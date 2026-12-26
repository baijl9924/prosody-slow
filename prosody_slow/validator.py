# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pre-flight validator for competition submission ZIP archives and WAV files."""

from __future__ import annotations

import csv
import io
import wave
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio_io import _read_pcm_bytes, read_wav
from .metrics import _quiet_run_samples


@dataclass
class ValidationReport:
    """Result of validating a submission ZIP against competition requirements."""

    ok: bool
    checked_files: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    max_ratio_error: float = 0.0
    max_edge_growth_ms: float = 0.0
    total_clipped_samples: int = 0


def _read_wav_bytes_checked(raw: bytes) -> tuple[np.ndarray, int, int, int]:
    """Validate WAV container header and decode PCM samples."""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        ch = wf.getnchannels()
        width = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        comp = wf.getcomptype()
        if comp != "NONE":
            raise ValueError(f"compressed WAV ({comp})")
        frames = wf.readframes(nframes)
    data = _read_pcm_bytes(frames, width)
    return data, ch, width, sr


def validate_submission_zip(
    zip_path: str | Path,
    natural_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    expected_rate: float = 1.7,
    ratio_tolerance: float = 0.005,
    expected_sr: int = 48000,
    edge_warn_ms: float = 35.0,
) -> ValidationReport:
    """Check ZIP layout, WAV format, duration ratio, clipping, and quiet edges."""
    zp = Path(zip_path)
    errors: list[str] = []
    warnings: list[str] = []
    if not zp.is_file():
        return ValidationReport(ok=False, checked_files=0, errors=[f"Missing zip: {zp}"])

    expected_ids: dict[str, Path] = {}
    if manifest_path is not None:
        mp = Path(manifest_path)
        if not mp.is_file():
            return ValidationReport(ok=False, checked_files=0, errors=[f"Missing manifest: {mp}"])
        delim = "\t" if mp.suffix.lower() == ".tsv" else ","
        with mp.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            base_dir = mp.parent
            for row in reader:
                cid = row.get("clip_id", "").strip()
                if not cid:
                    continue
                nat_rel = row.get("natural_path", "").strip()
                if natural_dir is not None:
                    nat_p = Path(natural_dir) / f"{cid}.wav"
                    if not nat_p.is_file() and nat_rel:
                        nat_p = base_dir / nat_rel
                else:
                    nat_p = base_dir / nat_rel if nat_rel else Path("")
                expected_ids[cid] = nat_p
    elif natural_dir is not None:
        for p in sorted(Path(natural_dir).glob("*.wav")):
            expected_ids[p.stem] = p

    max_ratio_err = 0.0
    max_edge_growth = 0.0
    total_clipped = 0
    checked = 0

    with zipfile.ZipFile(zp, "r") as zf:
        names = zf.namelist()
        # Reject enclosing folders, hidden files, and non-WAV entries.
        seen_ids: set[str] = set()
        for name in names:
            if "/" in name or "\\" in name:
                errors.append(f"Enclosing directory not allowed: {name}")
                continue
            if not name.endswith(".wav"):
                errors.append(f"Unexpected non-WAV file: {name}")
                continue
            cid = name[:-4]
            if cid in seen_ids:
                errors.append(f"Duplicate entry: {name}")
                continue
            seen_ids.add(cid)

            try:
                data, ch, width, sr = _read_wav_bytes_checked(zf.read(name))
            except Exception as exc:
                errors.append(f"Unreadable WAV {name}: {exc}")
                continue

            if ch != 1:
                errors.append(f"{name}: expected mono (1 ch), got {ch}")
            if width != 2:
                errors.append(f"{name}: expected 16-bit PCM (2 bytes), got {width}")
            if sr != expected_sr:
                errors.append(f"{name}: expected {expected_sr} Hz, got {sr} Hz")
            if not np.all(np.isfinite(data)):
                errors.append(f"{name}: contains NaN or Inf")
                continue

            clipped = int(np.sum(np.abs(data) >= 32767.0 / 32768.0))
            total_clipped += clipped
            if clipped > 0:
                warnings.append(f"{name}: {clipped} samples hit full-scale")

            nat_p = expected_ids.get(cid)
            if nat_p is not None and nat_p.is_file():
                nat_audio, nat_sr = read_wav(nat_p)
                nat_dur = len(nat_audio) / max(1, nat_sr)
                out_dur = len(data) / max(1, sr)
                ratio = out_dur / max(nat_dur, 1e-9)
                r_err = abs(ratio - expected_rate)
                max_ratio_err = max(max_ratio_err, r_err)
                if r_err > ratio_tolerance:
                    errors.append(
                        f"{name}: ratio {ratio:.5f} outside {expected_rate:.3f} +/- {ratio_tolerance}"
                    )

                if nat_sr == sr:
                    n_lead, n_trail = _quiet_run_samples(nat_audio)
                    o_lead, o_trail = _quiet_run_samples(data)
                    lead_ms = (o_lead - n_lead) * 1000.0 / sr
                    trail_ms = (o_trail - n_trail) * 1000.0 / sr
                    growth = max(0.0, lead_ms, trail_ms)
                    max_edge_growth = max(max_edge_growth, growth)
                    if growth > edge_warn_ms:
                        warnings.append(
                            f"{name}: quiet edge grew by {growth:.1f} ms (lead={lead_ms:.1f}, trail={trail_ms:.1f})"
                        )
            checked += 1

        if expected_ids:
            exp_set = set(expected_ids.keys())
            missing = sorted(exp_set - seen_ids)
            extra = sorted(seen_ids - exp_set)
            if missing:
                errors.append(f"Missing {len(missing)} clips (first: {missing[:3]})")
            if extra:
                errors.append(f"Extra {len(extra)} clips (first: {extra[:3]})")

    return ValidationReport(
        ok=len(errors) == 0,
        checked_files=checked,
        errors=errors,
        warnings=warnings,
        max_ratio_error=round(max_ratio_err, 6),
        max_edge_growth_ms=round(max_edge_growth, 2),
        total_clipped_samples=total_clipped,
    )
