# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Command-line interface for prosody-slow."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from . import EngineConfig, read_wav, slow_speech, write_wav
from .audio_io import resample_audio
from .baselines import ffmpeg_atempo, phase_vocoder, uniform_wsola
from .metrics import evaluate_conversion
from .report import build_html_report
from .validator import validate_submission_zip

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def _cmd_convert(args: argparse.Namespace) -> int:
    audio, sr = read_wav(args.input)
    cfg = EngineConfig(
        target_rate=args.rate,
        target_sample_rate=args.sr,
        use_text_hints=bool(args.text),
    )
    res = slow_speech(audio, sr, cfg, text=args.text)
    write_wav(args.output, res.audio, res.sample_rate)
    if args.stats:
        ref = resample_audio(audio, sr, res.sample_rate) if sr != res.sample_rate else audio
        m = evaluate_conversion(
            ref,
            res.audio,
            res.sample_rate,
            target_rate=args.rate,
            orig_analysis=res.analysis,
            frame_in_edges=res.plan.frame_in_edges,
            frame_out_edges=res.plan.frame_out_edges,
        )
        m["class_mean_rates"] = {k: round(v, 3) for k, v in res.plan.class_mean_rates.items()}
        m["pause_added_share"] = round(res.plan.pause_added_share, 3)
        print(json.dumps(m, indent=2))
    return 0


def _collect_batch_jobs(
    in_dir: Path | None,
    manifest_path: Path | None,
) -> list[tuple[str, Path, str | None]]:
    jobs: list[tuple[str, Path, str | None]] = []
    if manifest_path is not None:
        delim = "\t" if manifest_path.suffix.lower() == ".tsv" else ","
        base = manifest_path.parent
        with manifest_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter=delim):
                cid = row.get("clip_id", "").strip()
                if not cid:
                    continue
                nat_rel = row.get("natural_path", "").strip()
                if in_dir is not None and (in_dir / f"{cid}.wav").is_file():
                    path = in_dir / f"{cid}.wav"
                elif nat_rel:
                    path = base / nat_rel
                elif in_dir is not None:
                    path = in_dir / f"{cid}.wav"
                else:
                    raise FileNotFoundError(f"Cannot resolve audio path for clip_id={cid}")
                text = row.get("sentence", "").strip() or None
                jobs.append((cid, path, text))
    elif in_dir is not None:
        for p in sorted(in_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                jobs.append((p.stem, p, None))
    else:
        raise ValueError("Provide --in-dir or --manifest")
    return jobs


def _cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.in_dir) if args.in_dir else None
    manifest = Path(args.manifest) if args.manifest else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = _collect_batch_jobs(in_dir, manifest)
    if not jobs:
        print("No input clips found.", file=sys.stderr)
        return 1

    cfg = EngineConfig(
        target_rate=args.rate,
        target_sample_rate=args.sr,
        use_text_hints=args.use_text,
    )

    out_paths: list[tuple[str, Path]] = []
    for cid, src_path, text in jobs:
        audio, sr = read_wav(src_path)
        # Process every clip strictly independently (zero cross-clip state).
        res = slow_speech(audio, sr, cfg, text=text if args.use_text else None)
        dst = out_dir / f"{cid}.wav"
        write_wav(dst, res.audio, res.sample_rate)
        out_paths.append((cid, dst))

    print(f"Converted {len(out_paths)} clips to {out_dir}")

    if args.zip:
        zp = Path(args.zip)
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
            for cid, dst in out_paths:
                # Flat top-level archive entry with zero enclosing folder.
                zf.write(dst, arcname=f"{cid}.wav")
        print(f"Wrote submission archive: {zp}")

        report = validate_submission_zip(
            zp,
            natural_dir=in_dir,
            manifest_path=manifest,
            expected_rate=args.rate,
            expected_sr=args.sr or 48000,
        )
        print(
            f"Validation ok={report.ok} files={report.checked_files} "
            f"max_ratio_err={report.max_ratio_error:.6f} "
            f"max_edge_growth_ms={report.max_edge_growth_ms:.2f} "
            f"clipped={report.total_clipped_samples}"
        )
        for err in report.errors[:10]:
            print(f"ERROR: {err}", file=sys.stderr)
        for warn in report.warnings[:10]:
            print(f"WARN: {warn}", file=sys.stderr)
        if not report.ok:
            return 2

    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_submission_zip(
        args.zip,
        natural_dir=args.natural_dir,
        manifest_path=args.manifest,
        expected_rate=args.rate,
        ratio_tolerance=args.tolerance,
        expected_sr=args.sr,
    )
    print(
        json.dumps(
            {
                "ok": report.ok,
                "checked_files": report.checked_files,
                "max_ratio_error": report.max_ratio_error,
                "max_edge_growth_ms": report.max_edge_growth_ms,
                "total_clipped_samples": report.total_clipped_samples,
                "errors": report.errors,
                "warnings": report.warnings,
            },
            indent=2,
        )
    )
    return 0 if report.ok else 2


def _cmd_benchmark(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not files:
        print(f"No audio files found in {in_dir}", file=sys.stderr)
        return 1

    target_sr = args.sr
    cfg = EngineConfig(target_rate=args.rate, target_sample_rate=None)

    per_method: dict[str, list[dict[str, float]]] = {
        "prosody_slow": [],
        "uniform_wsola": [],
        "phase_vocoder": [],
        "ffmpeg_atempo": [],
    }
    class_rates_acc: dict[str, list[float]] = {}
    pause_shares: list[float] = []
    per_clip: list[dict[str, Any]] = []
    html_samples: list[dict[str, Any]] = []

    for p in files:
        audio, sr = read_wav(p)
        if target_sr is not None and sr != target_sr:
            audio = resample_audio(audio, sr, target_sr)
            sr = target_sr

        res = slow_speech(audio, sr, cfg)
        unif = uniform_wsola(audio, sr, args.rate)
        pvoc = phase_vocoder(audio, sr, args.rate)
        atmp = ffmpeg_atempo(audio, sr, args.rate)

        clip_entry: dict[str, Any] = {
            "clip": p.name,
            "duration_s": round(len(audio) / sr, 3),
            "class_mean_rates": {k: round(v, 3) for k, v in res.plan.class_mean_rates.items()},
            "pause_added_share": round(res.plan.pause_added_share, 3),
        }
        for k, v in res.plan.class_mean_rates.items():
            class_rates_acc.setdefault(k, []).append(v)
        pause_shares.append(res.plan.pause_added_share)

        m_pros = evaluate_conversion(
            audio,
            res.audio,
            sr,
            target_rate=args.rate,
            orig_analysis=res.analysis,
            frame_in_edges=res.plan.frame_in_edges,
            frame_out_edges=res.plan.frame_out_edges,
        )
        per_method["prosody_slow"].append(m_pros)
        clip_entry["prosody_slow"] = m_pros

        m_unif = evaluate_conversion(audio, unif, sr, target_rate=args.rate, orig_analysis=res.analysis)
        per_method["uniform_wsola"].append(m_unif)
        clip_entry["uniform_wsola"] = m_unif

        m_pvoc = evaluate_conversion(audio, pvoc, sr, target_rate=args.rate, orig_analysis=res.analysis)
        per_method["phase_vocoder"].append(m_pvoc)
        clip_entry["phase_vocoder"] = m_pvoc

        if atmp is not None:
            m_atmp = evaluate_conversion(audio, atmp, sr, target_rate=args.rate, orig_analysis=res.analysis)
            per_method["ffmpeg_atempo"].append(m_atmp)
            clip_entry["ffmpeg_atempo"] = m_atmp

        per_clip.append(clip_entry)
        html_samples.append(
            {
                "name": p.name,
                "sample_rate": sr,
                "orig": audio,
                "prosody_slow": res.audio,
                "uniform_wsola": unif,
                "local_rates": res.plan.local_rates.tolist(),
                "class_means": res.plan.class_mean_rates,
            }
        )

    agg_methods: dict[str, dict[str, float]] = {}
    for method, items in per_method.items():
        if not items:
            continue
        keys = items[0].keys()
        agg: dict[str, float] = {}
        for k in keys:
            vals = [float(x[k]) for x in items if not (k == "f0_rmse_semitones" and x[k] < 0)]
            if not vals:
                agg[k] = 0.0
            elif k == "clipped_samples":
                agg[k] = float(sum(vals))
            elif k == "max_edge_growth_ms":
                agg[k] = round(max(vals), 2)
            else:
                agg[k] = round(float(np.mean(vals)), 5)
        agg_methods[method] = agg

    summary: dict[str, Any] = {
        "target_rate": args.rate,
        "sample_rate": target_sr or sr,
        "num_clips": len(files),
        "mean_class_rates": {k: round(float(np.mean(v)), 3) for k, v in class_rates_acc.items()},
        "mean_pause_added_share": round(float(np.mean(pause_shares)), 3),
        "methods": agg_methods,
        "per_clip": per_clip,
    }

    text = json.dumps(summary, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_clip"}, indent=2))

    if args.out_html:
        build_html_report(summary, html_samples, args.out_html)
        print(f"Wrote HTML report: {args.out_html}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prosody-slow",
        description="Phonetic-aware prosody-preserving speech slowing engine (MPL-2.0)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert a single audio clip")
    p_conv.add_argument("input", help="Input audio path (WAV or ffmpeg-supported)")
    p_conv.add_argument("output", help="Output mono 16-bit PCM WAV path")
    p_conv.add_argument("--rate", type=float, default=1.7, help="Target stretch ratio (default: 1.7)")
    p_conv.add_argument("--sr", type=int, default=None, help="Optional output sample rate (e.g. 48000)")
    p_conv.add_argument("--text", default=None, help="Optional sentence text for phrasing pause hints")
    p_conv.add_argument("--stats", action="store_true", help="Print JSON acoustic metrics")
    p_conv.set_defaults(func=_cmd_convert)

    p_batch = sub.add_parser("batch", help="Process a directory or metadata.tsv independently per clip")
    p_batch.add_argument("--in-dir", default=None, help="Directory of natural input audio clips")
    p_batch.add_argument("--out-dir", required=True, help="Directory to write slowed 48 kHz mono WAVs")
    p_batch.add_argument("--manifest", default=None, help="Optional metadata.tsv / metadata.csv")
    p_batch.add_argument("--zip", default=None, help="Optional flat top-level submission.zip path")
    p_batch.add_argument("--rate", type=float, default=1.7, help="Target stretch ratio (default: 1.7)")
    p_batch.add_argument("--sr", type=int, default=48000, help="Output sample rate (default: 48000)")
    p_batch.add_argument("--use-text", action="store_true", help="Use sentence punctuation hints from manifest")
    p_batch.set_defaults(func=_cmd_batch)

    p_val = sub.add_parser("validate", help="Validate a submission ZIP archive")
    p_val.add_argument("--zip", required=True, help="Submission ZIP path")
    p_val.add_argument("--natural-dir", default=None, help="Directory of natural input WAVs")
    p_val.add_argument("--manifest", default=None, help="Optional metadata.tsv / metadata.csv")
    p_val.add_argument("--rate", type=float, default=1.7, help="Expected stretch ratio (default: 1.7)")
    p_val.add_argument("--tolerance", type=float, default=0.005, help="Allowed ratio tolerance")
    p_val.add_argument("--sr", type=int, default=48000, help="Expected sample rate (default: 48000)")
    p_val.set_defaults(func=_cmd_validate)

    p_bm = sub.add_parser("benchmark", help="Benchmark prosody-slow vs uniform baselines")
    p_bm.add_argument("--input-dir", required=True, help="Directory of input speech clips")
    p_bm.add_argument("--out-json", default=None, help="Output JSON metrics path")
    p_bm.add_argument("--out-html", default=None, help="Output standalone HTML A/B report path")
    p_bm.add_argument("--rate", type=float, default=1.7, help="Target stretch ratio (default: 1.7)")
    p_bm.add_argument("--sr", type=int, default=48000, help="Working/eval sample rate (default: 48000)")
    p_bm.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
