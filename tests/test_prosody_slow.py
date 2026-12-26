# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and integration tests for prosody-slow."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from prosody_slow import EngineConfig, read_wav, resample_audio, slow_speech, write_wav
from prosody_slow.cli import main as cli_main
from prosody_slow.metrics import evaluate_conversion
from prosody_slow.report import build_html_report
from prosody_slow.validator import validate_submission_zip


def _make_synthetic_utterance(sample_rate: int = 48000, f0_hz: float = 140.0) -> np.ndarray:
    """Create a speech-like clip with quiet edges, plosive, vowel, pause, fricative, vowel."""
    rng = np.random.default_rng(123)
    parts: list[np.ndarray] = []

    def _silence(dur_s: float, noise_std: float = 0.0005) -> np.ndarray:
        n = int(round(dur_s * sample_rate))
        return rng.normal(0.0, noise_std, size=n)

    def _vowel(dur_s: float, f0: float, amp: float = 0.35) -> np.ndarray:
        n = int(round(dur_s * sample_rate))
        t = np.arange(n, dtype=np.float64) / sample_rate
        sig = (
            0.55 * np.sin(2.0 * math.pi * f0 * t)
            + 0.30 * np.sin(2.0 * math.pi * 2.0 * f0 * t + 0.3)
            + 0.18 * np.sin(2.0 * math.pi * 3.0 * f0 * t + 0.9)
            + 0.09 * np.sin(2.0 * math.pi * 4.0 * f0 * t + 1.4)
        )
        env = np.hanning(max(4, min(n, int(0.03 * sample_rate)) * 2))
        half = len(env) // 2
        amp_env = np.ones(n, dtype=np.float64)
        amp_env[:half] = env[:half]
        amp_env[-half:] = env[-half:]
        return amp * sig * amp_env

    def _plosive_burst(dur_s: float = 0.025) -> np.ndarray:
        n = int(round(dur_s * sample_rate))
        t = np.arange(n, dtype=np.float64) / sample_rate
        burst = np.exp(-t / 0.006) * (0.55 * rng.normal(0.0, 1.0, size=n) + 0.45 * np.sin(2 * math.pi * 1800 * t))
        return np.clip(burst, -0.8, 0.8)

    def _fricative(dur_s: float = 0.18) -> np.ndarray:
        n = int(round(dur_s * sample_rate))
        white = rng.normal(0.0, 1.0, size=n)
        # First-order high-pass creates sibilant /s/-like spectrum.
        hp = np.diff(white, prepend=white[0])
        hp *= 0.14 / (np.sqrt(np.mean(hp * hp)) + 1e-9)
        return hp

    parts.append(_silence(0.08))
    parts.append(_plosive_burst(0.025))
    parts.append(_vowel(0.55, f0_hz))
    parts.append(_silence(0.22))
    parts.append(_fricative(0.20))
    parts.append(_plosive_burst(0.020))
    parts.append(_vowel(0.60, f0_hz * 1.06))
    parts.append(_silence(0.09))
    return np.concatenate(parts)


@pytest.mark.parametrize("rate", [1.4, 1.7, 2.0])
def test_exact_duration_and_audio_hygiene(rate: float) -> None:
    sr = 48000
    x = _make_synthetic_utterance(sr, f0_hz=135.0)
    res = slow_speech(x, sr, EngineConfig(target_rate=rate))
    expected_n = int(round(len(x) * rate))
    assert len(res.audio) == expected_n
    assert np.all(np.isfinite(res.audio))

    metrics = evaluate_conversion(
        x,
        res.audio,
        sr,
        target_rate=rate,
        orig_analysis=res.analysis,
        frame_in_edges=res.plan.frame_in_edges,
        frame_out_edges=res.plan.frame_out_edges,
    )
    assert metrics["duration_error_pct"] < 0.05
    assert metrics["clipped_samples"] == 0.0
    assert metrics["peak_dbfs"] <= -0.95
    assert metrics["dc_offset"] < 1e-3
    assert abs(metrics["active_rms_delta_db"]) < 0.6
    assert abs(metrics["rms_delta_db"]) < 2.2
    assert metrics["max_edge_growth_ms"] < 25.0


@pytest.mark.parametrize("f0_hz", [105.0, 215.0])
def test_pitch_and_timbre_preservation(f0_hz: float) -> None:
    sr = 48000
    x = _make_synthetic_utterance(sr, f0_hz=f0_hz)
    res = slow_speech(x, sr, EngineConfig(target_rate=1.7))
    metrics = evaluate_conversion(
        x,
        res.audio,
        sr,
        target_rate=1.7,
        orig_analysis=res.analysis,
        frame_in_edges=res.plan.frame_in_edges,
        frame_out_edges=res.plan.frame_out_edges,
    )
    assert 0.0 <= metrics["f0_rmse_semitones"] < 0.5
    assert metrics["timbre_mfcc_cosine"] > 0.96


def test_non_uniform_phonetic_class_rates() -> None:
    sr = 48000
    x = _make_synthetic_utterance(sr, f0_hz=150.0)
    cfg = EngineConfig(target_rate=1.7)
    res = slow_speech(x, sr, cfg)
    rates = res.plan.class_mean_rates

    # Voiced steady-state vowels must elongate significantly more than transients and fricatives.
    assert rates["voiced"] > rates["fricative"]
    assert rates["voiced"] > 1.65
    # Verify strong transient bursts (w_transient > 0.5) remain razor-sharp.
    strong_trans = res.analysis.w_transient > 0.5
    assert np.any(strong_trans)
    assert float(np.mean(res.plan.local_rates[strong_trans])) < 1.18
    assert rates["fricative"] >= float(np.mean(res.plan.local_rates[strong_trans]))
    assert rates["edge"] <= 1.05
    assert res.plan.pause_added_share <= cfg.max_pause_share_of_added + 0.05


def test_independent_per_clip_determinism(tmp_path: Path) -> None:
    sr = 48000
    a = _make_synthetic_utterance(sr, f0_hz=120.0)
    b = _make_synthetic_utterance(sr, f0_hz=230.0)

    pa = tmp_path / "in" / "a.wav"
    pb = tmp_path / "in" / "b.wav"
    write_wav(pa, a, sr)
    write_wav(pb, b, sr)

    single_res = slow_speech(*read_wav(pa), EngineConfig(target_rate=1.7))
    single_wav = tmp_path / "single.wav"
    write_wav(single_wav, single_res.audio, sr)

    rc = cli_main(
        [
            "batch",
            "--in-dir",
            str(tmp_path / "in"),
            "--out-dir",
            str(tmp_path / "out"),
            "--rate",
            "1.7",
            "--sr",
            "48000",
        ]
    )
    assert rc == 0
    assert (tmp_path / "out" / "a.wav").read_bytes() == single_wav.read_bytes()


def test_edge_cases_and_resampling() -> None:
    # Speed-up fallback (< 1.0)
    x = _make_synthetic_utterance(16000, f0_hz=160.0)
    r_fast = slow_speech(x, 16000, EngineConfig(target_rate=0.85))
    assert len(r_fast.audio) == int(round(len(x) * 0.85))

    # Ultra-short clip
    short = np.sin(2.0 * math.pi * 220.0 * np.arange(800) / 16000.0) * 0.2
    r_short = slow_speech(short, 16000, EngineConfig(target_rate=1.7))
    assert len(r_short.audio) == int(round(len(short) * 1.7))

    # Digitally silent clip
    silent = np.zeros(24000, dtype=np.float64)
    r_sil = slow_speech(silent, 16000, EngineConfig(target_rate=1.7))
    assert len(r_sil.audio) == int(round(24000 * 1.7))
    assert np.all(np.isfinite(r_sil.audio))

    # Hot signal limiting
    hot = np.sin(2.0 * math.pi * 180.0 * np.arange(48000) / 48000.0) * 1.4
    r_hot = slow_speech(hot, 48000, EngineConfig(target_rate=1.7))
    assert float(np.max(np.abs(r_hot.audio))) <= 10.0 ** (-1.0 / 20.0) + 1e-4

    # Pure-NumPy resampling to 48 kHz
    y48 = resample_audio(x, 16000, 48000)
    assert len(y48) == len(x) * 3


def test_batch_manifest_zip_and_validator(tmp_path: Path) -> None:
    sr = 48000
    nat_dir = tmp_path / "test" / "natural"
    nat_dir.mkdir(parents=True)
    cid1 = "00000000-0000-0000-0000-000000000001"
    cid2 = "00000000-0000-0000-0000-000000000002"
    write_wav(nat_dir / f"{cid1}.wav", _make_synthetic_utterance(sr, 125.0), sr)
    write_wav(nat_dir / f"{cid2}.wav", _make_synthetic_utterance(sr, 210.0), sr)

    manifest = tmp_path / "test" / "metadata.tsv"
    manifest.write_text(
        "clip_id\tnatural_path\tsentence\n"
        f"{cid1}\tnatural/{cid1}.wav\tYes, I understand the question.\n"
        f"{cid2}\tnatural/{cid2}.wav\tWait; let me check the time.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    zp = tmp_path / "submission.zip"
    rc = cli_main(
        [
            "batch",
            "--in-dir",
            str(nat_dir),
            "--out-dir",
            str(out_dir),
            "--manifest",
            str(manifest),
            "--zip",
            str(zp),
            "--rate",
            "1.7",
            "--sr",
            "48000",
            "--use-text",
        ]
    )
    assert rc == 0
    rep = validate_submission_zip(zp, natural_dir=nat_dir, manifest_path=manifest, expected_rate=1.7, expected_sr=48000)
    assert rep.ok
    assert rep.checked_files == 2
    assert rep.max_ratio_error < 0.001
    assert rep.total_clipped_samples == 0

    with zipfile.ZipFile(zp, "r") as zf:
        assert sorted(zf.namelist()) == [f"{cid1}.wav", f"{cid2}.wav"]

    # Bad nested folder ZIP must fail validation.
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.write(out_dir / f"{cid1}.wav", arcname=f"folder/{cid1}.wav")
    bad_rep = validate_submission_zip(bad_zip, natural_dir=nat_dir, manifest_path=manifest)
    assert not bad_rep.ok
    assert any("Enclosing directory" in e for e in bad_rep.errors)


def test_html_report_generation(tmp_path: Path) -> None:
    sr = 16000
    x = _make_synthetic_utterance(sr, f0_hz=150.0)
    res = slow_speech(x, sr, EngineConfig(target_rate=1.7))
    html_path = tmp_path / "report.html"
    build_html_report(
        {
            "target_rate": 1.7,
            "sample_rate": sr,
            "num_clips": 1,
            "methods": {
                "prosody_slow": {
                    "duration_error_pct": 0.001,
                    "f0_rmse_semitones": 0.05,
                    "timbre_mfcc_cosine": 0.995,
                    "voicing_retention": 0.99,
                    "transient_sharpness": 0.95,
                    "max_edge_growth_ms": 0.0,
                    "clipped_samples": 0.0,
                    "rms_delta_db": 0.02,
                }
            },
        },
        [
            {
                "name": "synth.wav",
                "sample_rate": sr,
                "orig": x,
                "prosody_slow": res.audio,
                "uniform_wsola": res.audio,
                "local_rates": res.plan.local_rates.tolist(),
                "class_means": res.plan.class_mean_rates,
            }
        ],
        html_path,
    )
    content = html_path.read_text(encoding="utf-8")
    assert "prosody-slow Benchmark Report" in content
    assert "data:audio/wav;base64," in content
