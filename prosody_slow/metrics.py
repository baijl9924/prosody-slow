# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Quantitative acoustic evaluation metrics for speech slowing systems."""

from __future__ import annotations

import math

import numpy as np

from .analysis import FrameAnalysis, analyze_audio
from .audio_io import rms_db
from .config import EngineConfig


def _log_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 26,
    f_min: float = 60.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Build triangular Mel filterbank matrix [n_mels, n_fft // 2 + 1]."""
    f_hi = min(sample_rate * 0.48, f_max or 7600.0)
    mel_lo = 2595.0 * math.log10(1.0 + f_min / 700.0)
    mel_hi = 2595.0 * math.log10(1.0 + f_hi / 700.0)
    mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f0, f1, f2 = bins[m - 1], bins[m], bins[m + 1]
        if f1 > f0:
            fb[m - 1, f0:f1] = (np.arange(f0, f1) - f0) / (f1 - f0)
        if f2 > f1:
            fb[m - 1, f1:f2] = (f2 - np.arange(f1, f2)) / (f2 - f1)
    return fb


def _mfcc_summary(audio: np.ndarray, sample_rate: int, n_mfcc: int = 16) -> np.ndarray:
    """Compute active-speech mean MFCC vector for speaker timbre similarity."""
    win = max(64, int(round(sample_rate * 0.025)))
    hop = max(32, int(round(sample_rate * 0.010)))
    n_fft = 1 << max(win, 256).bit_length()
    if len(audio) < win:
        return np.zeros(n_mfcc, dtype=np.float64)

    fb = _log_mel_filterbank(sample_rate, n_fft)
    n_mels = fb.shape[0]
    k = np.arange(n_mfcc, dtype=np.float64)[:, None]
    n = np.arange(n_mels, dtype=np.float64)[None, :]
    dct = np.cos(math.pi * k * (n + 0.5) / n_mels)

    window = np.hanning(win)
    n_frames = 1 + (len(audio) - win) // hop
    feats: list[np.ndarray] = []
    energies: list[float] = []
    for i in range(n_frames):
        seg = audio[i * hop : i * hop + win]
        e = float(np.mean(seg * seg))
        energies.append(e)
        pow_spec = np.abs(np.fft.rfft(seg * window, n=n_fft)) ** 2
        mel = np.log(np.maximum(fb @ pow_spec, 1e-12))
        # Drop c0 (overall gain) so cosine measures timbre/formant envelope.
        feats.append((dct @ mel)[1:])

    arr = np.asarray(feats, dtype=np.float64)
    e_arr = np.asarray(energies, dtype=np.float64)
    active = e_arr >= max(1e-7, float(np.percentile(e_arr, 35)))
    if not np.any(active):
        active = np.ones(len(e_arr), dtype=bool)
    return np.mean(arr[active], axis=0)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _quiet_run_samples(audio: np.ndarray, threshold: float = 64.0 / 32768.0) -> tuple[int, int]:
    """Count leading and trailing contiguous quiet samples (Topic 95 metric)."""
    loud = np.where(np.abs(audio) > threshold)[0]
    if len(loud) == 0:
        return len(audio), 0
    return int(loud[0]), int(len(audio) - 1 - loud[-1])


def evaluate_conversion(
    orig: np.ndarray,
    conv: np.ndarray,
    sample_rate: int,
    target_rate: float = 1.7,
    orig_analysis: FrameAnalysis | None = None,
    frame_in_edges: np.ndarray | None = None,
    frame_out_edges: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute comprehensive acoustic preservation & sanity metrics."""
    cfg = EngineConfig(target_rate=target_rate)
    a_orig = orig_analysis if orig_analysis is not None else analyze_audio(orig, sample_rate, cfg)
    a_conv = analyze_audio(conv, sample_rate, cfg)

    n_target = target_rate * len(orig)
    actual_ratio = len(conv) / max(1, len(orig))
    dur_err_pct = 100.0 * abs(len(conv) - n_target) / max(1.0, n_target)

    # Pitch (F0) preservation RMSE in semitones on aligned voiced frames.
    f0_errs_st: list[float] = []
    if a_orig.num_frames > 2 and a_conv.num_frames > 2:
        for i in range(a_orig.num_frames):
            f_ref = float(a_orig.f0_hz[i])
            if f_ref <= 0.0 or a_orig.voicing_prob[i] < 0.65:
                continue
            if frame_out_edges is not None and i < len(frame_out_edges) - 1:
                out_mid = 0.5 * (frame_out_edges[i] + frame_out_edges[i + 1])
                j = int(round(out_mid / a_conv.hop_samples))
            else:
                j = int(round((i / max(1, a_orig.num_frames - 1)) * (a_conv.num_frames - 1)))
            j = max(0, min(a_conv.num_frames - 1, j))
            # Allow ±1 frame lookup tolerance for tiny alignment jitter.
            best_err: float | None = None
            for jj in range(max(0, j - 1), min(a_conv.num_frames, j + 2)):
                f_cur = float(a_conv.f0_hz[jj])
                if f_cur > 0.0 and a_conv.voicing_prob[jj] > 0.50:
                    err = abs(12.0 * math.log2(f_cur / f_ref))
                    if best_err is None or err < best_err:
                        best_err = err
            if best_err is not None and best_err < 12.0:
                f0_errs_st.append(best_err)
    f0_rmse_st = (
        math.sqrt(sum(e * e for e in f0_errs_st) / len(f0_errs_st))
        if f0_errs_st
        else float("nan")
    )
    f0_median_st = float(np.median(f0_errs_st)) if f0_errs_st else float("nan")
    f0_within_1st = (
        float(np.mean(np.asarray(f0_errs_st) <= 1.0)) if f0_errs_st else float("nan")
    )

    # Speaker identity / spectral envelope similarity (active MFCC cosine).
    mfcc_orig = _mfcc_summary(orig, sample_rate)
    mfcc_conv = _mfcc_summary(conv, sample_rate)
    timbre_cos = _cosine(mfcc_orig, mfcc_conv)

    # Voiced harmonicity / voicing retention (lower = metallic/phasiness distortion).
    v_mask_o = a_orig.voicing_prob > 0.65
    v_mask_c = a_conv.voicing_prob > 0.65
    voiced_frac_orig = float(np.mean(v_mask_o)) if len(v_mask_o) else 0.0
    voiced_frac_conv = float(np.mean(v_mask_c)) if len(v_mask_c) else 0.0
    voicing_retention = voiced_frac_conv / max(voiced_frac_orig, 1e-6) if voiced_frac_orig > 0 else 1.0

    # Consonant transient sharpness: compare p95 positive spectral-flux peak height.
    # Uniform stretching smears sharp onset spikes, dropping p95 flux significantly.
    flux_o_p95 = float(np.percentile(a_orig.flux, 95)) if len(a_orig.flux) else 0.0
    flux_c_p95 = float(np.percentile(a_conv.flux, 95)) if len(a_conv.flux) else 0.0
    transient_sharpness = flux_c_p95 / max(flux_o_p95, 1e-6) if flux_o_p95 > 0 else 1.0

    # Clipping, DC offset, loudness match, and quiet-edge growth (Topic 95 check).
    peak = float(np.max(np.abs(conv))) if len(conv) else 0.0
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
    clipped_samples = int(np.sum(np.abs(conv) >= 0.9999))
    dc_offset = abs(float(np.mean(conv))) if len(conv) else 0.0
    rms_delta_db = rms_db(conv) - rms_db(orig)

    def _active_rms_db(sig: np.ndarray) -> float:
        fr = max(64, int(0.02 * sample_rate))
        nf = len(sig) // fr
        if nf < 2:
            return rms_db(sig)
        blk = sig[: nf * fr].reshape(nf, fr)
        e = np.sqrt(np.mean(blk * blk, axis=1) + 1e-24)
        thr = max(10.0 ** (-50.0 / 20.0), float(np.percentile(e, 15)) * 2.5)
        act = e >= thr
        val = float(np.sqrt(np.mean(e[act] ** 2) + 1e-24)) if np.any(act) else float(np.sqrt(np.mean(sig * sig) + 1e-24))
        return 20.0 * math.log10(max(val, 1e-12))

    active_rms_delta_db = _active_rms_db(conv) - _active_rms_db(orig)

    orig_lead, orig_trail = _quiet_run_samples(orig)
    conv_lead, conv_trail = _quiet_run_samples(conv)
    lead_growth_ms = (conv_lead - orig_lead) * 1000.0 / sample_rate
    trail_growth_ms = (conv_trail - orig_trail) * 1000.0 / sample_rate
    max_edge_growth_ms = max(0.0, lead_growth_ms, trail_growth_ms)

    return {
        "actual_ratio": round(actual_ratio, 5),
        "duration_error_pct": round(dur_err_pct, 5),
        "f0_rmse_semitones": round(f0_rmse_st, 4) if not math.isnan(f0_rmse_st) else -1.0,
        "f0_median_semitones": round(f0_median_st, 4) if not math.isnan(f0_median_st) else -1.0,
        "f0_within_1st": round(f0_within_1st, 4) if not math.isnan(f0_within_1st) else -1.0,
        "timbre_mfcc_cosine": round(timbre_cos, 5),
        "voicing_retention": round(voicing_retention, 4),
        "transient_sharpness": round(transient_sharpness, 4),
        "peak_dbfs": round(peak_dbfs, 3),
        "clipped_samples": float(clipped_samples),
        "dc_offset": round(dc_offset, 6),
        "rms_delta_db": round(rms_delta_db, 3),
        "active_rms_delta_db": round(active_rms_delta_db, 3),
        "lead_edge_growth_ms": round(lead_growth_ms, 2),
        "trail_edge_growth_ms": round(trail_growth_ms, 2),
        "max_edge_growth_ms": round(max_edge_growth_ms, 2),
    }
