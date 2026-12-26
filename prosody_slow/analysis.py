# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Phonetic acoustic feature extraction, YIN pitch tracking, and soft class weights."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import EngineConfig


@dataclass
class FrameAnalysis:
    """Per-frame acoustic features and soft phonetic class posteriors."""

    sample_rate: int
    hop_samples: int
    win_samples: int
    num_frames: int
    frame_centers: np.ndarray
    rms_db: np.ndarray
    snr_db: np.ndarray
    noise_floor_db: float
    zcr: np.ndarray
    flatness: np.ndarray
    flux: np.ndarray
    hf_ratio: np.ndarray
    f0_hz: np.ndarray
    voicing_prob: np.ndarray
    # Soft class posteriors (each shape [num_frames], rows sum to 1.0)
    w_edge: np.ndarray
    w_pause: np.ndarray
    w_transient: np.ndarray
    w_fricative: np.ndarray
    w_voiced: np.ndarray
    # Contiguous quiet-margin frame indices at start/end (never stretched)
    lead_edge_frames: int
    trail_edge_frames: int


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _smooth_1d(x: np.ndarray, sigma_frames: float) -> np.ndarray:
    if sigma_frames <= 0.1 or len(x) < 3:
        return x.copy()
    radius = max(1, int(math.ceil(3.0 * sigma_frames)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(x, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _yin_frame_pitch(
    frame: np.ndarray,
    sample_rate: int,
    tau_min: int,
    tau_max: int,
    threshold: float,
) -> tuple[float, float]:
    """FFT-accelerated YIN pitch estimator for a single frame.

    Returns (f0_hz, voicing_prob) where f0_hz=0.0 when unvoiced.
    """
    n = len(frame)
    w = min(n, tau_max + n // 2)
    if w <= tau_max + 2:
        return 0.0, 0.0
    x = frame - np.mean(frame)
    energy = float(np.dot(x, x))
    if energy < 1e-10:
        return 0.0, 0.0

    # Windowed energy prefix for exact difference function d(tau).
    half = n // 2
    if half <= tau_min + 2:
        return 0.0, 0.0
    max_lag = min(tau_max, n - half - 1)
    if max_lag <= tau_min + 2:
        return 0.0, 0.0

    n_fft = 1 << (n + max_lag).bit_length()
    spec_a = np.fft.rfft(x[:half], n=n_fft)
    spec_b = np.fft.rfft(x, n=n_fft)
    corr = np.fft.irfft(spec_b * np.conj(spec_a), n=n_fft)[: max_lag + 1]

    sq = x * x
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    e0 = cs[half]
    e_tau = cs[half : half + max_lag + 1] - cs[: max_lag + 1]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * corr)

    # Cumulative mean normalized difference function (CMNDF).
    cmndf = np.ones(max_lag + 1, dtype=np.float64)
    cum = np.cumsum(diff[1:])
    lags = np.arange(1, max_lag + 1, dtype=np.float64)
    cmndf[1:] = diff[1:] * lags / np.maximum(cum, 1e-18)

    # First local minimum below threshold (avoids octave errors).
    seg = cmndf[tau_min : max_lag + 1]
    if len(seg) == 0:
        return 0.0, 0.0
    below = np.where(seg < threshold)[0]
    if len(below) > 0:
        idx = int(below[0]) + tau_min
        while idx + 1 <= max_lag and cmndf[idx + 1] < cmndf[idx]:
            idx += 1
        tau = idx
    else:
        tau = int(np.argmin(seg)) + tau_min

    d_min = float(cmndf[tau])

    # Parabolic interpolation for sub-sample pitch accuracy.
    tau_refined = float(tau)
    if 1 <= tau < max_lag:
        a = float(cmndf[tau - 1])
        b = float(cmndf[tau])
        c = float(cmndf[tau + 1])
        denom = 2.0 * (a - 2.0 * b + c)
        if abs(denom) > 1e-12:
            shift = max(-0.5, min(0.5, (a - c) / denom))
            tau_refined = tau + shift

    f0 = sample_rate / max(tau_refined, 1e-6)
    # Smooth voicing probability calibrated to YIN's typical dips (0.02..0.35).
    voicing = float(_sigmoid((0.28 - d_min) / 0.07))
    if d_min > 0.55:
        return 0.0, voicing * 0.25
    return f0, voicing


def _median_smooth_f0(f0: np.ndarray, voicing: np.ndarray) -> np.ndarray:
    """Remove isolated octave jumps with a 5-frame masked median filter."""
    out = f0.copy()
    n = len(f0)
    if n < 5:
        return out
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        vals = f0[lo:hi]
        mask = (vals > 0.0) & (voicing[lo:hi] > 0.45)
        if np.sum(mask) >= 3:
            out[i] = float(np.median(vals[mask]))
    return out


def analyze_audio(
    audio: np.ndarray,
    sample_rate: int,
    config: EngineConfig | None = None,
) -> FrameAnalysis:
    """Extract acoustic features and soft phonetic class posteriors."""
    cfg = config or EngineConfig()
    x = np.asarray(audio, dtype=np.float64)
    n_samples = len(x)

    hop = max(16, int(round(sample_rate * cfg.hop_ms / 1000.0)))
    win = max(hop * 2, int(round(sample_rate * cfg.win_ms / 1000.0)))
    # YIN benefits from a slightly wider analysis frame to resolve 65 Hz male F0.
    yin_win = max(win, int(round(sample_rate * 0.036)))

    if n_samples == 0:
        empty = np.zeros(0, dtype=np.float64)
        return FrameAnalysis(
            sample_rate=sample_rate,
            hop_samples=hop,
            win_samples=win,
            num_frames=0,
            frame_centers=empty,
            rms_db=empty,
            snr_db=empty,
            noise_floor_db=-70.0,
            zcr=empty,
            flatness=empty,
            flux=empty,
            hf_ratio=empty,
            f0_hz=empty,
            voicing_prob=empty,
            w_edge=empty,
            w_pause=empty,
            w_transient=empty,
            w_fricative=empty,
            w_voiced=empty,
            lead_edge_frames=0,
            trail_edge_frames=0,
        )

    num_frames = max(1, int(math.ceil(n_samples / hop)))
    centers = np.minimum(n_samples - 1, np.arange(num_frames) * hop + hop // 2)

    half_win = win // 2
    half_yin = yin_win // 2
    padded = np.pad(x, (half_win, win), mode="constant")
    padded_yin = np.pad(x, (half_yin, yin_win), mode="constant")

    window = np.hanning(win)
    n_fft = 1 << max(win, 256).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    hf_mask = freqs >= 2800.0
    speech_band = (freqs >= 80.0) & (freqs <= min(sample_rate * 0.48, 10000.0))

    rms_arr = np.empty(num_frames, dtype=np.float64)
    zcr_arr = np.empty(num_frames, dtype=np.float64)
    flat_arr = np.empty(num_frames, dtype=np.float64)
    hf_arr = np.empty(num_frames, dtype=np.float64)
    f0_arr = np.zeros(num_frames, dtype=np.float64)
    voic_arr = np.zeros(num_frames, dtype=np.float64)

    tau_min = max(2, int(math.floor(sample_rate / cfg.f0_max_hz)))
    tau_max = max(tau_min + 4, int(math.ceil(sample_rate / cfg.f0_min_hz)))

    prev_log_mag: np.ndarray | None = None
    flux_arr = np.zeros(num_frames, dtype=np.float64)

    for i in range(num_frames):
        c = int(centers[i])
        seg = padded[c : c + win]
        seg_rms = math.sqrt(float(np.mean(seg * seg)) + 1e-20)
        rms_arr[i] = max(-100.0, 20.0 * math.log10(seg_rms))

        signs = np.signbit(seg)
        zcr_arr[i] = float(np.mean(signs[1:] != signs[:-1])) if len(seg) > 1 else 0.0

        spec = np.abs(np.fft.rfft(seg * window, n=n_fft))
        power = spec * spec + 1e-18
        band_power = power[speech_band]
        if len(band_power) > 0:
            geo = math.exp(float(np.mean(np.log(band_power))))
            arith = float(np.mean(band_power))
            flat_arr[i] = max(0.0, min(1.0, geo / max(arith, 1e-18)))
        else:
            flat_arr[i] = 1.0

        total_p = float(np.sum(power)) + 1e-18
        hf_arr[i] = float(np.sum(power[hf_mask]) / total_p)

        log_mag = np.log1p(spec * 100.0)
        if prev_log_mag is not None:
            diff = np.maximum(0.0, log_mag - prev_log_mag)
            flux_arr[i] = float(np.sqrt(np.mean(diff * diff)))
        prev_log_mag = log_mag

        # Skip YIN on near-silent frames for speed and cleaner voicing posteriors.
        if rms_arr[i] > -62.0:
            yin_seg = padded_yin[c : c + yin_win]
            f0_hz, vprob = _yin_frame_pitch(
                yin_seg,
                sample_rate,
                tau_min,
                tau_max,
                cfg.yin_threshold,
            )
            f0_arr[i] = f0_hz
            voic_arr[i] = vprob

    # Robust noise-floor estimation (handles clean studio and constant background noise).
    p10 = float(np.percentile(rms_arr, 10))
    p90 = float(np.percentile(rms_arr, 90))
    dynamic_range = max(0.0, p90 - p10)
    # If the clip has little silence (short single-word clip), avoid pinning floor too high.
    noise_floor = min(p10, p90 - 22.0) if dynamic_range < 24.0 else p10
    noise_floor = max(-72.0, min(-28.0, noise_floor))
    snr_db = rms_arr - noise_floor

    # Smooth voicing slightly and filter isolated octave glitches.
    voic_smooth = _smooth_1d(voic_arr, 1.0)
    f0_clean = _median_smooth_f0(f0_arr, voic_smooth)

    # Normalize spectral flux relative to clip median/IQR so plosive bursts pop reliably.
    flux_med = float(np.median(flux_arr))
    flux_scale = max(0.05, float(np.percentile(flux_arr, 90)) - flux_med)
    flux_norm = (flux_arr - flux_med) / flux_scale

    # Energy onset derivative detects stop releases even on muffled recordings.
    energy_rise = np.zeros(num_frames, dtype=np.float64)
    if num_frames > 1:
        energy_rise[1:] = np.maximum(0.0, rms_arr[1:] - rms_arr[:-1])
    onset_boost = np.clip((energy_rise - 5.0) / 8.0, 0.0, 2.5)
    transient_score = flux_norm + 0.9 * onset_boost

    # Detect contiguous quiet leading/trailing clip margins (Topic 95 protection).
    quiet_edge = snr_db < cfg.edge_snr_db
    lead_edge = 0
    while lead_edge < num_frames and quiet_edge[lead_edge]:
        lead_edge += 1
    trail_edge = 0
    while trail_edge < num_frames and quiet_edge[num_frames - 1 - trail_edge]:
        trail_edge += 1

    # Add a small guard frame only if the clip isn't entirely quiet.
    if lead_edge + trail_edge < num_frames:
        lead_guard = min(num_frames, lead_edge + cfg.edge_guard_frames) if lead_edge > 0 else cfg.edge_guard_frames
        trail_guard = min(num_frames, trail_edge + cfg.edge_guard_frames) if trail_edge > 0 else cfg.edge_guard_frames
    else:
        lead_guard = 0
        trail_guard = 0

    w_edge = np.zeros(num_frames, dtype=np.float64)
    if lead_guard > 0:
        w_edge[:lead_guard] = 1.0
    if trail_guard > 0:
        w_edge[num_frames - trail_guard :] = 1.0

    # Silence / internal pause likelihood (low SNR + low ZCR or very low energy).
    p_silence = _sigmoid((9.0 - snr_db) / 2.5) * (1.0 - w_edge)
    # Require slight temporal continuity so brief stop-closure micro-dips stay transient/short.
    p_silence = _smooth_1d(p_silence, 0.9) * (1.0 - w_edge)

    speech_active = np.clip(1.0 - w_edge - p_silence, 0.0, 1.0)

    # Unvoiced fricative / sibilant likelihood (high ZCR or high HF energy, low voicing, flat).
    # For 8 kHz clips HF ratio above 2.8 kHz is naturally stronger, so weight ZCR & flatness heavily.
    fric_evidence = (
        1.1 * (zcr_arr - 0.14) / 0.08
        + 0.8 * (hf_arr - 0.28) / 0.16
        + 0.6 * (flat_arr - 0.22) / 0.15
        - 1.8 * (voic_smooth - 0.35)
    )
    p_fric = _sigmoid(fric_evidence) * _sigmoid((snr_db - 4.0) / 3.0)

    # Transient / plosive burst / rapid articulation transition likelihood.
    p_trans_raw = _sigmoid((transient_score - 1.15) / 0.42) * _sigmoid((snr_db - 5.0) / 3.5)
    # Asymmetric 1-frame forward hold so burst + initial aspiration stay sharp and intact.
    p_trans = p_trans_raw.copy()
    if num_frames > 1:
        p_trans[1:] = np.maximum(p_trans[1:], 0.72 * p_trans_raw[:-1])
        p_trans[:-1] = np.maximum(p_trans[:-1], 0.35 * p_trans_raw[1:])

    # Voiced steady-state vowel / sonorant likelihood.
    p_voiced_raw = np.clip(
        _sigmoid((voic_smooth - 0.38) / 0.14)
        * (1.0 - 0.55 * _sigmoid((flat_arr - 0.35) / 0.12))
        * (1.0 - 0.45 * p_trans),
        0.02,
        1.0,
    )

    # Combine speech-active posteriors so all 5 class weights sum strictly to 1.0.
    w_trans = speech_active * p_trans
    rem = np.maximum(0.0, speech_active - w_trans)
    fric_share = p_fric / np.maximum(p_fric + p_voiced_raw, 1e-6)
    w_fric = rem * fric_share
    w_voiced = rem * (1.0 - fric_share)
    w_pause = p_silence

    # Exact renormalization guard.
    total = w_edge + w_pause + w_trans + w_fric + w_voiced
    total = np.maximum(total, 1e-12)
    w_edge /= total
    w_pause /= total
    w_trans /= total
    w_fric /= total
    w_voiced /= total

    return FrameAnalysis(
        sample_rate=sample_rate,
        hop_samples=hop,
        win_samples=win,
        num_frames=num_frames,
        frame_centers=centers,
        rms_db=rms_arr,
        snr_db=snr_db,
        noise_floor_db=noise_floor,
        zcr=zcr_arr,
        flatness=flat_arr,
        flux=flux_arr,
        hf_ratio=hf_arr,
        f0_hz=f0_clean,
        voicing_prob=voic_smooth,
        w_edge=w_edge,
        w_pause=w_pause,
        w_transient=w_trans,
        w_fricative=w_fric,
        w_voiced=w_voiced,
        lead_edge_frames=lead_edge,
        trail_edge_frames=trail_edge,
    )
