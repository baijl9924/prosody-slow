# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pitch-synchronous class-adaptive WSOLA and room-tone pause synthesizer."""

from __future__ import annotations

import math

import numpy as np

from .analysis import FrameAnalysis
from .config import EngineConfig
from .planner import TimeWarpPlan


def _ncc_best_offset(
    x: np.ndarray,
    target_seg: np.ndarray,
    center: int,
    search_radius: int,
    grain_len: int | None = None,
) -> tuple[int, float]:
    """Find best waveform-similarity offset in [center - R, center + R].

    Uses FFT-accelerated normalized cross-correlation (NCC) with a gentle
    quadratic lag-continuity prior so equal pitch cycles prefer the closest
    monotonic candidate (preventing echoes and backward jumps).
    """
    n = len(x)
    win_len = len(target_seg)
    full_len = max(win_len, grain_len if grain_len is not None else win_len)
    max_start = n - full_len
    if max_start <= 0:
        return 0, 1.0

    t_energy = float(np.dot(target_seg, target_seg))
    if t_energy < 1e-12:
        return max(0, min(max_start, center)), 0.0

    lo = max(0, min(max_start, center - search_radius))
    hi = max(lo, min(max_start, center + search_radius))
    if hi <= lo:
        return lo, 0.0

    seg_len = hi - lo + win_len
    cand_buf = x[lo : lo + seg_len]
    n_corr = hi - lo + 1

    # FFT cross-correlation of cand_buf with target_seg.
    n_fft = 1 << (len(cand_buf) + win_len).bit_length()
    corr = np.fft.irfft(
        np.fft.rfft(cand_buf, n=n_fft) * np.conj(np.fft.rfft(target_seg, n=n_fft)),
        n=n_fft,
    )[:n_corr]

    # Exact sliding candidate energy via cumulative sum.
    sq = cand_buf * cand_buf
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    c_energy = np.maximum(0.0, cs[win_len : win_len + n_corr] - cs[:n_corr])

    denom = np.sqrt(c_energy * t_energy) + 1e-12
    ncc = corr / denom

    # Gentle proximity prior prevents jumping across distant similar syllables.
    lags = (np.arange(n_corr, dtype=np.float64) + lo) - float(center)
    norm_r = max(1.0, float(search_radius))
    scores = ncc - 0.020 * (lags / norm_r) ** 2

    best_idx = int(np.argmax(scores))
    return lo + best_idx, float(ncc[best_idx])


def _build_room_tone_pool(
    x: np.ndarray,
    analysis: FrameAnalysis,
    grain_len: int,
) -> np.ndarray:
    """Gather quiet ambient room-tone samples from the input clip itself.

    Avoids artificial zero-silence gating and eliminates repetitive buzz when
    extending internal pauses.
    """
    if len(x) <= grain_len or analysis.num_frames == 0:
        return x.copy()

    # Select frames closest to the clip's ambient noise floor (bottom 20% RMS).
    p20 = float(np.percentile(analysis.rms_db, 20))
    quiet_frames = np.where(analysis.rms_db <= max(p20, analysis.noise_floor_db + 5.0))[0]
    if len(quiet_frames) == 0:
        quiet_frames = np.array([int(np.argmin(analysis.rms_db))])

    hop = analysis.hop_samples
    chunks: list[np.ndarray] = []
    for f_idx in quiet_frames:
        s = max(0, int(f_idx) * hop)
        e = min(len(x), s + hop)
        if e > s:
            chunks.append(x[s:e])

    if not chunks:
        return np.zeros(max(grain_len, 1), dtype=np.float64)

    pool = np.concatenate(chunks)
    if len(pool) < grain_len * 2:
        # Mirror-tile short pools smoothly to avoid hard wrap seams.
        rev = pool[::-1]
        unit = np.concatenate([pool, rev])
        reps = int(math.ceil((grain_len * 2) / max(1, len(unit))))
        pool = np.tile(unit, reps)
    return pool


def _interp_analysis_pos(plan: TimeWarpPlan, out_pos: float) -> tuple[float, int]:
    """Map an output sample index to (analysis_sample_pos, frame_index)."""
    out_edges = plan.frame_out_edges
    in_edges = plan.frame_in_edges
    if out_pos <= 0.0:
        return 0.0, 0
    if out_pos >= out_edges[-1]:
        return float(in_edges[-1]), max(0, len(in_edges) - 2)

    idx = int(np.searchsorted(out_edges, out_pos, side="right")) - 1
    idx = max(0, min(len(out_edges) - 2, idx))
    o0 = float(out_edges[idx])
    o1 = float(out_edges[idx + 1])
    frac = (out_pos - o0) / max(o1 - o0, 1e-12)
    a_pos = float(in_edges[idx] + frac * (in_edges[idx + 1] - in_edges[idx]))
    return a_pos, idx


def synthesize_prosody(
    audio: np.ndarray,
    analysis: FrameAnalysis,
    plan: TimeWarpPlan,
    config: EngineConfig | None = None,
) -> np.ndarray:
    """Render time-warped speech matching plan.n_target_samples exactly."""
    cfg = config or EngineConfig()
    x = np.asarray(audio, dtype=np.float64)
    sr = analysis.sample_rate
    n_in = len(x)
    n_out = int(plan.n_target_samples)

    if n_in == 0 or n_out == 0:
        return np.zeros(n_out, dtype=np.float64)
    if n_out == n_in:
        return x.copy()

    # Exact fixed COLA hop for glitch-free boundary-matched crossfades.
    hop = max(32, int(round(sr * cfg.synth_hop_ms / 1000.0)))
    win_len = 2 * hop

    if n_in <= win_len or n_out <= win_len:
        # Ultra-short clip fallback: smooth linear interpolation.
        t_src = np.linspace(0.0, n_in - 1, n_out)
        return np.interp(t_src, np.arange(n_in, dtype=np.float64), x)

    # Boundary-matched fade curves over [0, hop):
    #   corr mode   : cos^2 + sin^2 == 1.0  (amplitude-preserving for voiced/transients)
    #   uncorr mode : cos^2 + sin^2 == 1.0  via sqrt-Hann cos / sin (power-preserving)
    u = np.arange(hop, dtype=np.float64) / float(hop)
    fade_out_corr = 0.5 * (1.0 + np.cos(math.pi * u))
    fade_in_corr = 0.5 * (1.0 - np.cos(math.pi * u))
    fade_out_uncorr = np.cos(0.5 * math.pi * u)
    fade_in_uncorr = np.sin(0.5 * math.pi * u)

    min_search = max(8, int(round(sr * cfg.min_search_ms / 1000.0)))
    max_search = max(min_search + 4, int(round(sr * cfg.max_search_ms / 1000.0)))
    jitter_max = max(4, int(round(sr * cfg.fricative_jitter_ms / 1000.0)))

    rng = np.random.default_rng(cfg.seed)
    room_pool = _build_room_tone_pool(x, analysis, win_len)
    pool_max = max(0, len(room_pool) - win_len)

    # Allocate output buffer slightly oversized, then trim cleanly to n_out.
    n_steps = int(math.ceil(n_out / hop)) + 2
    out = np.zeros(n_steps * hop + hop, dtype=np.float64)

    # First grain starts verbatim at sample 0 to preserve clip onset intact.
    prev_grain = x[:win_len].copy()
    prev_src_pos = 0
    prev_is_passthrough = True
    out[:hop] = prev_grain[:hop]

    max_start = n_in - win_len
    n_frames = analysis.num_frames

    for step in range(1, n_steps):
        out_pos = step * hop
        if out_pos >= n_out:
            break

        # Query target analysis position at the midpoint of this grain.
        a_pos, f_idx = _interp_analysis_pos(plan, float(out_pos))
        f_idx = max(0, min(n_frames - 1, f_idx))
        ideal_start = int(round(a_pos))
        ideal_start = max(0, min(max_start, ideal_start))

        local_rate = float(plan.local_rates[f_idx]) if len(plan.local_rates) > f_idx else 1.0
        w_edge = float(analysis.w_edge[f_idx])
        w_pause = float(analysis.w_pause[f_idx])
        w_trans = float(analysis.w_transient[f_idx])
        w_fric = float(analysis.w_fricative[f_idx])
        w_voiced = float(analysis.w_voiced[f_idx])
        f0 = float(analysis.f0_hz[f_idx])
        voicing = float(analysis.voicing_prob[f_idx])

        # Exact expected continuation from the previous grain (zero division artifacts).
        expected_tail = prev_grain[hop:win_len]

        use_mode = "corr"
        is_passthrough = False

        # Protect trailing edge verbatim once near the end of the clip.
        remaining_out = n_out - out_pos
        remaining_in = n_in - ideal_start
        if w_edge > 0.50 or (remaining_out <= win_len + hop and abs(remaining_out - remaining_in) <= hop):
            # Exact lock at start/end edges so Topic 95 quiet margins never grow.
            if remaining_out <= hop * 2 and n_in >= n_out - out_pos:
                src_start = max(0, min(max_start, n_in - remaining_out))
            elif w_edge > 0.50 and out_pos < (analysis.lead_edge_frames + 2) * analysis.hop_samples:
                src_start = max(0, min(max_start, out_pos))
            else:
                src_start = ideal_start
            cur_grain = x[src_start : src_start + win_len].copy()
            is_passthrough = True
            use_mode = "corr"

        elif (w_trans > 0.52 and local_rate <= 1.15) or abs(local_rate - 1.0) <= 0.04:
            # Direct sample-for-sample pass-through keeps plosive bursts razor-sharp.
            natural_next = prev_src_pos + hop
            if prev_is_passthrough and abs(natural_next - ideal_start) <= hop:
                src_start = max(0, min(max_start, natural_next))
            else:
                # Phase-align gently when entering a transient from a stretched vowel.
                src_start, ncc = _ncc_best_offset(
                    x,
                    expected_tail,
                    ideal_start,
                    min(min_search, max_search),
                    grain_len=win_len,
                )
                if ncc < 0.25:
                    src_start = ideal_start
            src_start = max(0, min(max_start, src_start))
            cur_grain = x[src_start : src_start + win_len].copy()
            is_passthrough = True
            use_mode = "corr"

        elif w_pause > 0.55 and local_rate > 1.08 and pool_max > 0:
            # Non-repeating ambient room-tone grain scaled to local frame RMS.
            rt_idx = int(rng.integers(0, pool_max + 1))
            cur_grain = room_pool[rt_idx : rt_idx + win_len].copy()
            # Match energy smoothly to original internal pause level.
            target_rms = 10.0 ** (float(analysis.rms_db[f_idx]) / 20.0)
            grain_rms = math.sqrt(float(np.mean(cur_grain * cur_grain)) + 1e-20)
            if grain_rms > 1e-8:
                scale = min(4.0, max(0.05, target_rms / grain_rms))
                cur_grain *= scale
            src_start = ideal_start
            use_mode = "uncorr"

        elif w_fric > 0.45 and w_voiced < 0.45:
            # De-correlated power-preserving OLA prevents metallic comb-filtering on /s, sh, f/.
            jitter = int(rng.integers(-jitter_max, jitter_max + 1))
            src_start = max(0, min(max_start, ideal_start + jitter))
            cur_grain = x[src_start : src_start + win_len].copy()
            use_mode = "uncorr"

        else:
            # Pitch-synchronous WSOLA: search spans at least one full pitch period T0.
            if f0 > 40.0 and voicing > 0.35:
                period = sr / f0
                search_r = int(round(0.75 * period))
                search_r = max(min_search, min(max_search, search_r))
            else:
                search_r = int(round(0.5 * (min_search + max_search)))

            src_start, ncc = _ncc_best_offset(
                x, expected_tail, ideal_start, search_r, grain_len=win_len
            )
            src_start = max(0, min(max_start, src_start))
            cur_grain = x[src_start : src_start + win_len].copy()
            # If correlation drops during an abrupt transition, use power-safe crossfade.
            use_mode = "corr" if ncc >= 0.25 else "uncorr"

        if use_mode == "corr":
            out[out_pos : out_pos + hop] = (
                expected_tail * fade_out_corr + cur_grain[:hop] * fade_in_corr
            )
        else:
            out[out_pos : out_pos + hop] = (
                expected_tail * fade_out_uncorr + cur_grain[:hop] * fade_in_uncorr
            )

        prev_grain = cur_grain
        prev_src_pos = src_start
        prev_is_passthrough = is_passthrough

    y = np.ascontiguousarray(out[:n_out], dtype=np.float64)

    # Guarantee verbatim first/last sample continuity on silent margins (no added padding).
    if n_in >= 64 and n_out >= 64:
        edge_copy = min(
            int(round(sr * 0.004)),
            n_out // 8,
            n_in // 8,
        )
        if edge_copy >= 16:
            fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, edge_copy)))
            y[:edge_copy] = x[:edge_copy] * (1.0 - fade) + y[:edge_copy] * fade
            y[-edge_copy:] = y[-edge_copy:] * (1.0 - fade) + x[-edge_copy:] * fade

    return y
