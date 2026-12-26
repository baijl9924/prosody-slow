# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Closed-form monotonic exact-duration phonetic time-warping planner."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .analysis import FrameAnalysis, _smooth_1d
from .config import EngineConfig


@dataclass
class TimeWarpPlan:
    """Monotonic time-warping schedule mapping output samples to input samples."""

    n_in_samples: int
    n_target_samples: int
    target_rate: float
    local_rates: np.ndarray
    # Cumulative analysis sample position at each synthesis frame boundary
    # Length == num_frames_out + 1; anchor_in[0] == 0, anchor_in[-1] == n_in_samples
    frame_out_edges: np.ndarray
    frame_in_edges: np.ndarray
    # Diagnostics
    class_mean_rates: dict[str, float]
    pause_added_share: float
    edge_mean_rate: float


def _apply_punctuation_hints(
    text: str,
    analysis: FrameAnalysis,
    pause_bonus: np.ndarray,
) -> np.ndarray:
    """Gently boost internal pause candidates near punctuation positions.

    Never invents new silence or alters clip boundaries; only biases existing
    acoustic micro-pauses near clause punctuation (comma, semicolon, colon, dash).
    """
    cleaned = text.strip()
    if len(cleaned) < 6 or analysis.num_frames < 10:
        return pause_bonus
    # Exclude sentence-final punctuation.
    inner = cleaned[:-1] if cleaned[-1] in ".!?" else cleaned
    rel_positions: list[float] = []
    for m in re.finditer(r"[,;:—–]|\s-\s", inner):
        rel_positions.append(m.start() / max(1, len(cleaned)))
    if not rel_positions:
        return pause_bonus

    out = pause_bonus.copy()
    n = analysis.num_frames
    for rel in rel_positions:
        center = rel * n
        dist = np.abs(np.arange(n, dtype=np.float64) - center)
        # Wide gentle Gaussian window (~12% of clip length) matching speaking-rate drift.
        sigma = max(4.0, 0.08 * n)
        out += 0.25 * np.exp(-0.5 * (dist / sigma) ** 2) * (analysis.w_pause > 0.35)
    return out


def _cap_internal_pauses(
    w_pause: np.ndarray,
    rates: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    hop_s: float,
    max_added_s: float,
) -> np.ndarray:
    """Cap absolute added silence per contiguous internal pause run."""
    out = hi.copy()
    is_pause = w_pause > 0.55
    n = len(is_pause)
    i = 0
    while i < n:
        if not is_pause[i]:
            i += 1
            continue
        j = i
        while j < n and is_pause[j]:
            j += 1
        run_s = (j - i) * hop_s
        if run_s > 1e-6:
            # Allow at most max_added_s total elongation across this single pause.
            max_run_rate = 1.0 + max_added_s / run_s
            capped = np.minimum(out[i:j], np.maximum(lo[i:j], max_run_rate))
            # Respect nominal rate ordering smoothly.
            out[i:j] = np.minimum(capped, np.maximum(rates[i:j], lo[i:j]) * 1.15)
        i = j
    return out


def _solve_water_fill(
    lo: np.ndarray,
    nom: np.ndarray,
    hi: np.ndarray,
    weights: np.ndarray,
    target_sum: float,
) -> np.ndarray:
    """Find monotonic elastic scaling producing exact weighted sum == target_sum.

    Uses bisection on a single scalar elasticity factor lambda so frames stay
    strictly inside [lo, hi] while prioritizing phonetic classes with larger
    headroom (voiced steady-state vowels and modest pauses over transients).
    """
    n = len(weights)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    lo_sum = float(np.dot(lo, weights))
    hi_sum = float(np.dot(hi, weights))

    if target_sum <= lo_sum + 1e-9:
        # Target rate is below minimum elastic bound (e.g. rate <= 1.0).
        if lo_sum > 1e-9:
            return lo * (target_sum / lo_sum)
        return np.full(n, target_sum / max(float(np.sum(weights)), 1e-12))

    if target_sum >= hi_sum - 1e-9:
        # Target rate exceeds all caps; distribute remainder gently onto elastic frames.
        out = hi.copy()
        rem = target_sum - hi_sum
        elastic = np.maximum(0.0, hi - lo)
        e_sum = float(np.dot(elastic, weights))
        if e_sum > 1e-9:
            out += rem * (elastic / e_sum)
        else:
            out += rem / max(float(np.sum(weights)), 1e-12)
        return out

    # Piecewise-linear monotone interpolation:
    #   lambda in [0, 1]: lo -> nom
    #   lambda in [1, 2]: nom -> hi
    nom_sum = float(np.dot(nom, weights))

    def _eval(lam: float) -> np.ndarray:
        if lam <= 1.0:
            return lo + lam * (nom - lo)
        return nom + (lam - 1.0) * (hi - nom)

    if abs(target_sum - nom_sum) <= 1e-9:
        return nom.copy()

    if target_sum < nom_sum:
        a, b = 0.0, 1.0
    else:
        a, b = 1.0, 2.0

    for _ in range(60):
        mid = 0.5 * (a + b)
        cur_sum = float(np.dot(_eval(mid), weights))
        if cur_sum < target_sum:
            a = mid
        else:
            b = mid

    return _eval(0.5 * (a + b))


def plan_time_warp(
    analysis: FrameAnalysis,
    n_in_samples: int,
    config: EngineConfig | None = None,
    text: str | None = None,
) -> TimeWarpPlan:
    """Compute a smooth, monotonic, exact-duration warping plan."""
    cfg = config or EngineConfig()
    rate = float(cfg.target_rate)
    if rate <= 0.0:
        raise ValueError(f"target_rate must be positive, got {rate}")

    n_target = max(1, int(round(n_in_samples * rate)))
    if analysis.num_frames == 0 or n_in_samples == 0:
        return TimeWarpPlan(
            n_in_samples=n_in_samples,
            n_target_samples=n_target,
            target_rate=rate,
            local_rates=np.zeros(0, dtype=np.float64),
            frame_out_edges=np.array([0.0, float(n_target)]),
            frame_in_edges=np.array([0.0, float(n_in_samples)]),
            class_mean_rates={},
            pause_added_share=0.0,
            edge_mean_rate=1.0,
        )

    nf = analysis.num_frames
    hop = analysis.hop_samples
    hop_s = hop / analysis.sample_rate

    # Exact duration each analysis frame represents (last frame may be shorter).
    in_lengths = np.full(nf, float(hop), dtype=np.float64)
    remainder = n_in_samples - (nf - 1) * hop
    in_lengths[-1] = float(max(1, remainder))

    # For speed-up (rate < 1.0), gracefully degrade to near-uniform safe scaling.
    if rate < 1.0:
        uniform = np.full(nf, n_target / max(1, n_in_samples), dtype=np.float64)
        out_lengths = in_lengths * uniform
        out_edges = np.concatenate(([0.0], np.cumsum(out_lengths)))
        in_edges = np.concatenate(([0.0], np.cumsum(in_lengths)))
        out_edges[-1] = float(n_target)
        in_edges[-1] = float(n_in_samples)
        return TimeWarpPlan(
            n_in_samples=n_in_samples,
            n_target_samples=n_target,
            target_rate=rate,
            local_rates=uniform,
            frame_out_edges=out_edges,
            frame_in_edges=in_edges,
            class_mean_rates={"uniform": float(np.mean(uniform))},
            pause_added_share=0.0,
            edge_mean_rate=float(np.mean(uniform)),
        )

    # Nominal phonetic stretch rates and tight per-frame elasticity bounds.
    pause_base = np.full(nf, cfg.pause_base_rate, dtype=np.float64)
    if cfg.use_text_hints and text:
        pause_base = _apply_punctuation_hints(text, analysis, pause_base)

    nom = (
        analysis.w_edge * 1.00
        + analysis.w_transient * cfg.transient_base_rate
        + analysis.w_fricative * cfg.fricative_base_rate
        + analysis.w_voiced * cfg.voiced_base_rate
        + analysis.w_pause * pause_base
    )
    lo = (
        analysis.w_edge * cfg.edge_min_rate
        + analysis.w_transient * cfg.transient_min_rate
        + analysis.w_fricative * cfg.fricative_min_rate
        + analysis.w_voiced * cfg.voiced_min_rate
        + analysis.w_pause * cfg.pause_min_rate
    )
    hi = (
        analysis.w_edge * cfg.edge_max_rate
        + analysis.w_transient * cfg.transient_max_rate
        + analysis.w_fricative * cfg.fricative_max_rate
        + analysis.w_voiced * cfg.voiced_max_rate
        + analysis.w_pause * cfg.pause_max_rate
    )

    # Smooth rates lightly while keeping transients sharp and edges pinned near 1.0.
    nom_smooth = _smooth_1d(nom, 1.3)
    # Nonlinearly pin frames carrying strong transient bursts so plosives stay crisp.
    trans_pin = np.clip((analysis.w_transient - 0.16) / 0.34, 0.0, 1.0)
    pin = np.clip(np.maximum(analysis.w_edge, 0.90 * trans_pin), 0.0, 1.0)
    nom = pin * np.where(analysis.w_edge > 0.5, 1.00, cfg.transient_base_rate) + (1.0 - pin) * nom_smooth
    # Also tighten upper cap on strong transient bursts.
    hi = np.where(analysis.w_transient > 0.35, np.minimum(hi, cfg.transient_max_rate + 0.18 * (1.0 - trans_pin)), hi)
    nom = np.clip(nom, lo, hi)

    # Cap per-pause absolute added duration to keep pauses human-sized.
    hi = _cap_internal_pauses(
        analysis.w_pause,
        nom,
        lo,
        hi,
        hop_s,
        cfg.max_pause_added_s,
    )
    nom = np.clip(nom, lo, hi)

    # First exact-duration water-filling solve.
    rates = _solve_water_fill(lo, nom, hi, in_lengths, float(n_target))

    # Enforce Topic 94 safeguard: pauses must not dominate total added duration.
    total_added = max(0.0, float(n_target - n_in_samples))
    if total_added > 1.0:
        pause_added = float(np.dot(np.maximum(0.0, rates - 1.0) * analysis.w_pause, in_lengths))
        max_pause_added = total_added * cfg.max_pause_share_of_added
        if pause_added > max_pause_added and pause_added > 1e-6:
            shrink = max_pause_added / pause_added
            pause_mask = analysis.w_pause > 0.35
            new_hi = hi.copy()
            # Lower pause ceilings proportionally while keeping voiced frames elastic.
            pause_cap = 1.0 + (rates - 1.0) * shrink
            new_hi = np.where(pause_mask, np.minimum(new_hi, np.maximum(lo, pause_cap)), new_hi)
            new_nom = np.clip(nom, lo, new_hi)
            rates = _solve_water_fill(lo, new_nom, new_hi, in_lengths, float(n_target))
            hi = new_hi

    # Strictly re-pin contiguous edge silence frames to ~1.0x while preserving class caps.
    edge_frames = analysis.w_edge > 0.99
    if np.any(edge_frames) and np.any(~edge_frames):
        edge_target = float(np.dot(np.ones(nf)[edge_frames], in_lengths[edge_frames]))
        non_edge = ~edge_frames
        rem_target = float(n_target) - edge_target
        non_edge_in = float(np.sum(in_lengths[non_edge]))
        if rem_target > non_edge_in and rem_target <= non_edge_in * 2.55:
            rates[edge_frames] = 1.0
            # Keep transient/fricative ceilings intact; relax only voiced headroom if needed.
            ne_hi = hi[non_edge].copy()
            ne_sum_hi = float(np.dot(ne_hi, in_lengths[non_edge]))
            if rem_target > ne_sum_hi:
                voiced_mask = analysis.w_voiced[non_edge] > 0.35
                ne_hi = np.where(voiced_mask, np.maximum(ne_hi, 2.75), ne_hi)
            rates[non_edge] = _solve_water_fill(
                lo[non_edge],
                np.clip(rates[non_edge], lo[non_edge], ne_hi),
                ne_hi,
                in_lengths[non_edge],
                rem_target,
            )

    # Final exact-sum normalization (zero drift to exact target sample).
    out_lengths = in_lengths * rates
    drift = float(n_target) - float(np.sum(out_lengths))
    if abs(drift) > 1e-6:
        elastic_w = in_lengths * np.maximum(0.01, analysis.w_voiced + 0.3 * analysis.w_fricative)
        e_sum = float(np.sum(elastic_w))
        if e_sum > 1e-9:
            out_lengths += drift * (elastic_w / e_sum)
            out_lengths = np.maximum(1.0, out_lengths)
            out_lengths *= float(n_target) / float(np.sum(out_lengths))
        else:
            out_lengths *= float(n_target) / float(np.sum(out_lengths))
        rates = out_lengths / np.maximum(in_lengths, 1.0)

    out_edges = np.concatenate(([0.0], np.cumsum(out_lengths)))
    in_edges = np.concatenate(([0.0], np.cumsum(in_lengths)))
    out_edges[-1] = float(n_target)
    in_edges[-1] = float(n_in_samples)

    def _wmean(cls_w: np.ndarray) -> float:
        denom = float(np.dot(cls_w, in_lengths))
        if denom < 1e-6:
            return 1.0
        return float(np.dot(cls_w * rates, in_lengths) / denom)

    class_means = {
        "edge": _wmean(analysis.w_edge),
        "pause": _wmean(analysis.w_pause),
        "transient": _wmean(analysis.w_transient),
        "fricative": _wmean(analysis.w_fricative),
        "voiced": _wmean(analysis.w_voiced),
    }

    pause_added_final = float(
        np.dot(np.maximum(0.0, rates - 1.0) * analysis.w_pause, in_lengths)
    )
    pause_share = pause_added_final / max(total_added, 1.0) if total_added > 1.0 else 0.0

    return TimeWarpPlan(
        n_in_samples=n_in_samples,
        n_target_samples=n_target,
        target_rate=rate,
        local_rates=rates,
        frame_out_edges=out_edges,
        frame_in_edges=in_edges,
        class_mean_rates=class_means,
        pause_added_share=pause_share,
        edge_mean_rate=class_means["edge"],
    )
