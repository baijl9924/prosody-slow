# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Public API for prosody-slow: phonetic-aware prosody-preserving speech slowing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import FrameAnalysis, analyze_audio
from .audio_io import (
    match_active_rms,
    read_wav,
    remove_dc_offset,
    resample_audio,
    soft_true_peak_limit,
    write_wav,
)
from .config import EngineConfig
from .planner import TimeWarpPlan, plan_time_warp
from .synthesizer import synthesize_prosody


@dataclass
class ConversionResult:
    """Output waveform plus phonetic analysis and warping diagnostics."""

    audio: np.ndarray
    sample_rate: int
    analysis: FrameAnalysis
    plan: TimeWarpPlan


def slow_speech(
    audio: np.ndarray,
    sample_rate: int,
    config: EngineConfig | None = None,
    text: str | None = None,
) -> ConversionResult:
    """Slow speech non-uniformly while preserving voice, pitch, and clarity.

    Each clip is processed completely independently (zero cross-clip state).
    """
    cfg = config or EngineConfig()
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1:
        x = x.mean(axis=-1)

    if cfg.remove_dc:
        x = remove_dc_offset(x)

    if cfg.target_sample_rate is not None and cfg.target_sample_rate != sample_rate:
        x = resample_audio(x, sample_rate, cfg.target_sample_rate)
        sr = int(cfg.target_sample_rate)
    else:
        sr = int(sample_rate)

    analysis = analyze_audio(x, sr, cfg)
    plan = plan_time_warp(analysis, len(x), cfg, text=text)
    y = synthesize_prosody(x, analysis, plan, cfg)

    if cfg.remove_dc:
        y = remove_dc_offset(y)
    if cfg.match_loudness:
        y = match_active_rms(x, y, sr)
    y = soft_true_peak_limit(y, ceiling_dbfs=cfg.true_peak_ceiling_dbfs, sample_rate=sr)

    return ConversionResult(audio=y, sample_rate=sr, analysis=analysis, plan=plan)


__all__ = [
    "ConversionResult",
    "EngineConfig",
    "FrameAnalysis",
    "TimeWarpPlan",
    "analyze_audio",
    "plan_time_warp",
    "read_wav",
    "resample_audio",
    "slow_speech",
    "synthesize_prosody",
    "write_wav",
]
