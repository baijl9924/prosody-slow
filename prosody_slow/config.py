# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Configuration dataclasses for prosody-aware speech slowing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineConfig:
    """Parameters controlling phonetic analysis, warping, and synthesis.

    All defaults are tuned for natural learner-friendly English speech at
    target_rate=1.7 (preserving consonants, speaker timbre, pitch, and
    natural room tone while elongating steady vowels and modest pauses).
    """

    target_rate: float = 1.7
    hop_ms: float = 10.0
    win_ms: float = 25.0

    # F0 tracking bounds (covers deep male voices through bright female/child)
    f0_min_hz: float = 65.0
    f0_max_hz: float = 450.0
    yin_threshold: float = 0.20

    # Nominal relative stretch weights and bounds per phonetic class
    edge_min_rate: float = 1.00
    edge_max_rate: float = 1.02

    transient_base_rate: float = 1.03
    transient_min_rate: float = 1.00
    transient_max_rate: float = 1.15

    fricative_base_rate: float = 1.20
    fricative_min_rate: float = 1.02
    fricative_max_rate: float = 1.40

    voiced_base_rate: float = 1.92
    voiced_min_rate: float = 1.05
    voiced_max_rate: float = 2.45

    pause_base_rate: float = 2.15
    pause_min_rate: float = 1.00
    pause_max_rate: float = 2.45

    # Human-listening safeguard: prevent awkward dead-air pauses
    max_pause_added_s: float = 0.28
    max_pause_share_of_added: float = 0.30

    # Edge silence protection (prevents padding-check failures at clip boundaries)
    edge_snr_db: float = 10.0
    edge_guard_frames: int = 1

    # Synthesis parameters (10 ms hop keeps rapid pitch glides and plosive bursts tight)
    synth_hop_ms: float = 10.0
    voiced_win_ms: float = 20.0
    min_search_ms: float = 4.5
    max_search_ms: float = 16.5
    fricative_jitter_ms: float = 2.0

    # Output conditioning
    target_sample_rate: int | None = None
    match_loudness: bool = True
    true_peak_ceiling_dbfs: float = -1.0
    remove_dc: bool = True
    seed: int = 42

    # Optional text-aware phrasing bias for internal pauses
    use_text_hints: bool = False
