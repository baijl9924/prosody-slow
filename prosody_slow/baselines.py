# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Baseline uniform time-scale modification methods for benchmarking."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import wave

import numpy as np

from .audio_io import _read_pcm_bytes, write_wav
from .synthesizer import _ncc_best_offset


def uniform_wsola(
    audio: np.ndarray,
    sample_rate: int,
    rate: float,
    hop_ms: float = 10.0,
    search_ms: float = 10.0,
) -> np.ndarray:
    """Standard uniform WSOLA stretching every frame identically."""
    x = np.asarray(audio, dtype=np.float64)
    n_in = len(x)
    n_out = max(1, int(round(n_in * rate)))
    if n_in == 0 or n_out == n_in:
        return x.copy()

    hop = max(32, int(round(sample_rate * hop_ms / 1000.0)))
    win_len = 2 * hop
    search_r = max(8, int(round(sample_rate * search_ms / 1000.0)))
    if n_in <= win_len or n_out <= win_len:
        return np.interp(np.linspace(0.0, n_in - 1, n_out), np.arange(n_in), x)

    u = np.arange(hop, dtype=np.float64) / float(hop)
    fade_out = 0.5 * (1.0 + np.cos(math.pi * u))
    fade_in = 0.5 * (1.0 - np.cos(math.pi * u))

    n_steps = int(math.ceil(n_out / hop)) + 2
    out = np.zeros(n_steps * hop + hop, dtype=np.float64)
    prev_grain = x[:win_len].copy()
    out[:hop] = prev_grain[:hop]
    max_start = n_in - win_len

    for step in range(1, n_steps):
        out_pos = step * hop
        if out_pos >= n_out:
            break
        ideal = int(round((out_pos / max(1, n_out)) * n_in))
        ideal = max(0, min(max_start, ideal))
        src_start, _ = _ncc_best_offset(
            x, prev_grain[hop:win_len], ideal, search_r, grain_len=win_len
        )
        src_start = max(0, min(max_start, src_start))
        cur_grain = x[src_start : src_start + win_len].copy()
        out[out_pos : out_pos + hop] = (
            prev_grain[hop:win_len] * fade_out + cur_grain[:hop] * fade_in
        )
        prev_grain = cur_grain

    return np.ascontiguousarray(out[:n_out], dtype=np.float64)


def phase_vocoder(
    audio: np.ndarray,
    sample_rate: int,
    rate: float,
    n_fft: int = 2048,
    hop_div: int = 4,
) -> np.ndarray:
    """Standard uniform STFT phase vocoder (exhibits classic phasiness baseline)."""
    x = np.asarray(audio, dtype=np.float64)
    n_in = len(x)
    n_out = max(1, int(round(n_in * rate)))
    if n_in == 0 or n_out == n_in:
        return x.copy()

    # Scale FFT size sensibly for sample rate (~40-45 ms window).
    target_win = max(256, int(round(sample_rate * 0.042)))
    n_fft = 1 << (target_win - 1).bit_length()
    hop_s = max(32, n_fft // hop_div)
    win = np.hanning(n_fft)

    pad = n_fft
    x_pad = np.pad(x, (pad, pad), mode="constant")
    n_frames_out = max(2, int(math.ceil((n_out + pad) / hop_s)) + 2)
    speed = 1.0 / rate  # analysis step per synthesis step

    out_len = (n_frames_out + 2) * hop_s + n_fft
    out = np.zeros(out_len, dtype=np.float64)
    w_sum = np.zeros(out_len, dtype=np.float64)
    win_sq = win * win

    omega = 2.0 * math.pi * np.arange(n_fft // 2 + 1, dtype=np.float64) / n_fft
    phase_acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    prev_phase: np.ndarray | None = None

    for k in range(n_frames_out):
        t = k * hop_s * speed + pad
        i0 = int(math.floor(t))
        if i0 < 0:
            i0 = 0
        if i0 + n_fft + 1 >= len(x_pad):
            break
        frac = t - i0
        frame0 = x_pad[i0 : i0 + n_fft] * win
        frame1 = x_pad[i0 + 1 : i0 + 1 + n_fft] * win
        spec0 = np.fft.rfft(frame0)
        spec1 = np.fft.rfft(frame1)
        mag = (1.0 - frac) * np.abs(spec0) + frac * np.abs(spec1)
        phase = np.angle(spec0)

        if prev_phase is None:
            phase_acc = phase.copy()
        else:
            delta = phase - prev_phase - omega * (hop_s * speed)
            delta = (delta + math.pi) % (2.0 * math.pi) - math.pi
            phase_acc += omega * hop_s + delta * rate

        prev_phase = phase
        synth = np.fft.irfft(mag * np.exp(1j * phase_acc), n=n_fft) * win
        s_pos = k * hop_s
        out[s_pos : s_pos + n_fft] += synth
        w_sum[s_pos : s_pos + n_fft] += win_sq

    mask = w_sum > 1e-8
    out[mask] /= w_sum[mask]
    start = pad
    if start + n_out > len(out):
        out = np.pad(out, (0, start + n_out - len(out)))
    return np.ascontiguousarray(out[start : start + n_out], dtype=np.float64)


def ffmpeg_atempo(audio: np.ndarray, sample_rate: int, rate: float) -> np.ndarray | None:
    """Run ffmpeg's WSOLA-based atempo filter (returns None if ffmpeg missing)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    tempo = 1.0 / rate
    # atempo accepts [0.5, 100.0]; chain filters if rate > 2.0.
    parts: list[str] = []
    rem = tempo
    while rem < 0.5:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.6f}")
    af = ",".join(parts)

    with tempfile.NamedTemporaryFile(suffix=".wav") as fin, tempfile.NamedTemporaryFile(
        suffix=".wav"
    ) as fout:
        write_wav(fin.name, audio, sample_rate)
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                fin.name,
                "-filter:a",
                af,
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                fout.name,
            ],
            check=True,
        )
        with wave.open(fout.name, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        return _read_pcm_bytes(raw, 2)
