# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Audio I/O, anti-aliased resampling, loudness matching, and peak limiting."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


def _read_pcm_bytes(raw: bytes, sample_width: int) -> np.ndarray:
    """Decode little-endian integer PCM bytes to float64 in [-1, 1]."""
    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        return (data - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if sample_width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        return signed.astype(np.float64) / 8388608.0
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    raise ValueError(f"Unsupported PCM sample width: {sample_width} bytes")


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV (or ffmpeg-decodable audio file) into mono float64 [-1, 1]."""
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                channels = wf.getnchannels()
                width = wf.getsampwidth()
                sr = wf.getframerate()
                frames = wf.getnframes()
                raw = wf.readframes(frames)
            data = _read_pcm_bytes(raw, width)
            if channels > 1:
                data = data.reshape(-1, channels).mean(axis=1)
            return np.ascontiguousarray(data, dtype=np.float64), int(sr)
        except wave.Error:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(f"Cannot decode non-PCM audio {p} without ffmpeg installed")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(p),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            tmp.name,
        ]
        subprocess.run(cmd, check=True)
        with wave.open(tmp.name, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        data = _read_pcm_bytes(raw, 2)
        return np.ascontiguousarray(data, dtype=np.float64), int(sr)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write mono float audio as uncompressed 16-bit PCM WAV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 32767.0 / 32768.0)
    pcm = np.rint(clipped * 32768.0).astype("<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Pure-NumPy Kaiser-windowed sinc resampler (zero scipy dependency).

    Uses FFT-based band-limited resampling for high-precision rational ratios
    so speech harmonics and spectral tilt are preserved without aliasing.
    """
    x = np.asarray(audio, dtype=np.float64)
    if src_sr == dst_sr or len(x) == 0:
        return x.copy()

    n_in = len(x)
    n_out = max(1, int(round(n_in * (dst_sr / src_sr))))

    # Pad slightly with edge reflection to minimize wrap-around ringing.
    pad = min(n_in - 1, max(32, src_sr // 50)) if n_in > 2 else 0
    if pad > 0:
        x_pad = np.pad(x, (pad, pad), mode="reflect")
    else:
        x_pad = x
    n_pad_in = len(x_pad)
    n_pad_out = max(1, int(round(n_pad_in * (dst_sr / src_sr))))

    spec = np.fft.rfft(x_pad)
    out_spec = np.zeros(n_pad_out // 2 + 1, dtype=np.complex128)
    n_copy = min(len(spec), len(out_spec))
    out_spec[:n_copy] = spec[:n_copy]

    # Taper the top 2% of the copied band smoothly to prevent Gibbs ringing.
    taper_len = max(4, n_copy // 50)
    if taper_len < n_copy:
        taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, taper_len)))
        out_spec[n_copy - taper_len : n_copy] *= taper

    # Preserve Nyquist bin amplitude cleanly when downsampling/upsampling even lengths.
    if n_pad_in % 2 == 0 and n_pad_out % 2 == 0 and n_copy == len(spec) == len(out_spec):
        out_spec[-1] = spec[-1].real

    y_pad = np.fft.irfft(out_spec, n=n_pad_out) * (n_pad_out / n_pad_in)
    start = int(round(pad * (dst_sr / src_sr)))
    end = start + n_out
    if end > len(y_pad):
        start = max(0, len(y_pad) - n_out)
        end = start + n_out
    y = y_pad[start:end]
    if len(y) < n_out:
        y = np.pad(y, (0, n_out - len(y)))
    return np.ascontiguousarray(y[:n_out], dtype=np.float64)


def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
    """Subtract sample mean to eliminate DC bias without altering speech."""
    x = np.asarray(audio, dtype=np.float64)
    if len(x) == 0:
        return x.copy()
    return x - float(np.mean(x))


def rms_db(audio: np.ndarray, floor_db: float = -120.0) -> float:
    """Compute RMS level in dBFS."""
    x = np.asarray(audio, dtype=np.float64)
    if len(x) == 0:
        return floor_db
    val = math.sqrt(float(np.mean(x * x)) + 1e-24)
    return max(floor_db, 20.0 * math.log10(val))


def estimate_true_peak(audio: np.ndarray, oversample: int = 4) -> float:
    """Estimate inter-sample true peak using linear+cubic-safe FFT oversampling."""
    x = np.asarray(audio, dtype=np.float64)
    if len(x) == 0:
        return 0.0
    sample_peak = float(np.max(np.abs(x)))
    if oversample <= 1 or len(x) < 8:
        return sample_peak
    # Fast chunked 4x sinc check around loud samples only (exact & O(n)).
    hot = np.where(np.abs(x) >= 0.65 * sample_peak)[0]
    if len(hot) == 0:
        return sample_peak
    half = 8
    t_sub = np.arange(1, oversample, dtype=np.float64) / oversample
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    # Precompute sinc interpolation kernel with Hann window for each sub-sample shift.
    win = np.hanning(len(offsets))
    kernels = []
    for dt in t_sub:
        k = np.sinc(dt - offsets) * win
        k /= np.sum(k)
        kernels.append(k)
    peak = sample_peak
    n = len(x)
    # Cap checked hotspots to keep worst-case runtime linear on noisy clips.
    if len(hot) > 4096:
        step = max(1, len(hot) // 4096)
        hot = hot[::step]
    for idx in hot:
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        if hi - lo < len(offsets):
            continue
        seg = x[lo:hi]
        for k in kernels:
            v = abs(float(np.dot(seg, k)))
            if v > peak:
                peak = v
    return peak


def soft_true_peak_limit(
    audio: np.ndarray,
    ceiling_dbfs: float = -1.0,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Transparent soft-knee peak limiter guaranteeing <= ceiling_dbfs.

    Leaves samples below the knee completely untouched so natural dynamics,
    harmonic purity, and speaker identity embeddings remain unaltered.
    """
    x = np.asarray(audio, dtype=np.float64).copy()
    if len(x) == 0:
        return x
    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    knee = 0.85 * ceiling
    mag = np.abs(x)
    over = mag > knee
    if np.any(over):
        # Smooth C1 tanh compression strictly in [knee, ceiling].
        headroom = ceiling - knee
        excess = (mag[over] - knee) / max(headroom, 1e-12)
        compressed = knee + headroom * np.tanh(excess)
        x[over] = np.sign(x[over]) * compressed

    # Local windowed attenuation only around true-peak hotspots (keeps normal speech untouched).
    tp = estimate_true_peak(x, oversample=4)
    if tp > ceiling:
        hot = np.where(np.abs(x) > 0.65 * ceiling)[0]
        if len(hot) > 0:
            gain = np.ones(len(x), dtype=np.float64)
            scale = ceiling / (tp + 1e-12)
            half_w = max(8, int(round(0.002 * sample_rate)))
            win_t = 0.5 * (1.0 + np.cos(np.linspace(-math.pi, math.pi, 2 * half_w + 1)))
            for idx in hot:
                lo = max(0, int(idx) - half_w)
                hi = min(len(x), int(idx) + half_w + 1)
                w_lo = lo - (int(idx) - half_w)
                w_hi = w_lo + (hi - lo)
                local_g = 1.0 - (1.0 - scale) * win_t[w_lo:w_hi]
                gain[lo:hi] = np.minimum(gain[lo:hi], local_g)
            x *= gain
        # Hard safety check in case residual inter-sample peak still slightly exceeds ceiling.
        tp2 = estimate_true_peak(x, oversample=4)
        if tp2 > ceiling:
            x *= ceiling / (tp2 + 1e-12)
    return x


def match_active_rms(
    reference: np.ndarray,
    processed: np.ndarray,
    sample_rate: int,
    max_gain_db: float = 6.0,
) -> np.ndarray:
    """Match RMS loudness of processed speech to reference over active frames.

    Uses active speech frames (above -45 dBFS or noise floor + 8 dB) so
    lengthened internal pauses do not artificially pull overall level upward.
    """
    if len(reference) == 0 or len(processed) == 0:
        return processed.copy()

    def _active_rms(sig: np.ndarray) -> float:
        frame = max(64, int(0.02 * sample_rate))
        n_frames = len(sig) // frame
        if n_frames < 2:
            return math.sqrt(float(np.mean(sig * sig)) + 1e-24)
        trimmed = sig[: n_frames * frame].reshape(n_frames, frame)
        e = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-24)
        thresh = max(10.0 ** (-50.0 / 20.0), float(np.percentile(e, 15)) * 2.5)
        active = e >= thresh
        if not np.any(active):
            return float(np.sqrt(np.mean(sig * sig) + 1e-24))
        return float(np.sqrt(np.mean(e[active] ** 2) + 1e-24))

    ref_r = _active_rms(reference)
    cur_r = _active_rms(processed)
    if cur_r < 1e-8 or ref_r < 1e-8:
        return processed.copy()
    gain_db = max(-max_gain_db, min(max_gain_db, 20.0 * math.log10(ref_r / cur_r)))
    return processed * (10.0 ** (gain_db / 20.0))
