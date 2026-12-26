# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Self-contained static HTML A/B audio and spectrogram comparison report."""

from __future__ import annotations

import base64
import html
import io
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import resample_audio


def _wav_to_data_uri(audio: np.ndarray, sample_rate: int, preview_sr: int = 16000) -> str:
    """Encode audio snippet as compact base64 mono 16-bit PCM WAV data URI."""
    sig = resample_audio(audio, sample_rate, preview_sr) if sample_rate > preview_sr else audio
    sr = min(sample_rate, preview_sr)
    clipped = np.clip(sig, -1.0, 32767.0 / 32768.0)
    pcm = np.rint(clipped * 32768.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _compact_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    max_cols: int = 180,
    n_rows: int = 48,
) -> list[list[int]]:
    """Compute compact log-magnitude spectrogram quantized to 0..255."""
    sig = resample_audio(audio, sample_rate, 16000) if sample_rate > 16000 else audio
    sr = min(sample_rate, 16000)
    n_fft = 512
    hop = max(64, int(len(sig) / max_cols))
    win = np.hanning(n_fft)
    if len(sig) < n_fft:
        sig = np.pad(sig, (0, n_fft - len(sig)))
    n_frames = max(1, 1 + (len(sig) - n_fft) // hop)
    spec = np.empty((n_rows, n_frames), dtype=np.float64)
    for i in range(n_frames):
        seg = sig[i * hop : i * hop + n_fft] * win
        mag = np.abs(np.fft.rfft(seg))[: n_fft // 2]
        # Downsample frequency bins cleanly to n_rows (0..8 kHz).
        blocks = mag[: (len(mag) // n_rows) * n_rows].reshape(n_rows, -1)
        spec[:, i] = np.log1p(np.mean(blocks, axis=1) * 40.0)
    if spec.shape[1] > max_cols:
        idx = np.linspace(0, spec.shape[1] - 1, max_cols).astype(int)
        spec = spec[:, idx]
    hi = float(np.percentile(spec, 99.5)) if spec.size else 1.0
    norm = np.clip(spec / max(hi, 1e-6), 0.0, 1.0)
    return np.rint(norm * 255.0).astype(int).tolist()


def build_html_report(
    summary: dict[str, Any],
    samples: list[dict[str, Any]],
    out_path: str | Path,
    max_audio_clips: int = 3,
) -> Path:
    """Write a standalone HTML report with A/B players and canvas spectrograms."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    methods = summary.get("methods", {})
    rows_html = []
    for method, stats in methods.items():
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(method)}</code></td>"
            f"<td>{stats.get('duration_error_pct', 0):.4f}%</td>"
            f"<td>{stats.get('f0_rmse_semitones', 0):.3f} st</td>"
            f"<td>{stats.get('f0_median_semitones', 0):.3f} st</td>"
            f"<td>{100.0 * stats.get('f0_within_1st', 0):.1f}%</td>"
            f"<td>{stats.get('timbre_mfcc_cosine', 0):.4f}</td>"
            f"<td>{stats.get('voicing_retention', 0):.3f}</td>"
            f"<td>{stats.get('transient_sharpness', 0):.3f}</td>"
            f"<td>{stats.get('max_edge_growth_ms', 0):.1f} ms</td>"
            f"<td>{int(stats.get('clipped_samples', 0))}</td>"
            f"<td>{stats.get('active_rms_delta_db', stats.get('rms_delta_db', 0)):+.2f} dB</td>"
            "</tr>"
        )

    cards_data: list[dict[str, Any]] = []
    for item in samples[:max_audio_clips]:
        sr = int(item["sample_rate"])
        max_preview = min(len(item["orig"]), sr * 4)
        orig_seg = item["orig"][:max_preview]
        pros_seg = item["prosody_slow"][: int(round(max_preview * summary["target_rate"]))]
        unif_seg = item["uniform_wsola"][: int(round(max_preview * summary["target_rate"]))]
        rates = item.get("local_rates", [])
        if len(rates) > 180:
            idx = np.linspace(0, len(rates) - 1, 180).astype(int)
            rates = [round(float(rates[k]), 3) for k in idx]
        else:
            rates = [round(float(v), 3) for v in rates]
        cards_data.append(
            {
                "name": item["name"],
                "orig_uri": _wav_to_data_uri(orig_seg, sr),
                "pros_uri": _wav_to_data_uri(pros_seg, sr),
                "unif_uri": _wav_to_data_uri(unif_seg, sr),
                "orig_spec": _compact_spectrogram(orig_seg, sr),
                "pros_spec": _compact_spectrogram(pros_seg, sr),
                "unif_spec": _compact_spectrogram(unif_seg, sr),
                "local_rates": rates,
                "class_means": item.get("class_means", {}),
            }
        )

    payload_json = json.dumps(cards_data)
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>prosody-slow benchmark report</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 28px; line-height: 1.5; }}
  h1, h2 {{ margin: 0 0 12px; font-weight: 650; }}
  .sub {{ color: #94a3b8; margin-bottom: 24px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; margin-bottom: 28px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; font-size: 14px; }}
  th {{ background: #0b1220; color: #cbd5e1; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 22px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-top: 12px; }}
  .panel {{ background: #0f172a; border-radius: 8px; padding: 12px; }}
  audio {{ width: 100%; height: 34px; margin: 6px 0 8px; }}
  canvas {{ width: 100%; height: 96px; display: block; border-radius: 6px; background: #020617; }}
  .meta {{ color: #94a3b8; font-size: 12px; margin-top: 8px; }}
</style>
</head>
<body>
<h1>prosody-slow Benchmark Report</h1>
<p class="sub">Target stretch rate: {summary['target_rate']:.2f}x | Clips evaluated: {summary['num_clips']} | Sample rate: {summary['sample_rate']} Hz</p>
<h2>Aggregate Acoustic Comparison</h2>
<table>
<thead><tr>
<th>Method</th><th>Duration Err</th><th>F0 RMSE</th><th>F0 Med</th><th>&le;1 st</th><th>Timbre Cos</th>
<th>Voicing Ret.</th><th>Transient Sharp.</th><th>Max Edge Growth</th>
<th>Clipped</th><th>Active RMS Delta</th>
</tr></thead>
<tbody>{''.join(rows_html)}</tbody>
</table>
<h2>A/B Listening &amp; Spectrograms</h2>
<div id="cards"></div>
<script>
const CARDS = {payload_json};
function drawSpec(canvas, data) {{
  const rows = data.length, cols = data[0].length;
  canvas.width = cols; canvas.height = rows;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {{
    for (let c = 0; c < cols; c++) {{
      const v = data[rows - 1 - r][c] / 255;
      const idx = (r * cols + c) * 4;
      img.data[idx] = Math.round(255 * Math.min(1, v * 1.45));
      img.data[idx + 1] = Math.round(255 * Math.pow(v, 1.35) * 0.9);
      img.data[idx + 2] = Math.round(255 * (0.18 + 0.82 * Math.pow(v, 0.7) * (1 - 0.55 * v)));
      img.data[idx + 3] = 255;
    }}
  }}
  ctx.putImageData(img, 0, 0);
}}
function drawRates(canvas, rates) {{
  canvas.width = 360; canvas.height = 68;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#020617'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  const lo = 0.9, hi = 2.6;
  ctx.strokeStyle = '#334155'; ctx.beginPath();
  const y17 = canvas.height * (1 - (1.7 - lo) / (hi - lo));
  ctx.moveTo(0, y17); ctx.lineTo(canvas.width, y17); ctx.stroke();
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2; ctx.beginPath();
  rates.forEach((v, i) => {{
    const x = (i / Math.max(1, rates.length - 1)) * canvas.width;
    const y = canvas.height * (1 - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }});
  ctx.stroke();
}}
const host = document.getElementById('cards');
CARDS.forEach(card => {{
  const el = document.createElement('div'); el.className = 'card';
  const cm = Object.entries(card.class_means).map(([k, v]) => `${{k}}: ${{v.toFixed(2)}}x`).join(' | ');
  el.innerHTML = `<h3>${{card.name}}</h3>
    <div class="grid">
      <div class="panel"><strong>Original</strong><audio controls src="${{card.orig_uri}}"></audio><canvas class="sp-o"></canvas></div>
      <div class="panel"><strong>prosody-slow</strong><audio controls src="${{card.pros_uri}}"></audio><canvas class="sp-p"></canvas></div>
      <div class="panel"><strong>uniform WSOLA</strong><audio controls src="${{card.unif_uri}}"></audio><canvas class="sp-u"></canvas></div>
    </div>
    <div class="panel" style="margin-top:12px;"><strong>Local Stretch Curve (reference line = 1.70x)</strong><canvas class="rt" style="height:68px;margin-top:6px;"></canvas><div class="meta">${{cm}}</div></div>`;
  host.appendChild(el);
  drawSpec(el.querySelector('.sp-o'), card.orig_spec);
  drawSpec(el.querySelector('.sp-p'), card.pros_spec);
  drawSpec(el.querySelector('.sp-u'), card.unif_spec);
  drawRates(el.querySelector('.rt'), card.local_rates);
}});
</script>
</body>
</html>
"""
    p.write_text(doc, encoding="utf-8")
    return p
