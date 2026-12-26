# prosody-slow

Phonetic-aware, prosody-preserving speech slowing engine licensed under MPL-2.0. Built with Python stdlib and NumPy only (no SciPy, PyTorch, or proprietary APIs required).

Uniform time-stretching (phase vocoders or fixed-rate WSOLA) slows plosive bursts, sibilants, steady vowels, and pauses identically. At 1.7x duration that tends to smear stop consonants, turn fricatives metallic, and stretch quiet clip margins. `prosody-slow` instead slows each frame according to its acoustic class:

- Quiet clip edges stay pinned near 1.0x so leading and trailing silence does not grow.
- Plosive bursts and rapid onsets stay near 1.0x to 1.15x via direct pass-through to keep consonants crisp.
- Unvoiced fricatives use de-correlated sine-window overlap-add to avoid comb-filtering buzz.
- Steady voiced vowels and sonorants carry the bulk of the elongation (around 1.8x to 2.0x) using pitch-synchronous WSOLA guided by FFT-accelerated YIN pitch tracking.
- Internal pauses elongate moderately with non-repeating ambient room-tone sampled from the input clip itself, capped so pauses never dominate added duration.

Each input clip is processed completely independently with zero cross-clip state. Output loudness matches active speech RMS with DC removal and a soft-knee -1.0 dBFS true-peak limiter.

## Install

Requires Python 3.10+ and NumPy. Optional `ffmpeg` is used only when decoding non-WAV formats (FLAC, MP3, OGG) or running the `ffmpeg_atempo` benchmark baseline.

```bash
pip install -e ".[dev]"
```

## Usage

Convert a single recording (for example, to 1.7x duration at 48 kHz mono 16-bit PCM WAV):

```bash
python -m prosody_slow convert input.wav output.wav --rate 1.7 --sr 48000 --stats
```

Batch-convert a directory or `metadata.tsv` manifest, pack a flat top-level submission ZIP (no enclosing directory), and run pre-flight validation:

```bash
python -m prosody_slow batch \
  --in-dir path/to/test/natural \
  --out-dir path/to/out \
  --manifest path/to/test/metadata.tsv \
  --zip submission.zip \
  --rate 1.7 \
  --sr 48000
```

Pass `--use-text` to gently bias existing internal pauses near clause punctuation from the manifest's `sentence` column (never invents new silences or pads edges).

Validate an existing submission ZIP:

```bash
python -m prosody_slow validate \
  --zip submission.zip \
  --natural-dir path/to/test/natural \
  --manifest path/to/test/metadata.tsv \
  --rate 1.7 \
  --sr 48000
```

Run the benchmark suite comparing `prosody-slow` against `uniform_wsola`, `phase_vocoder`, and `ffmpeg_atempo`, producing JSON metrics and a self-contained HTML A/B listening and spectrogram report:

```bash
python -m prosody_slow benchmark \
  --input-dir path/to/wavs \
  --out-json benchmarks/results.json \
  --out-html benchmarks/report.html \
  --rate 1.7 \
  --sr 48000
```

## Benchmark (9 public-domain English clips at 48 kHz, 1.7x)

Evaluated across 9 real English speech segments (1.9s to 5.2s) from public-domain sources (LJSpeech female studio utterances, JFK male reverberant speech, and Silero conversational test speech) resampled to 48 kHz mono 16-bit PCM WAV.

| Method | Duration err | F0 RMSE | F0 median | Within 1 st | Timbre MFCC cos | Transient sharpness | Max edge growth | Clipped | Active RMS delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prosody_slow` | 0.00002% | 0.863 st | 0.101 st | 96.0% | 0.99821 | 1.025 | 0.00 ms | 0 | -0.002 dB |
| `uniform_wsola` | 0.00002% | 0.933 st | 0.116 st | 95.8% | 0.99987 | 0.932 | 56.27 ms | 0 | -0.031 dB |
| `phase_vocoder` | 0.00002% | 1.748 st | 0.508 st | 73.6% | 0.99893 | 0.701 | 10.08 ms | 12 | -2.860 dB |
| `ffmpeg_atempo` | 0.36588% | 0.596 st | 0.034 st | 98.6% | 0.99977 | 0.883 | 28.69 ms | 0 | -0.086 dB |

Mean phonetic class stretch rates for `prosody_slow` on those 9 clips: edge 1.000x, transient 1.430x (soft-weighted; strong plosive bursts pinned near 1.03x to 1.15x), fricative 1.535x, pause 1.784x, voiced 1.876x. Mean pause share of added duration: 25.2%.

Because `prosody_slow` stretches vowels longer than fricatives, the unweighted clip-mean MFCC cosine sits 0.0016 below `uniform_wsola`. With uniform class rates, the same synthesizer scores 0.99985 on `lj_0004_f_5s1.wav` (compared to 0.99875 for `ffmpeg_atempo`).

Full machine-readable metrics live in [benchmarks/results.json](benchmarks/results.json), and an interactive offline A/B audio and spectrogram report lives in [benchmarks/report.html](benchmarks/report.html).

## Architecture

- `prosody_slow/audio_io.py` decodes PCM WAV (with optional `ffmpeg` fallback), writes mono 16-bit PCM WAV, performs pure-NumPy band-limited FFT resampling, matches active RMS loudness, and applies soft-knee true-peak limiting.
- `prosody_slow/analysis.py` computes frame-level RMS, SNR, noise floor, ZCR, spectral flatness, positive spectral flux, high-frequency energy ratio, and FFT-accelerated YIN F0 / voicing probability to emit soft posteriors over edge, pause, transient, fricative, and voiced classes.
- `prosody_slow/planner.py` enforces per-class rate bounds, per-pause duration caps, and pause-share caps via water-filling bisection so the discrete output lands on `round(target_rate * n_in)` samples exactly.
- `prosody_slow/synthesizer.py` renders boundary-matched amplitude-preserving (Hann) or power-preserving (sine) crossfades across pass-through edges/transients, pitch-synchronous WSOLA voiced segments, jittered fricatives, and room-tone internal pauses.
- `prosody_slow/validator.py` verifies flat top-level ZIP layout, mono 16-bit PCM 48 kHz headers, length ratios, clipping, NaN/Inf, and quiet-edge growth.

## Tests

```bash
pytest -v
```

## License

Mozilla Public License Version 2.0. See [LICENSE](LICENSE).
