"""Whisper language-head scan: top language probabilities per fixed window. Recon only (one label per window)."""
import json
import sys

import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.decoding import detect_language
from mlx_whisper.load_models import load_model

wav, out, win = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
model = load_model("mlx-community/whisper-large-v3-turbo", dtype=mx.float16)
audio, sr = sf.read(wav, dtype="float32")
assert sr == 16000
rows, step = [], int(win * sr)
for i in range(0, len(audio) - sr, step):
    seg = audio[i:i + step]
    rms = float(np.sqrt(np.mean(seg ** 2)))
    mel = pad_or_trim(log_mel_spectrogram(seg, n_mels=model.dims.n_mels), N_FRAMES, axis=-2).astype(mx.float16)
    _, probs = detect_language(model, mel)
    top = sorted(probs.items(), key=lambda kv: -kv[1])[:4]
    rows.append({"t": i / sr, "rms": round(rms, 4), "top": [(k, round(float(v), 3)) for k, v in top]})
json.dump(rows, open(out, "w"))
tally = {}
for r in rows:
    tally[r["top"][0][0]] = tally.get(r["top"][0][0], 0) + 1
print("windows", len(rows), "top-language tally", dict(sorted(tally.items(), key=lambda kv: -kv[1])))
for r in rows:
    m, s = divmod(int(r["t"]), 60)
    print(f"{m:02d}:{s:02d} rms={r['rms']:.3f} " + " ".join(f"{k}:{v:.2f}" for k, v in r["top"]))
