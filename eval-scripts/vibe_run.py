"""VibeVoice-ASR (MLX 8-bit) over a file in 10-minute windows. Usage: vibe_run.py wav out.json [window_seconds]"""
import json, sys, time
import numpy as np, soundfile as sf
from mlx_audio.stt import load
wav, out = sys.argv[1], sys.argv[2]
win = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
audio, sr = sf.read(wav, dtype="float32"); assert sr == 16000
t0 = time.time(); model = load("mlx-community/VibeVoice-ASR-8bit"); print("load", round(time.time() - t0, 1), flush=True)
rows, words = [], []
n = max(1, round(len(audio) / sr / win))
edges = np.linspace(0, len(audio), n + 1).astype(int)
for a, b in zip(edges[:-1], edges[1:]):
    t = time.time()
    res = model.generate(audio[a:b], sampling_rate=sr, max_tokens=12000, repetition_penalty=1.0)
    segs = res.segments or []
    print(f"window {a/sr:.0f}-{b/sr:.0f}s: {len(segs)} segments, {len(res.text)} chars in {time.time()-t:.0f}s", flush=True)
    rows.append({"start": a / sr, "end": b / sr, "text": res.text, "segments": segs, "seconds": round(time.time() - t, 1)})
    for s in segs:
        try:
            s0, s1, txt = float(s.get("start", s.get("start_time"))) + a / sr, float(s.get("end", s.get("end_time"))) + a / sr, s.get("text", "")
        except Exception:
            continue
        toks = txt.split()
        for i, w in enumerate(toks):
            words.append({"text": w, "start": round(s0 + (s1 - s0) * i / max(len(toks), 1), 2), "end": round(s0 + (s1 - s0) * (i + 1) / max(len(toks), 1), 2), "speaker": s.get("speaker", s.get("speaker_id"))})
    json.dump({"rows": rows, "words": words}, open(out, "w"), ensure_ascii=False, indent=1)
print("vibevoice done", len(words), "words in", round(time.time() - t0), "s")
