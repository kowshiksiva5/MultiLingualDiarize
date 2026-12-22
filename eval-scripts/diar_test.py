"""Nemotron-3-Diarization smoke run: speaker turns + talk-time per speaker."""
import json, sys, time
from collections import defaultdict
from mlx_audio.vad import load
wav, out = sys.argv[1], sys.argv[2]
t0 = time.time()
model = load("mlx-community/Nemotron-3-Diarization", strict=True)
res = model.generate(wav, min_duration=0.25, merge_gap=0.5)
segs = [{"start": round(float(s.start), 2), "end": round(float(s.end), 2), "speaker": int(s.speaker)} for s in res.segments]
segs.sort(key=lambda s: s["start"])
json.dump(segs, open(out, "w"))
talk = defaultdict(float)
for s in segs: talk[s["speaker"]] += s["end"] - s["start"]
print("wall", round(time.time() - t0, 1), "s | segments", len(segs), "| speakers", dict((k, round(v, 1)) for k, v in sorted(talk.items())))
for s in segs[:12]: print(s)
