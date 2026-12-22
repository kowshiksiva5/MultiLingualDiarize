"""Bake-off runner for Nemotron-3.5-Transcribe (MLX). One model load, many jobs.

jobs.json: [{"id", "wav", "start", "end", "task", "word_timestamps", "hotwords", "max_tokens", "repetition_penalty"}]
out.json:  {id: {text, words, finish_reason, gen_tokens, seconds, audio_seconds}}
"""
import json
import sys
import time

import mlx.core as mx
import soundfile as sf
from mlx_audio.stt import load

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"

jobs_path, out_path = sys.argv[1], sys.argv[2]
model_id = sys.argv[3] if len(sys.argv) > 3 else MODEL
jobs = json.load(open(jobs_path))
try:
    done = json.load(open(out_path))
except FileNotFoundError:
    done = {}

t0 = time.time()
model = load(model_id, strict=True)
print(f"load {time.time() - t0:.1f}s  active {mx.get_active_memory() / 1e9:.1f} GB", flush=True)

cache = {}
for job in jobs:
    if job["id"] in done:
        continue
    if job["wav"] not in cache:
        audio, sr = sf.read(job["wav"], dtype="float32")
        assert sr == 16000 and audio.ndim == 1, (sr, audio.shape)
        cache = {job["wav"]: audio}
    audio = cache[job["wav"]]
    a, b = int(job.get("start", 0) * 16000), int(job.get("end", len(audio) / 16000) * 16000)
    clip = audio[a:b]
    kw = {"task": job.get("task", "asr"), "max_tokens": job.get("max_tokens", 16384)}
    if job.get("word_timestamps"):
        kw["word_timestamps"] = True
    if job.get("hotwords"):
        kw["hotwords"] = job["hotwords"]
    if job.get("repetition_penalty"):
        kw["repetition_penalty"] = job["repetition_penalty"]
    if job.get("prompt"):
        kw["prompt"] = job["prompt"]
    t = time.time()
    try:
        res = model.generate(clip, **kw)
        row = {
            "text": res.text,
            "words": res.segments if job.get("word_timestamps") else None,
            "turns": None if job.get("word_timestamps") else res.segments,
            "finish_reason": res.finish_reason,
            "gen_tokens": res.generation_tokens,
        }
    except Exception as e:  # keep the batch alive; the failure is the finding
        row = {"error": f"{type(e).__name__}: {e}"}
    row["seconds"] = round(time.time() - t, 1)
    row["audio_seconds"] = round(len(clip) / 16000, 1)
    row["peak_gb"] = round(mx.get_peak_memory() / 1e9, 1)
    done[job["id"]] = row
    json.dump(done, open(out_path, "w"), ensure_ascii=False, indent=1)
    print(f"{job['id']}: {row['audio_seconds']}s audio in {row['seconds']}s  finish={row.get('finish_reason')}  "
          f"tokens={row.get('gen_tokens')}  peak={row['peak_gb']}GB  err={row.get('error')}", flush=True)
    mx.clear_cache()
