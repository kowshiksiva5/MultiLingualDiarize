"""Whisper large-v3 (MLX) full-file run with word timestamps. Usage: whisper_run.py wav out.json [language]"""
import json, sys, time
import mlx_whisper
wav, out = sys.argv[1], sys.argv[2]
lang = sys.argv[3] if len(sys.argv) > 3 else None
t = time.time()
res = mlx_whisper.transcribe(wav, path_or_hf_repo="mlx-community/whisper-large-v3-mlx", language=lang, word_timestamps=True,
                             condition_on_previous_text=False, hallucination_silence_threshold=2.0, verbose=None)
words = [{"text": w["word"].strip(), "start": round(float(w["start"]), 2), "end": round(float(w["end"]), 2), "p": round(float(w["probability"]), 3)}
         for s in res["segments"] for w in s.get("words", [])]
json.dump({"language": res.get("language"), "text": res["text"], "words": words, "seconds": round(time.time() - t, 1),
           "segments": [{"start": s["start"], "end": s["end"], "text": s["text"], "avg_logprob": s["avg_logprob"], "no_speech_prob": s["no_speech_prob"], "compression_ratio": s["compression_ratio"]} for s in res["segments"]]},
          open(out, "w"), ensure_ascii=False, indent=1)
print(f"whisper {lang}: {len(words)} words in {time.time() - t:.0f}s")
