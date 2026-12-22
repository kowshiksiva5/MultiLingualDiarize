"""First full decode only, written to the same cache the mixscribe command reads (work/decode_raw@180.json), so a
later `mixscribe <file> --out <folder>` picks it up. Usage: pass1.py <recording> <out folder>"""
import sys, time
from pathlib import Path
import numpy as np
from mixscribe import audio, pipeline, speakers
from mixscribe.engines import Nemotron, prompt_for

src, out = Path(sys.argv[1]), Path(sys.argv[2])
work = out / "work"
t0 = time.time()
wavs = audio.prepare(src, work, ["raw", "hp", "df"])
sound = audio.load(wavs["raw"])
diar_file = work / "speakers.npz"
if not diar_file.exists():
    diar = speakers.diarize(wavs["raw"])
    np.savez(diar_file, stride=diar["stride"], probs=diar["probs"])
    print("speakers", diar["talk_seconds"], flush=True)
d = np.load(diar_file)
activity, stride = (d["probs"] > 0.5).any(1), float(d["stride"])
got = pipeline.run_pass(Nemotron(), sound, prompt_for(["hindi", "telugu", "english"]), 180.0, activity, stride,
                        native=True, cache=work / "decode_raw@180.json")
print(f"{src.name}: {len(got['words'])} words, spans {len(got['spans'])}, {time.time() - t0:.0f}s", flush=True)
