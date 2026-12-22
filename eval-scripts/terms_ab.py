"""Does a glossary in the prompt fix names without inventing them? Decodes the same stretches with and without it.
Usage: terms_ab.py <work dir with raw.wav, speakers.npz, decode_raw@180.json> <out json> <terms, comma separated>"""
import json, sys, re
from pathlib import Path
import numpy as np
from mixscribe import audio, pipeline
from mixscribe.engines import Nemotron, prompt_for

work, out, terms = Path(sys.argv[1]), sys.argv[2], [t.strip() for t in sys.argv[3].split(",")]
sound = audio.load(work / "raw.wav")
d = np.load(work / "speakers.npz"); stride = float(d["stride"]); activity = (d["probs"] > 0.5).any(1)
known = json.loads((work / "decode_raw@180.json").read_text())["words"]
STRETCHES = [(0, 180), (180, 330), (640, 780), (1080, 1140), (1255, 1300), (1380, 1420)]
languages = ["hindi", "telugu", "english"]
engine = Nemotron()
rows = []
for a, b in STRETCHES:
    lead = [w for w in known if a - pipeline.LEAD <= w["start"] < a]
    row = {"start": a, "end": b}
    for name, prompt in (("plain", prompt_for(languages)), ("terms", prompt_for(languages, terms))):
        got = pipeline.run_pass(engine, sound, prompt, pipeline.WINDOW, activity, stride, start=float(a), end=float(b),
                                lead=lead if len(lead) >= pipeline.MIN_LEAD_WORDS else (), native=True, log=lambda *_: None)
        row[name] = " ".join(w["text"] for w in got["words"])
        row[name + "_n"] = len(got["words"])
    rows.append(row)
    json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"--- {a}-{b}s: plain {row['plain_n']} words, terms {row['terms_n']} words", flush=True)
    for t in terms:
        pat = re.compile(re.escape(t), re.I)
        na, nb = len(pat.findall(row["plain"])), len(pat.findall(row["terms"]))
        if na or nb:
            print(f"    {t}: plain {na}, with terms {nb}", flush=True)
