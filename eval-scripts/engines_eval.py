"""Screen a candidate speech engine on its own: decode a recording in windows cut at quiet points, write timed words
[{text, start, end}], score them with strict.py. Screening uses the tuning file only, never the held-out set.

Usage: engines_eval.py <engine> <audio> <out.json> [--languages telugu,hindi] [--window 30]
       engines_eval.py diarbench <engine> <run name> <tune|heldout> [--window 15]
Engines: sravaani, bodhan, indicconformer, flex, hima, koyal600, koyal120. Each runs under the Python environment its
function or its engine_<name>.py file names."""
import functools
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mixscribe.audio import SR, decode, quiet_cuts  # noqa: E402
from mixscribe.bodhan import spread  # noqa: E402

SNAPSHOTS = Path.home() / ".cache/huggingface/hub"
CODES = {"telugu": "te", "hindi": "hi", "english": "en"}
SCRIPT = {"telugu": "te", "hindi": "hi"}


def snapshot(repo: str) -> str:
    found = sorted((SNAPSHOTS / f"models--{repo.replace('/', '--')}" / "snapshots").glob("*"))
    if not found:
        sys.exit(f"{repo} is not downloaded")
    return str(found[-1])


def sravaani(audio: np.ndarray, languages: list[str], longest: float, lock: bool = True) -> list[dict]:
    from mixscribe.engines import sravaani_words
    return sravaani_words(audio, {name: SCRIPT[name] for name in languages}, window=longest, lock=lock)


def bodhan(audio: np.ndarray, languages: list[str], longest: float) -> list[dict]:
    """Bodhan as mixscribe runs it (mixscribe.bodhan): Core, and Flex on Telugu windows. Run this script with
    ~/.cache/mixscribe-ext/bodhan-venv/bin/python: under transformers 5.x its generation returns garbage."""
    from mixscribe.bodhan import transcribe
    return transcribe(audio, [CODES[name] for name in languages], window=longest)


@functools.cache
def conformer_model():
    path = snapshot("ai4bharat/indic-conformer-600m-multilingual")
    sys.path.insert(0, path)
    from model_onnx import IndicASRConfig, IndicASRModel
    return IndicASRModel(IndicASRConfig(ts_folder=path))


def indicconformer(audio: np.ndarray, languages: list[str], longest: float) -> list[dict]:
    """AI4Bharat IndicConformer 600M (MIT), RNNT decoding on CPU (ONNX), one language per call: it cannot switch, so
    it is screened with the recording's own language given (its best case). Same environment as Bodhan, plus
    onnxruntime."""
    asr, lang = conformer_model(), CODES[languages[0]]
    words = []
    for a, b in quiet_cuts(audio, longest, longest / 2):
        words += spread(asr(torch.from_numpy(audio[a:b]).float()[None], lang, decoding="rnnt"), a, b)
    return words


def external(module: str, function: str = "transcribe"):
    """An engine kept in a file of its own (eval-scripts/engine_<name>.py), imported only when it is asked for."""
    def run(audio: np.ndarray, languages: list[str], longest: float) -> list[dict]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        return getattr(importlib.import_module(module), function)(audio, languages, longest)
    return run


ENGINES = {"sravaani": sravaani, "bodhan": bodhan, "indicconformer": indicconformer, "flex": external("engine_flex"),
           "hima": external("engine_hima"), "koyal600": external("engine_koyal", "transcribe600"),
           "koyal120": external("engine_koyal", "transcribe120")}
GIVEN_LANGUAGE = {"indicconformer", "koyal600", "koyal120"}  # engines that cannot identify or switch languages

def diarbench(engine: str, name: str, which: str, longest: float) -> None:
    """Every DiarBench sample of a set, written where diarbench_run.py score reads runs (languages left open, as
    mixscribe's default)."""
    from diarbench import DATA, LANGUAGES, manifest
    for language in LANGUAGES:
        for item in manifest()["languages"][language][which]:
            out = DATA / "runs" / name / item["sample_id"] / "transcript.json"
            if out.exists():
                continue
            audio = decode(DATA / "audio" / f"{item['sample_id']}.wav")
            started = time.time()
            words = ENGINES[engine](audio, [language.lower()] if engine in GIVEN_LANGUAGE else ["telugu", "hindi"], longest)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"engine": engine, "words": words}, ensure_ascii=False))
            print(f"{item['sample_id']}: {len(words)} words, {(time.time() - started) / (len(audio) / SR):.2f}x", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["diarbench"]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        diarbench(args[1], args[2], args[3], float(args[args.index("--window") + 1]) if "--window" in args else 15.0)
        sys.exit()
    if len(args) < 3 or args[0] not in ENGINES:
        sys.exit(__doc__)
    engine, src, out = args[:3]
    languages = args[args.index("--languages") + 1].split(",") if "--languages" in args else ["telugu", "hindi"]
    longest = float(args[args.index("--window") + 1]) if "--window" in args else 30.0
    audio = decode(Path(src))
    started = time.time()
    words = ENGINES[engine](audio, languages, longest)
    took = time.time() - started
    Path(out).write_text(json.dumps({"engine": engine, "languages": languages, "window": longest, "seconds": round(took, 1),
                                     "audio_seconds": round(len(audio) / SR, 1), "words": words}, ensure_ascii=False))
    print(f"{engine}: {len(words)} words, {took:.0f} s for {len(audio) / SR:.0f} s of audio ({took / (len(audio) / SR):.2f}x)")
