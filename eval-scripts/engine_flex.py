"""Bodhan Indic-Transcribe Flex (bodhan-ai/indic-transcribe-flex, Indic Open Model License: free to run locally,
credit Bodhan), screened beside Core. One model for 27 languages, built on nvidia/canary-1b-v2. In mode "mixed" it
writes Hindi and Telugu in their own script and English words and digits in Latin letters. No word times.
Loaded from model.safetensors (no pickle). Runs in ~/.cache/mixscribe-ext/bodhan-venv (torch 2.11.0, transformers
4.57.6), the environment of mixscribe.bodhan: under transformers 5.x its generation returns garbage.

Usage: bodhan-venv/bin/python eval-scripts/engine_flex.py <audio> <out.json> [--languages telugu,hindi] [--window 30]"""
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.15")  # see mixscribe.bodhan: keeps looping windows from growing to 25 GB

REPO = "bodhan-ai/indic-transcribe-flex"
REVISION = "ecba9bac9013c0340fe814b336897ee51ed80be9"  # its own Python code runs: pinned to the revision read on 22 Dec 2026
ENV = Path.home() / ".cache/mixscribe-ext/bodhan-venv"
ENV_PACKAGES = ["torch==2.11.0", "torchaudio==2.11.1", "transformers==4.57.6", "sentencepiece", "soundfile", "numpy"]
CODES = {"telugu": "te", "hindi": "hi", "english": "en"}
FILES = ["*.py", "*.json", "*.model", "feature_extractor.safetensors", "model.safetensors"]


@functools.cache
def model():
    import torch
    from huggingface_hub import snapshot_download
    path = snapshot_download(REPO, revision=REVISION, allow_patterns=FILES)
    sys.path.insert(0, path)
    from indic_transcribe import IndicTranscribe
    return IndicTranscribe.from_pretrained(path, device="mps" if torch.backends.mps.is_available() else "cpu")


def transcribe(audio: np.ndarray, languages: list[str], longest: float) -> list[dict]:
    """Flex over 16 kHz audio in windows cut at pauses. One language given is used as is; with several it picks one
    per window among them. Mode 'mixed' writes English and numbers in Latin letters."""
    from mixscribe.audio import quiet_cuts
    from mixscribe.bodhan import spread
    codes = [CODES[name] for name in languages]
    asr, words = model(), []
    for a, b in quiet_cuts(audio, longest, longest / 2):
        text = asr.transcribe(audio[a:b], lang=codes[0] if len(codes) == 1 else None, mode="mixed",
                              allowed_langs=codes if len(codes) > 1 else None)
        words += spread(text, a, b)
    return words


if __name__ == "__main__":
    from mixscribe.audio import SR, decode
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    languages = args[args.index("--languages") + 1].split(",") if "--languages" in args else ["telugu", "hindi"]
    longest = float(args[args.index("--window") + 1]) if "--window" in args else 30.0
    audio = decode(Path(args[0]))
    model()
    started = time.time()
    words = transcribe(audio, languages, longest)
    took = time.time() - started
    Path(args[1]).write_text(json.dumps({"engine": "flex", "languages": languages, "window": longest, "seconds": round(took, 1),
                                         "audio_seconds": round(len(audio) / SR, 1), "words": words}, ensure_ascii=False))
    print(f"flex: {len(words)} words, {took:.0f} s for {len(audio) / SR:.0f} s of audio ({took / (len(audio) / SR):.2f}x)")
