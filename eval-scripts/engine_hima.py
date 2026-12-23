"""Hima-ASR (Prahaladha/hima-asr, licence apache-2.0-and-gemma: Apache 2.0 for the Hima parts, the Gemma Terms of Use
and Prohibited Use Policy bind the writer half): Hindi, Telugu and nine other Indian languages plus English, no word
times. It writes the language tag itself ('<hindi native>') before the text, so with several languages given it picks
one per window; when it names one outside the list (English speech inside a Hindi or Telugu recording) the window is
re-run in the language of the window before it (the first given at the start).
Writes Indic script (English words in Devanagari or Telugu letters) in STYLE 'native'; 'mixed' would write English in
Latin letters. Runs in the Python environment ENV (transformers 5.x, which the repo's own code needs; Bodhan's
environment has 4.57), on the Mac GPU. Its repo code (modeling_hima_asr.py, configuration_hima_asr.py) was read in full
on 22 Dec 2026: it loads weights and runs greedy decoding, nothing else. Weights are safetensors.
Usage: ENV/bin/python eval-scripts/engine_hima.py <audio> <out.json> [telugu,hindi] [window]"""
import functools
import json
import sys
from pathlib import Path

REPO = "Prahaladha/hima-asr"
REVISION = "7f7fd3034a7fed7fdd1c752e3d83251ce0a7dd7b"
ENV = Path.home() / ".cache/mixscribe-ext/hima-venv"
ENV_PACKAGES = ["torch==2.11.0", "torchaudio==2.11.1", "transformers==5.13.0", "sentencepiece==0.2.3", "soundfile==0.14.0",
                "numpy==2.5.5", "huggingface_hub==1.33.0", "safetensors==0.8.0"]
FILES = ["config.json", "configuration_hima_asr.py", "modeling_hima_asr.py", "preprocessor_config.json", "tokenizer.json",
         "tokenizer_config.json", "model.safetensors", "NOTICE", "LICENSE"]  # not decide/: the decision head is not needed
CODES = {"telugu": "te", "hindi": "hi", "english": "en"}
STYLE = "native"
TAG = "<(\\w+) \\w+>"  # the language name it writes first, e.g. <hindi native>


@functools.cache
def model():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel
    path = snapshot_download(REPO, revision=REVISION, allow_patterns=FILES)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.float32).to(device).eval()


def write_window(window, language: str | None) -> tuple[str, str | None]:
    """The text of one window and the language the model chose. With a language given it is forced and returned."""
    import re
    asr = model()
    if language:
        return asr.transcribe(window, language=language, style=STYLE), language
    frames, counts = asr._hear([window])
    pieces = asr._write(frames, counts)[0]
    raw = asr._get_helpers()[1].decode(pieces)
    tag = re.match(TAG, raw)
    clean = sys.modules[type(asr).__module__].clean_text
    return clean(raw), tag.group(1) if tag else None


def transcribe(audio, languages: list[str], longest: float) -> list[dict]:
    """Hima over 16 kHz audio in windows cut at pauses. One language given is forced; with several it picks one per
    window among them (see the module docstring for a window it assigns elsewhere)."""
    from mixscribe.audio import quiet_cuts
    from mixscribe.bodhan import spread
    allowed, said, previous = set(languages), [], languages[0]
    for a, b in quiet_cuts(audio, longest, longest / 2):
        window = audio[a:b]
        if len(languages) == 1:
            text, _ = write_window(window, CODES[languages[0]])
        else:
            text, chosen = write_window(window, None)
            if chosen in allowed:
                previous = chosen
            else:
                text, _ = write_window(window, CODES[previous])
        said += spread(text, a, b)
    return said


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mixscribe.audio import decode
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["telugu", "hindi"]
    Path(sys.argv[2]).write_text(json.dumps(
        transcribe(decode(Path(sys.argv[1])), names, float(sys.argv[4]) if len(sys.argv) > 4 else 30.0), ensure_ascii=False))
