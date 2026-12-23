"""Bodhan Indic-Transcribe, two models of one design (bodhan-ai/indic-transcribe-core and -flex, Indic Open Model
License: free to run locally, credit Bodhan). Core writes Hindi, English in Indic script; Flex writes Telugu, English
in Latin letters. No word times. They run in a process and Python environment of their own: under transformers 5.x
their generation returns garbage (checked 20 Dec 2026, CPU and MPS)."""
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BODHAN = "bodhan-ai/indic-transcribe-core"
BODHAN_REVISION = "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"  # its own Python code runs: pinned to the revision read on 20 Dec 2026
# Scripts it writes: on DiarBench tuning alone it beat mixscribe c64af0e on Hindi (strict CER -4.6, 95% interval
# -7.7 to -2.0) and matched it on Telugu (roman CER -1.3, -3.9 to +1.4) (screening log T2-10)
BODHAN_WRITES = ("te", "hi")
FLEX = "bodhan-ai/indic-transcribe-flex"
FLEX_REVISION = "ecba9bac9013c0340fe814b336897ee51ed80be9"
# Weights, tokenizer and features only: Core's pinned code runs both models. The two repositories ship the same model,
# tokenizer and feature code (compared file by file, 22 Dec 2026); this also skips Flex's second 4.9 GB copy (NeMo).
FLEX_FILES = ["*.json", "*.model", "*.safetensors"]
# Languages whose windows Flex decodes in Core's place. On DiarBench tuning Flex alone beat Core on Telugu (strict CER
# 35.96 vs 44.47, WER 50.43 vs 60.24) and lost on Hindi (42.92 vs 34.96: it loops on short answers and skips one
# speaker's turns) (screening log T2-15).
FLEX_DECODES = ("te",)
BODHAN_WINDOW = 30.0  # it trains on clips of up to 30 s; its own long-form helper cuts at pauses into <= 30 s pieces
SURE = 0.98  # Core's certainty of a language from which it overrules SraVaani; 0.95 to 0.995 gave about the same on the tuning recordings
ENV = Path.home() / ".cache/mixscribe-ext/bodhan-venv"
# A window that loops to the 512-token limit grew Bodhan to 25 GB (hindi_051 at 26:13, 21 Dec 2026): the GPU allocator
# kept every freed buffer. Freeing its cache above 0.15 of the recommended GPU memory (about 8 GB on a 64 GB Mac) held
# that window at 12.9 GB with the same text.
MPS_LOW_WATERMARK = "0.15"
ENV_PACKAGES = ["torch==2.11.0", "torchaudio==2.11.1", "transformers==4.57.6", "sentencepiece", "soundfile", "numpy"]


def python() -> Path:
    """The interpreter of Bodhan's own environment, made on first use (about 1 GB of packages)."""
    exe, ready = ENV / "bin" / "python", ENV / "ready"
    if ready.exists():
        return exe
    print("first run with Bodhan: making its own Python environment (torch 2.11, transformers 4.57) ...", flush=True)
    shutil.rmtree(ENV, ignore_errors=True)  # a half-made one from a stopped run
    uv = shutil.which("uv")
    steps = ([[uv, "venv", str(ENV), "--python", "3.12", "-q"], [uv, "pip", "install", "--python", str(exe), "-q", *ENV_PACKAGES]] if uv
             else [[sys.executable, "-m", "venv", str(ENV)], [str(exe), "-m", "pip", "install", "-q", *ENV_PACKAGES]])
    for step in steps:
        done = subprocess.run(step, capture_output=True, text=True)
        if done.returncode:
            shutil.rmtree(ENV, ignore_errors=True)
            raise RuntimeError(f"could not make its environment: {done.stderr.strip()[-300:]}")
    ready.touch()
    return exe


def words(wav: Path, codes: list[str], out: Path, runs: list[tuple[float, str]] = ()) -> list[dict]:
    """Bodhan's words for `wav`, written to `out` too. `codes`: the Indic languages that may be spoken ('te', 'hi');
    `runs`: where the talk changes from one to the other, when known (audio.language_cuts)."""
    part = out.with_suffix(".part.json")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "PYTORCH_MPS_LOW_WATERMARK_RATIO": MPS_LOW_WATERMARK}
    done = subprocess.run([str(python()), "-m", "mixscribe.bodhan", str(wav), json.dumps(codes), str(part), json.dumps(runs)],
                          capture_output=True, text=True, env=env)
    if done.returncode:
        raise RuntimeError(f"it stopped (exit {done.returncode}): {done.stderr.strip()[-400:]}")
    part.replace(out)
    return json.loads(out.read_text())


def spread(text: str, a: int, b: int) -> list[dict]:
    """The words of one window (first sample, one past the last) spread evenly over it: fallback times, which retime
    replaces with times from the decodes."""
    from .audio import SR
    said, span = text.split(), (b - a) / SR
    return [{"text": w, "start": round(a / SR + i * span / max(len(said), 1), 2),
             "end": round(a / SR + (i + 1) * span / max(len(said), 1), 2), "fallback_time": True} for i, w in enumerate(said)]


def load(flex: bool):
    """Core or Flex on the GPU, run by Core's code."""
    import torch
    from huggingface_hub import snapshot_download
    code = snapshot_download(BODHAN, revision=BODHAN_REVISION, ignore_patterns=["nemo/*"])  # a second copy of the weights, 4.9 GB
    if code not in sys.path:
        sys.path.insert(0, code)
    from indic_transcribe import IndicTranscribe
    path = snapshot_download(FLEX, revision=FLEX_REVISION, allow_patterns=FLEX_FILES) if flex else code
    return IndicTranscribe.from_pretrained(path, device="mps" if torch.backends.mps.is_available() else "cpu")


def unload() -> None:
    """Hand back the GPU memory of a model nothing refers to any more, so the next one does not load on top of it."""
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def agreed_runs(core, audio, codes: list[str], runs: list[tuple[float, str]], window: float) -> list[tuple[float, str]]:
    """`runs` after Core has listened to every stretch: where it is SURE of the other language it is right far more often
    than SraVaani, which writes hard Telugu talk as something like Marathi; where it is not, SraVaani is. Neighbours that
    now have one language are one run."""
    from .audio import SR, language_cuts
    agreed = []
    for a, b, heard in language_cuts(audio, runs, window, window / 2):
        language, certainty = core.identify(audio[a:b], allowed_langs=codes)[0]
        language = language if certainty >= SURE or heard is None else heard
        if not agreed or agreed[-1][1] != language:
            agreed.append((a / SR, language))
    return agreed


def transcribe(audio, codes: list[str], runs: list[tuple[float, str]] = (), window: float = BODHAN_WINDOW) -> list[dict]:
    """Bodhan over 16 kHz audio in windows cut at pauses, each window decoded once: by Flex when its language is one
    of FLEX_DECODES, by Core otherwise. One language given is used as is; with several, Core names each window's
    language among them, and with `runs` (where the talk changes language) no window holds two and each word says its
    'language'. One model is on the GPU at a time. Mode 'mixed' writes numbers as digits; Flex also writes
    English in Latin letters, and its words say so ('own_latin')."""
    from .audio import language_cuts
    asr = load(False) if len(codes) > 1 or codes[0] not in FLEX_DECODES else None
    runs = agreed_runs(asr, audio, codes, runs, window) if len(codes) > 1 and len(runs) > 1 else []
    named = [(a, b, codes[0] if len(codes) == 1 else heard or asr.identify(audio[a:b], allowed_langs=codes)[0][0])
             for a, b, heard in language_cuts(audio, runs, window, window / 2)]
    text = {}
    for flex in (False, True):
        turn = [w for w in named if (w[2] in FLEX_DECODES) == flex]
        if flex:
            asr = None
            unload()
            asr = load(True) if turn else None
        for a, b, language in turn:
            text[a, b] = asr.transcribe(audio[a:b], lang=language, mode="mixed")
    asr = None
    unload()
    return [{**w, **({"own_latin": True} if language in FLEX_DECODES else {}), **({"language": language} if len(runs) > 1 else {})}
            for a, b, language in named for w in spread(text[a, b], a, b)]


if __name__ == "__main__":  # python -m mixscribe.bodhan <wav> <["te", "hi"]> <out.json> <[[second, language], ...]>, in Bodhan's environment
    from .audio import decode
    from .child import stop_with_parent
    stop_with_parent()
    Path(sys.argv[3]).write_text(json.dumps(transcribe(decode(Path(sys.argv[1])), json.loads(sys.argv[2]), json.loads(sys.argv[4])), ensure_ascii=False))
