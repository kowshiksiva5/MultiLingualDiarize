"""Bodhan Indic-Transcribe Core (bodhan-ai/indic-transcribe-core, Indic Open Model License: free to run locally,
credit Bodhan): writes Hindi and Telugu, English in Indic script, no word times. Runs in a process and Python
environment of its own: under transformers 5.x its generation returns garbage (checked 20 Dec 2026, CPU and MPS)."""
import functools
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
BODHAN_WINDOW = 30.0  # it trains on clips of up to 30 s; its own long-form helper cuts at pauses into <= 30 s pieces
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


def words(wav: Path, codes: list[str], out: Path) -> list[dict]:
    """Bodhan's words for `wav`, written to `out` too. `codes`: the Indic languages that may be spoken ('te', 'hi')."""
    part = out.with_suffix(".part.json")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "PYTORCH_MPS_LOW_WATERMARK_RATIO": MPS_LOW_WATERMARK}
    done = subprocess.run([str(python()), "-m", "mixscribe.bodhan", str(wav), json.dumps(codes), str(part)],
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


@functools.cache
def model():
    import torch
    from huggingface_hub import snapshot_download
    path = snapshot_download(BODHAN, revision=BODHAN_REVISION)
    sys.path.insert(0, path)
    from indic_transcribe import IndicTranscribe
    return IndicTranscribe.from_pretrained(path, device="mps" if torch.backends.mps.is_available() else "cpu")


def transcribe(audio, codes: list[str], window: float = BODHAN_WINDOW) -> list[dict]:
    """Bodhan over 16 kHz audio in windows cut at pauses. One language given is used as is; with several it picks one
    per window among them. Mode 'mixed' writes numbers as digits."""
    from .audio import quiet_cuts
    asr, said = model(), []
    for a, b in quiet_cuts(audio, window, window / 2):
        said += spread(asr.transcribe(audio[a:b], lang=codes[0] if len(codes) == 1 else None, mode="mixed",
                                      allowed_langs=codes if len(codes) > 1 else None), a, b)
    return said


if __name__ == "__main__":  # python -m mixscribe.bodhan <wav> <["te", "hi"]> <out.json>, in Bodhan's environment
    from .audio import decode
    from .child import stop_with_parent
    stop_with_parent()
    Path(sys.argv[3]).write_text(json.dumps(transcribe(decode(Path(sys.argv[1])), json.loads(sys.argv[2])), ensure_ascii=False))
