"""Adalat AI Koyal open speech models for engines_eval.py. Both write rich orthography: punctuation and numerals as
digits, English words in the script of the language (Devanagari or Telugu), real word times.

  transcribe600  koyal-indic-600m-1.0, multilingual (hi, kn, ml, te), licence OpenMDW 1.1. A NeMo prompt-conditioned
                 RNN-T checkpoint run by NeMo on CPU, offline attention. It needs the language given: its card says
                 there is no language identification, so only languages[0] is used.
  transcribe120  koyal-hi-120m-1.0 / koyal-te-120m-1.0, one model per language, licence CC BY 4.0. Their official ONNX
                 exports (full precision, TDT decoding) run by onnx-asr on CPU; the model of languages[0] is used.

Both run in the Python environment ENV (NeMo, torch, onnx-asr), not in the project's. Run engines_eval.py's screening
with ENV/bin/python. No Python code of any model repo runs: NeMo loads the .nemo checkpoint with torch's safe loading
(weights_only, the default of torch 2.11) and onnx-asr reads the ONNX files."""
import functools
from pathlib import Path

import numpy as np

KOYAL_600M = "adalat-ai/koyal-indic-600m-1.0"
KOYAL_600M_REVISION = "959231d2816f60f9ea680246092270fb059e0785"
KOYAL_600M_FILE = "koyal-indic-600m-1.0.nemo"
KOYAL_120M_ONNX = {
    "hindi": ("adalat-ai/koyal-hi-120m-1.0-onnx", "7430294230d0eb468efaba028bf410226a8c5ca4"),
    "telugu": ("adalat-ai/koyal-te-120m-1.0-onnx", "0b92030b0a224cbdbfc55991cbe2be50eb1a7e67"),
}
KOYAL_120M_FILES = ["encoder-model.onnx", "decoder_joint-model.onnx", "vocab.txt", "config.json"]
PROMPT_LANGUAGE = {"hindi": "hi-IN", "telugu": "te-IN"}
ENV = Path.home() / ".cache/mixscribe-ext/koyal-venv"
ENV_PACKAGES = ["torch==2.11.0", "nemo-toolkit[asr]==3.0.0", "numpy==2.5.5", "onnx-asr==0.13.0", "onnxruntime==1.32.0",
                "huggingface_hub==2.8.0", "soundfile==0.14.0"]


@functools.cache
def model600():
    from huggingface_hub import snapshot_download
    from omegaconf import open_dict
    import nemo.collections.asr as nemo_asr
    path = snapshot_download(KOYAL_600M, revision=KOYAL_600M_REVISION, allow_patterns=[KOYAL_600M_FILE])
    model = nemo_asr.models.ASRModel.restore_from(f"{path}/{KOYAL_600M_FILE}", map_location="cpu")
    model.eval()
    model.encoder.set_default_att_context_size([-1, -1])  # offline: full-window attention
    decoding = model.cfg.decoding
    with open_dict(decoding):
        decoding.compute_timestamps = True
        decoding.preserve_alignments = True
    model.change_decoding_strategy(decoding, verbose=False)
    return model


@functools.cache
def model120(language: str):
    import onnx_asr
    from huggingface_hub import snapshot_download
    repo, revision = KOYAL_120M_ONNX[language]
    path = snapshot_download(repo, revision=revision, allow_patterns=KOYAL_120M_FILES)
    return onnx_asr.load_model("nemo-conformer-tdt", path).with_timestamps()


def words_from_tokens(tokens: list[str], starts: list[float], ends: list[float], offset: float) -> list[dict]:
    """Words of a token stream: a token that begins with a space starts a new word."""
    words = []
    for token, start, end in zip(tokens, starts, ends):
        if token.startswith(" ") or not words:
            words.append({"text": token.strip(), "start": offset + start, "end": offset + end})
        else:
            words[-1]["text"] += token
            words[-1]["end"] = offset + end
    return [{**w, "start": round(w["start"], 2), "end": round(w["end"], 2)} for w in words if w["text"]]


def transcribe600(audio: np.ndarray, languages: list[str], longest: float) -> list[dict]:
    """Koyal 600M over 16 kHz audio in windows cut at pauses. The language must be given; languages[0] is used."""
    from mixscribe.audio import SR, quiet_cuts
    asr, prompt, words = model600(), PROMPT_LANGUAGE[languages[0]], []
    frame = asr.cfg.preprocessor.window_stride * asr.encoder.subsampling_factor
    for a, b in quiet_cuts(audio, longest, longest / 2):
        hypothesis = asr.transcribe([audio[a:b]], target_lang=prompt, batch_size=1, return_hypotheses=True, verbose=False)[0]
        words += [{"text": w["word"], "start": round(a / SR + w["start_offset"] * frame, 2),
                   "end": round(a / SR + w["end_offset"] * frame, 2)}
                  for w in hypothesis.timestamp["word"]]
    return words


def transcribe120(audio: np.ndarray, languages: list[str], longest: float) -> list[dict]:
    """Koyal 120M of languages[0] ('hindi' or 'telugu') over 16 kHz audio in windows cut at pauses."""
    from mixscribe.audio import SR, quiet_cuts
    asr, words = model120(languages[0]), []
    for a, b in quiet_cuts(audio, longest, longest / 2):
        said = asr.recognize(np.ascontiguousarray(audio[a:b], dtype=np.float32))
        if said.tokens:
            words += words_from_tokens(said.tokens, said.timestamps, said.end_timestamps, a / SR)
    return words
