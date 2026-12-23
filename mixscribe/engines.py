"""Speech engines. Lead: NVIDIA Nemotron-3.5-Transcribe (MLX, official NVFP4 weights). Witnesses: a Whisper, tuned for Hindi
where it fits, and SraVaani 1.5 (Indic scripts with English in Latin letters)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .audio import SR, quiet_cuts
from .text import collapse_loops, loop_share

NEMOTRON = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"
WHISPER = "mlx-community/whisper-large-v3-mlx"
HINGLISH = "Oriserve/Whisper-Hindi2Hinglish-Apex"
SRAVAANI = "ARTPARK-IISc/SraVaani-1.5"
SRAVAANI_REVISION = "5b421b22c0476987a216619b3705981d294826ad"  # its own Python code runs: pinned to the revision read on 18 Dec 2026
# Scripts SraVaani writes (others only vote): Telugu, where it beat the Nemotron run on the tuning file by far (skeleton
# Telugu-English WER 29.1 vs 53.1 clean, 32.4 vs 63.3 noisy); Hindi stays with Nemotron (15.7 / 26.3 vs 16.1 / 20.0).
SRAVAANI_WRITES = ("te",)
# Penalty on its "say nothing" choice: on fast conversation it drops words (DiarBench tuning, first 5 min of telugu_057,
# hindi_047, hindi_076: pooled strict CER 53.7 at 0, 49.9 at 1, 47.9 at 2, 47.4 at 3; words kept 52% -> 64% at 2).
SRAVAANI_BLANK_PENALTY = 2.0
SRAVAANI_WINDOW = 15.0  # longer windows that hold both Hindi and Telugu came out in the wrong script (screening log #1)
NOT_SPEECH = {"", "nan"}  # the Hindi-tuned model writes the literal word "nan" where it hears only noise
SCRIPTS = {"hindi": "Devanagari", "marathi": "Devanagari", "telugu": "Telugu script", "tamil": "Tamil script",
           "kannada": "Kannada script", "malayalam": "Malayalam script", "bengali": "Bengali script",
           "gujarati": "Gujarati script", "punjabi": "Gurmukhi", "odia": "Odia script", "urdu": "Urdu script"}
# Prompts are the model card's own: "Code-switching / script control", "Verbatim ASR" and "Speech translation".
VERBATIM = ("Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions. "
            "Formatting: punctuation and capitalization. Output: transcript only.")
TRANSLATE = "Please translate the given speech to English."
TOKENS_PER_SECOND = 12  # generous: clean Hinglish runs near 5; a decode that needs more is looping
# A second engine left to MLX's defaults grew to 32 GB on a 30-minute file beside the main engine (telugu_048, 21 Dec
# 2026): MLX keeps freed buffers up to its whole memory limit. Capped at 2 GB, 10 minutes of it peaked at 6.3 GB
# instead of 19.1 with the same words. Its retries at higher temperatures sample at random, so two runs differed
# on half their words; a fixed seed makes each run repeat the last.
WITNESS_CACHE_BYTES = 2_000_000_000
MAIN_CACHE_BYTES = 1_000_000_000  # the same for the main engine: its loading alone left 15 GB of freed buffers behind
WITNESS_SEED = 0


def prompt_for(languages: list[str], terms: list[str] | None = None) -> str:
    indic = [f"{lang.title()} in {SCRIPTS[lang]}" for lang in languages if lang in SCRIPTS]
    if indic:
        prompt = ("Transcribe verbatim in the original languages. Preserve hesitations and false starts. "
                  f"Write {', '.join(indic)} and English in Latin script. Return only the transcript.")
    else:
        prompt = VERBATIM
    if terms:
        prompt += f" Context terms: {', '.join(terms)}."
    return prompt


def looping_tail(ids: list[int]) -> int:
    """Tokens to drop when the tail is one unit repeated 3+ times over 30+ tokens (a decode stuck in a loop), else 0."""
    for unit in range(1, 41):
        reps = 1
        while len(ids) >= unit * (reps + 1) and ids[-unit * (reps + 1):len(ids) - unit * reps] == ids[-unit:]:
            reps += 1
        if reps >= 3 and unit * reps >= 30:
            return unit * (reps - 1)
    return 0


def reread_tail(ids: list[int], size: int = 30) -> int:
    """Tokens to drop when the last `size` tokens already stand earlier in the answer: the model has gone back and is
    writing a passage out again (seen with units of 150+ tokens, which looping_tail does not reach), else 0."""
    if len(ids) < 2 * size:
        return 0
    tail = ids[-size:]
    for at in range(len(ids) - 2 * size, -1, -1):
        if ids[at] == tail[0] and ids[at:at + size] == tail:
            extra = 0  # the copy began before the tail: walk both back while they still match
            while at - extra > 0 and ids[at - extra - 1] == ids[len(ids) - size - extra - 1] and len(ids) - size - extra - 1 > at + size:
                extra += 1
            return size + extra
    return 0


class Nemotron:
    def __init__(self, model_id: str = NEMOTRON):
        import mlx.core as mx
        from mlx_audio.stt import load
        mx.set_cache_limit(MAIN_CACHE_BYTES)
        self.model = load(model_id, strict=True)
        self.model.llm.mtp = None  # 1.3 GB that only mlx-audio's speculative decoding reads; _decode does not use it
        mx.clear_cache()

    def transcribe(self, clip: np.ndarray, prompt: str, offset: float = 0.0, timestamps: bool = True,
                   lead_text: str = "", lead_seconds: float = 0.0) -> dict:
        """One window. Returns text, timed words (file time) and how the decode stopped: 'end', 'loop' or 'length'.

        `lead_text` is the already-known transcript of the clip's first `lead_seconds`. The answer is forced to start
        with it, so the model carries on as a verbatim transcript in the same scripts. Without it a noisy window often
        comes back as a one-line English gist.
        """
        import mlx.core as mx
        budget = int((len(clip) / SR - lead_seconds) * TOKENS_PER_SECOND) + 100
        try:
            text, segments, stopped = self._decode(clip, prompt, lead_text, budget, timestamps)
        except ValueError:  # the aligner refuses a transcript that cannot fit the audio: a failed decode
            return {"text": "", "words": [], "stopped": "length"}
        finally:
            mx.clear_cache()
        words = [{"text": w["text"], "start": round(w["start"] + offset, 2), "end": round(w["end"] + offset, 2)}
                 for w in segments or [] if w["text"].strip()]
        if loop_share(text) > 0.15:
            stopped = "loop"
        return {"text": collapse_loops(text), "words": words, "stopped": stopped}

    def _decode(self, clip, prompt, lead_text, budget, timestamps):
        """mlx-audio's own generate() with two additions: the answer starts with `lead_text`, and a loop ends the decode."""
        import mlx.core as mx
        from mlx_audio.lm.generate import generate_step
        from mlx_audio.lm.sample_utils import make_sampler
        from mlx_audio.stt.models.nemotron_transcribe.nemotron_transcribe import resolve_prompt
        from mlx_audio.stt.models.nemotron_transcribe.timestamps import align_words
        from mlx_audio.stt.utils import wired_limit
        m = self.model
        with wired_limit(m):
            prepared = m._prepare_inputs(clip, resolve_prompt("asr", prompt, None, None, m.config.audio_locator_tag),
                                         None, False, timestamps)
            tokens, embeddings = prepared[:2]
            lead = m._tokenizer.encode(lead_text, add_special_tokens=False) if lead_text else []
            if lead:
                ids = mx.array(lead)
                tokens = mx.concatenate([tokens, ids])
                embeddings = mx.concatenate([embeddings, m.llm.backbone.embeddings(ids[None])[0].astype(embeddings.dtype)])
            made, stopped = [], "length"
            for token, _ in generate_step(tokens, m, input_embeddings=embeddings, max_tokens=budget,
                                          sampler=make_sampler(0.0), prefill_step_size=512):
                if token in m.config.eos_token_id:
                    stopped = "end"
                    break
                made.append(int(token))
                if len(made) % 10 == 0 and (drop := looping_tail(made) or reread_tail(made)):
                    made, stopped = made[:-drop], "loop"
                    break
            text = m._tokenizer.decode(lead + made)
            segments = None
            if timestamps:
                states, probabilities, duration = prepared[2]
                # The answer names no speakers, so mlx-audio would fit all of it into the talk of the one speaker it
                # matches best: words landed up to a minute off (58 of 141 inside their clip; 134 of 142 with everyone's
                # talk) and with five speakers it refused good transcripts whole.
                anyone = np.array(probabilities[0].astype(mx.float32)).max(axis=1, keepdims=True)
                segments = align_words(text, m._alignment_tokenizer, m.ctc_timestamp, states, anyone, duration, m.config.pe_encoder_config,
                                       special_tokens=m._tokenizer.all_special_tokens,
                                       speaker_frame_seconds=m.config.processor_config.hop_length / m.sample_rate)
        return text, segments, stopped


class Whisper:
    """A second model family: its mistakes are not Nemotron's. Used to confirm words, never as the main text.

    HINGLISH is whisper-large-v3-turbo tuned on about 700 hours of noisy Indian Hindi. It writes Hindi in Latin script
    under the English token (asked for 'hi' it collapses), so always give it language 'en'. On the test call it agreed
    with Nemotron on 61% of words; plain Whisper large-v3 on 32%."""

    def __init__(self, model_id: str = WHISPER):
        self.model_id, self.model = model_id, None
        if model_id == HINGLISH:  # published in transformers format, which mlx-audio reads as it is
            from mlx_audio.stt import load
            self.model = load(model_id)

    def transcribe(self, clip: np.ndarray, language: str | None, offset: float = 0.0, quick: bool = False) -> dict:
        """`quick`: one attempt per half minute, no retries at higher temperatures. Enough to see whether the engine
        fits a sample, and several times faster on speech in a language it was not asked for."""
        options = dict(language=language, word_timestamps=True, condition_on_previous_text=False,
                       hallucination_silence_threshold=2.0, verbose=None, **({"temperature": 0.0} if quick else {}))
        if self.model is not None:
            segments = self.model.generate(clip, **options).segments
        else:
            import mlx_whisper
            segments = mlx_whisper.transcribe(clip, path_or_hf_repo=self.model_id, **options)["segments"]
        words = [{"text": w["word"].strip(), "start": round(float(w["start"]) + offset, 2), "end": round(float(w["end"]) + offset, 2)}
                 for s in segments for w in s.get("words", []) if w["word"].strip(" .,?!").lower() not in NOT_SPEECH]
        return {"text": collapse_loops(" ".join(w["text"] for w in words)), "words": words}


def second_opinion(model_id: str, language: str, wav: Path, windows: list[tuple[float, float]], quick: bool = False) -> list[list[dict]]:
    """The timed words a Whisper hears in each window of `wav`, from a process of its own. The Hindi-tuned model
    loads through mlx-audio and plain large-v3 through mlx-whisper, and the two in one process crash it (segfault,
    seen 16 Dec 2026); apart, neither can take the decodes of the main engine down with it."""
    done = subprocess.run([sys.executable, "-m", "mixscribe.engines", model_id, language, str(wav), json.dumps(windows), str(int(quick))],
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"second engine {model_id} stopped (exit {done.returncode}): {done.stderr.strip()[-600:]}")
    return json.loads(done.stdout.splitlines()[-1])


def language_shares(wav: Path, windows: list[tuple[float, float]]) -> dict[str, float]:
    """How likely plain Whisper finds each language ({'es': 0.97, ...}), averaged over windows of at most 30 s, from a
    process of its own."""
    done = subprocess.run([sys.executable, "-m", "mixscribe.engines", "languages", str(wav), json.dumps(windows)], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"language check stopped (exit {done.returncode}): {done.stderr.strip()[-600:]}")
    return json.loads(done.stdout.splitlines()[-1])


def _language_shares(audio: np.ndarray, windows: list[tuple[float, float]]) -> dict[str, float]:
    import mlx.core as mx
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.load_models import load_model
    model, total = load_model(WHISPER, dtype=mx.float16), {}
    for a, b in windows:
        mel = log_mel_spectrogram(audio[int(a * SR):int(b * SR)], n_mels=model.dims.n_mels, padding=N_SAMPLES)
        for code, share in model.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16))[1].items():
            total[code] = total.get(code, 0.0) + share / len(windows)
    return {code: round(share, 3) for code, share in sorted(total.items(), key=lambda x: -x[1])[:8]}


def _sravaani_decode(model, enc, frames: int, bias_at) -> tuple[list[int], list[int]]:
    """One greedy decode of a window's encoder output: SraVaani's own `_greedy_one` (pinned revision) with the token
    bias picked per encoder frame, `bias_at(frame)`, so each language run of a window keeps its own script."""
    import torch
    cfg, dev = model.config, model._anchor.device
    nd, blank, durs = cfg.num_durations, cfg.blank_id, cfg.durations
    h = torch.zeros(cfg.pred_rnn_layers, 1, cfg.pred_hidden, device=dev, dtype=model._io_dtype)
    c = torch.zeros(cfg.pred_rnn_layers, 1, cfg.pred_hidden, device=dev, dtype=model._io_dtype)
    last, toks, stamps, t = blank, [], [], 0
    tlen = torch.ones(1, dtype=torch.int32, device=dev)
    while t < frames:
        f = enc.narrow(2, t, 1)
        added, need = 0, True
        while need and added < cfg.max_symbols:
            logits, _, h2, c2 = model.decoder_joint(f, torch.tensor([[last]], dtype=torch.int32, device=dev), tlen, h, c)
            logits = logits[0, 0, 0]
            k = int((logits[:-nd].float() + bias_at(t)).argmax().item())
            skip = durs[int(logits[-nd:].argmax().item())]
            if k != blank:
                toks.append(k); stamps.append(t); h, c, last = h2, c2, k
            added += 1; t += skip; need = skip == 0
        if added == cfg.max_symbols:
            t += 1
    return toks, stamps


def sravaani_words(audio: np.ndarray, languages: dict[str, str], window: float = SRAVAANI_WINDOW, lock: bool = True,
                   blank_penalty: float = SRAVAANI_BLANK_PENALTY) -> list[dict]:
    """SraVaani's timed words for the whole recording (`languages`: name -> script code of the Indic languages allowed),
    in windows of at most SRAVAANI_WINDOW seconds cut at pauses. With several Indic languages allowed it may write one
    in the other's letters, so each window is decoded once with all of them and again with each language run (text.
    script_runs of the first decode) locked to its own script. Both decodes share one encoder pass (89% of the time).
    Runs on CPU (its fp16 export asks the Mac GPU for float64 and fails there) at about 0.05x real time (25 min in 77 s, 19 Dec)."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    from .text import script_runs
    torch.set_num_threads(max(1, (torch.get_num_threads() or 2) // 2))  # leave room for the main engine
    model = AutoModel.from_pretrained(snapshot_download(SRAVAANI, revision=SRAVAANI_REVISION), trust_remote_code=True).to("cpu").eval()
    model._ensure_loaded()
    build_logit_bias = sys.modules[type(model).__module__].build_logit_bias
    sp, step, sub = model._get_tokenizer(), model._frame_seconds(), int(getattr(model.config, "subsampling_factor", 8))
    bias = {key: torch.tensor(build_logit_bias(sp, list(key), None, blank_penalty)[0], dtype=torch.float32)
            for key in [tuple(languages)] + [(name,) for name in languages]}
    name_of = {code: name for name, code in languages.items()}
    words = []
    with torch.no_grad():
        for a, b in quiet_cuts(audio, window, window / 2):
            x = torch.as_tensor(audio[a:b], dtype=torch.float32).reshape(1, -1)
            feats, length = model.extract_features(x, torch.tensor([x.shape[1]]))
            out = model.forward(input_features=feats, feature_lengths=length.long())
            enc, frames, total = out.last_hidden_state, int(out.encoder_lengths[0]), -(-int(length[0]) // sub)
            union = bias[tuple(languages)]
            said = model._make_timestamps(sp, *_sravaani_decode(model, enc, frames, lambda t: union), step, total)["word"]
            runs = script_runs([{"text": w["word"], "start": w["start"], "end": w["end"]} for w in said]) if lock and len(languages) > 1 else []
            runs = [(int(at / step), bias[(name_of[code],)]) for at, code in runs if code in name_of]
            if runs:
                runs[0] = (0, runs[0][1])
                def bias_at(t, runs=runs):
                    return next(b for at, b in reversed(runs) if t >= at)
                said = model._make_timestamps(sp, *_sravaani_decode(model, enc, frames, bias_at), step, total)["word"]
            words += [{"text": w["word"].strip(), "start": round(a / SR + w["start"], 2), "end": round(a / SR + w["end"], 2)}
                      for w in said if w["word"].strip()]
    return words


def native_opinion(wav: Path, languages: dict[str, str]) -> list[dict]:
    """SraVaani's words for `wav` from a process of its own, as with the Whispers. `languages`: name -> script code
    of the Indic languages that may be spoken."""
    done = subprocess.run([sys.executable, "-m", "mixscribe.engines", SRAVAANI, json.dumps(languages), str(wav)], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"SraVaani stopped (exit {done.returncode}): {done.stderr.strip()[-600:]}")
    return json.loads(done.stdout.splitlines()[-1])


if __name__ == "__main__":  # python -m mixscribe.engines <model> <language> <wav> <[[start, end], ...]> <quick: 0 or 1>
    from .audio import load
    from .child import stop_with_parent
    stop_with_parent()
    if sys.argv[1] == SRAVAANI:  # python -m mixscribe.engines ARTPARK-IISc/SraVaani-1.5 <{name: script}> <wav>
        print(json.dumps(sravaani_words(load(Path(sys.argv[3])), json.loads(sys.argv[2])), ensure_ascii=False))
        sys.exit()
    import mlx.core as mx
    mx.set_cache_limit(WITNESS_CACHE_BYTES)
    mx.random.seed(WITNESS_SEED)
    if sys.argv[1] == "languages":  # python -m mixscribe.engines languages <wav> <[[start, end], ...]>
        print(json.dumps(_language_shares(load(Path(sys.argv[2])), json.loads(sys.argv[3]))))
        sys.exit()
    engine, sound = Whisper(sys.argv[1]), load(Path(sys.argv[3]))
    print(json.dumps([engine.transcribe(sound[int(a * SR):int(b * SR)], sys.argv[2], offset=a, quick=sys.argv[5] == "1")["words"]
                      for a, b in json.loads(sys.argv[4])], ensure_ascii=False))
