"""How a speaker sounds (happy, angry, sad ...), a guess from the voice alone. It runs on the finished turns in a process of
its own, in Bodhan's environment."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# WavLM large trained on the acted-out and podcast speech of the Odyssey 2024 emotion challenge (MIT licence, 1.3 GB)
MODEL = "3loi/SER-Odyssey-Baseline-WavLM-Categorical"
REVISION = "50632bbc8b89cbaa45077f1404601d9776cfe387"
NAMES = ["angry", "sad", "happy", "surprised", "afraid", "disgusted", "contemptuous", "neutral"]
MEAN, STD = -8.278621631819787e-05, 0.08485510250851999  # of its training audio, from its config
WAVLM_LARGE = {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16, "intermediate_size": 4096,
               "feat_extract_norm": "layer", "do_stable_layer_norm": True}
# A turn is marked only when its likeliest feeling is over this. On real Hindi and Telugu calls (DiarBench tuning) that marks
# 64% of the turns with a laugh as happy and 8% of the others; the other feelings could only be tested on acted clips.
SURE = 0.6
SHORTEST, LONGEST = 1.5, 12.0  # seconds: less voice than this says little; more than this is judged in pieces
NOT_SHOWN = {"neutral"}


def pieces(turns: list[dict]) -> list[list[float]]:
    """[start, end] of the stretches of voice to judge: each turn, cut at a word border when it is long."""
    out = []
    for turn in turns:
        start = end = turn["start"]
        for word in turn["words"]:
            if word["end"] - start > LONGEST and end - start >= SHORTEST:
                out.append([start, end])
                start = word["start"]
            end = word["end"]
        if end - start >= SHORTEST:
            out.append([start, end])
    return out


def feeling(kept: list[dict], start: float, end: float) -> str | None:
    """The feeling to show for a turn: the likeliest one over its stretches, when it is likely enough and not neutral."""
    inside = [(min(k["end"], end) - max(k["start"], start), k["likely"]) for k in kept if k["start"] < end and k["end"] > start]
    if not inside:
        return None
    share = {name: sum(length * likely[name] for length, likely in inside) / sum(length for length, _ in inside) for name in inside[0][1]}
    top = max(share, key=share.get)
    return top if top not in NOT_SHOWN and share[top] >= SURE else None


def judged(wav: Path, stretches: list[list[float]], out: Path) -> list[dict]:
    """How likely each feeling is in each stretch: {'start', 'end', 'likely': {feeling: share}}. Kept in `out` for the
    same stretches."""
    if out.exists():
        kept = json.loads(out.read_text())
        if [[k["start"], k["end"]] for k in kept] == stretches:
            return kept
    if not stretches:
        return []
    from .bodhan import python
    asked, part = out.with_suffix(".asked.json"), out.with_suffix(".part.json")
    asked.write_text(json.dumps(stretches))
    part.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
    done = subprocess.run([str(python()), "-m", "mixscribe.feelings", str(wav), str(asked), str(part)], capture_output=True, text=True, env=env)
    asked.unlink()
    if done.returncode or not part.exists():
        raise RuntimeError(f"it stopped (exit {done.returncode}): {done.stderr.strip()[-400:]}")
    part.replace(out)
    return json.loads(out.read_text())


def likelihoods(audio: np.ndarray, stretches: list[list[float]]) -> list[dict]:
    """The model on each stretch. Its own code is not run: WavLM comes from transformers, and the small part on top
    (attention-weighted mean and spread of the frames, then two linear layers) is written out here."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import WavLMConfig, WavLMModel

    from .audio import SR
    saved = load_file(hf_hub_download(MODEL, "model.safetensors", revision=REVISION))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    wavlm = WavLMModel(WavLMConfig(**WAVLM_LARGE))
    renamed = {k.removeprefix("ssl_model.").replace("conv.weight_g", "conv.parametrizations.weight.original0")
               .replace("conv.weight_v", "conv.parametrizations.weight.original1"): v for k, v in saved.items() if k.startswith("ssl_model.")}
    wavlm.load_state_dict(renamed)
    wavlm = wavlm.eval().to(device)
    top = {k: v.to(device) for k, v in saved.items() if not k.startswith("ssl_model.")}
    linear = torch.nn.functional.linear
    out = []
    with torch.inference_mode():
        for start, end in stretches:
            heard = audio[int(start * SR):int(end * SR)]
            if len(heard) < SR // 2:  # a last word stamped past the end of the recording: nothing there to judge
                out.append({"start": start, "end": end, "likely": {name: float(name == "neutral") for name in NAMES}})
                continue
            voice = torch.from_numpy((heard - MEAN) / (STD + 1e-6)).float().to(device)
            frames = wavlm(voice[None]).last_hidden_state[0]
            weight = (torch.tanh(linear(frames, top["pool_model.sap_linear.weight"], top["pool_model.sap_linear.bias"]))
                      @ top["pool_model.attention"]).softmax(0)
            mean = (frames * weight).sum(0)
            spread = ((frames ** 2 * weight).sum(0) - mean ** 2).clamp(min=1e-5).sqrt()
            hidden = linear(torch.cat([mean, spread]), top["ser_model.fc.0.0.weight"], top["ser_model.fc.0.0.bias"])
            hidden = torch.nn.functional.layer_norm(hidden, hidden.shape, top["ser_model.fc.0.1.weight"], top["ser_model.fc.0.1.bias"]).relu()
            shares = linear(hidden, top["ser_model.out.0.weight"], top["ser_model.out.0.bias"]).softmax(0).cpu().tolist()
            out.append({"start": start, "end": end, "likely": {name: round(share, 3) for name, share in zip(NAMES, shares)}})
    return out


if __name__ == "__main__":  # python -m mixscribe.feelings <wav> <stretches.json> <out.json>, in Bodhan's environment
    from .audio import load
    from .child import stop_with_parent
    stop_with_parent()
    Path(sys.argv[3]).write_text(json.dumps(likelihoods(load(Path(sys.argv[1])), json.loads(Path(sys.argv[2]).read_text()))))
