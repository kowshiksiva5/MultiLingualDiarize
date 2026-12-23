"""Sounds that are not words (laughing, coughing, a phone, a door, music): BEATs trained on AudioSet's strong labels, from
PretrainedSED (MIT, code and weights). It runs on the whole recording in a process of its own, in Bodhan's environment,
which has the torchaudio it needs."""
import json
import os
import subprocess
import sys
import urllib.request
from hashlib import sha256
from pathlib import Path

import numpy as np

CODE_REPO = "https://github.com/fschmid56/PretrainedSED"
CODE_REVISION = "1aa47e482f7e89904cba2338999345025d8b4e36"  # its Python code runs: pinned to the revision read on 22 Dec 2026
FOLDER = Path.home() / ".cache" / "mixscribe-ext" / "beats"
WEIGHTS = "https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/BEATs_strong_1.pt"
WEIGHTS_SHA256 = "db13a79ae90a0cfd0f9911a6a1d8cdb89324322bee642dcfe32de022123b8b54"
PIECE = 10.0  # seconds: the length it was trained on
FRAMES = 250  # answers per piece, one every 40 ms
CLASSES = 447
SMOOTH = 9  # frames of the median filter that removes flicker
SHORTEST = 0.12  # seconds: a sound shorter than this is dropped
GAP, SCENE_GAP = 0.6, 15.0  # seconds a person's sound, or one of the surroundings, may stop for and still be the same one
# How sure it must be. On a 25-minute test file with 156 known sounds, half of them under speech (22 Dec 2026): 0.5 found
# 36 of 156, 0.3 66, 0.2 84, 0.15 96, with 17% of what it reported at 0.15 not the sound that was there; on 25 minutes of
# plain speech it reported nothing even at 0.1. On 43 real calls (5.55 h) people had marked laughing in 395 passages: at 0.15
# it found a laugh in 290 of them, and 200 of the 282 laughs it reported fell inside one (44 would by chance).
LIKELY = 0.15
NOTHING = 1e-4  # a loudest sample under this (80 dB below full scale, after quiet recordings are lifted) is silence

PERSON = {"laughs", "cries", "baby cries", "coughs", "clears throat", "sneezes", "sniffs", "sighs", "gasps", "yawns", "shouts", "whispers"}
# What the transcript calls a sound -> the AudioSet classes that count as it. Speech, breathing, hum and room noise are left out.
NAMES = {
    "laughs": ["Laughter", "Baby laughter", "Belly laugh", "Chuckle, chortle", "Giggle", "Snicker"],
    "cries": ["Crying, sobbing", "Whimper", "Wail, moan"],
    "baby cries": ["Baby cry, infant cry"],
    "coughs": ["Cough"],
    "clears throat": ["Throat clearing"],
    "sneezes": ["Sneeze"],
    "sniffs": ["Sniff"],
    "sighs": ["Sigh"],
    "gasps": ["Gasp"],
    "yawns": ["Yawn"],
    "shouts": ["Shout", "Yell", "Screaming", "Children shouting", "Battle cry"],
    "whispers": ["Whispering"],
    "sings": ["Singing", "Male singing", "Female singing", "Child singing", "Choir", "Humming", "Chant"],
    "whistles": ["Whistling"],
    "applause": ["Applause", "Clapping"],
    "cheering": ["Cheering"],
    "music": ["Music"],
    "phone": ["Telephone", "Telephone bell ringing", "Ringtone", "Cellphone buzz, vibrating alert"],
    "doorbell": ["Doorbell", "Ding-dong"],
    "knocking": ["Knock"],
    "door": ["Door", "Slam", "Sliding door", "Cupboard open or close", "Drawer open or close"],
    "typing": ["Typing", "Computer keyboard", "Typewriter"],
    "beeping": ["Beep, bleep", "Alarm", "Alarm clock", "Smoke detector, smoke alarm", "Buzzer", "Reversing beeps", "Fire alarm"],
    "siren": ["Siren", "Ambulance (siren)", "Police car (siren)", "Civil defense siren", "Fire engine, fire truck (siren)"],
    "car horn": ["Vehicle horn, car horn, honking, toot", "Air horn, truck horn"],
    "vehicle": ["Vehicle", "Car", "Motorcycle", "Truck", "Bus", "Car passing by", "Traffic noise, roadway noise", "Train"],
    "dog": ["Dog", "Bark", "Bow-wow", "Yip", "Howl"],
    "cat": ["Cat", "Meow"],
    "birds": ["Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet", "Crow", "Caw"],
    "water": ["Water tap, faucet", "Sink (filling or washing)", "Pour", "Toilet flush", "Splash, splatter"],
    "rain": ["Rain", "Rain on surface", "Thunder", "Thunderstorm"],
    "dishes": ["Dishes, pots, and pans", "Cutlery, silverware", "Glass chink, clink"],
    "glass breaks": ["Glass shatter", "Smash, crash", "Crockery breaking and smashing"],
    "footsteps": ["Walk, footsteps"],
    "vacuum cleaner": ["Vacuum cleaner"],
    "bang": ["Gunshot, gunfire", "Explosion", "Fireworks", "Firecracker", "Bang"],
}


def spans(likely: np.ndarray, step: float, threshold: float = LIKELY, gap: float = GAP) -> list[tuple[float, float, float]]:
    """(start, end, highest likelihood) of each stretch of a frame-by-frame likelihood that stays over `threshold`."""
    half = SMOOTH // 2
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(likely, half, mode="edge"), SMOOTH), axis=1)
    over = np.flatnonzero(np.diff(np.pad((smooth >= threshold).astype(np.int8), 1)))
    out = []
    for a, b in zip(over[::2], over[1::2]):
        if out and (a - out[-1][1]) * step < gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(round(a * step, 2), round(b * step, 2), round(float(likely[a:b].max()), 2)) for a, b in out if (b - a) * step >= SHORTEST]


def code_dir() -> Path:
    """The model's code at its pinned revision and its weights, fetched on first use (364 MB)."""
    repo, weights = FOLDER / "repo", FOLDER / "BEATs_strong_1.pt"
    if not (repo / ".git").exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", CODE_REPO, str(repo)], check=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != CODE_REVISION:
        subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin", CODE_REVISION], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", CODE_REVISION], check=True)
    if not weights.exists():
        part = weights.with_suffix(".part")
        urllib.request.urlretrieve(WEIGHTS, part)
        if sha256(part.read_bytes()).hexdigest() != WEIGHTS_SHA256:
            part.unlink()
            raise RuntimeError("the sound model's download is damaged")
        part.rename(weights)
    return repo


def likelihoods(audio: np.ndarray, batch: int = 8) -> np.ndarray:
    """[frames, classes]: how likely each AudioSet class is, every 40 ms."""
    import torch

    from .audio import SR
    repo = code_dir()
    sys.path.insert(0, str(repo))
    from models.beats.BEATs import BEATs, BEATsConfig
    saved = torch.load(FOLDER / "BEATs_strong_1.pt", map_location="cpu", weights_only=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, head = BEATs(BEATsConfig()), torch.nn.Linear(768, CLASSES)
    model.load_state_dict({k.removeprefix("model.model."): v for k, v in saved.items() if k.startswith("model.model.")})
    head.load_state_dict({k: saved[f"strong_head.{k}"] for k in ("weight", "bias")})
    model, head = model.eval().to(device), head.eval().to(device)
    size = int(PIECE * SR)
    pieces = np.pad(audio, (0, -len(audio) % size)).reshape(-1, size)
    out = []
    with torch.no_grad():
        for i in range(0, len(pieces), batch):
            mel = model.preprocess(torch.from_numpy(pieces[i:i + batch].copy())).unsqueeze(1).to(device)
            found = model.extract_features(mel, do_preprocess=False)[0].transpose(1, 2).cpu()  # Metal has no uneven adaptive pooling
            found = torch.nn.functional.adaptive_avg_pool1d(found, FRAMES).transpose(1, 2)
            out.append(torch.sigmoid(head(found.to(device))).cpu().numpy())
    return np.concatenate(out).reshape(-1, CLASSES)[:int(np.ceil(len(audio) / SR * FRAMES / PIECE))]


def muted(likely: np.ndarray, audio: np.ndarray) -> np.ndarray:
    """No sound where the recording holds none: the model calls digital silence music."""
    from .audio import SR
    step = int(PIECE / FRAMES * SR)
    level = np.abs(np.pad(audio, (0, max(0, len(likely) * step - len(audio))))[:len(likely) * step]).reshape(-1, step).max(1)
    return np.where(level[:, None] < NOTHING, 0.0, likely)


def named(likely: np.ndarray, classes: list[str], threshold: float = LIKELY) -> list[dict]:
    """The sounds of NAMES found in `likely`, in order: {'start', 'end', 'sound', 'likely'}."""
    at = {name: i for i, name in enumerate(classes)}
    return sorted(({"start": a, "end": b, "sound": sound, "likely": top} for sound, kinds in NAMES.items()
                   for a, b, top in spans(likely[:, [at[k] for k in kinds]].max(1), PIECE / FRAMES, threshold, GAP if sound in PERSON else SCENE_GAP)), key=lambda s: s["start"])


def heard(wav: Path, out: Path) -> list[dict]:
    """The sounds in `wav`, written to `out` too."""
    from .bodhan import python
    part = out.with_suffix(".part.json")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
    done = subprocess.run([str(python()), "-m", "mixscribe.sounds", str(wav), str(part)], capture_output=True, text=True, env=env)
    if done.returncode:
        raise RuntimeError(f"it stopped (exit {done.returncode}): {done.stderr.strip()[-400:]}")
    part.replace(out)
    return json.loads(out.read_text())


if __name__ == "__main__":  # python -m mixscribe.sounds <wav> <out.json> [likelihoods.npy], in Bodhan's environment
    from .audio import load
    from .child import stop_with_parent
    stop_with_parent()
    audio = load(Path(sys.argv[1]))
    found = muted(likelihoods(audio), audio)
    if len(sys.argv) > 3:
        np.save(sys.argv[3], found.astype(np.float16))
    from data_util.audioset_classes import as_strong_train_classes  # on the path since likelihoods() ran
    Path(sys.argv[2]).write_text(json.dumps(named(found, as_strong_train_classes)))
