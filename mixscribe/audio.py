"""Audio in: any container ffmpeg reads -> 16 kHz mono WAV variants at a standard level, plus a level report."""
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
# highpass removes rumble under the voice band; dynaudnorm evens out near and far speakers without pumping.
FILTERS = {"raw": None, "hp": "highpass=f=110,dynaudnorm=f=250:g=15:p=0.9"}
SWITCH_SLACK = 0.6  # seconds around a change of language in which its quietest moment is looked for
SPEECH_LEVEL_DB = -20.0  # where the loud end of the talk is put: 95th percentile of 25 ms frames, dBFS
MAX_GAIN_DB = 45.0  # anything that needs more is noise, not quiet speech
# Speech this close to the noise floor gets a denoised copy (denoise.py) for SraVaani and the third decode. The noisy
# tuning file sits at 17.7 dB, the clean one at 76.2; DiarBench tuning recordings 12.6-62.8 (median 28.6, 5 of 43 under
# 20). On clean audio the copy cost words (tuning file, SraVaani on it: WER 23.6 -> 25.3), so it stays off there.
NOISY_DB = 20.0


def decode(src: Path, audio_filter: str | None = None) -> np.ndarray:
    """Any container ffmpeg reads -> mono float samples at SR."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-ac", "1"] + (["-af", audio_filter] if audio_filter else [])
    try:
        done = subprocess.run(cmd + ["-ar", str(SR), "-f", "f32le", "-"], check=True, capture_output=True)
    except FileNotFoundError:
        raise SystemExit("ffmpeg is not installed: brew install ffmpeg") from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"ffmpeg could not read {src.name}: {error.stderr.decode(errors='replace').strip()[-300:]}") from None
    return np.frombuffer(done.stdout, dtype=np.float32)


def frame_db(audio: np.ndarray) -> np.ndarray:
    frames = audio[: len(audio) // 400 * 400].reshape(-1, 400)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)


def quiet_cuts(audio: np.ndarray, longest: float, reach: float) -> list[tuple[int, int]]:
    """(first sample, one past the last) of windows no longer than `longest` seconds, each ending at the quietest
    frame of its last `reach` seconds, so a word is rarely cut in two."""
    db = frame_db(audio)
    hop = len(audio) / max(len(db), 1)
    cuts, start = [], 0
    while len(audio) - start > longest * SR:
        lo, hi = int((start + (longest - reach) * SR) / hop), int((start + longest * SR) / hop)
        cut = int((lo + int(np.argmin(db[lo:hi]))) * hop)
        cuts.append((start, cut))
        start = cut
    cuts.append((start, len(audio)))
    return cuts


def language_cuts(audio: np.ndarray, runs: list[tuple[float, str]], longest: float, reach: float) -> list[tuple[int, int, str | None]]:
    """Windows as quiet_cuts makes them that never hold two languages: (first sample, one past the last, language).
    `runs`: [(from second, language)] as text.script_runs gives them. A switch sits at the quietest frame within
    SWITCH_SLACK of its time; a run shorter than a second goes with the one after it, the last with the one before. With one run or none the windows
    are those of quiet_cuts and the language is None (not known)."""
    db, edges = frame_db(audio), [(0, runs[0][1] if len(runs) > 1 else None)]
    hop = len(audio) / max(len(db), 1)
    for at, language in runs[1:]:
        lo, hi = int(max(at - SWITCH_SLACK, 0) * SR / hop), int((at + SWITCH_SLACK) * SR / hop)
        if lo >= len(db):
            break
        cut = int((lo + int(np.argmin(db[lo:hi]))) * hop)
        if cut - edges[-1][0] < SR:
            edges[-1] = (edges[-1][0], language)
        else:
            edges.append((cut, language))
    if len(edges) > 1 and len(audio) - edges[-1][0] < SR:
        edges.pop()
    return [(start + a, start + b, language) for (start, language), (end, _) in zip(edges, edges[1:] + [(len(audio), None)])
            for a, b in quiet_cuts(audio[start:end], longest, reach)]


def prepare(src: Path, workdir: Path, variants: list[str]) -> dict[str, Path]:
    """Write the requested variants ('raw', 'hp') as 16-bit WAV and return name -> path.

    Every variant gets the one gain that puts the loud end of the talk at SPEECH_LEVEL_DB (kept in gain_db.txt). A phone
    left on a meeting table records speech 30-40 dB under full scale; the second engine and the speaker model read
    absolute level and lose speech that quiet, and dynaudnorm alone lifts it by 20 dB at most."""
    workdir.mkdir(parents=True, exist_ok=True)
    out = {name: workdir / f"{name}.wav" for name in variants}
    if all(path.exists() for path in out.values()):
        return out
    plain = decode(src)
    gain_db = float(np.clip(SPEECH_LEVEL_DB - np.percentile(frame_db(plain), 95), -MAX_GAIN_DB, MAX_GAIN_DB)) if len(plain) >= 400 else 0.0
    (workdir / "gain_db.txt").write_text(f"{gain_db:.1f}")
    for name, path in out.items():
        audio = decode(src, f"volume={gain_db:.1f}dB,{FILTERS[name]}") if FILTERS[name] else plain * 10 ** (gain_db / 20)
        sf.write(str(path), np.clip(audio, -1.0, 1.0), SR, subtype="PCM_16")
    return out


def load(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    assert sr == SR and audio.ndim == 1, f"{path}: expected 16 kHz mono, got {sr} Hz {audio.shape}"
    return audio


def level_report(audio: np.ndarray) -> dict:
    """Loudness of 25 ms frames in dBFS, after the gain. speech_minus_floor under ~15 dB means a noisy room."""
    db = frame_db(audio)
    floor, median, speech = (float(np.percentile(db, p)) for p in (10, 50, 95))
    return {"seconds": round(len(audio) / SR, 1), "floor_db": round(floor, 1), "median_db": round(median, 1),
            "speech_db": round(speech, 1), "speech_minus_floor_db": round(speech - floor, 1),
            "clipped_share": round(float((np.abs(audio) > 0.99).mean()), 5)}
