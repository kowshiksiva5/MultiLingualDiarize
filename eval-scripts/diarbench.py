"""Sarvam's Indic DiarBench (CC-BY-4.0) as a real-speech test: references, a recording-disjoint tuning/held-out split,
a pre-screen of each recording, the transliteration null test, and audio export. Parquet and audio stay out of git.

Usage: diarbench.py split | prescreen | null | export <tune|heldout> [language ...]
Importable: samples(language), reference(sample), MANIFEST."""
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strict import PAREN, normalized, text_rate  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "eval-data" / "diarbench"
MANIFEST = DATA / "manifest.json"
LANGUAGES = ("Telugu", "Hindi")
SEED = 20261218
TUNE_SHARE = 1 / 3
# How overlapping talk is ordered in the one-stream reference, fixed before any engine runs (council final edit 3).
OVERLAP_RULE = "time-ordered: segments sorted by start time, then end time, then speaker, and joined"


def samples(language: str, audio: bool = False) -> list[dict]:
    columns = ["sample_id", "recording_id", "dataset_type", "duration_seconds", "num_speakers", "annotated_transcript"]
    table = pq.read_table(DATA / language / "test-00000-of-00001.parquet", columns=columns + (["audio"] if audio else []))
    return table.to_pylist()


def segments(sample: dict) -> list[dict]:
    return sorted(sample["annotated_transcript"], key=lambda s: (s["start_time"], s["end_time"], s["speaker_id"]))


def reference(sample: dict, native: bool = False) -> str:
    """The whole recording as one stream under OVERLAP_RULE. native=True keeps the native-script half of each
    "native(english)" token instead of the English one (only the null test wants that)."""
    text = " ".join(s["transcript"] for s in segments(sample))
    return PAREN.sub(lambda m: f" {m.group(1)} ", text) if native else text


def overlap_share(sample: dict) -> float:
    """Share of talk time during which two or more people speak."""
    edges = sorted([(s["start_time"], 1) for s in sample["annotated_transcript"]] + [(s["end_time"], -1) for s in sample["annotated_transcript"]])
    talk = both = 0.0
    live, last = 0, None
    for t, step in edges:
        if last is not None and live:
            talk += t - last
            both += (t - last) if live >= 2 else 0.0
        live, last = live + step, t
    return both / talk if talk else 0.0


def latin_share(text: str) -> float:
    words = normalized(text).split()
    return sum(bool(re.fullmatch(r"[a-z0-9']+", w)) for w in words) / max(len(words), 1)


def split() -> dict:
    """Recording-disjoint (speaker ids are local to a recording, so recordings are the only safe unit), stratified by
    near field / far field / in the wild, a third of each stratum's recordings for tuning."""
    out = {"seed": SEED, "tune_share": round(TUNE_SHARE, 3), "overlap_rule": OVERLAP_RULE, "languages": {}}
    for language in LANGUAGES:
        rows = samples(language, audio=True)
        by_recording = defaultdict(list)
        for row in rows:
            by_recording[(row["dataset_type"], row["recording_id"])].append(row)
        strata = defaultdict(list)
        for kind, recording in sorted(by_recording):
            strata[kind].append(recording)
        sets = {"tune": [], "heldout": []}
        for kind, recordings in sorted(strata.items()):
            random.Random(f"{SEED}:{language}:{kind}").shuffle(recordings)
            cut = round(len(recordings) * TUNE_SHARE)
            for n, recording in enumerate(recordings):
                for row in by_recording[kind, recording]:
                    sets["tune" if n < cut else "heldout"].append({
                        "sample_id": row["sample_id"], "recording_id": recording, "type": kind,
                        "seconds": row["duration_seconds"], "speakers": row["num_speakers"],
                        "audio_sha256": hashlib.sha256(row["audio"]["bytes"]).hexdigest()})
        out["languages"][language] = {name: sorted(items, key=lambda x: x["sample_id"]) for name, items in sets.items()}
    MANIFEST.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def prescreen() -> list[dict]:
    where = {item["sample_id"]: name for language in manifest()["languages"].values() for name, items in language.items() for item in items}
    rows = []
    for language in LANGUAGES:
        for sample in samples(language):
            text = reference(sample)
            rows.append({"sample_id": sample["sample_id"], "set": where.get(sample["sample_id"]), "type": sample["dataset_type"],
                         "minutes": round(sample["duration_seconds"] / 60, 1), "latin": round(latin_share(text), 3),
                         "overlap": round(overlap_share(sample), 3), "words": len(normalized(text).split())})
    return rows


def null_test() -> dict:
    """Same speech, English words written in the native script vs in Roman letters, scored on the roman tier: what
    a perfect transcript loses only to how English is spelled. No gain smaller than this is claimed (council edit 2)."""
    out = {}
    for language in LANGUAGES:
        errors = size = 0
        for sample in samples(language):
            r = text_rate(reference(sample), reference(sample, native=True))["roman"]
            errors, size = errors + r["letter_edits"], size + r["letters"]
        out[language] = round(100 * errors / size, 2)
    return out


def export(which: str, languages=LANGUAGES) -> list[Path]:
    keep = {item["sample_id"] for language in languages for item in manifest()["languages"][language][which]}
    folder = DATA / "audio"
    folder.mkdir(exist_ok=True)
    written = []
    for language in languages:
        for row in samples(language, audio=True):
            if row["sample_id"] in keep:
                path = folder / f"{row['sample_id']}.wav"
                if not path.exists():
                    path.write_bytes(row["audio"]["bytes"])
                written.append(path)
    return written


def selfcheck() -> None:
    fake = {"annotated_transcript": [{"speaker_id": "B", "transcript": "రెండు", "start_time": 1.0, "end_time": 3.0},
                                     {"speaker_id": "A", "transcript": "ఇది డిబేటబుల్(debatable)", "start_time": 0.0, "end_time": 2.0}]}
    assert reference(fake) == "ఇది డిబేటబుల్(debatable) రెండు"
    assert normalized(reference(fake)) == "ఇది debatable రెండు" and normalized(reference(fake, native=True)) == "ఇది డిబేటబుల్ రెండు"
    assert abs(overlap_share(fake) - 1 / 3) < 1e-9  # 0-3 s of talk, 1-2 s with both
    assert latin_share("ఇది debatable 2") == 2 / 3
    print("diarbench ok")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    if command == "selfcheck":
        selfcheck()
    elif command == "split":
        result = split()
        for language, sets in result["languages"].items():
            for name, items in sets.items():
                print(f"{language:7s} {name:8s} samples {len(items):3d}  recordings {len({i['recording_id'] for i in items}):3d}  "
                      f"hours {sum(i['seconds'] for i in items) / 3600:5.2f}  by type {dict(sorted({t: sum(i['type'] == t for i in items) for t in {i['type'] for i in items}}.items()))}")
    elif command == "prescreen":
        print(json.dumps(prescreen(), ensure_ascii=False))
    elif command == "null":
        print(json.dumps(null_test()))
    elif command == "export":
        print(len(export(sys.argv[2], tuple(sys.argv[3:]) or LANGUAGES)), "files")
    else:
        sys.exit(__doc__)
