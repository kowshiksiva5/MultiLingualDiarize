import math
import re
import unicodedata
import wave
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from math import isclose
from pathlib import Path

import numpy as np

RATE = 16000
INDIC = "ARTPARK-IISc/SraVaani-1.5"
INDIC_REV = "5b421b22c0476987a216619b3705981d294826ad"


def write_clip(path: Path, audio: np.ndarray):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        w.writeframes(np.clip(audio * 32768, -32768, 32767).astype("<i2").tobytes())


@dataclass
class Candidate:
    text: str
    words: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


class Indic:
    name = "SraVaani 1.5"

    def __init__(self):
        from transformers import AutoModel
        # Only run the model's custom Python from this specific revision.
        self.model = AutoModel.from_pretrained(
            INDIC, revision=INDIC_REV, code_revision=INDIC_REV, trust_remote_code=True
        ).to("cpu").eval()

    def recognize(self, audio, scratch):
        import torch
        path = Path(scratch) / "input.wav"
        write_clip(path, audio)
        with torch.inference_mode():
            hypothesis = self.model.transcribe(
                [str(path)], languages=["telugu", "hindi"], allow_latin=True,
                timestamps=True, return_hypotheses=True
            )[0]
        timings = getattr(hypothesis, "timestamp", {}) or {}
        words = [{"text": w["word"], "start": w["start"], "end": w["end"]}
                 for w in timings.get("word", [])]
        return Candidate(hypothesis.text.strip(), words)


@dataclass(frozen=True, order=True)
class Turn:
    start: float
    end: float
    speaker: str


def overlaps(turns):
    """Intervals containing at least two distinct active speaker labels."""
    events = []
    for t in turns:
        events += [(t.start, 1, t.speaker), (t.end, -1, t.speaker)]
    active, intervals, prev = defaultdict(int), [], 0.0
    for time, step, label in sorted(events):
        if len(active) > 1 and time > prev:
            intervals.append((prev, time))
        active[label] += step
        if not active[label]:
            del active[label]
        prev = time
    return intervals


class Timeline:
    def __init__(self, exclusive, original):
        self.turns = sorted(exclusive)
        self.ends = [t.end for t in self.turns]
        self.overlap = overlaps(original)
        self.overlap_ends = [b for _, b in self.overlap]

    def window_flags(self, start, end):
        flags = set()
        i = bisect_right(self.ends, start)
        labels = set()
        while i < len(self.turns) and self.turns[i].start < end:
            labels.add(self.turns[i].speaker)
            i += 1
        if len(labels) > 1:
            flags.add("speaker change")
        if not labels:
            flags.add("uncertain speaker")
        j = bisect_right(self.overlap_ends, start)
        if j < len(self.overlap) and self.overlap[j][0] < end:
            flags.add("overlapping speech")
        return flags

    def assign(self, start, end):
        scores = defaultdict(float)
        end = max(start + .001, end)
        i = bisect_right(self.ends, start)
        while i < len(self.turns) and self.turns[i].start < end:
            t = self.turns[i]
            scores[t.speaker] += min(t.end, end) - max(t.start, start)
            i += 1
        j = bisect_right(self.overlap_ends, start)
        flags = []
        if j < len(self.overlap) and self.overlap[j][0] < end:
            flags.append("overlapping speech")
        if len(scores) > 1:
            flags.append("speaker boundary")
            first, second = sorted(scores.values(), reverse=True)[:2]
            if isclose(first, second, abs_tol=1e-6):
                return "Unknown", flags + ["uncertain speaker"]
        if not scores or max(scores.values()) < .5 * (end - start):
            return "Unknown", flags + ["uncertain speaker"]
        return max(scores, key=scores.get), flags


def normalize(text):
    # Keep combining marks, essential in both Indic scripts.
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(ch if unicodedata.category(ch)[0] in "LMN" else " "
                           for ch in text).split())


def script_runs(text):
    """Approximate language switches by the sequence of writing systems."""
    runs = []
    for ch in text:
        if ch.isalpha():
            script = unicodedata.name(ch, "UNKNOWN").split()[0]
            if not runs or runs[-1] != script:
                runs.append(script)
    return tuple(runs)


def number_tokens(text):
    # WER folds punctuation. Review must still distinguish 1.5 from 1 5,
    # times from decimals, and positive from negative values.
    return tuple(re.findall(r"[+−-]?\d+(?:[.,:/٫٬-]\d+)*%?", text))


def clock_words(candidate, start, end):
    """Return absolute seconds or explicitly fall back to a window timestamp."""
    out = []
    for w in candidate.words:
        try:
            a, b = float(w["start"]), float(w["end"])
            token = w["text"].strip()
        except (TypeError, AttributeError, ValueError, KeyError):
            return []
        if not token:
            continue
        if not (math.isfinite(a) and math.isfinite(b) and a < b and b > 0 and a < end - start):
            return []
        a, b = max(start, round(start + a, 4)), min(end, round(start + b, 4))
        if b <= a or (out and (a < out[-1]["start"] or b < out[-1]["end"])):
            return []
        word = {"text": token, "start": a, "end": b}
        if "probability" in w:
            word["probability"] = round(float(w["probability"]), 4)
        out.append(word)
    return out


def _timed_groups(text, words):
    """Map timing tokens to original characters, preserving spelling and punctuation."""
    cursor = 0
    offsets = []
    for w in words:
        pos = text.find(w["text"], cursor)
        if pos < 0 or normalize(text[cursor:pos]):
            return None
        offsets.append(pos)
        cursor = pos + len(w["text"])
    if not words or normalize(text[cursor:]):
        return None
    offsets[0] = 0
    offsets.append(len(text))
    return offsets


def captions(text, words, start, end, timeline, flags):
    if not text:
        return []
    offsets = _timed_groups(text, words)
    if offsets is None:
        flags.add("window timing only")
        label = None
        if timeline is not None:
            label, reasons = timeline.assign(start, end)
            flags.update(reasons)
            if reasons:
                label = "Unknown"
        return [dict(start=start, end=end, speaker=label, text=text)]

    cues = []
    first = 0
    for i, w in enumerate(words):
        speaker = None
        if timeline is not None:
            speaker, reasons = timeline.assign(w["start"], w["end"])
            flags.update(reasons)
        w["speaker"] = speaker
        if i and (speaker != words[i-1]["speaker"]
                  or w["start"] - words[i-1]["end"] > 1.0
                  or w["end"] - words[first]["start"] > 7.0):
            first = i
        if first == i:
            cues.append(dict(start=w["start"], end=w["end"], speaker=speaker, text=""))
        cues[-1]["end"] = max(cues[-1]["end"], w["end"])
        cues[-1]["text"] = text[offsets[first]:offsets[i+1]].strip()
    return cues


def reconcile(candidates, start, end, timeline=None):
    """Review disagreements against the recording. Model order defines the default."""
    flags = set()
    if timeline is not None:
        flags.update(timeline.window_flags(start, end))
    aligned = {}
    sequences = set()
    for name, item in candidates.items():
        flags.update(item.flags)
        if re.search(r"(.{2,28}?)\1{3,}", item.text):
            flags.add("repeating text")
        sequence = script_runs(item.text)
        sequences.add(sequence)
        if set(sequence) - {"LATIN", "TELUGU", "DEVANAGARI"}:
            flags.add("unexpected script")
        aligned[name] = asdict(item)
        aligned[name]["words"] = clock_words(item, start, end)
    if len({normalize(v.text) for v in candidates.values()}) > 1:
        flags.add("models disagree")
    if len(sequences) > 1:
        flags.add("check language switches")
    if len({number_tokens(v.text) for v in candidates.values()}) > 1:
        flags.update({"models disagree", "check numbers"})
    default = next(iter(candidates))
    primary = next((k for k, v in candidates.items() if v.text), default)
    if primary != default:
        flags.add("primary empty")
    if not candidates[primary].text:
        flags.add("no transcript")
    result = aligned[primary]
    cues = captions(result["text"], result["words"], start, end, timeline, flags)
    return dict(start=start, end=end, primary=primary, candidates=aligned,
                flags=sorted(flags), cues=cues)