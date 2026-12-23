"""Decodes -> one timeline -> consensus. No single decode is trusted: a word counts when another decode heard it too."""
import bisect
import collections
import difflib
import json
import re
from pathlib import Path

import numpy as np

from .audio import SR
from .text import english_for, loop_share, norm, script_of, script_runs, skeleton

WINDOW = 180.0  # long context keeps the model on the mixed-script task; 30-60 s windows of noisy talk drift into translation
LEAD = 25.0  # seconds of already-transcribed audio replayed in front of a window, with their text forced as the start of the answer
MIN_LEAD_WORDS = 12
MIN_PROGRESS = 20.0  # a decode that gets less far than this before stopping is not kept
QUIET_TAIL = 8.0  # speech seconds allowed after the last word before a stop counts as early
SKIP = 60.0  # how far to move on when nothing decodes
MIN_WORDS_PER_SPEECH_SECOND = 1.0  # talk runs at 2-4 words a second; under 1 the decode gave up
MIN_BLOCK_DENSITY = 0.4  # a decode with fewer words per speech second in a block skipped it, and has no vote there
RECITED = 8  # this many words in a row from the primer mean the decode read the primer out again instead of the audio
RESAID_REACH, RESAID_SHARE = 200, 0.6  # words looked at on each side of a joint; share of the old end that must come again
MAX_WORDS_PER_SECOND = 8.0  # nobody talks faster: more means a passage written out twice or a broken alignment
NATIVE_SHARE = 0.25  # a primer must show the scripts the prompt asked for
BAND = 150.0  # seconds two decodes may disagree about where the same word sits
NEAR = 8.0  # once the decodes share one timeline: seconds within which a word in one confirms the same word in another
CLOCK_SHARE = 0.3  # the second engine sets the clock only when its anchors number this share of the fullest decode's words
KNOWN_SHARE = 0.3  # ... or when it lines up with this share of an untimed engine's words: it hears the recording well
NEAR_CLOCK = 4.0  # seconds from where the second engine's words put it that another decode may place an untimed word
NEAR_SWITCH, SHORT_BLOCK = 6.0, 4.0  # seconds; 3 to 15 and 2 to 6 gave the same errors on the mixed read test
SETTLED = 0.8  # share of a block's words a second decode must confirm before the block needs no more work
MAX_DECODES = 6  # decodes a stretch gets before it is left marked as not settled
# Full decodes: (audio variant, first-window length). Different audio and different cuts, so every word is decoded in
# different surroundings. The first two always run; the others only when repairs would cover most of the recording anyway.
PASS_PLANS = [("raw", 180.0), ("hp", 90.0), ("hp", 150.0), ("raw", 60.0)]
NOISY_PASS_PLANS = [("raw", 180.0), ("hp", 90.0), ("dn", 150.0), ("raw", 60.0)]  # dn: audio.NOISY_DB, denoise.py
REPAIR_CONTEXT = [45.0, 90.0, 20.0, 60.0]  # seconds of settled talk decoded again in front of an unsettled stretch
MIN_REPAIR = 120.0  # a repair decode is at least this long: short windows of noisy talk drift into a gist
MOSTLY = 0.7  # repairs adding up to this share of the recording are done as one more full decode instead


def speech_seconds(activity: np.ndarray | None, stride: float, a: float, b: float) -> float:
    if activity is None:
        return 0.6 * max(0.0, b - a)  # no speaker model: assume ordinary talk
    return float(activity[int(a / stride):int(b / stride)].sum() * stride)


def dense_until(new: list[dict], t: float, reach: float, activity: np.ndarray | None, stride: float, step: float = 30.0) -> float:
    """Where a decode stopped following the talk: the start of the first half minute that has speech but almost no
    words (the model slid into a gist). Returns `reach` when it kept up to the end."""
    a = t
    while a < reach:
        b = min(reach, a + step)
        need = MIN_BLOCK_DENSITY * speech_seconds(activity, stride, a, b)
        if need >= 3 and sum(1 for w in new if a <= w["start"] < b) < need:
            return a
        a = b
    return reach


def crammed(new: list[dict], step: float = 10.0) -> bool:
    """Some ten seconds hold more words than anyone can say."""
    if not new:
        return False
    counts = np.bincount([int(w["start"] // step) for w in new])
    return bool(counts.max() > MAX_WORDS_PER_SECOND * step)


def recites(new: list[dict], lead_text: str) -> bool:
    """The decode wrote its primer out a second time. Every decode gets the same primers, so the vote cannot be relied
    on to drop this: in a three-minute recording three decodes of four did it and 25 false words got through."""
    said, given = [skeleton(w["text"]) for w in new], [skeleton(w) for w in lead_text.split()]
    runs = {run for i in range(len(given) - RECITED + 1) if len(set(run := tuple(given[i:i + RECITED]))) >= RECITED - 2}
    return any(tuple(said[i:i + RECITED]) in runs for i in range(len(said) - RECITED + 1))


def resaid(before: list[dict], new: list[dict]) -> tuple[int, int] | None:
    """Where a resumed decode says the end of what stands again: (the first word of `before` that comes again, the
    number of words of `new` up to the end of the copy), or None.

    The aligner can stamp the last words of a window half a minute early; the chain then resumes from that time and
    hears them again. In 2 of 3 whole decodes of a three-minute English file 54 to 110 words stood twice, too many
    decodes for the vote to drop them, and the transcript had 493 words for 382 spoken."""
    a, b = ([skeleton(w["text"]) for w in part] for part in (before[-RESAID_REACH:], new[:RESAID_REACH]))
    runs = {tuple(b[j:j + RECITED]) for j in range(len(b) - RECITED + 1)}
    for i in range(len(a) - RECITED + 1):
        run = tuple(a[i:i + RECITED])
        if run in runs and len(set(run)) >= RECITED - 2:
            same = [m for m in difflib.SequenceMatcher(None, a[i:], b, autojunk=False).get_matching_blocks() if m.size > 1]
            if sum(m.size for m in same) >= RESAID_SHARE * (len(a) - i):  # all the rest comes again, not one phrase of it
                return len(before) - len(a) + i, same[-1].b + same[-1].size
    return None


def plan_windows(duration: float, size: float = WINDOW) -> list[tuple[float, float]]:
    """Consecutive windows of `size` seconds; the last absorbs a short leftover."""
    cuts = [float(t) for t in np.arange(0.0, duration, size) if duration - t >= size / 3] or [0.0]
    return list(zip(cuts, cuts[1:] + [duration]))


def primers(words: list[dict], duration: float, native: bool) -> list[dict]:
    """Up to three clean LEAD-second stretches of a finished decode, from the start, middle and end of the recording:
    {'start', 'end', 'text'}. One is glued in front of a window that has nothing transcribed before it. Several, because
    a primer cut from the window being decoded would be heard twice (seen: the model then writes the passage out twice)."""
    starts = np.array([w["start"] for w in words])
    found = {}
    for target in (0.1, 0.5, 0.9):
        for s in sorted(np.arange(0.0, max(duration - LEAD, 1.0), 5.0), key=lambda s: abs(s - target * duration)):
            head = [w for w in words[np.searchsorted(starts, s):np.searchsorted(starts, s + LEAD)] if w["end"] <= s + LEAD]
            if (2 * MIN_LEAD_WORDS <= len(head) <= MAX_WORDS_PER_SECOND * LEAD / 2
                    and (not native or sum(script_of(w["text"]) != "latin" for w in head) >= NATIVE_SHARE * len(head))):
                found[float(s)] = {"start": max(0.0, head[0]["start"] - 0.2), "end": head[-1]["end"] + 0.2, "text": " ".join(w["text"] for w in head)}
                break
    return list(found.values())


def run_pass(engine, audio: np.ndarray, prompt: str, first: float, activity: np.ndarray | None, stride: float,
             primers: list[dict] = (), primer_first: bool = False, native: bool = False,
             cache: Path | None = None, log=print, start: float = 0.0, end: float | None = None, lead=()) -> dict:
    """One decode of the file, or of `start`..`end`, as a chain of windows.

    Returns {'words': timed words, 'spans': [start, end] stretches this decode covered}.

    Each window is decoded with a lead-in whose text is forced as the start of the answer: either the last LEAD seconds
    already transcribed ('carry'; `lead` supplies them when the chain starts mid-file) or a primer, a clean stretch of
    the same recording glued in front (the first of `primers` that lies outside the window; without `primers` the
    decode takes one from its own first clean window). On noisy talk a plain decode often returns a one-line English
    gist or loops; the lead-in keeps the model transcribing. A window that stops early or loops keeps what it got and
    the chain resumes from its last word. A stretch no attempt decodes is left out of 'spans', so this decode has no
    vote there (it is NOT counted as silence).
    """
    if cache and cache.exists():
        return json.loads(cache.read_text())
    end = len(audio) / SR if end is None else end
    words, t, size, clean = list(lead), start, first, True
    spans = [[words[0]["start"], start]] if words else []
    seeded = len(words), len(spans)
    own = not primers
    primers = list(primers)

    def attempt(kind, b):
        if kind == "carry":
            carried = [w for w in words if w["start"] >= t - LEAD]
            a0 = max(0.0, carried[0]["start"] - 0.2)
            return a0, audio[int(a0 * SR):int(b * SR)], " ".join(w["text"] for w in carried), t - a0
        if kind == "primer":
            seconds = primer["end"] - primer["start"]
            clip = np.concatenate([audio[int(primer["start"] * SR):int(primer["end"] * SR)], audio[int(t * SR):int(b * SR)]])
            return t - seconds, clip, primer["text"], seconds
        return t, audio[int(t * SR):int(b * SR)], "", 0.0

    while end - t > 1.0:
        b = end if end - (t + size) < WINDOW / 3 else t + size
        size = WINDOW
        kinds = []
        if spans and spans[-1][1] == t and sum(1 for w in words if w["start"] >= t - LEAD) >= MIN_LEAD_WORDS:
            kinds.append("carry")
        primer = next((p for p in primers if not (p["start"] < b and t < p["end"])), None)
        if primer:
            kinds.insert(0 if primer_first or not clean else len(kinds), "primer")
        kept = None
        for kind in kinds + ["plain"]:
            a0, clip, lead_text, lead_seconds = attempt(kind, b)
            got = engine.transcribe(clip, prompt, offset=a0, lead_text=lead_text, lead_seconds=lead_seconds)
            new = [w for w in got["words"] if w["start"] >= t]
            if crammed(new) or kind == "primer" and recites(new, lead_text):
                continue
            last = min(b, new[-1]["end"]) if new else t
            done = got["stopped"] == "end" and speech_seconds(activity, stride, last, b) < QUIET_TAIL
            reach = b if done else last
            kept_up = dense_until(new, t, reach, activity, stride)
            if kept_up < reach:
                new = [w for w in new if w["start"] < kept_up]
                reach, done = (new[-1]["end"] if new else t), False
            need = MIN_WORDS_PER_SPEECH_SECOND * speech_seconds(activity, stride, t, reach)
            if reach - t >= min(MIN_PROGRESS, b - t) and (len(new) >= need or done and new and need < 3):  # a lone "Hello?" is all there is
                kept = (new, reach, done, kind)
                break
        if not kept:
            skip = min(b, t + SKIP)
            log(f"  {t:.0f}-{skip:.0f}s: no clean decode, left to the other decodes")
            t, clean = skip, False
            continue
        new, reach, clean, kind = kept
        if not clean:
            log(f"  {t:.0f}-{b:.0f}s: decode stopped at {reach:.0f}s, resuming from there")
        if own and not primers and clean and kind != "primer":
            head = [w for w in new if w["end"] <= t + LEAD]
            if len(head) >= 2 * MIN_LEAD_WORDS and (not native or sum(script_of(w["text"]) != "latin" for w in head) >= NATIVE_SHARE * len(head)):
                primers.append({"start": max(0.0, head[0]["start"] - 0.2), "end": head[-1]["end"] + 0.2, "text": " ".join(w["text"] for w in head)})
        if again := resaid(words, new):
            if again[0] >= seeded[0]:
                words = words[:again[0]]
            else:  # the lead-in of a repair is not this decode's own: the copy goes
                new = new[again[1]:]
        words += new
        spans.append([t, reach])
        t = reach
    result = {"words": words[seeded[0]:], "spans": spans[seeded[1]:]}
    if cache:
        cache.write_text(json.dumps(result, ensure_ascii=False))
    return result


def block_cuts(duration: float, activity: np.ndarray | None, stride: float, target: float = 30.0, slack: float = 6.0) -> list[float]:
    """Block borders near every `target` seconds, moved to the quietest moment within +-slack so they do not split words."""
    cuts, t = [0.0], target
    while t < duration - target / 2:
        if activity is not None and len(activity):
            a, b = int((t - slack) / stride), int((t + slack) / stride)
            smooth = np.convolve(activity[a:b], np.ones(31) / 31, mode="same")
            t = (a + int(np.argmin(smooth))) * stride
        cuts.append(round(float(t), 2))
        t += target
    return cuts + [duration]


def switch_borders(cuts: list[float], words: list[dict]) -> list[float]:
    """Block borders with one at every change of 'language' in Bodhan's words, so that one engine can write the Telugu and
    another the Hindi beside it. Borders by the clock within NEAR_SWITCH of a change go, and so does a change that would
    leave a block under SHORT_BLOCK. Words that name no language leave the borders as they are. Give it the words before retime."""
    switches = [(a["end"] + b["start"]) / 2 for a, b in zip(words, words[1:]) if a.get("language") != b.get("language")]
    kept = [c for c in cuts[1:-1] if all(abs(c - at) > NEAR_SWITCH for at in switches)]
    out = [cuts[0]]
    for at in sorted({*kept, *switches}):
        if at - out[-1] >= SHORT_BLOCK and cuts[-1] - at >= SHORT_BLOCK:
            out.append(at)
    return out + [cuts[-1]]


def align(a: list[str], b: list[str], ta, tb, band: float = BAND, chunk: int = 2000) -> list[tuple[int, int]]:
    """Index pairs lining up two skeleton lists: the most words in common, in order, pairing only words that sit within
    `band` seconds of each other and preferring the nearer of two equal choices (a pair is worth 1 at the same instant,
    0.5 at `band`). Filled a row at a time in numpy, so two 5,000-word decodes take about a second."""
    ids = {k: n for n, k in enumerate({str(k) for k in a} | {str(k) for k in b})}  # skeletons only: lining up is permissive
    A = np.array([ids[str(k)] if k else -1 for k in a], dtype=np.int64)
    B = np.array([ids[str(k)] if k else -2 for k in b], dtype=np.int64)
    TA, TB = np.asarray(ta, dtype=float), np.asarray(tb, dtype=float)
    pairs = []
    for lo in range(0, len(A), chunk):
        hi = min(len(A), lo + chunk)
        near = np.flatnonzero((TB >= TA[lo:hi].min() - band) & (TB <= TA[lo:hi].max() + band))
        near = near[near > pairs[-1][1]] if pairs else near  # a later chunk starts after the last word already paired
        if not len(near):
            continue
        j0, m, n = int(near[0]), int(near[-1] - near[0] + 1), hi - lo
        keys, times = B[j0:j0 + m], TB[j0:j0 + m]
        table = np.zeros((n + 1, m + 1))
        for i in range(n):
            gap = np.abs(times - TA[lo + i])
            paired = np.where((keys == A[lo + i]) & (gap <= band), table[i, :-1] + 1.0 - 0.5 * gap / band, 0.0)
            table[i + 1, 1:] = np.maximum.accumulate(np.maximum(paired, table[i, 1:]))
        found, i, j = [], n, m
        while i and j:
            if table[i, j] == table[i - 1, j]:
                i -= 1
            elif table[i, j] == table[i, j - 1]:
                j -= 1
            else:
                found.append((lo + i - 1, j0 + j - 1))
                i, j = i - 1, j - 1
        pairs += found[::-1]
    return pairs


def shared(a: list[dict], b: list[dict], band: float = 20.0) -> int:
    """How many words two word lists have in common, in order and within `band` seconds of each other."""
    x = [(k, w["start"]) for w in a if (k := skeleton(w["text"]))]
    y = [(k, w["start"]) for w in b if (k := skeleton(w["text"]))]
    return len(align([k for k, _ in x], [k for k, _ in y], [t for _, t in x], [t for _, t in y], band=band)) if x and y else 0


def _rising(values: list[float]) -> list[int]:
    """Indices of a longest run of values that never goes down (not necessarily neighbours)."""
    tails, at, before = [], [], []
    for i, v in enumerate(values):
        k = bisect.bisect_right(tails, v)
        tails[k:k + 1], at[k:k + 1] = [v], [i]
        before.append(at[k - 1] if k else -1)
    out, i = [], at[-1] if at else -1
    while i >= 0:
        out.append(i)
        i = before[i]
    return out[::-1]


def _runs(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The pairs that sit in a run of three or more neighbouring pairs: a lone common word proves nothing."""
    have = set(pairs)
    return [(x, y) for x, y in pairs if any(all((x + k, y + k) in have for k in run) for run in ((-2, -1), (-1, 1), (1, 2)))]


def _placed(own: np.ndarray, anchors: list[int], targets: list[float]) -> np.ndarray | None:
    """New times for a decode's words, None without an anchor: its anchors at their targets, less those that would run backwards, every other
    word between the anchors around it, and what comes before the first or after the last one moved along with it."""
    keep = _rising(targets)
    if not keep:
        return None
    at, to = own[[anchors[k] for k in keep]], np.array([targets[k] for k in keep])
    return np.interp(own, at, to) + np.minimum(own - at[0], 0.0) + np.maximum(own - at[-1], 0.0)


def retime(passes: dict[str, dict], memo: dict | None = None) -> dict[str, dict]:
    """The same decodes on one shared timeline (a copy; the input keeps its own times).

    The aligner places words many seconds off where people talk over each other, so one sentence lands in different
    half minutes in different decodes and block voting would compare the wrong stretches. A word that lines up with
    the same word in other decodes, three or more in a row, is an anchor: its time becomes the median of those
    times. Anchors whose new times would run backwards are dropped (one wrong pairing must not drag its neighbours),
    and every other word keeps its place between the anchors around it. `memo` keeps pair alignments between calls.

    Then the whole timeline is moved onto the clock of the second engine (a 'witness'), wherever a word of it is an
    anchor. On test recordings with known times the main engine stamped 16-38% of its words outside the clip they
    were spoken in, some 15 s off; Whisper's word times missed for 6%. Every decode goes through the same map, so
    they stay lined up with each other. A second engine that shares little with the main one (the wrong language
    for the recording) is not used as a clock: with anchors a minute apart the map stretched the talk between
    them and the vote got worse (word errors 33.1% -> 35.6% on the test file). One that shares little with the main
    engine and much with Bodhan is: there it is the main engine that is off (two Telugu calls, 10 s late).

    An engine without word times ('untimed', Bodhan) is placed last, on the finished timeline: by the second engine's
    word where one lines up, else by the median of the others. Placed by all of them together, it followed the main
    engine's late stamps where SraVaani lined up with Bodhan only: a third of the words of one call were 10 s off.
    Where the second engine hears the recording well ('known'), the others place a word only near where it puts it: the
    main engine's own times ran up to 42 s late in one Telugu call and took a seventh of the words with them.
    """
    memo = {} if memo is None else memo
    names = [n for n, p in passes.items() if p["words"]]
    keys = {n: [skeleton(w["text"]) for w in passes[n]["words"]] for n in names}
    own = {n: np.maximum.accumulate(np.array([w["start"] for w in passes[n]["words"]], dtype=float)) for n in names}
    untimed = {n for n in names if passes[n].get("untimed")}
    seen = {n: [[t] for t in own[n]] for n in names if n not in untimed}
    beside = {n: [{} for _ in own[n]] for n in untimed}  # for each word of an untimed engine: the words that line up with it
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a, b) not in memo:
                memo[a, b] = _runs(align(keys[a], keys[b], own[a], own[b]))
            for x, y in memo[a, b]:
                if a in untimed or b in untimed:
                    for n, i, other, j in ((a, x, b, y), (b, y, a, x)):
                        if n in untimed and other not in untimed:
                            beside[n][i][other] = j
                else:
                    seen[a][x].append(own[b][y])
                    seen[b][y].append(own[a][x])
    out = {n: {**p, "words": [dict(w) for w in p["words"]]} for n, p in passes.items()}

    def move(n: str, starts: np.ndarray | None) -> None:
        for w, s in zip(out[n]["words"], () if starts is None else starts):
            w["start"], w["end"] = round(float(s), 2), round(float(s + w["end"] - w["start"]), 2)

    for n in seen:
        anchors = [i for i, times in enumerate(seen[n]) if len(times) > 1]
        move(n, _placed(own[n], anchors, [float(np.median(seen[n][i])) for i in anchors]))
    ticks = sorted({(out[n]["words"][i]["start"], float(own[n][i])) for n in seen if passes[n].get("witness")
                    for i, times in enumerate(seen[n]) if len(times) > 1})
    ticks = [ticks[k] for k in _rising([clock for _, clock in ticks])]
    ticks = [tick for tick, before in zip(ticks, [(-1.0, 0.0)] + ticks) if tick[0] > before[0]]  # one clock time per shared time
    fullest = max((len(passes[n]["words"]) for n in names if not passes[n].get("witness")), default=0)
    known = any(sum(any(passes[other].get("witness") for other in at) for at in found) >= KNOWN_SHARE * len(found) for found in beside.values())
    if len(ticks) >= (2.0 if known else max(2.0, CLOCK_SHARE * fullest)):
        at, to = np.array(ticks).T
        for n in seen:
            shared = np.array([w["start"] for w in out[n]["words"]])
            move(n, own[n] if passes[n].get("witness") else
                 np.interp(shared, at, to) + np.minimum(shared - at[0], 0.0) + np.maximum(shared - at[-1], 0.0))
    for n in untimed:
        by_clock, by_others = [{i: float(np.median(starts)) for i, at in enumerate(beside[n])
                                if (starts := [out[other]["words"][j]["start"] for other, j in at.items() if bool(passes[other].get("witness")) == clock])}
                               for clock in (True, False)]
        rough = _placed(own[n], list(by_clock), list(by_clock.values())) if known else None
        times = {**{i: t for i, t in by_others.items() if rough is None or abs(t - rough[i]) <= NEAR_CLOCK}, **by_clock}
        move(n, _placed(own[n], sorted(times), [times[i] for i in sorted(times)]))
    return out


def _one_apart(a: str, b: str) -> bool:
    """Skeletons that differ by at most one letter (one changed, added or dropped), three letters or more."""
    if min(len(a), len(b)) < 3 or abs(len(a) - len(b)) > 1:
        return False
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]


def latin_english(passes: dict[str, dict], band: float = 30.0) -> dict[str, dict]:
    """An untimed engine (Bodhan) writes English words in Indic script ('कल्चरल' for 'cultural'). Where a decode on
    the shared timeline has an English word in the same place, its Latin spelling is written instead: the same
    consonant skeleton lined up in order, or one letter apart between two words that did line up. Romanised Hindi or
    Telugu in a decode ('hain', 'andi') is not taken for English (text.english_for). Words of a model that writes
    English in Latin letters itself ('own_latin', Bodhan Flex) are left as written: respelling them cost Telugu 1.5
    points of strict CER on DiarBench tuning (screening log T2-21). Give it retimed decodes."""
    voters = [n for n, p in passes.items() if p["words"] and not p.get("witness")]
    out = dict(passes)
    for name, p in passes.items():
        if not p.get("untimed") or not p["words"]:
            continue
        words = [dict(w) for w in p["words"]]
        keys = [skeleton(w["text"]) for w in words]
        at = np.maximum.accumulate(np.array([w["start"] for w in words], dtype=float))
        done = [script_of(w["text"]) == "latin" or w.get("own_latin", False) for w in words]
        for voter in voters:  # ponytail: the first decode with an English word there wins; votes if two ever disagree
            theirs = passes[voter]["words"]
            their_keys = [skeleton(w["text"]) for w in theirs]
            pairs = align(keys, their_keys, at, np.maximum.accumulate(np.array([w["start"] for w in theirs], dtype=float)), band=band)
            for x, y in pairs:
                if not done[x] and english_for(theirs[y]["text"], words[x]["text"]):
                    words[x]["text"], done[x] = theirs[y]["text"], True
            for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
                free = y0 + 1
                for x in range(x0 + 1, x1):
                    if done[x]:
                        continue
                    y = next((y for y in range(free, y1) if english_for(theirs[y]["text"], words[x]["text"]) and _one_apart(keys[x], their_keys[y])), None)
                    if y is not None:
                        words[x]["text"], done[x], free = theirs[y]["text"], True, y + 1
        out[name] = {**p, "words": words}
    return out


_FOLDS = (("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("w", "v"), ("z", "j"))


def _fold(word: str) -> str:
    """Spelling noise out of a Latin-letter word: an h after a consonant, doubled letters, long vowels."""
    word = re.sub(r"(?<=[bcdgjkpt])h", "", word)
    word = re.sub(r"(.)\1+", r"\1", word)
    for a, b in _FOLDS:
        word = word.replace(a, b)
    return word


class Mark(str):
    """A word's skeleton (it lines words up) that also remembers the word as written. Two marks are the same word when
    their skeletons match and, if both are in one script, they are spelled the same: "CEO" and "CIO", or "కలం" and
    "కాలం", are two readings, while "मीटिंग" and "meeting" (two scripts) still confirm each other."""
    def __new__(cls, text: str):
        mark = super().__new__(cls, skeleton(text))
        mark.script, mark.written = script_of(text), norm(text)
        if mark.script == "latin":  # romanised Hindi/Telugu has no fixed spelling: fold length, aspiration and doubling, keep the vowel
            mark.written = _fold(mark.written)
        return mark

    def __eq__(self, other):
        if not str.__eq__(self, other):
            return False
        return not isinstance(other, Mark) or self.script != other.script or self.written == other.written

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = str.__hash__


ROUTE_SHARE = 0.5  # share of an engine's Indic-script words in a block that must be in a script it writes
NEXT_WORDS = 6  # how far to look on either side of a doubtful place for the script of the talk around it


def _writes_here(said: list[dict], scripts: set[str]) -> bool:
    """True when most of the Indic-script words an engine heard in a block are in one of `scripts` (English words, in
    Latin letters, do not count either way), or a whole run of them is: where a Telugu and a Hindi sentence share a
    block, the main engine writes the Telugu in Hindi or Latin letters (mixed test file, 22 Dec 2026)."""
    found = [script_of(w["text"]) for w in said]
    indic = [code for code in found if code not in ("latin", "other")]
    mine = sum(code in scripts for code in indic)
    return mine >= 3 and (mine >= ROUTE_SHARE * len(indic) or any(code in scripts for _, code in script_runs(said)))


SAME_SCRIPT = 0.8  # share of an untimed engine's Indic words in a block that must be in the script the others mostly used
# A Bodhan window that loops writes one word dozens of times in place of the talk (hindi_051 held-out: one word 69
# times in 4 s; telugu_070 tuning: 169 times where the others have 40 words of talk). Cutting the copies keeps a block
# with the talk missing, so the others write that block. The share is the one a Nemotron chunk is dropped at (engines.py).
LOOPING = 0.15


def _loops(said: list[dict]) -> bool:
    return loop_share(" ".join(w["text"] for w in said)) > LOOPING


def _same_script(said: list[dict], others: list[list[dict]]) -> bool:
    """An engine that picks one language per window (Bodhan) writes Hindi in Telugu letters when a window holds both;
    it writes a block only where the other engines mostly wrote one Indic script and most of its Indic words are in it."""
    theirs = collections.Counter(code for words in others for code in map(script_of, (w["text"] for w in words)) if code not in ("latin", "other"))
    if not theirs:
        # Known limit: this also lets it write English talk the others have in Latin letters, in Indic letters (hindi_047,
        # tuning: 8 blocks). Refusing blocks where another engine wrote half as many words fixed those and passed on
        # tuning, but on held-out it cost Hindi (strict CER +0.14, upper bound +0.46 against a 0.3 margin; 21 Dec 2026).
        return True
    main, count = theirs.most_common(1)[0]
    if count < SAME_SCRIPT * sum(theirs.values()):
        return False
    mine = [code for code in map(script_of, (w["text"] for w in said)) if code not in ("latin", "other")]
    return sum(code == main for code in mine) >= SAME_SCRIPT * len(mine)


def _partners(x: list[str], y: list[str], tx, ty) -> list[int]:
    """For each item of x, the item of y it lines up with (the most in common, in order, each pair within NEAR
    seconds), or -1. A one-letter key counts only next to another pair: है, का, the and to all shrink to one letter,
    and alone such a word meets its like by chance."""
    was = [-1] * len(x)
    for i, j in align(x, y, tx, ty, band=NEAR):
        if x[i] == y[j]:
            was[i] = j
    to = list(was)
    for i, j in enumerate(was):
        if j >= 0 and len(x[i]) <= 1 and not ((i and j and was[i - 1] == j - 1) or (i + 1 < len(was) and was[i + 1] == j + 1)):
            to[i] = -1
    return to


FILLERS = {skeleton(w) for w in "uh um uhh umm er ah hmm mm mhm huh".split()}  # "uh" against "um" is not two readings


def _within(part: tuple, whole: tuple) -> bool:
    """True when `part` can be had from `whole` by leaving words out."""
    rest = iter(whole)
    return all(k in rest for k in part)


def _disputes(got: list[int], partners: dict[str, list[int]], keys: dict[str, list[str]], own: list[str],
              longest: int = 8) -> list[tuple[int | None, int, int, dict]]:
    """Places where the others have words the chosen decode does not, as (its first word nobody else has or None,
    first word of the place, one past its last, readings). A place is what lies between two neighbouring firm
    words, firm being a word two others have (one, when only one other voted), and it counts when it holds a word
    nobody else has or holds nothing at all (the chosen decode may have dropped something). `readings` is what
    the others have between the same two words, {skeletons: [(decode, first, one past last), ...]}, fillers aside
    and only when it adds a word: an other decode that merely lacks the doubtful word is no reason to write
    anything else."""
    need, out = min(2, len(partners)), []
    firm = [i for i, n in enumerate(got) if n >= need]
    for left, right in zip(firm, firm[1:]):
        at = next((k for k in range(left + 1, right) if not got[k]), None)
        if right - left - 1 > longest or (at is None and right - left > 1):
            continue
        mine, readings = tuple(k for k in own[left + 1:right] if k), {}
        for name, to in partners.items():
            a, b = to[left], to[right]
            reading = tuple(k for k in keys[name][a + 1:b] if k and k not in FILLERS) if 0 <= a < b else ()
            if reading and not _within(reading, mine):
                readings.setdefault(reading, []).append((name, a + 1, b))
        if readings:
            out.append((at, left + 1, right, readings))
    return out


def _trimmed(theirs: list[dict], mine: list[dict]) -> list[dict]:
    """`theirs` without the words it begins and ends with that `mine` begins and ends with too."""
    a = b = 0
    while a < min(len(theirs), len(mine)) and skeleton(theirs[a]["text"]) == skeleton(mine[a]["text"]):
        a += 1
    while b < min(len(theirs), len(mine)) - a and skeleton(theirs[-1 - b]["text"]) == skeleton(mine[-1 - b]["text"]):
        b += 1
    return theirs[a:len(theirs) - b] or theirs


def _seam(x: list[dict], y: list[dict], hi: int, lo: int, t: float, floor: int = 0, reach: float = 15.0) -> tuple[int, int]:
    """Where to leave decode x and enter decode y around time t: (one past x's last word, y's first word), right after
    a run of words both have. Two decodes rarely put a sentence at the same instant, so a cut by time alone writes it
    twice or drops it. Falls back to the cut by time (hi, lo) when they share no run near t. `floor` is where x's
    own stretch begins: a join before it would end the stretch before it starts, and the talk would be written twice."""
    xs = [i for i in range(max(floor, hi - 80), min(len(x), hi + 80)) if abs(x[i]["start"] - t) <= reach]
    ys = [j for j in range(max(0, lo - 80), min(len(y), lo + 80)) if abs(y[j]["start"] - t) <= reach]
    if not xs or not ys:
        return hi, lo
    shared = _runs(align([skeleton(x[i]["text"]) for i in xs], [skeleton(y[j]["text"]) for j in ys],
                         [x[i]["start"] for i in xs], [y[j]["start"] for j in ys], band=reach))
    if not shared:
        return hi, lo
    i, j = min(shared, key=lambda pair: abs((x[xs[pair[0]]]["start"] + y[ys[pair[1]]]["start"]) / 2 - t))
    return xs[i] + 1, ys[j] + 1


HOLE = 2.0  # seconds without a written word, with HOLE_TALK seconds of talk in them, that are looked at again
HOLE_TALK = 1.5
HOLE_WORDS = 3  # a reading with fewer words than this does not fill one


def holes(words: list[dict], activity: np.ndarray | None, stride: float) -> list[tuple[float, float]]:
    """Stretches where someone talks and no word is written."""
    if activity is None:
        return []
    found, now = [], 0.0
    for start, end in [*((w["start"], w["end"]) for w in words), (len(activity) * stride,) * 2]:
        if start - now >= HOLE and speech_seconds(activity, stride, now, start) >= HOLE_TALK:
            found.append((now, start))
        now = max(now, end)
    return found


def _unsaid(new: list[dict], beside: list[dict]) -> list[dict]:
    """`new` without the passages of three words or more that `beside` has too: the same talk at a slightly other time."""
    again = {i for i, _ in _runs(align(*([skeleton(w["text"]) for w in ws] for ws in (new, beside)), *([w["start"] for w in ws] for ws in (new, beside)), band=NEAR))}
    return [w for i, w in enumerate(new) if i not in again]


def _filled(words: list[dict], passes: dict[str, dict], activity: np.ndarray | None, stride: float) -> list[dict]:
    """The vote takes one decode per block, and that decode may have skipped a sentence the others have. Such a hole is
    written from one other reading, its words marked as nobody's but its own: in the script of the talk around it, the
    timed writer first, then the reading the others share most with. A reading that loops fills nothing, and neither does
    an engine that only votes. Tuning calls, 23 Dec 2026: Telugu strict CER 36.12 -> 35.50, Hindi 34.44 -> 34.36.
    Known limit: at a join of two decodes the same talk, heard differently by both, can stand twice."""
    for a, b in holes(words, activity, stride)[::-1]:
        at = next((i for i, w in enumerate(words) if w["start"] >= b), len(words))
        near = collections.Counter(c for w in words[max(0, at - NEXT_WORDS):at + NEXT_WORDS] if (c := script_of(w["text"])) not in ("latin", "other"))
        said = {name: [w for w in p["words"] if a <= w["start"] < b and speech_seconds(activity, stride, max(w["start"] - 1, 0.0), w["end"] + 1) > 0]
                for name, p in passes.items() if p.get("writes") or not p.get("witness")}  # a word far from any talk was made up
        said = {name: _unsaid(ws, words[max(0, at - 25):at + 25]) for name, ws in said.items()}
        said = {name: ws for name, ws in said.items() if HOLE_WORDS <= len(ws) <= MAX_WORDS_PER_SECOND * (b - a) and not _loops(ws)}
        keys = {name: [skeleton(w["text"]) for w in ws] for name, ws in said.items()}

        def rank(name):
            same = bool(near) and sum(script_of(w["text"]) == near.most_common(1)[0][0] for w in said[name]) >= HOLE_WORDS
            shared = sum(key in keys[other] for other in keys if other != name for key in keys[name])
            return same, bool(passes[name].get("writes")) and not passes[name].get("untimed"), shared / len(keys[name])
        if said:
            name = max(said, key=rank)
            words = words[:at] + [{**w, "support": 0, "pass": name} for w in said[name]] + words[at:]
    return words


def consensus(passes: dict[str, dict], cuts: list[float], activity: np.ndarray | None = None, stride: float = 0.01) -> tuple[list[dict], list[dict]]:
    """Per block keep the decode that agrees most with the others (the medoid), mark each of its words with how many
    other decodes contain it, and join neighbouring blocks at words both of their decodes have. Where the kept decode
    has words nobody else has and two others agree on different words in that place, theirs are written instead;
    where only one other differs, its reading rides along as 'other'. A decode votes on a block only where it
    covered it, did not skip the talk and did not cram it. A flagged 'witness' (another engine) confirms words and
    is the text only where no decode has any: a word it alone heard is then marked as a guess like any other, and the
    block still counts as unsettled. With `activity`, talk the kept decode has no word for is then written from another
    reading (`_filled`). Give it retimed decodes. Returns (words, block report rows)."""
    passes = latin_english(passes)
    words = {name: p["words"] for name, p in passes.items()}
    starts = {name: np.maximum.accumulate(np.array([w["start"] for w in ws], dtype=float)) if ws else np.zeros(0) for name, ws in words.items()}
    confirmed = {name: np.zeros(len(ws), dtype=int) for name, ws in words.items()}
    rows, picks = [], []  # picks: [block number, decode, its first word, one past its last word]
    swaps, others = {}, {}  # by (decode, word): (one past the run, donor decode, its first, one past its last, backers) / text
    for number, (t0, t1) in enumerate(zip(cuts, cuts[1:])):
        mid, speech = (t0 + t1) / 2, speech_seconds(activity, stride, t0, t1)
        row = {"start": t0, "end": t1, "speech": round(speech, 1), "pass": None, "agreement": 0.0, "confirmed": 0.0, "words": 0, "voters": 0}
        rows.append(row)
        # the first block also takes words timed before 0 s and the last one words timed past the end
        low, high = (-np.inf if number == 0 else t0), (np.inf if number == len(cuts) - 2 else t1)
        span = {name: (int(np.searchsorted(starts[name], low)), int(np.searchsorted(starts[name], high)))
                for name, p in passes.items() if any(a <= mid < b for a, b in p["spans"])}
        # the timed writer names the script even where it caught too few words to vote
        heard = [words[name][lo:hi] for name, (lo, hi) in span.items() if passes[name].get("writes") and not passes[name].get("untimed")]
        heard = [said for said in heard if sum(script_of(w["text"]) not in ("latin", "other") for w in said) >= 3]
        dense = {name: (lo, hi) for name, (lo, hi) in span.items()
                 if MIN_BLOCK_DENSITY * speech <= hi - lo <= MAX_WORDS_PER_SECOND * (t1 - t0)}
        if any(not passes[name].get("witness") for name in dense):  # else every decode is thin here: keep them, not only the other engine
            span = dense
        keys = {name: [Mark(w["text"]) for w in words[name][lo:hi]] for name, (lo, hi) in span.items()}

        def script_heard(name):
            """The other engines mostly wrote the script `name` writes here, or the timed writer alone did: in a recording that
            holds Hindi and Telugu the main engine writes each in the other's letters at times, which kept Bodhan
            out of 72 of 88 Telugu blocks of a two-hour file (word errors 43.7% against 34.8% for the same calls alone)."""
            here = {o: words[o][slice(*span[o])] for o in span if not passes[o].get("untimed")}
            return any(_same_script(words[name][slice(*span[name])], others) for others in [list(here.values()), *([said] for said in heard)])

        # an engine flagged to write a script ('writes') writes the blocks where it hears that script; every other decode
        # then only votes there
        routed = [name for name in span if passes[name].get("writes") and _writes_here(words[name][slice(*span[name])], passes[name]["writes"])
                  and (not passes[name].get("untimed") or not _loops(words[name][slice(*span[name])]) and script_heard(name))]
        # Bodhan is the better writer of every script it writes (Telugu strict CER alone: Flex 35.96, SraVaani 45.58):
        # where it is routed the timed writer only votes. The timed writer keeps its say where it heard the script
        # change inside the block (Bodhan picks one language per window and writes the Hindi there in Telugu letters),
        # and it writes the blocks Bodhan loops in or is refused
        timed = [name for name in routed if not passes[name].get("untimed")]
        if len(timed) < len(routed) and not any(len(script_runs(words[name][slice(*span[name])])) > 1 for name in timed):
            routed = [name for name in routed if passes[name].get("untimed")]

        def writer(name):
            return name in routed if routed else not passes[name].get("witness")
        candidates = [name for name in span if writer(name)]
        alone = any(keys.values()) and not any(keys[name] for name in candidates)  # better another engine's words than none
        if alone:
            candidates = [name for name in span if keys[name]]
        if not candidates:
            continue
        times = {name: starts[name][lo:hi] for name, (lo, hi) in span.items()}
        hits = {a: {b: _partners(keys[a], keys[b], times[a], times[b]) for b in keys if b != a} for a in candidates}

        def overlap(a):  # mean of the two-way overlap with every other voter
            vals = [2 * sum(j >= 0 for j in h) / (len(keys[a]) + len(keys[b])) if keys[a] or keys[b] else 1.0 for b, h in hits[a].items()]
            return sum(vals) / len(vals) if vals else 0.0

        def support(a):
            return [sum(h[i] >= 0 for h in hits[a].values()) for i in range(len(keys[a]))]

        def weight(a):  # words other decodes also have, less the ones no other has once three or more decodes can say so
            return sum(n if n else -(len(keys) - 2) / 2 for n in support(a))

        def latin(name):
            return sum(script_of(w["text"]) == "latin" for w in words[name][slice(*span[name])]) / max(len(keys[name]), 1)
        for a in candidates:
            confirmed[a][slice(*span[a])] = support(a)
        usual = float(np.median([latin(name) for name in span]))
        # ties go to the decode written in the scripts most decodes used (one that romanised Hindi loses), then the fuller one
        best = max(candidates, key=lambda a: (weight(a), -abs(latin(a) - usual), len(keys[a])))
        picks.append([number, best, *span[best]])
        own = passes[best].get("writes") if routed and not passes[best].get("untimed") else None

        def foreign(a, b):
            """The place lies in talk the routed writer only votes on elsewhere: the Hindi beside its Telugu."""
            low, high = span[best]
            sides = words[best][max(low, a - NEXT_WORDS):a][::-1], words[best][b:min(high, b + NEXT_WORDS)]
            near = [next((c for w in side if (c := script_of(w["text"])) not in ("latin", "other")), None) for side in sides]
            return bool(own) and None not in near and not any(code in own for code in near)
        got, first = support(best), span[best][0]
        if alone and (activity is None or speech < 1) and not any(got):  # engines make up a "Thank you" in silence
            picks.pop()
            continue
        total, sure, open_ = len(got), sum(1 for n in got if n), 0
        for at, a, b, readings in _disputes(got, hits[best], keys, keys[best]):
            backers = max(readings.values(), key=len)
            name, lo, hi = next((x for x in backers if writer(x[0])), backers[0])
            if len(backers) >= 2 and (writer(name) or foreign(first + a, first + b)):  # two others agree: theirs is written
                swaps[best, first + a] = (first + b, name, span[name][0] + lo, span[name][0] + hi, len(backers) - 1)
                total, sure = total - (b - a) + hi - lo, sure - sum(1 for n in got[a:b] if n) + hi - lo
            elif at is not None:
                theirs = _trimmed(words[name][span[name][0] + lo:span[name][0] + hi], words[best][first + a:first + b])
                others[best, first + at] = " ".join(w["text"] for w in theirs)
                open_ += 1
        row.update({"pass": best, "agreement": round(overlap(best), 3), "words": total, "voters": len(keys), "decodes": 0 if alone else len(candidates),
                    "confirmed": 0.0 if alone else round(sure / max(total, 1), 3), "disputed": open_, "routed": bool(routed)})
    for here, there in zip(picks, picks[1:]):
        if there[0] == here[0] + 1 and there[1] != here[1]:
            here[3], there[2] = _seam(words[here[1]], words[there[1]], here[3], there[2], cuts[there[0]], floor=here[2])
    final, written = [], {}  # written: one past the last word of each decode already in the text
    for _, name, lo, hi in picks:
        i = lo = max(lo, written.get(name, 0))  # two joins must never write a word of one decode twice
        written[name] = max(hi, lo)
        while i < hi:
            end, donor, a, b, backers = swaps.pop((name, i), (hi + 1, None, 0, 0, 0))
            if end <= hi and i > lo:  # the place survived the joins whole: write what two others agree on, kept between its neighbours
                floor, roof = float(starts[name][i - 1]), float(starts[name][end]) if end < len(starts[name]) else float("inf")
                for w, t in zip(words[donor][a:b], starts[donor][a:b]):
                    t = min(max(float(t), floor), roof)
                    final.append({**w, "start": round(t, 2), "end": round(t + w["end"] - w["start"], 2), "support": backers, "pass": donor})
                if end > i:
                    i = end
                    continue
            word = {**words[name][i], "start": round(float(starts[name][i]), 2), "support": int(confirmed[name][i]), "pass": name}
            if (name, i) in others:
                word["other"] = others[name, i]
            final.append(word)
            i += 1
    final = _filled(final, passes, activity, stride)
    now = 0.0
    for word in final:  # times never run backwards and never start before 0 s
        if word["start"] < now:
            word["start"], word["end"] = now, round(now + word["end"] - word["start"], 2)
        now = word["start"]
    return final, rows


def unsettled(rows: list[dict]) -> list[tuple[float, float]]:
    """Stretches worth another decode: someone is talking and either no second decode confirms the text yet, or two
    decodes differ on some words and a third has not been asked. A block an engine routed to itself is settled: other
    decodes only vote there, so one more cannot change its text. Neighbouring blocks are joined."""
    todo = []
    for row in rows:
        if row.get("routed"):
            continue
        if row["speech"] >= 3 and (row["confirmed"] < SETTLED or (row.get("disputed") and row.get("decodes", 3) < 3)):
            if todo and todo[-1][1] == row["start"]:
                todo[-1][1] = row["end"]
            else:
                todo.append([row["start"], row["end"]])
    return [(a, b) for a, b in todo]


def repair_windows(todo: list[tuple[float, float]], before: float) -> list[tuple[float, float]]:
    """What to decode again for the unsettled stretches: each with `before` seconds of talk in front of it and at
    least MIN_REPAIR of audio in all, windows that would overlap joined into one. A window that would begin before
    0 s is pushed right and keeps its length, so what does not fit in front goes behind. `before` changes every
    round, so no stretch is decoded twice over the same audio (the decoder is deterministic: that would be a copy).
    An end past the end of the recording is the caller's to trim."""
    windows = []
    for a, b in todo:
        wanted = min(a, b - MIN_REPAIR) - before
        start = max(0.0, wanted)
        end = b + start - wanted
        if windows and start <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], end)
        else:
            windows.append([start, end])
    return [(a, b) for a, b in windows]


def repeats(new: dict, old: dict) -> bool:
    """True when `new` has exactly the words `old` has over the same stretches, at the same times. The decoder is
    deterministic: the same audio decoded from the same start is one voter, not two."""
    said = [(w["text"], w["start"]) for w in new["words"]]
    return said == [(w["text"], w["start"]) for w in old["words"] if any(a <= w["start"] < b for a, b in new["spans"])]


NUMBER_WORDS = set((
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
    "twenty thirty forty fifty sixty seventy eighty ninety hundred thousand lakh lakhs crore crores million billion percent k lpa ctc "
    "एक दो तीन चार पाँच पांच छह छः सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस "
    "छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस "
    "पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ "
    "पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी "
    "तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे "
    "सौ डेढ़ ढाई हज़ार हजार लाख करोड़ प्रतिशत "
    "ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది పది పదకొండు పన్నెండు పదమూడు పద్నాలుగు పదిహేను పదహారు పదిహేడు పద్దెనిమిది "
    "పంతొమ్మిది ఇరవై ముప్పై నలభై యాభై అరవై డెబ్బై ఎనభై తొంభై వంద నూరు వెయ్యి వేలు లక్ష లక్షలు కోటి కోట్లు శాతం "
    "ek teen paanch chhe saat aath nau chalis pachas sattar assi nabbe hazaar hazar"  # not do, char, das, bees, tees, saath, sau: English words too
).split())
# An Indic word spelt a little differently still counts when its consonants match a number word (three or more letters).
NUMBER_KEYS = {key for word in NUMBER_WORDS if script_of(word) != "latin" and len(key := skeleton(word)) >= 3}


def numbers(words: list[dict]) -> list[dict]:
    """The figure-like words it knows (digits; number words in English, Hindi and Telugu), each with its time and
    support, so they can be checked by ear."""
    return [w for w in words if any(c.isdigit() for c in w["text"]) or norm(w["text"]) in NUMBER_WORDS
            or (script_of(w["text"]) != "latin" and skeleton(w["text"]) in NUMBER_KEYS)]


def thin(rows: list[dict]) -> list[tuple[float, float]]:
    """Blocks where someone talks for six seconds or more and almost nothing was written: speech may be missing."""
    return [(row["start"], row["end"]) for row in rows if row["speech"] >= 6 and row["words"] < MIN_BLOCK_DENSITY * row["speech"]]


def coverage(words: list[dict], activity: np.ndarray | None, stride: float) -> float | None:
    """Share of the time someone is speaking that has a transcribed word within 2 s. Word times are the limit of
    this number: on a test file with every word present it read 0.86 at 1 s, because the main engine bunches the
    times of some words. A low value means look at `thin`, the list of stretches with speech and few words."""
    if activity is None or not activity.any():
        return None
    covered = np.zeros(len(activity), dtype=bool)
    for w in words:
        covered[max(0, int((w["start"] - 2) / stride)):int((w["end"] + 2) / stride)] = True
    return round(float((covered & activity).sum() / activity.sum()), 3)
