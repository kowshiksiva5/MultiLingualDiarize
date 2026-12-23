"""Text helpers that are safe for Indic scripts: normalise, romanise, compare, find loops."""
import functools
import re
import unicodedata

# Devanagari, Telugu and the other Indic blocks share one layout (ISCII), so one offset table
# romanises all of them. Vowel signs carry their own vowel; a bare consonant gets a schwa.
_BLOCKS = {0x0900: "hi", 0x0980: "bn", 0x0A00: "pa", 0x0A80: "gu", 0x0B00: "or", 0x0B80: "ta", 0x0C00: "te", 0x0C80: "kn", 0x0D00: "ml"}
_VOWELS = dict(zip(range(0x05, 0x15), "a aa i ii u uu ri l e e e ai o o o au".split()))
_CONS = dict(zip(range(0x15, 0x3A), "k kh g gh ng ch chh j jh ny t th d dh n t th d dh n n p ph b bh m y r r l l l v sh sh s h".split()))
_SIGNS = dict(zip(range(0x3E, 0x4D), "aa i ii u uu ri ri e e e ai o o o au".split()))
_MARKS = {0x01: "n", 0x02: "n", 0x03: "h"}
_NUKTA = {"k": "q", "kh": "kh", "g": "g", "j": "z", "d": "r", "dh": "rh", "ph": "f", "y": "y"}
_DEVA_NUKTA = dict(zip(range(0x58, 0x60), "q kh g z r rh f y".split()))
_VIRAMA, _NUKTA_SIGN = 0x4D, 0x3C


def norm(text: str) -> str:
    """NFC, lower case, punctuation/symbols/format characters out. Vowel signs stay (\\w would drop them)."""
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join("".join(" " if unicodedata.category(c)[0] in "PSC" else c for c in text).split())


COMMON_ENGLISH = 4.0  # wordfreq Zipf: 'school' 5.7, 'matching' 4.1; romanised Telugu 'nina' 3.9, 'andi' 3.0
_NOT_ENGLISH = frozenset({"anna"})  # romanised Telugu (brother) that is common English too


@functools.cache
def _frequency_languages() -> frozenset[str]:
    from wordfreq import available_languages
    return frozenset(available_languages())


def english_for(latin: str, native: str) -> bool:
    """True when a Latin word is likelier English than the Indic-script word in the same place is a word of its own
    language (wordfreq Zipf frequencies): 'first' over 'फर्स्ट', but 'मेरे' over 'mere' and 'करते' over 'karate'.
    For a language wordfreq lacks (Telugu) the Latin word must be common English. Three letters or more."""
    from wordfreq import zipf_frequency
    word, language = norm(latin), script_of(native)
    if len(word) < 3 or not (word.isascii() and word.isalpha()) or word in _NOT_ENGLISH:
        return False
    english = zipf_frequency(word, "en")
    if language in _frequency_languages():
        return english >= 3.0 and english >= zipf_frequency(norm(native), language)
    return english >= COMMON_ENGLISH


def script_of(word: str) -> str:
    """'latin', an Indic language code such as 'hi' or 'te', or 'other', by the first letter found."""
    for c in word:
        o = ord(c)
        if c.isascii() and c.isalpha():
            return "latin"
        if 0x0900 <= o < 0x0D80:
            return _BLOCKS[o & ~0x7F]
    return "other"


def script_runs(words: list[dict], least: int = 3) -> list[tuple[float, str]]:
    """Where the Indic script changes in timed words: [(switch time, script)], the first at 0. Latin words do not
    count; a stretch shorter than `least` Indic words joins the run before it (the first joins the one after), so a
    stray word in the other script is not a switch. A switch sits midway between the two runs' nearest words."""
    found = [(w, code) for w in words if (code := script_of(w["text"])) not in ("latin", "other")]
    groups = []  # [script, first word, last word, count]
    for w, code in found:
        if groups and groups[-1][0] == code:
            groups[-1][2], groups[-1][3] = w, groups[-1][3] + 1
        else:
            groups.append([code, w, w, 1])
    merged = []
    for g in groups:
        if merged and (g[3] < least or merged[-1][0] == g[0]):
            merged[-1][2], merged[-1][3] = g[2], merged[-1][3] + g[3]
        elif merged and merged[-1][3] < least:  # a short first stretch joins this run
            merged[-1] = [g[0], merged[-1][1], g[2], merged[-1][3] + g[3]]
        else:
            merged.append(g)
    runs, last = [], None
    for g in merged:
        if not runs or runs[-1][1] != g[0]:
            runs.append((0.0 if not runs else round((last["end"] + g[1]["start"]) / 2, 2), g[0]))
        last = g[2]
    return runs


def romanise(text: str) -> str:
    """Indic script to plain Latin letters (rough, deterministic). Latin text passes through."""
    out, pending = [], False  # pending: last consonant still owes its inherent 'a'
    for c in unicodedata.normalize("NFC", text):
        o = ord(c)
        off = o & 0x7F if 0x0900 <= o < 0x0D80 else None
        if off is None:
            if pending and c.isalnum():
                pending = False  # Latin right after a consonant: no schwa
            elif pending:
                out.append("a")
                pending = False
            out.append(c)
        elif off in _CONS or (o & ~0x7F == 0x0900 and off in _DEVA_NUKTA):
            if pending:
                out.append("a")
            out.append(_CONS.get(off) or _DEVA_NUKTA[off])
            pending = True
        elif off == _NUKTA_SIGN and out:
            out[-1] = _NUKTA.get(out[-1], out[-1])
        elif off in _SIGNS:
            out.append(_SIGNS[off])
            pending = False
        elif off == _VIRAMA:
            pending = False
        elif off in _VOWELS:
            if pending:
                out.append("a")
            out.append(_VOWELS[off])
            pending = False
        elif off in _MARKS:
            if pending:
                out.append("a")
            out.append(_MARKS[off])
            pending = False
        elif 0x66 <= off <= 0x6F:
            out.append(str(off - 0x66))
    return "".join(out)  # a word-final consonant keeps no schwa (Hindi drops it; Telugu rarely ends in one)


_SKELETON_SUBS = [("chh", "c"), ("ch", "c"), ("sh", "s"), ("ph", "f"), ("bh", "b"), ("dh", "d"), ("th", "t"), ("kh", "k"),
                  ("gh", "g"), ("jh", "j"), ("ck", "k"), ("q", "k"), ("z", "j"), ("w", "v"), ("x", "ks"), ("c", "k"), ("mp", "np"), ("mb", "nb")]


def skeleton(word: str) -> str:
    """Script-agnostic consonant key: 'meeting' and 'मीटिंग' both give 'mtng'. For matching, not for display.

    ponytail: spelling-blind (soft g/c in English differ); a pronunciation lexicon would be the upgrade.
    Figures keep every digit and their decimal point: 10, 100 and 1.5 are three different keys.
    """
    s = romanise(norm(re.sub(r"(?<=\d)[.,](?=\d)", lambda mark: "point" if mark.group() == "." else "", word)))
    for a, b in _SKELETON_SUBS:
        s = s.replace(a, b)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if c.isalnum())  # other alphabets keep their letters, without accents
    head, rest = s[:1], re.sub(r"[aeiouy]", "", s[1:])
    return re.sub(r"([a-z])\1+", r"\1", head + rest)


_CHAR_RUN = re.compile(r"(.)\1{20,}", re.DOTALL)
_BLOCK_RUN = re.compile(r"(.{1,4096}?)\1{19,}", re.DOTALL)


def collapse_loops(text: str) -> str:
    """The model card's guardrail: a character repeated 21+ times or a block repeated 20+ times becomes one copy."""
    return _BLOCK_RUN.sub(lambda m: m.group(1), _CHAR_RUN.sub(lambda m: m.group(1), text))


def loop_share(text: str, n: int = 4, min_repeats: int = 4) -> float:
    """Share of words sitting in an n-gram that occurs min_repeats+ times: 0 is clean, above ~0.1 means a decode loop."""
    words = norm(text).split()
    if len(words) < n * min_repeats:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    counts = {}
    for g in grams:
        counts[g] = counts.get(g, 0) + 1
    looped = set()
    for i, g in enumerate(grams):
        if counts[g] >= min_repeats:
            looped.update(range(i, i + n))
    return len(looped) / len(words)
