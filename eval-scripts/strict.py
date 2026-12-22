"""Strict scoring: vowels, spelling and script count. truth.py's consonant skeleton stays for lining words up with their
clips (and as the legacy score); the error counts here compare the real words.

Two tiers, both Unicode NFC, lower case, punctuation out (mixscribe.text.norm):
- strict: the words as written. Sarvam's normalized convention: English in Roman letters, figures as digits. A DiarBench
  reference token such as "డిబేటబుల్(debatable)" becomes "debatable".
- roman: each word romanised (vowels kept), so the same sound written in another script still matches.
Importable: clip_rate(refs, words), text_rate(ref_text, hyp_text), bootstrap(units, ...), bootstrap_p(units, ...)."""
import re
import sys
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from truth import align  # noqa: E402
from mixscribe.text import norm, romanise, skeleton  # noqa: E402

PAREN = re.compile(r"(\S*?)\(([^()]*)\)")


def normalized(text: str) -> str:
    """DiarBench "native(english)" tokens to their English form, then NFC, lower case, punctuation out."""
    return norm(PAREN.sub(lambda m: f" {m.group(2)} ", text))


def tokens(text: str, tier: str) -> list[str]:
    words = normalized(text).split()
    return [romanise(w) for w in words] if tier == "roman" else words


def edits(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    """(word edits, letter edits): letters compare the words joined by single spaces."""
    return Levenshtein.distance(ref, hyp), Levenshtein.distance(" ".join(ref), " ".join(hyp))


def text_rate(ref_text: str, hyp_text: str) -> dict:
    """Whole-text WER and CER (%) for both tiers, plus the raw counts for pooling."""
    out = {}
    for tier in ("strict", "roman"):
        r, h = tokens(ref_text, tier), tokens(hyp_text, tier)
        we, ce = edits(r, h)
        out[tier] = {"wer": round(100 * we / max(len(r), 1), 1), "cer": round(100 * ce / max(len(" ".join(r)), 1), 1),
                     "word_edits": we, "words": len(r), "letter_edits": ce, "letters": len(" ".join(r))}
    return out


def clip_rate(refs: list[dict], words: list[dict]) -> dict:
    """Per language: strict and roman WER/CER of a timed transcript against reference clips. Transcript words go to
    clips by truth.align's skeleton line-up (word times are not trusted), so every word lands somewhere exactly once."""
    ref_keys, ref_tok, ends = [], [], []
    for r in refs:
        for w in normalized(r["text"]).split():
            if k := skeleton(w):
                ref_keys.append((k, r["language"]))
                ref_tok.append(w)
        ends.append(len(ref_keys))
    hyp_keys, hyp_tok = [], []
    for n, w in enumerate(sorted(words, key=lambda w: w["start"])):
        for t in normalized(w["text"]).split():
            if k := skeleton(t):
                hyp_keys.append((k, n))
                hyp_tok.append(t)
    _, _, cut = align(ref_keys, hyp_keys)
    tally = {}
    first = 0
    for i, (r, last) in enumerate(zip(refs, ends)):
        lo = 0 if i == 0 else cut[first]  # words before the first clip's match count against the first clip
        want, got = ref_tok[first:last], hyp_tok[lo:cut[last]]
        for tier in ("strict", "roman"):
            a, b = (want, got) if tier == "strict" else ([romanise(x) for x in want], [romanise(x) for x in got])
            we, ce = edits(a, b)
            t = tally.setdefault(tier, {}).setdefault(r["language"], [0, 0, 0, 0])
            t[0] += we; t[1] += len(a); t[2] += ce; t[3] += len(" ".join(a))
        first = last
    out = {}
    for tier, langs in tally.items():
        res = {lang: {"wer": round(100 * v[0] / max(v[1], 1), 1), "cer": round(100 * v[2] / max(v[3], 1), 1)}
               for lang, v in sorted(langs.items())}
        tot = np.sum(list(langs.values()), axis=0)
        res["all"] = {"wer": round(100 * tot[0] / max(tot[1], 1), 1), "cer": round(100 * tot[2] / max(tot[3], 1), 1)}
        out[tier] = res
    return out


def bootstrap(units: list[tuple[int, int, int, int]], n: int = 4000, seed: int = 20261218, digits: int | None = 2) -> tuple[float, float, float]:
    """Paired bootstrap over units (clips or recordings). Each unit: (baseline edits, new edits, reference size, _).
    Returns (difference in points, low, high) of new minus baseline error rate, 95% interval; resampling whole units.
    digits=None gives the unrounded values, which is what a gate must compare."""
    u, draws = _draws(units, n, seed)
    got = _diff(u), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    return got if digits is None else tuple(round(x, digits) for x in got)


def bootstrap_p(units: list[tuple[int, int, int, int]], n: int = 4000, seed: int = 20261218) -> float:
    """One-sided: the share of resamples in which the new error rate is not lower (difference >= 0)."""
    return float(np.mean(_draws(units, n, seed)[1] >= 0))


def _diff(s: np.ndarray) -> float:
    return 100 * (s[:, 1].sum() - s[:, 0].sum()) / s[:, 2].sum()


def _draws(units, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    u = np.array([x[:3] for x in units], dtype=float)
    rng = np.random.default_rng(seed)
    return u, np.array([_diff(u[rng.integers(0, len(u), len(u))]) for _ in range(n)])


if __name__ == "__main__" and len(sys.argv) > 2:  # strict.py refs.json name=words.json ...
    import json
    refs = json.load(open(sys.argv[1]))
    for arg in sys.argv[2:]:
        name, path = arg.split("=", 1)
        words = json.load(open(path)); words = words["words"] if isinstance(words, dict) else words
        print(f"{name:26s}", json.dumps(clip_rate(refs, words), ensure_ascii=False))
elif __name__ == "__main__":
    # the two errors the skeleton scorer misses must count here
    assert text_rate("the CEO said", "the CIO said")["strict"]["wer"] > 0
    assert text_rate("కలం ఇవ్వు", "కాలం ఇవ్వు")["strict"]["cer"] > 0
    assert text_rate("కలం ఇవ్వు", "కాలం ఇవ్వు")["roman"]["cer"] > 0
    # a DiarBench reference reads as its normalized form; script-only differences pass the roman tier
    assert normalized("ఇది డిబేటబుల్(debatable) క్వశ్చన్(question).") == "ఇది debatable question"
    assert text_rate("ఇది డిబేటబుల్(debatable)", "ఇది debatable")["strict"]["wer"] == 0
    assert text_rate("मीटिंग है", "मीटिंग है।")["strict"]["wer"] == 0
    # clips: a perfect copy is 0; one wrong word and one dropped word count once each
    refs = [{"language": "x", "start": 0, "end": 5, "text": "रूमानियत में cultural determinism का बड़ा element था"},
            {"language": "y", "start": 6, "end": 9, "text": "two dry powders mixed"}]
    text = "रूमानियत में cultural determinism का बड़ा element था two dry powders mixed".split()
    words = [{"text": t, "start": 40.0 + i} for i, t in enumerate(text)]
    assert clip_rate(refs, words)["strict"]["all"]["wer"] == 0.0
    words[2]["text"], words = "natural", words[:-1]
    got = clip_rate(refs, words)["strict"]
    assert got["x"]["wer"] == 12.5 and got["y"]["wer"] == 25.0, got
    lo_hi = bootstrap([(5, 3, 100, 0), (4, 2, 100, 0), (6, 4, 100, 0)])
    assert lo_hi[0] == -2.0 and lo_hi[2] <= 0, lo_hi
    print("strict ok")
