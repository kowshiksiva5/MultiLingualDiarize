"""Two scored runs of the same recordings, compared recording by recording. Usage: paired.py <old> <new> <tune|heldout>
Prints pooled strict letter and word error, the difference and its 95% interval (5,000 resamples of the recordings)."""
import json
import random
import sys
from pathlib import Path

SCORES = Path(__file__).resolve().parent.parent / "eval-data/diarbench/scores"


def compare(old: dict, new: dict, unit: str) -> tuple[float, float, float, float, int, int]:
    keys = sorted(new)
    assert keys == sorted(old), "the two runs do not hold the same recordings"

    def rate(scores, chosen):
        return 100 * sum(scores[k]["strict"][f"{unit}_edits"] for k in chosen) / sum(scores[k]["strict"][f"{unit}s"] for k in chosen)
    rng = random.Random(7)
    diffs = sorted(rate(new, some) - rate(old, some) for some in ([rng.choice(keys) for _ in keys] for _ in range(5000)))
    return (rate(old, keys), rate(new, keys), diffs[125], diffs[4874],
            sum(rate(new, [k]) < rate(old, [k]) for k in keys), sum(rate(new, [k]) > rate(old, [k]) for k in keys))


if __name__ == "__main__":
    old, new = (json.loads((SCORES / f"{name}-{sys.argv[3]}.json").read_text())["languages"] for name in sys.argv[1:3])
    for language in new:
        for unit in ("letter", "word"):
            a, b, low, high, better, worse = compare(old[language]["units"], new[language]["units"], unit)
            print(f"{language:7} {unit:6} {a:6.2f} -> {b:6.2f}  {b - a:+.2f} [{low:+.2f}, {high:+.2f}]  better {better}, worse {worse}")
