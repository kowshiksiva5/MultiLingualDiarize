"""Accuracy regression test (release bar): on each held-out CS-FLEURS variant, every listed word and letter error of the
candidate must be no higher than the frozen baseline's and within the fixed bar, and its matched-word timing (share of
matched words inside their clip) no lower than the baseline's and at least 90%.
Usage: regression.py <refs.json> <variant>=<baseline transcript.json>,<candidate transcript.json> ...
Exits 1 if any check fails."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from truth import clock, rate  # noqa: E402

BAR = {"clean": {"all": 30.7, "hin-eng": 16.1, "tel-eng": 53.1, "cer:all": 11.1, "cer:hin-eng": 9.7, "cer:tel-eng": 12.6},
       "noisy": {"all": 37.1, "hin-eng": 20.0, "tel-eng": 63.3, "cer:all": 15.2, "cer:hin-eng": 11.7, "cer:tel-eng": 18.9}}
INSIDE_CLIP = 90.0


def measures(refs: list, path: str) -> dict:
    words = json.load(open(path))["words"]
    r = rate(refs, words)
    out = {k: r[k] for k in ("all", "hin-eng", "tel-eng")}
    out.update({f"cer:{k}": v for k, v in r["cer"].items()})
    out["inside_clip"] = clock(refs, words)["inside_clip"]
    return out


def check(variant: str, base: dict, cand: dict) -> list[str]:
    failed = []
    for key, cap in BAR[variant].items():
        if cand[key] > base[key]:
            failed.append(f"{variant} {key}: {cand[key]} above baseline {base[key]}")
        if cand[key] > cap:
            failed.append(f"{variant} {key}: {cand[key]} above bar {cap}")
    if cand["inside_clip"] < min(base["inside_clip"], 100.0) or cand["inside_clip"] < INSIDE_CLIP:
        failed.append(f"{variant} inside_clip: {cand['inside_clip']} (baseline {base['inside_clip']}, floor {INSIDE_CLIP})")
    return failed


def selfcheck() -> None:
    base = {**BAR["clean"], "inside_clip": 95.0}
    assert check("clean", base, dict(base)) == []
    worse = {**base, "tel-eng": 53.2}
    assert len(check("clean", base, worse)) == 2, check("clean", base, worse)
    assert check("clean", base, {**base, "inside_clip": 94.0}), "timing drop must fail"
    print("regression ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selfcheck"]:
        selfcheck()
        sys.exit()
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    refs = json.load(open(sys.argv[1]))
    failed = []
    for spec in sys.argv[2:]:
        variant, paths = spec.split("=", 1)
        base_path, cand_path = paths.split(",")
        base, cand = measures(refs, base_path), measures(refs, cand_path)
        print(variant, "baseline ", base)
        print(variant, "candidate", cand)
        failed += check(variant, base, cand)
    print("\n".join(failed) if failed else "PASS: every measure within the bar and no worse than the baseline")
    sys.exit(1 if failed else 0)
