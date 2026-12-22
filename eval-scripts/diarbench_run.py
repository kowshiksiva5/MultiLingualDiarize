"""Run one mixscribe version over a DiarBench set and score it. Resumable: a sample with a finished transcript is
skipped. Audio comes from `diarbench.py export`; outputs go to eval-data/diarbench/runs/<name>/ (git-ignored), scores
to eval-data/diarbench/scores/<name>-<set>.json.

Usage: diarbench_run.py run <name> <tune|heldout> [--code <folder holding a mixscribe package>] [--languages Telugu,Hindi]
       diarbench_run.py score <name> <tune|heldout>
       diarbench_run.py judge <base> <new> <tune|heldout> <tuning base> <tuning new>
       diarbench_run.py pace <base> <new> --code-base <folder> --code-new <folder>
       diarbench_run.py memory <name> --code <folder>
pace: the two versions timed back to back (base, new, new, base) on PACE_SAMPLES, so both see the same machine load;
judge then takes that ratio for speed (his rule, 20 Dec: if the held-out timing fails, re-time paired under equal load).
memory: the MEMORY_EACH longest held-out samples per language, run with the whole-tree meter into runs/mem-<name>/;
judge takes the memory gate from there (his call, 21 Dec: the 48 GB gate counts every process of a run).
The frozen baseline: --code with `git archive baseline-16dec mixscribe` unpacked (council final edit 1)."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diarbench import DATA, LANGUAGES, manifest, reference, samples  # noqa: E402
from strict import text_rate  # noqa: E402
from treemem import Peak  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS, SCORES = DATA / "runs", DATA / "scores"


def option(args: list[str], name: str, default=None):
    return args[args.index(name) + 1] if name in args else default


PACE_SEED, PACE_EACH = 20261220, 3  # samples per language for pace, fixed before any held-out timing was judged


def pace_samples() -> list[dict]:
    import random
    pick = random.Random(PACE_SEED)
    return [item for language in LANGUAGES for item in pick.sample(manifest()["languages"][language]["heldout"], PACE_EACH)]


MEMORY_EACH = 2  # memory grows with length, so the longest samples bound it
# ... and in a noisy room the noise filter runs beside the engines: the longest held-out sample per language that
# mixscribe called a noisy room (8bc5adb run logs; the four longest are all quiet rooms)
MEMORY_NOISY = ("hindi_052", "telugu_056")


def memory_samples() -> list[dict]:
    held = {language: manifest()["languages"][language]["heldout"] for language in LANGUAGES}
    return ([item for items in held.values() for item in items if item["sample_id"] in MEMORY_NOISY]
            + [item for items in held.values() for item in sorted(items, key=lambda i: -i["seconds"])[:MEMORY_EACH]])


def run_one(item: dict, out: Path, code: Path) -> dict:
    """One mixscribe run of a sample into `out`; writes and returns its stats."""
    wav = DATA / "audio" / f"{item['sample_id']}.wav"
    if not wav.exists():
        sys.exit(f"missing {wav}: run diarbench.py export first")
    out.mkdir(parents=True, exist_ok=True)
    launch = f"import sys; sys.path.insert(0, {str(code)!r}); from mixscribe.cli import main; main()"
    started = time.time()
    with open(out / "run.log", "w") as log:
        # run from the code's own folder: mixscribe starts its second engines as `python -m mixscribe.engines`, and
        # Python looks in the current folder first, so from the repo they would load the repo's copy (as the
        # baseline's first sample did, 18 Dec; its Whisper code was unchanged)
        done = subprocess.Popen(["/usr/bin/time", "-l", sys.executable, "-c", launch, str(wav), "--out", str(out)],
                                stdout=log, stderr=subprocess.STDOUT, cwd=code, env={**os.environ, "PYTHONPATH": str(code)})
        with Peak(done.pid) as tree:
            done.wait()
    took = time.time() - started
    # peak footprint, not resident size: resident size leaves out the model weights MLX keeps in GPU memory
    peak = re.search(r"(\d+)\s+peak memory footprint", (out / "run.log").read_text())
    stats = {"seconds": round(took, 1), "audio_seconds": item["seconds"], "exit": done.returncode,
             "peak_gb": round(int(peak.group(1)) / 1e9, 1) if peak else None, "tree_peak_gb": round(tree.peak / 1e9, 3),
             "tree_parts_gb": {name: round(b / 1e9, 2) for name, b in sorted(tree.parts.items(), key=lambda x: -x[1])},
             "tree_most_gb": {name: round(b / 1e9, 2) for name, b in sorted(tree.most.items(), key=lambda x: -x[1])},
             "load": round(os.getloadavg()[1], 1)}
    (out / "stats.json").write_text(json.dumps(stats))
    return stats


def run(name: str, which: str, code: Path, languages: tuple[str, ...]) -> None:
    items = [item for language in languages for item in manifest()["languages"][language][which]]
    for n, item in enumerate(items, 1):
        out = RUNS / name / item["sample_id"]
        if (out / "transcript.json").exists():
            continue
        got = run_one(item, out, code)
        print(f"[{n}/{len(items)}] {item['sample_id']} exit {got['exit']} in {got['seconds'] / 60:.1f} min "
              f"({got['seconds'] / item['seconds']:.2f}x audio)", flush=True)


def pace(base_name: str, new_name: str, base_code: Path, new_code: Path) -> dict:
    """Wall-time ratio new / base from back-to-back runs (base, new, new, base) of PACE_SAMPLES; resumable."""
    folder, totals = RUNS / f"pace-{new_name}", {"base": 0.0, "new": 0.0}
    for item in pace_samples():
        for turn, (side, code) in enumerate([("base", base_code), ("new", new_code), ("new", new_code), ("base", base_code)]):
            out = folder / item["sample_id"] / f"{turn}-{side}"
            done = json.loads((out / "stats.json").read_text()) if (out / "transcript.json").exists() else run_one(item, out, code)
            totals[side] += done["seconds"]
            print(f"pace {item['sample_id']} {turn}-{side}: {done['seconds']:.0f} s, load {done.get('load')}", flush=True)
    result = {"base": base_name, "new": new_name, "samples": [i["sample_id"] for i in pace_samples()], **totals,
              "wall_ratio": round(totals["new"] / totals["base"], 4)}
    (folder / "pace.json").write_text(json.dumps(result, indent=1))
    return result


def transcript_text(path: Path) -> str:
    doc = json.loads(path.read_text())
    words = doc["words"] if isinstance(doc, dict) else doc
    return " ".join(w["text"] for w in sorted(words, key=lambda w: w["start"]))


def score(name: str, which: str) -> dict:
    """Pooled per recording (a recording's samples summed), then per language: letter and word edits over reference
    size, on both tiers. Units are kept for the paired bootstrap."""
    out = {"name": name, "set": which, "languages": {}}
    for language in LANGUAGES:
        wanted = {item["sample_id"]: item["recording_id"] for item in manifest()["languages"][language][which]}
        units, missing = {}, []
        for sample in samples(language):
            if sample["sample_id"] not in wanted:
                continue
            path = RUNS / name / sample["sample_id"] / "transcript.json"
            if not path.exists():
                missing.append(sample["sample_id"])
                continue
            r = text_rate(reference(sample), transcript_text(path))
            unit = units.setdefault(wanted[sample["sample_id"]], {tier: {"word_edits": 0, "words": 0, "letter_edits": 0, "letters": 0} for tier in r})
            for tier, counts in r.items():
                for key in unit[tier]:
                    unit[tier][key] += counts[key]
        if not units:
            continue
        total = {tier: {key: sum(u[tier][key] for u in units.values()) for key in ("word_edits", "words", "letter_edits", "letters")} for tier in ("strict", "roman")}
        out["languages"][language] = {
            "recordings": len(units), "missing": missing,
            **{tier: {"wer": round(100 * t["word_edits"] / t["words"], 2), "cer": round(100 * t["letter_edits"] / t["letters"], 2)} for tier, t in total.items()},
            "units": units}
    SCORES.mkdir(exist_ok=True)
    (SCORES / f"{name}-{which}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def power(base: dict, new: dict, language: str = "Telugu", tier: str = "strict", heldout: int | None = None) -> dict:
    """The power gate (council plan): from the paired per-recording CER differences of two tuning-set runs, the
    smallest difference the held-out set can show at 95% confidence and 80% power. Superiority is claimed only if this
    is at most 2 CER points; else the result is reported as non-inferiority plus the measured effect."""
    a, b = base["languages"][language]["units"], new["languages"][language]["units"]
    shared = sorted(set(a) & set(b))
    diffs = [100 * (b[r][tier]["letter_edits"] / b[r][tier]["letters"] - a[r][tier]["letter_edits"] / a[r][tier]["letters"]) for r in shared]
    n = heldout or len({i["recording_id"] for i in manifest()["languages"][language]["heldout"]})
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan")
    mde = (1.96 + 0.84) * sd / np.sqrt(n)
    return {"language": language, "tier": tier, "tuning_recordings": len(shared), "mean_diff": round(float(np.mean(diffs)), 2),
            "sd_diff": round(sd, 2), "heldout_recordings": n, "mde": round(float(mde), 2), "superiority_possible": bool(mde <= 2.0)}


MARGINS = {"cer": 0.3, "wer": 0.5}  # council plan-vfinal: non-inferiority margins, strict tier, points over the baseline
MEASURES = {"cer": ("letter_edits", "letters"), "wer": ("word_edits", "words")}


def holm(pvalues: dict, alpha: float = 0.05) -> dict:
    """Holm step-down: which claims hold, by name."""
    held, order = {}, sorted(pvalues, key=pvalues.get)
    for i, name in enumerate(order):
        held[name] = pvalues[name] <= alpha / (len(order) - i) and all(held[o] for o in order[:i])
    return held


def judge(base_name: str, new_name: str, which: str, tune_base: str, tune_new: str, memory_run: str | None = None) -> dict:
    """The held-out verdict fixed before any held-out result (HANDOFF, 19 Dec): per language, recording-level paired
    bootstrap of new minus base. Non-inferior when the upper bound is within MARGINS on the strict tier. Superiority
    only where the tuning-set power gate allows (MDE <= 2) and Holm over those claims holds. Gates compare unrounded
    values. `memory_run`: the run whose whole-tree peaks count (default mem-<new>), for a memory fix made after the
    accuracy run."""
    from strict import bootstrap, bootstrap_p
    base, new = score(base_name, which), score(new_name, which)
    tb, tn = score(tune_base, "tune"), score(tune_new, "tune")
    rows, pvalues = [], {}
    # a recording or sample missing from either run would leave the pairs without a trace, and a recording with only
    # some of its samples would be scored against a smaller reference
    wanted = {language: {item["recording_id"] for item in manifest()["languages"][language][which]} for language in LANGUAGES}
    complete = all(set(run["languages"].get(language, {}).get("units", {})) == wanted[language] and not run["languages"][language]["missing"]
                   for run in (base, new) for language in LANGUAGES)
    for language in LANGUAGES:
        a, b = base["languages"][language]["units"], new["languages"][language]["units"]
        shared = sorted(set(a) & set(b))
        for tier in ("strict", "roman"):
            for measure, (edits, size) in MEASURES.items():
                units = [(a[r][tier][edits], b[r][tier][edits], a[r][tier][size], 0) for r in shared]
                diff, low, high = bootstrap(units, digits=None)
                row = {"language": language, "tier": tier, "measure": measure, "recordings": len(shared),
                       "diff": round(diff, 2), "low": round(low, 2), "high": round(high, 2)}
                if tier == "strict":
                    row["non_inferior"] = high <= MARGINS[measure]
                if measure == "cer" and power(tb, tn, language, tier)["superiority_possible"]:
                    pvalues[f"{language} {tier} {measure}"] = bootstrap_p(units)
                rows.append(row)
    held = holm(pvalues)
    stats = lambda name: {p.parent.name: json.loads(p.read_text()) for p in (RUNS / name).glob("*/stats.json")}
    sb, sn = stats(base_name), stats(new_name)
    paired = [k for k in sn if k in sb]
    wall = sum(sn[k]["seconds"] for k in paired) / sum(sb[k]["seconds"] for k in paired) if paired else None
    ran = all(s["exit"] == 0 for s in [*sb.values(), *sn.values()])
    # memory: the whole-tree peak of the memory runs, else of the run itself if every sample has one; the old
    # top-process peak_gb missed the child processes, so it no longer counts
    mem = stats(memory_run or f"mem-{new_name}") or sn
    measured = {i["sample_id"] for i in memory_samples()} <= set(mem) and all(s.get("tree_peak_gb") and s["exit"] == 0 for s in mem.values())
    peak = max(s["tree_peak_gb"] for s in mem.values()) if measured else None
    # an unmeasured speed or memory fails: no stats means the runs were not timed
    paced = RUNS / f"pace-{new_name}" / "pace.json"
    paced = json.loads(paced.read_text()) if paced.exists() and json.loads(paced.read_text())["base"] == base_name else None
    speed = paced["wall_ratio"] if paced and wall is not None and wall > 1.25 else wall
    verdict = (complete and ran and all(r.get("non_inferior", True) for r in rows) and speed is not None and speed <= 1.25
               and peak is not None and peak <= 48)
    return {"rows": rows, "superiority": {k: {"p": pvalues[k], "holds": held[k]} for k in pvalues}, "complete": complete, "all_exit_0": ran,
            "wall_ratio": wall and round(wall, 3), "paced_wall_ratio": paced and paced["wall_ratio"], "tree_peak_gb": peak, "pass": verdict}


def selfcheck() -> None:
    assert holm({"a": 0.01, "b": 0.04}) == {"a": True, "b": True} and holm({"a": 0.03, "b": 0.04}) == {"a": False, "b": False}
    assert holm({"a": 0.001, "b": 0.03, "c": 0.04}) == {"a": True, "b": False, "c": False}
    unit = lambda e: {"strict": {"letter_edits": e, "letters": 100, "word_edits": 0, "words": 1}}
    base = {"languages": {"Telugu": {"units": {"r1": unit(20), "r2": unit(30), "r3": unit(40)}}}}
    new = {"languages": {"Telugu": {"units": {"r1": unit(18), "r2": unit(27), "r3": unit(38)}}}}
    got = power(base, new, heldout=42)
    assert got["mean_diff"] == -2.33 and got["sd_diff"] == 0.58 and got["mde"] == 0.25, got
    print("diarbench_run ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selfcheck"]:
        selfcheck()
        sys.exit()
    args = sys.argv[1:]
    if args[:1] == ["judge"] and len(args) in (6, 8):  # judge <base> <new> <set> <tuning base> <tuning new> [--memory <run>]
        sys.path.insert(0, str(Path(__file__).parent))
        print(json.dumps(judge(*args[1:6], memory_run=option(args, "--memory")), indent=1))
        sys.exit()
    if args[:1] == ["pace"] and len(args) == 7:  # pace <base> <new> --code-base <folder> --code-new <folder>
        print(json.dumps(pace(args[1], args[2], Path(option(args, "--code-base")).resolve(), Path(option(args, "--code-new")).resolve())))
        sys.exit()
    if args[:1] == ["memory"] and len(args) in (4, 6):  # memory <name> --code <folder> [--only id,id]
        code, only = Path(option(args, "--code")).resolve(), option(args, "--only")
        for item in memory_samples():
            if only and item["sample_id"] not in only.split(","):
                continue
            # a second run of a sample decodes nothing (every decode is cached in work/) and would record a peak near zero
            folder = RUNS / f"mem-{args[1]}" / item["sample_id"]
            if (folder / "stats.json").exists():
                print(f"memory {item['sample_id']}: measured already", flush=True)
                continue
            if (folder / "work").exists():
                sys.exit(f"{folder} holds a stopped run: move it aside before measuring again")
            got = run_one(item, RUNS / f"mem-{args[1]}" / item["sample_id"], code)
            print(f"memory {item['sample_id']} ({item['seconds'] / 60:.0f} min): tree peak {got['tree_peak_gb']} GB, "
                  f"top process {got['peak_gb']} GB, exit {got['exit']}", flush=True)
        sys.exit()
    if len(args) < 3 or args[0] not in ("run", "score"):
        sys.exit(__doc__)
    command, name, which = args[:3]
    if command == "run":
        code = Path(option(args, "--code", str(ROOT))).resolve()
        run(name, which, code, tuple(option(args, "--languages", ",".join(LANGUAGES)).split(",")))
    result = score(name, which)
    for language, r in result["languages"].items():
        print(f"{name} {which} {language}: recordings {r['recordings']} missing {len(r['missing'])} | "
              f"strict WER {r['strict']['wer']} CER {r['strict']['cer']} | roman WER {r['roman']['wer']} CER {r['roman']['cer']}")
