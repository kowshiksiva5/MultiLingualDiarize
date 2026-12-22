"""mixscribe: transcribe recordings where people switch between Hindi, Telugu and English.

  mixscribe call.m4a                              audio in, transcript out: it decides how much work the recording needs
  mixscribe call.m4a --names "0=Asha,1=Me"        name the speakers once you know them (instant, nothing is decoded again)
  mixscribe focus call.mixscribe 05:10-05:50      decode the lines that matter several more times
  mixscribe selfcheck

Built and measured on Hindi, Telugu and English. --languages also takes the other languages the engine knows
(Tamil, Kannada, Malayalam, Bengali, Gujarati, Punjabi, Marathi, Odia, Urdu); those are not measured.
Everything runs on this Mac. The models are read from the local Hugging Face cache and the network is not used;
to fetch a missing model, run once with HF_HUB_OFFLINE=0.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before any model library is loaded: read models from disk, ask the network nothing

from . import audio, bodhan, denoise, pipeline, speakers  # noqa: E402
from .engines import HINGLISH, SRAVAANI_WRITES, TRANSLATE, WHISPER, Nemotron, native_opinion, prompt_for, second_opinion  # noqa: E402
from .text import script_of  # noqa: E402

CLEARLY, MIN_SHARED = 1.25, 20  # another engine is also run when it shares this much more with the first decode on some sample
ALSO = 0.5  # ... or when it shares at least half as many words as the best one over all samples: one more voter, a better transcript
INDIC_SCRIPTS = {"hi", "te", "ta", "kn", "ml", "bn", "gu", "pa", "or"}
# The script each Indic language is written in (text.script_of codes): what SraVaani is locked to and checked against.
WRITTEN_IN = {"hindi": "hi", "marathi": "hi", "telugu": "te", "tamil": "ta", "kannada": "kn", "malayalam": "ml",
              "bengali": "bn", "gujarati": "gu", "punjabi": "pa", "odia": "or"}
SPOKEN_NATIVE = 0.5  # share of SraVaani's words in an Indic script above which the talk is taken to be Indic speech
LANGUAGE_CODES = {"hindi": "hi", "telugu": "te", "tamil": "ta", "kannada": "kn", "malayalam": "ml", "bengali": "bn", "gujarati": "gu",
                  "punjabi": "pa", "odia": "or", "marathi": "mr", "urdu": "ur", "english": "en"}


def clock(t: float) -> str:
    return f"{int(t // 3600):d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}" if t >= 3600 else f"{int(t // 60):02d}:{int(t % 60):02d}"


def marked(words: list[dict]) -> str:
    """The words as text. A run no other decode heard is wrapped in ⟨ ⟩; after a bar, what another decode heard there."""
    out, i = [], 0
    while i < len(words):
        if words[i]["support"]:
            out.append(words[i]["text"])
            i += 1
            continue
        j = next((k for k in range(i + 1, len(words)) if words[k]["support"] or "other" in words[k]), len(words))
        run = " ".join(w["text"] for w in words[i:j])
        out.append(f"⟨{run} | {words[i]['other']}⟩" if "other" in words[i] else f"⟨{run}⟩")
        i = j
    return " ".join(out)


def render_markdown(words: list[dict], names: dict[int, str], title: str, receipt: dict, second: list[dict]) -> str:
    """Speaker turns with times. A word no other decode heard is wrapped in ⟨ ⟩: treat it as a guess.
    `second`: the second engines with their words on the transcript's own timeline."""
    lines = [f"# {title}", "",
             f"{receipt['confirmed_share']:.0%} of the words were heard by a second decode or by the second engine. "
             "⟨word⟩ marks one that was not; ⟨word | other⟩ also gives what another decode heard in its place. "
             "Stretches where the decodes still disagree are listed at the end.", ""]
    for turn in speakers.turns(words):
        who = names.get(turn["speaker"], f"Speaker {turn['speaker']}" if turn["speaker"] is not None else "Unknown")
        lines += [f"**[{clock(turn['start'])}] {who}:** {marked(turn['words'])}", ""]
    if receipt["not_settled"]:
        lines += ["## Check these by ear", "",
                  "These stretches still come out differently every time they are decoded. "
                  f"Below each: what the second engine ({receipt['second_engine']}) heard there.", ""]
        for span in receipt["not_settled"]:
            a, b = (seconds(x) for x in span.split("-"))
            there = [w for w in words if a <= w["start"] < b]
            heard = max(([w for w in engine["words"] if a <= w["start"] < b] for engine in second), key=lambda ws: pipeline.shared(ws, there))
            heard = " ".join(w["text"] for w in heard) or "(nothing)"
            lines += [f"- **{span}** second engine: {heard}", ""]
    return "\n".join(lines)


def render_srt(words: list[dict], names: dict[int, str]) -> str:
    cues, n = [], 0

    def stamp(t):
        return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d},{int(t % 1 * 1000):03d}"
    for turn in speakers.turns(words):
        for i in range(0, len(turn["words"]), 14):
            chunk = turn["words"][i:i + 14]
            n += 1
            who = names.get(turn["speaker"]) or ("" if turn["speaker"] is None else f"S{turn['speaker']}")
            line = " ".join(w["text"] for w in chunk)
            cues.append(f"{n}\n{stamp(chunk[0]['start'])} --> {stamp(chunk[-1]['end'])}\n{who + ': ' if who else ''}{line}\n")
    return "\n".join(cues)


def sample_windows(words: list[dict], duration: float, count: int = 4, length: float = 45.0) -> list[tuple[float, float]]:
    """`count` stretches spread over the recording, each where the first decode has the most words."""
    if duration <= count * length:
        return [(0.0, duration)]
    starts, out = np.array([w["start"] for w in words], dtype=float), []
    for k in range(count):
        grid = np.arange(k * duration / count, (k + 1) * duration / count - length + 0.1, 15.0)
        a = float(grid[int(np.argmax([((starts >= t) & (starts < t + length)).sum() for t in grid]))])
        out.append((a, a + length))
    return out


def fitting(shared: dict[str, list[int]]) -> list[str]:
    """Which second engines to run, by language: the one that shares the most words with the first decode over the
    samples, then any other that is the best on some sample and clearly ahead of it there (a recording in two
    parts), or that shares at least ALSO as many words as the best overall. On the mixed Hindi and Telugu test file
    Whisper in Telugu shared 0.6-0.7 as many as the Hindi-tuned engine and, run as well, lowered word error from
    32.1% to 30.7% (noisy copy 37.4% to 37.1%); Whisper in English shared 0.4 and is wrong for such talk."""
    ranked = sorted(shared, key=lambda language: -sum(shared[language]))
    wins = {x for x in ranked[1:] if sum(shared[x]) >= ALSO * sum(shared[ranked[0]])}
    for n, usual in enumerate(shared[ranked[0]]):
        top = max(shared, key=lambda language: shared[language][n])
        if shared[top][n] > CLEARLY * usual and shared[top][n] >= MIN_SHARED:
            wins.add(top)
    return ranked[:1] + [x for x in ranked[1:] if x in wins]


def second_engines(languages: list[str], wav: Path, words: list[dict], duration: float) -> dict:
    """The second engines for this recording, the best first. Each named language has an engine that fits it; a few
    samples are given to each, and `fitting` keeps the ones that share the most words with the first decode: one,
    or two when the recording is Hindi in one part and Telugu in another.
    Neither the script of the first decode nor a language detector can make this choice: the first engine sometimes
    writes Hindi or Telugu in Latin letters, and Whisper's detector calls Hindi full of English words English."""
    choices = {language: (HINGLISH, "en") if code == "hi" else (WHISPER, code) for language in languages if (code := LANGUAGE_CODES.get(language))}
    choices = choices or {"english": (WHISPER, "en")}
    shared, kept = {}, list(choices)
    if len(choices) > 1:
        windows = sample_windows(words, duration)
        for language, (model, code) in choices.items():
            heard = second_opinion(model, code, wav, windows, quick=True)
            shared[language] = [pipeline.shared(got, [w for w in words if a - 10 <= w["start"] < b + 10]) for got, (a, b) in zip(heard, windows)]
        kept = fitting(shared)
    print("second engine: " + ", ".join(f"{choices[x][0].split('/')[-1]} ({x})" for x in kept)
          + (f"; words shared with the first decode on each sample: {shared}" if shared else ""), flush=True)
    return {"shared_on_samples": shared,
            "engines": [{"engine": choices[x][0], "language": x, "words": second_opinion(*choices[x], wav, [(0.0, duration)])[0]} for x in kept]}


def claim(work: Path, src: Path, languages: list[str], terms: list[str]) -> dict:
    """Tie the work folder to one recording and its settings; returns its record ({'seconds': spent so far, ...}).
    Another recording is refused: its cached audio and decodes would be taken for this one's. The same recording
    with other languages or terms keeps its audio and speakers and loses its decodes, which depend on both."""
    with src.open("rb") as handle:
        now = {"source": src.name, "sha256": hashlib.file_digest(handle, "sha256").hexdigest(), "languages": languages, "terms": terms, "seconds": 0}
    record = work / "run.json"
    if record.exists():
        was = json.loads(record.read_text())
        if was["sha256"] != now["sha256"]:
            sys.exit(f"{work.parent} holds the work of another recording ({was['source']}). Give --out another folder, or delete that one.")
        if (was["languages"], was["terms"]) == (languages, terms):
            now["seconds"] = was["seconds"]
        else:
            for stale in [*work.glob("decode_*.json"), work / "second_engine.json", work / "sravaani.json", work / "bodhan.json", work / "english.json"]:
                stale.unlink(missing_ok=True)
            print("languages or terms changed since the last run: decoding again (audio and speakers are kept)")
    elif work.exists() and any(work.iterdir()):
        print(f"{work} was made before work folders were tied to a recording: taken as the work of {src.name}")
    work.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(now, ensure_ascii=False, indent=1))
    return now


def transcribe(args) -> Path:
    """Audio in, transcript out. Two decodes of the whole file and one by a second engine, a third decode wherever
    those two differ on a word, then more decodes only of the stretches that still do not confirm each other, until
    they do or a stretch has had MAX_DECODES. Every step is cached in work/, so a re-run (to name speakers, say)
    decodes nothing again."""
    src = Path(args.file).expanduser()
    out = Path(args.out).expanduser() if args.out else src.parent / f"{src.stem}.mixscribe"
    work = out / "work"
    languages = [x.strip().lower() for x in args.languages.split(",") if x.strip()]
    terms = [x.strip() for x in args.terms.split(",") if x.strip()] if args.terms else []
    if not src.is_file():
        sys.exit(f"no such file: {src}")
    if not languages or set(languages) - set(LANGUAGE_CODES):
        sys.exit(f"--languages takes any of: {', '.join(LANGUAGE_CODES)} (got: {args.languages})")
    try:
        names = {int(k): v for k, v in (pair.split("=") for pair in args.names.split(","))} if args.names else {}
    except ValueError:
        sys.exit('--names takes pairs like "0=Asha,1=Me"')
    t0 = time.time()

    run = claim(work, src, languages, terms)
    wavs = audio.prepare(src, work, ["raw", "hp"])
    samples = {name: audio.load(path) for name, path in wavs.items()}
    if len(samples["raw"]) < audio.SR:
        sys.exit(f"{src.name}: less than a second of audio")
    gain = work / "gain_db.txt"
    levels = {**audio.level_report(samples["raw"]), "gain_db": float(gain.read_text()) if gain.exists() else 0.0}
    duration = levels["seconds"]
    print(f"{src.name}: {clock(duration)}, speech {levels['speech_minus_floor_db']} dB over the noise floor"
          + (f", a very quiet recording: lifted {levels['gain_db']:.0f} dB" if levels["gain_db"] > 15 else ""))
    noisy = levels["speech_minus_floor_db"] < audio.NOISY_DB
    plans = pipeline.NOISY_PASS_PLANS if noisy else pipeline.PASS_PLANS
    if noisy:
        print("a noisy room: SraVaani and the third decode get a denoised copy", flush=True)

    diar_file = work / "speakers.npz"
    if args.no_speakers:
        diar = None
    elif diar_file.exists():
        diar = dict(np.load(diar_file, allow_pickle=False))
        diar = {"stride": float(diar["stride"]), "probs": diar["probs"]}
    else:
        diar = speakers.diarize(wavs["raw"])
        np.savez(diar_file, stride=diar["stride"], probs=diar["probs"])
        print(f"speakers: {diar['talk_seconds']} seconds of talk each")
    if diar is not None and not (diar["probs"] > 0.5).any():
        diar = None  # the speaker model found nobody: plan as if there were no speaker model, or no stretch would ever get more work
    activity = (diar["probs"] > 0.5).any(1) if diar else None
    stride = diar["stride"] if diar else 0.01

    prompt, cuts = prompt_for(languages, terms), pipeline.block_cuts(duration, activity, stride)
    state = {"engine": None, "primers": [], "native": any(lang != "english" for lang in languages)}
    passes, memo = {}, {}

    def decode(name, variant, first, **more):
        cache = work / f"decode_{name}.json"
        if not cache.exists() and state["engine"] is None:
            state["engine"] = Nemotron()
        got = pipeline.run_pass(state["engine"], samples[variant], prompt, first, activity, stride,
                                primers=state["primers"], native=state["native"], cache=cache, **more)
        if not any(pipeline.repeats(got, old) for old in passes.values()):  # a short recording decodes the same way twice: one voter
            passes[name] = got

    def full(n):
        variant, first = plans[n]
        print(f"decode {n + 1} of the whole recording ({variant} audio) ...", flush=True)
        decode(f"{variant}@{first:.0f}", variant, first, primer_first=n % 2 == 1)

    indic = {lang: WRITTEN_IN[lang] for lang in languages if lang in WRITTEN_IN}
    native_cache, bodhan_cache = work / "sravaani.json", work / "bodhan.json"
    # by language, not script: Marathi shares Hindi's script, and Bodhan's Hindi decoder is not a Marathi one
    bodhan_codes = [LANGUAGE_CODES[lang] for lang in languages if LANGUAGE_CODES.get(lang) in bodhan.BODHAN_WRITES]

    def opinion():
        heard = denoise.denoised(wavs["raw"], work / "dn.wav") if noisy else wavs["raw"]
        if native_cache.exists():
            return json.loads(native_cache.read_text())
        return native_opinion(heard, indic) if indic else []

    def untimed():
        if bodhan_cache.exists():
            return json.loads(bodhan_cache.read_text())
        if not bodhan_codes:
            return []
        try:
            return bodhan.words(wavs["raw"], bodhan_codes, bodhan_cache)
        except RuntimeError as failed:
            print(f"Bodhan left out: {failed}", flush=True)
            return []

    with concurrent.futures.ThreadPoolExecutor(2) as pool:  # beside the first decode, which keeps the GPU busy
        native, written_by_bodhan = pool.submit(opinion), pool.submit(untimed)
        full(0)
        native, written_by_bodhan = native.result(), written_by_bodhan.result()
    if noisy:
        samples["dn"] = audio.load(work / "dn.wav")
    if indic and not native_cache.exists():
        native_cache.write_text(json.dumps(native, ensure_ascii=False))
    first = passes[next(iter(passes))]["words"]
    share = lambda words: sum(script_of(w["text"]) in INDIC_SCRIPTS for w in words) / max(len(words), 1)
    # A first decode with next to no Indic script is English talk, or Indic talk the engine wrote in Latin letters, which
    # it then keeps doing when its own Latin lines are fed back as lead-ins (seen on the test file, 18 Dec 2026).
    # SraVaani writes Indic talk in its script and only English in Latin letters, so it tells the two apart and gives
    # the lead-ins in the right script.
    written, spoken = share(first) >= 0.05, share(native) >= SPOKEN_NATIVE
    state["native"] = state["native"] and (written or spoken)
    state["primers"] = pipeline.primers(first if written or not spoken else native, duration, state["native"])
    if state["native"] and not written:
        print(f"the first decode came out in Latin letters but SraVaani hears {share(native):.0%} Indic words: "
              "later decodes start from its lines", flush=True)
    full(1)

    cache = work / "second_engine.json"
    second = json.loads(cache.read_text()) if cache.exists() else None
    if not isinstance(second, dict):  # also redoes a cache written before the engine was picked by agreement
        second = second_engines(languages, wavs["raw"], first, duration)
        cache.write_text(json.dumps(second, ensure_ascii=False))
    for n, engine in enumerate(second["engines"]):
        passes["second engine" + (f" {n + 1}" if n else "")] = {"words": engine["words"], "spans": [[0.0, duration]], "witness": True}
    if native:
        passes["sravaani"] = {"words": native, "spans": [[0.0, duration]], "witness": True, "writes": SRAVAANI_WRITES}
    if written_by_bodhan:
        passes["bodhan"] = {"words": written_by_bodhan, "spans": [[0.0, duration]], "witness": True, "untimed": True,
                            "writes": bodhan.BODHAN_WRITES}

    fulls = 2
    for extra in range(pipeline.MAX_DECODES - 1):
        timed = pipeline.retime(passes, memo)
        words, blocks = pipeline.consensus(timed, cuts, activity, stride)
        todo = pipeline.unsettled(blocks)
        if not todo or extra == pipeline.MAX_DECODES - 2:
            break
        print(f"{sum(b - a for a, b in todo) / 60:.1f} min in {len(todo)} stretches not settled yet", flush=True)
        windows = [(a, min(b, duration)) for a, b in pipeline.repair_windows(todo, pipeline.REPAIR_CONTEXT[extra % len(pipeline.REPAIR_CONTEXT)])]
        if sum(b - a for a, b in windows) > pipeline.MOSTLY * duration and fulls < len(plans):
            full(fulls)
            fulls += 1
            continue
        variant = ("raw", "hp")[extra % 2]
        for a, b in windows:
            lead = [w for w in words if a - pipeline.LEAD <= w["start"] < a]
            decode(f"{variant}@{a:.0f}-{b:.0f}", variant, pipeline.WINDOW, start=a, end=b, primer_first=extra % 2 == 0,
                   lead=lead if len(lead) >= pipeline.MIN_LEAD_WORDS else ())
    if diar:
        speakers.assign(words, diar)

    english = None
    if args.english:
        cache = work / "english.json"
        if not cache.exists():
            state["engine"] = state["engine"] or Nemotron()
            rows = []
            for a, b in pipeline.plan_windows(duration):
                text = state["engine"].transcribe(samples["raw"][int(a * audio.SR):int(b * audio.SR)], TRANSLATE, timestamps=False)["text"]
                rows.append({"start": a, "end": b, "text": text})
            cache.write_text(json.dumps(rows, ensure_ascii=False))
        english = json.loads(cache.read_text())

    # the second engines on the transcript's own timeline: what they heard in a stretch is looked up by its times
    second = [{"engine": e["engine"], "language": e["language"], "words": timed["second engine" + (f" {n + 1}" if n else "")]["words"]}
              for n, e in enumerate(second["engines"])]
    voted = [b["agreement"] for b in blocks if b["voters"] >= 2 and b["speech"] >= 3]  # a silent block agrees with everything
    run["seconds"] += round(time.time() - t0)
    (work / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=1))
    receipt = {
        "file": src.name, "seconds": duration, "levels": levels, "denoised": noisy, "bodhan": bool(written_by_bodhan), "languages": languages, "terms": terms, "decodes": list(passes),
        "second_engine": ", ".join(e["engine"].split("/")[-1] for e in second), "words": len(words), "words_by_script": dict(collections.Counter(script_of(w["text"]) for w in words)),
        "mean_agreement": round(float(np.mean(voted)), 3) if voted else None,
        "confirmed_share": round(sum(1 for w in words if w["support"]) / max(len(words), 1), 3),
        "coverage": pipeline.coverage(words, activity, stride),
        "speech_but_few_words": [f"{clock(a)}-{clock(b)}" for a, b in pipeline.thin(blocks)],
        "most_decodes": max(b["voters"] for b in blocks) if blocks else 0,
        "not_settled": [f"{clock(a)}-{clock(b)}" for a, b in todo],
        "second_readings": sum(1 for w in words if "other" in w),
        "numbers_to_check": [{"at": clock(w["start"]), "text": w["text"], "confirmed_by": w["support"]} for w in pipeline.numbers(words)],
        "wall_seconds": run["seconds"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.json").write_text(json.dumps({"receipt": receipt, "blocks": blocks, "words": words, "second": second, "english": english}, ensure_ascii=False, indent=1))
    (out / "transcript.md").write_text(render_markdown(words, names, src.stem, receipt, second))
    (out / "transcript.srt").write_text(render_srt(words, names))
    if english:
        (out / "english.md").write_text(f"# {src.stem}: machine translation, not checked\n\n" + "\n\n".join(f"**[{clock(r['start'])}]** {r['text']}" for r in english))
    print(json.dumps({k: receipt[k] for k in ("words", "confirmed_share", "mean_agreement", "coverage", "speech_but_few_words", "not_settled", "wall_seconds")}))
    print(f"transcript: {out / 'transcript.md'}")
    return out


def seconds(stamp: str) -> float:
    total = 0.0
    for part in stamp.strip().split(":"):
        total = total * 60 + float(part)
    return total


def focus_plans(start: float, variants: list[str], decodes: int) -> list[tuple[str, float]]:
    """(audio variant, where the decode starts) for each extra decode: every variant from four distances before the
    passage. Near the start of a recording several of those begin at 0 s and would be one decode made twice, so
    each pair is listed once."""
    plans = []
    for before in (110.0, 80.0, 140.0, 50.0):
        for variant in variants:
            if (plan := (variant, max(0.0, start - before))) not in plans:
                plans.append(plan)
    return plans[:decodes]


def focus(args) -> Path:
    """Decode one passage several more times, each with different audio and a different amount of talk before it,
    and show where the decodes agree. For the lines that matter: a number, a promise, a name."""
    out = Path(args.folder).expanduser()
    if not (out / "transcript.json").exists():
        sys.exit(f"{out} is not the output folder of a finished run")
    doc = json.loads((out / "transcript.json").read_text())
    try:
        start, end = (seconds(x) for x in args.span.split("-"))
    except ValueError:
        sys.exit("give the passage as mm:ss-mm:ss")
    duration = doc["receipt"]["seconds"]
    if not 0 <= start < end <= duration + 1:
        sys.exit(f"{args.span} is not inside the recording, which is {clock(duration)} long")
    samples = {path.stem: audio.load(path) for path in sorted((out / "work").glob("*.wav"))}
    prompt, engine, reads = prompt_for(doc["receipt"]["languages"], doc["receipt"].get("terms")), Nemotron(), {}
    for variant, a in focus_plans(start, sorted(samples), args.decodes):
        lead = [w for w in doc["words"] if a - pipeline.LEAD <= w["start"] < a]
        got = pipeline.run_pass(engine, samples[variant], prompt, pipeline.WINDOW, None, 0.01, start=a, end=min(duration, end + 15.0),
                                lead=lead if len(lead) >= pipeline.MIN_LEAD_WORDS else (), log=lambda _: None)
        reads[f"{variant}, {start - a:.0f} s of talk before"] = got
    timed = {name: [w for w in read["words"] if start <= w["start"] < end] for name, read in pipeline.retime(reads).items()}
    words, _ = pipeline.consensus({name: {"words": said, "spans": [[start, end]]} for name, said in timed.items()}, [start, end])
    second = doc.get("second") or json.loads((out / "work" / "second_engine.json").read_text())["engines"]
    lines = [f"# {clock(start)} to {clock(end)}: {len(reads)} more decodes", "",
             "The decode that agrees most with the others. The number after a word is how many of the other decodes have it.", "",
             " ".join(f"{w['text']}[{w['support']}]" for w in words), "",
             *(f"Second engine ({e['engine'].split('/')[-1]}): " + " ".join(w["text"] for w in e["words"] if start <= w["start"] < end) for e in second), "",
             "Each decode:", ""]
    lines += [f"- **{name}:** {' '.join(w['text'] for w in said)}" for name, said in timed.items()]
    path = out / f"focus_{int(start):04d}_{int(end):04d}.md"
    path.write_text("\n".join(lines))
    print("\n".join(lines))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(prog="mixscribe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe", help="transcribe one recording (the default: `mixscribe call.m4a`)")
    t.add_argument("file")
    t.add_argument("--out", help="output folder (default: <file>.mixscribe next to the recording)")
    t.add_argument("--languages", default="hindi,telugu,english", help="languages that may be spoken, comma separated (default: hindi,telugu,english, which covers any mix of the three)")
    t.add_argument("--terms", help="names and jargon to bias toward, comma separated")
    t.add_argument("--names", help='speaker names once you know them, e.g. "0=Asha,1=Me"; re-running is instant')
    t.add_argument("--english", action="store_true", help="also write a machine English translation")
    t.add_argument("--no-speakers", action="store_true", help="skip speaker labels")
    f = sub.add_parser("focus", help="decode one passage several more times and show where the decodes agree")
    f.add_argument("folder", help="output folder of an earlier run")
    f.add_argument("span", help="mm:ss-mm:ss")
    f.add_argument("--decodes", type=int, default=8)
    sub.add_parser("selfcheck", help="run the built-in checks (no model needed)")
    argv = sys.argv[1:]
    if argv and argv[0] not in ("transcribe", "focus", "selfcheck", "-h", "--help"):
        argv = ["transcribe"] + argv
    args = parser.parse_args(argv)
    if args.cmd == "selfcheck":
        from .selfcheck import run
        sys.exit(run())
    try:
        {"transcribe": transcribe, "focus": focus}[args.cmd](args)
    except Exception as error:
        if type(error).__name__ != "LocalEntryNotFoundError" and "LocalEntryNotFoundError" not in str(error):
            raise
        sys.exit("A model this needs is not on this Mac yet. Run once with HF_HUB_OFFLINE=0 in front of the command to "
                 "download it from Hugging Face (speech model 22 GB, second engines 3 GB and 2 GB, SraVaani 1 GB, speaker model under 1 GB).")


if __name__ == "__main__":
    main()
