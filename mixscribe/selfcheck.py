"""Checks that need no model or recording: `mixscribe selfcheck`. Fails loudly if the text, audio or consensus logic breaks."""
import contextlib
import io
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import pipeline, speakers
from .cli import claim, fitting, focus_plans, marked, render_srt, sample_windows
from .engines import looping_tail, prompt_for, reread_tail
from .text import collapse_loops, english_for, loop_share, norm, script_of, script_runs, skeleton


def run() -> int:
    # Indic vowel signs survive normalisation (the classic \w bug drops them and inflates scores).
    assert norm("मीटिंग, में!") == "मीटिंग में" and norm("జీతం.") == "జీతం"
    # One key for a word whatever script it was written in.
    assert skeleton("meeting") == skeleton("मीटिंग") == skeleton("మీటింగ్") == "mtng"
    assert skeleton("company") == skeleton("कंपनी") == skeleton("కంపెనీ")
    assert script_of("बात") == "hi" and script_of("జీతం") == "te" and script_of("salary") == "latin"
    assert [skeleton(w) for w in "मीटिंग में salary की बात हुई".split()] == [skeleton(w) for w in "meeting में सैलरी की baat hui".split()]
    # Figures keep every digit: 10 is not 100, 1.5 is not 15; a thousands comma changes nothing.
    assert len({skeleton(n) for n in ("10", "100", "1000", "1.5", "15", "11", "1")}) == 7 and skeleton("1,000") == skeleton("1000")
    assert skeleton("coffee") == skeleton("cofee")  # doubled letters still fold
    # an untimed engine writes English in Indic script: Latin spelling comes from a decode only for English words
    assert english_for("first", "फर्स्ट") and english_for("school", "స్కూల్") and not english_for("mere", "मेरे")
    assert not english_for("hain", "हैं") and not english_for("andi", "అండి") and not english_for("anna", "అన్న")
    # Loops are seen and collapsed; normal speech is not flagged.
    assert loop_share("we were doing " * 50) > 0.9 and loop_share("so the plan is to talk to him next week about it") == 0
    assert len(collapse_loops("we were doing, " * 40)) < 40
    assert looping_tail(list(range(50)) + [7, 8, 9] * 12) == 33 and looping_tail(list(range(50)) + [7, 7, 7, 7]) == 0
    # A long passage written out a second time is cut back to the end of its first copy; ordinary text is left alone.
    passage = list(range(1000, 1170))
    assert reread_tail(list(range(60)) + passage + passage[:40]) == 40 and reread_tail(list(range(60)) + passage) == 0

    # Windows tile the recording exactly.
    for duration in (50.0, 200.0, 1919.1, 7570.0):
        windows = pipeline.plan_windows(duration)
        assert windows[0][0] == 0.0 and windows[-1][1] == duration
        assert all(a[1] == b[0] for a, b in zip(windows, windows[1:]))
        assert all(b - a <= pipeline.WINDOW * 4 / 3 + 1 for a, b in windows)

    # A pass is a chain: a window that fails with its lead-in is retried plain, an early stop or a loop resumes from the
    # last word, and a stretch nothing decodes is left out of the spans instead of being counted as silence.
    class Scripted:
        """Speaks two words a second, each named after its time; misbehaves where the script says so."""
        def __init__(self, script):
            self.script, self.calls = script, []

        def transcribe(self, clip, prompt, offset=0.0, lead_text="", lead_seconds=0.0):
            start, end = offset + lead_seconds, offset + len(clip) / pipeline.SR
            how = self.script.get((round(start), bool(lead_text)), "ok")
            self.calls.append((round(start), bool(lead_text), how))
            stop = {"ok": end, "early": start + 60, "loop": start + 40, "gist": start + 3}[how]
            times = np.arange(offset, stop - 0.01, 0.5)
            return {"text": "", "stopped": "loop" if how == "loop" else "end",
                    "words": [{"text": f"w{int(t * 2)}", "start": float(t), "end": float(t) + 0.4} for t in times]}
    sound = np.zeros(int(400 * pipeline.SR), dtype=np.float32)
    for script, spans in (({}, [[0.0, 180.0], [180.0, 400.0]]),
                          ({(180, True): "gist"}, [[0.0, 180.0], [180.0, 400.0]]),
                          ({(0, False): "early", (240, True): "loop"}, None),
                          ({(180, True): "gist", (180, False): "gist"}, [[0.0, 180.0], [240.0, 400.0]])):
        engine = Scripted(script)
        got = pipeline.run_pass(engine, sound, "", 180.0, None, 0.01, log=lambda *_: None)
        names = [w["text"] for w in got["words"]]
        assert len(names) == len(set(names)) and names == sorted(names, key=lambda n: int(n[1:])), "a chained pass repeats or reorders words"
        covered = sum(b - a for a, b in got["spans"])
        assert abs(len(names) - 2 * covered) <= 2 * len(got["spans"]), (script, len(names), got["spans"])
        if spans:
            assert got["spans"] == spans, (script, got["spans"])
        else:
            assert got["spans"][0] == [0.0, 59.9] and got["spans"][-1][1] == 400.0 and covered > 399, got["spans"]
    assert (180, False, "gist") in engine.calls
    # A window with nothing before it gets a primer from another part of the recording, never one cut from itself.
    spoken = [{"text": "बात" if i % 2 else "meeting", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(800)]
    found = pipeline.primers(spoken, 400.0, native=True)
    assert len(found) == 3 and found[0]["end"] < 100 < found[1]["start"] < 300 < found[2]["start"], found
    assert not pipeline.primers([w for w in spoken if w["text"] == "meeting"], 400.0, native=True)  # no Indic script: not a primer here
    engine = Scripted({(0, False): "gist"})
    got = pipeline.run_pass(engine, sound, "", 180.0, None, 0.01, primers=found, log=lambda *_: None)
    assert got["spans"][0][0] == 0.0 and engine.calls[0][:2] == (0, True) and len(sound) / pipeline.SR - got["spans"][-1][1] < 1
    # One stretch decoded again: it starts from the given lead-in, and only its own words and span come back.
    engine = Scripted({})
    lead = [{"text": f"w{int(t * 2)}", "start": float(t), "end": float(t) + 0.4} for t in np.arange(180.0, 200.0, 0.5)]
    got = pipeline.run_pass(engine, sound, "", 180.0, None, 0.01, start=200.0, end=300.0, lead=lead, log=lambda *_: None)
    assert got["spans"] == [[200.0, 300.0]] and engine.calls[0][:2] == (200, True)
    assert 200.0 <= got["words"][0]["start"] < 201.0 and 299.0 <= got["words"][-1]["start"] < 300.0
    assert pipeline.crammed([{"start": 10.0 + i * 0.1} for i in range(90)]) and not pipeline.crammed([{"start": i * 0.3} for i in range(90)])

    # Decodes that agree on the words but not on where they sit are moved onto one timeline before they are compared.
    said = [a + b + c for a in "bdfgk" for b in "lmnrt" for c in "sjvd"]
    def placed(shift_from=None, shift=0.0):
        return {"words": [{"text": w, "start": i * 0.3 + (shift if shift_from is not None and i >= shift_from else 0.0),
                           "end": i * 0.3 + 0.2 + (shift if shift_from is not None and i >= shift_from else 0.0)} for i, w in enumerate(said)],
                "spans": [[0.0, 80.0]]}
    moved = pipeline.retime({"a": placed(), "b": placed(40, 40.0), "c": placed()})
    assert max(abs(x["start"] - y["start"]) for x, y in zip(moved["a"]["words"], moved["b"]["words"])) < 0.5
    assert max(abs(x["start"] - i * 0.3) for i, x in enumerate(moved["a"]["words"])) < 0.5  # the two that agreed stay put
    both = pipeline.retime({"a": placed(), "b": placed(40, 40.0)})
    assert max(abs(x["start"] - y["start"]) for x, y in zip(both["a"]["words"], both["b"]["words"])) < 0.5
    # One wrong pairing is dropped; it must not pile the words after it onto a single instant.
    assert pipeline._rising([1.0, 2.0, 9.0, 3.0, 4.0, 4.0, 5.0]) == [0, 1, 3, 4, 5, 6]
    # an untimed engine (Bodhan) takes its times from the decodes and never gives them; its Indic-script English
    # gets the decode's Latin spelling, its Hindi stays Hindi
    timed_words = [{"text": t, "start": i * 0.4, "end": i * 0.4 + 0.3} for i, t in enumerate("यह trailer बहुत अच्छा hain dekho".split())]
    bodhan_words = [{"text": t, "start": 20.0 + i, "end": 20.5 + i} for i, t in enumerate("यह ट्रेलर बहुत अच्छा हैं देखो".split())]
    lined_up = pipeline.retime({"a": {"words": timed_words, "spans": [[0, 30]]}, "b": {"words": bodhan_words, "spans": [[0, 30]], "witness": True, "untimed": True}})
    assert [w["start"] for w in lined_up["a"]["words"]] == [w["start"] for w in timed_words] and abs(lined_up["b"]["words"][3]["start"] - 1.2) < 0.01
    assert [w["text"] for w in pipeline.latin_english(lined_up)["b"]["words"]] == "यह trailer बहुत अच्छा हैं देखो".split()
    hindi, telugu_letters = [{"text": t} for t in "यह बहुत अच्छा है".split()], [{"text": t} for t in "యహ బహుత్ అచ్ఛా హై".split()]
    assert pipeline._same_script(hindi, [hindi]) and not pipeline._same_script(telugu_letters, [hindi, hindi])
    assert not pipeline._same_script(hindi, [hindi, telugu_letters])  # the others hear two Indic languages there
    looped = [{"text": t} for t in "यह बहुत अच्छा है".split() + ["कर्मचारी"] * 69]
    talk = [{"text": f"word{chr(97 + i % 26)}{chr(97 + i // 26)}"} for i in range(60)]
    assert pipeline._loops(looped) and not pipeline._loops(talk + [{"text": "bye"}] * 7)  # a few real repeats are talk
    # a child engine ends once the run that started it is gone
    waits = "import sys, time; sys.path.insert(0, sys.argv[1]); from mixscribe.child import stop_with_parent; stop_with_parent(0.1); print('up', flush=True); time.sleep(30)"
    starts = f"import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', {waits!r}, sys.argv[1]]).pid, flush=True); import time; time.sleep(30)"
    parent = subprocess.Popen([sys.executable, "-c", starts, str(Path(__file__).resolve().parent.parent)], stdout=subprocess.PIPE, text=True)
    orphan = int(parent.stdout.readline())
    assert parent.stdout.readline().strip() == "up"  # the child writes to the same pipe once it watches
    parent.kill()
    parent.wait()
    for _ in range(50):
        if subprocess.run(["ps", "-p", str(orphan)], capture_output=True).returncode:
            break
        time.sleep(0.1)
    else:
        os.kill(orphan, signal.SIGKILL)
        raise AssertionError("a child engine outlived its run")
    stray = placed()
    stray["words"][50]["start"] += 20.0
    spread = np.diff([w["start"] for w in pipeline.retime({"a": placed(), "b": stray, "c": placed()})["a"]["words"]])
    assert spread.min() > 0.1, spread.min()
    assert pipeline.align(["x", "y"], ["x", "y", "x", "y"], [10.0, 11.0], [10.0, 11.0, 100.0, 101.0]) == [(0, 0), (1, 1)]
    # The second engine is the clock: two decodes of the main engine that are both 6 s late end up on its times.
    behind = {"a": placed(0, 6.0), "b": placed(0, 6.0), "w": {**placed(), "witness": True}}
    on_clock = pipeline.retime(behind)
    assert max(abs(x["start"] - i * 0.3) for name in "abw" for i, x in enumerate(on_clock[name]["words"])) < 0.5
    assert behind["a"]["words"][0]["start"] == 6.0  # the input keeps its own times
    # A second engine that shares little with the decodes (the wrong language for the recording) is not the clock.
    stranger = {"words": [{"text": said[i] if i < 6 else f"zz{i}q", "start": i * 0.3, "end": i * 0.3 + 0.2} for i in range(100)],
                "spans": [[0.0, 80.0]], "witness": True}
    off_clock = pipeline.retime({"a": placed(0, 6.0), "b": placed(0, 6.0), "w": stranger})
    assert abs(off_clock["a"]["words"][50]["start"] - (50 * 0.3 + 6.0)) < 0.5
    assert pipeline.align(["x", "y"], ["x", "y"], [0.0, 1.0], [500.0, 501.0]) == []  # too far apart to be the same words
    # Long lists are lined up in chunks: a word of the other list is never paired twice across a chunk edge.
    pairs = pipeline.align(["x"] * 6, ["x"] * 3, [0.0] * 6, [0.0] * 3, chunk=2)
    assert len(pairs) == 3 and len({j for _, j in pairs}) == 3, pairs
    # Inside a block a word confirms the same word only when it is near in time, and a one-letter key (है, का, the, to
    # all shrink to one letter) only next to another confirmed word.
    assert pipeline._partners(["bnk", "mny"], ["bnk", "mny"], [1.0, 2.0], [20.0, 21.0]) == [-1, -1]
    assert pipeline._partners(["h", "bnk", "k"], ["k", "xyz", "h", "bnk"], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]) == [2, 3, -1]
    # The same audio decoded the same way is one voter; a decode that differs anywhere in its own stretch is another.
    once = {"words": [{"text": "a", "start": 1.0}, {"text": "b", "start": 2.0}], "spans": [[0.0, 10.0]]}
    longer = {"words": once["words"] + [{"text": "c", "start": 12.0}], "spans": [[0.0, 20.0]]}
    assert pipeline.repeats(once, longer) and not pipeline.repeats(longer, once)

    # Consensus keeps what two passes agree on and drops a one-off hallucination.
    def timed(text, t0=0.0):
        return [{"text": w, "start": t0 + i * 0.5, "end": t0 + i * 0.5 + 0.4} for i, w in enumerate(text.split())]
    def voter(text, spans=((0.0, 30.0),)):
        return {"words": timed(text), "spans": [list(s) for s in spans]}
    passes = {"a": voter("उन्होंने कहा retention bonus छह महीने बाद देंगे"),
              "b": voter("unhone kaha retention bonus chhah mahine baad denge"),
              "c": voter("the network learns to map images to the caption space and so on")}
    words, rows = pipeline.consensus(passes, [0.0, 30.0])
    assert rows[0]["pass"] in ("a", "b") and all(w["support"] >= 1 for w in words), rows
    # SraVaani's windows end at a pause: noise with a 0.3 s silence at 12.5 s is cut there, and no window runs past 15 s.
    from .audio import SR, quiet_cuts
    noise = np.random.default_rng(0).normal(0, 0.1, 40 * SR).astype(np.float32)
    noise[int(12.5 * SR):int(12.8 * SR)] = 0
    cuts = quiet_cuts(noise, 15, 7.5)
    assert abs(cuts[0][1] / SR - 12.65) < 0.2 and all(b - a <= 15 * SR for a, b in cuts) and cuts[-1][1] == len(noise), cuts
    # One script, different spelling, is a dispute, not a confirmation: two decodes say CEO, one says CIO.
    for right, wrong in (("CEO", "CIO"), ("కలం", "కాలం")):
        said = f"the new {right} joined the team on monday morning"
        words, rows = pipeline.consensus({"a": voter(said.replace(right, wrong)), "b": voter(said), "c": voter(said)}, [0.0, 30.0])
        assert right in [w["text"] for w in words] and wrong not in [w["text"] for w in words], (right, [w["text"] for w in words])
        words, rows = pipeline.consensus({"a": voter(said.replace(right, wrong)), "b": voter(said)}, [0.0, 30.0])
        assert rows[0]["confirmed"] < 1.0, rows  # two decodes that differ on one word: that word is not confirmed
    assert pipeline.Mark("मीटिंग") == pipeline.Mark("meeting") and pipeline.Mark("CEO") != pipeline.Mark("CIO")
    assert pipeline.Mark("pradhamikanga") == pipeline.Mark("pradamikanga") and pipeline.Mark("kaalam") == pipeline.Mark("kalam")
    # An engine flagged to write Telugu writes the block where it hears Telugu, though two Latin decodes agree with each
    # other; in a Hindi block it only votes.
    telugu = {**voter("ఈ రోజు meeting లో మనం budget గురించి మాట్లాడాలి"), "witness": True, "writes": {"te"}}
    latin = "ee roju meeting lo manam budget gurinchi matladali"
    words, rows = pipeline.consensus({"a": voter(latin), "b": voter(latin), "s": telugu}, [0.0, 30.0])
    assert rows[0]["pass"] == "s" and words[0]["text"] == "ఈ", (rows, [w["text"] for w in words])
    assert not pipeline.unsettled([{**rows[0], "speech": 20}]), "a routed block needs no more decodes"
    hindi = {**voter("आज की meeting में हम budget पर बात करेंगे"), "witness": True, "writes": {"te"}}
    words, rows = pipeline.consensus({"a": voter("aaj ki meeting mein hum budget par baat karenge"), "b": voter("aaj ki meeting mein hum budget par baat karenge"), "s": hindi}, [0.0, 30.0])
    assert rows[0]["pass"] in ("a", "b"), rows
    # Script runs: a stray word in the other script is no switch; a real switch sits between the two runs.
    run = lambda text, t0=0.0: [{"text": x, "start": t0 + i, "end": t0 + i + 0.8} for i, x in enumerate(text.split())]
    assert script_runs(run("ఈ రోజు లో मैं మనం గురించి")) == [(0.0, "te")]
    assert script_runs(run("ఈ రోజు లో మనం") + run("आज की meeting में हम", 10.0)) == [(0.0, "te"), (6.9, "hi")]
    assert script_runs(run("only english here")) == []
    # A pass whose window failed has no vote there: its silence must not outvote the one pass that heard speech.
    words, rows = pipeline.consensus({"a": voter("only this pass decoded the block"), "b": voter("", spans=()), "c": voter("", spans=())}, [0.0, 30.0])
    assert len(words) == 6 and rows[0]["voters"] == 1 and not any(w["support"] for w in words)
    # Nor does a pass that skipped the talk: two passes with three words must not outvote one with the full sentence.
    full = "they said the retention bonus comes after six months and one more after that for everyone in the team"
    words, rows = pipeline.consensus({"a": voter(full), "b": voter("ok so yeah"), "c": voter("ok so yeah")}, [0.0, 30.0])
    assert len(words) == len(full.split()) and rows[0]["voters"] == 1, rows
    words, rows = pipeline.consensus({"a": voter("salary hike is ten percent"), "b": voter("salary hike is twenty percent")}, [0.0, 30.0])
    doubt = [w for w in words if not w["support"]]
    assert [w["text"] for w in doubt] in (["ten"], ["twenty"])  # the disputed number is flagged
    assert {doubt[0]["text"], doubt[0]["other"]} == {"ten", "twenty"}  # and carries what the other decode heard
    assert [w["text"] for w in pipeline.numbers(words)][-1] == "percent"
    figures = "eleven ग्यारह पच्चीस डेढ़ పదకొండు ఇరవై 4.5 पचीस".split()  # the last is a spelling the list does not have
    assert [w["text"] for w in pipeline.numbers(timed(" ".join(figures) + " बात meeting చెప్పారు do"))] == figures
    # Two decodes differ on a word: a third is asked, once.
    assert rows[0]["disputed"] == 1 and pipeline.unsettled([{**rows[0], "speech": 20}]) == [(0.0, 30.0)]
    assert not pipeline.unsettled([{**rows[0], "speech": 20, "decodes": 3}])
    # The fullest decode is kept, but where it has a word nobody else has and two others agree on another, theirs is written.
    whole = "we said the money is now in the bank so we are good for the rest of quarter and that is the most important thing for all of us here today"
    twice = whole.replace("quarter", "twenty seven")
    words, rows = pipeline.consensus({"a": voter(whole), "b": voter(twice.replace(" for all of us here today", "")),
                                      "c": voter(twice.replace("we said the money is now ", ""))}, [0.0, 30.0])
    assert rows[0]["pass"] == "a" and " ".join(w["text"] for w in words) == twice and all(w["support"] for w in words), [w["text"] for w in words]
    assert [w["start"] for w in words] == sorted(w["start"] for w in words)
    # Words the kept decode dropped come back when two others have them in the same place.
    dropped = twice.replace("in the bank ", "")
    words, rows = pipeline.consensus({"a": voter(dropped + " and more is said here by the first one only"), "b": voter(twice), "c": voter(twice)}, [0.0, 30.0])
    assert rows[0]["pass"] in "bc" or " ".join(w["text"] for w in words).startswith(twice), " ".join(w["text"] for w in words)
    got = pipeline._disputes([2, 2, 2, 2], {"b": [0, 1, 4, 5], "c": [0, 1, 4, 5]}, {"b": list("abxycd"), "c": list("abxycd")}, list("abcd"))
    assert got == [(None, 2, 2, {("x", "y"): [("b", 2, 4), ("c", 2, 4)]})], got
    words, rows = pipeline.consensus({"a": voter("so uh we are good"), "b": voter("so um we are good")}, [0.0, 30.0])
    assert rows[0]["disputed"] == 0 and not any("other" in w for w in words)  # a filler against a filler is not a second reading
    assert marked([{"text": "of", "support": 1}, {"text": "quarter", "support": 0, "other": "twenty seven"}, {"text": "uh", "support": 0},
                   {"text": "so", "support": 2}, {"text": "hmm", "support": 0}]) == "of ⟨quarter uh | twenty seven⟩ so ⟨hmm⟩"
    assert pipeline.shared(timed("the money is in the bank"), timed("so now money is in bank today")) == 4
    assert sample_windows(timed("a b c"), 100.0) == [(0.0, 100.0)]
    assert fitting({"hindi": [90, 80, 85, 88], "telugu": [30, 25, 28, 20], "english": [40, 41, 39, 38]}) == ["hindi"]
    assert fitting({"hindi": [37, 44, 67, 42], "telugu": [19, 33, 35, 51], "english": [5, 12, 23, 29]}) == ["hindi", "telugu"]  # measured, mixed file
    assert fitting({"hindi": [90, 80, 12, 9], "telugu": [10, 8, 70, 75], "english": [20, 18, 20, 18]}) == ["hindi", "telugu"]  # two parts, two languages
    assert fitting({"hindi": [90, 80, 85, 88], "telugu": [10, 8, 12, 9], "english": [60, 70, 66, 61]}) == ["hindi", "english"]  # half as many and more
    spread = sample_windows([{"start": t} for t in (10.0, 11.0, 500.0, 501.0, 502.0, 900.0)], 1200.0)
    assert len(spread) == 4 and spread[1][0] <= 500.0 < spread[1][1] and all(b - a == 45.0 for a, b in spread), spread
    # Another engine confirms words but is never the text; a block nobody confirms is queued for another decode.
    words, rows = pipeline.consensus({"w": {**voter(full), "witness": True}, "a": voter(full)}, [0.0, 30.0])
    assert rows[0]["pass"] == "a" and rows[0]["confirmed"] == 1.0 and not pipeline.unsettled(rows)
    # Two decodes that time a sentence on different sides of a block border: joined at shared words, it is written
    # once, whichever decode comes first (a cut by time would write four words twice, or lose them).
    line = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split()
    def spoken(before):  # `before` words fall ahead of the border at 30 s
        times = [30.0 - before + i for i in range(before)] + [30.5 + i for i in range(16 - before)]
        return [{"text": w, "start": t, "end": t + 0.3} for w, t in zip(line, times)]
    early, late = spoken(10), spoken(6)
    a, b = pipeline._seam(early, late, 10, 6, 30.0)
    assert [w["text"] for w in early[:a] + late[b:]] == line, (a, b)
    a, b = pipeline._seam(late, early, 6, 10, 30.0)
    assert [w["text"] for w in late[:a] + early[b:]] == line, (a, b)
    assert pipeline._seam(early, timed("nothing in common here at all", 28.0), 10, 3, 30.0) == (10, 3)
    assert pipeline._seam(early, late, 10, 6, 30.0, floor=12)[0] > 12  # a join never ends a stretch before it begins
    # Three blocks, the middle one from another decode: every word once, in order, times never running back.
    story = " ".join(f"{a}{b}{c}" for a in "bdfgk" for b in "lmnr" for c in "st")  # 40 different words
    def told(shift):
        return [{"text": w, "start": 2.0 * i + shift, "end": 2.0 * i + shift + 0.4} for i, w in enumerate(story.split())]
    edge = {"a": {"words": told(0.0), "spans": [[0.0, 20.0], [50.0, 80.0]]}, "b": {"words": told(3.0), "spans": [[20.0, 50.0]]},
            "c": {"words": told(-3.0), "spans": [[0.0, 80.0]]}}
    words, rows = pipeline.consensus(edge, [0.0, 20.0, 50.0, 80.0])
    assert [w["text"] for w in words] == story.split(), [w["text"] for w in words]
    assert all(x["start"] <= y["start"] for x, y in zip(words, words[1:])) and words[0]["start"] >= 0
    # Words a decode timed before 0 s or after the end are still in the text (the first and last blocks take them).
    late_end = {"a": voter("so that is all we have for today thank you everyone"), "b": voter("so that is all we have for today thank you everyone")}
    for word in late_end["a"]["words"][-3:] + late_end["b"]["words"][-3:]:
        word["start"], word["end"] = word["start"] + 40.0, word["end"] + 40.0
    for word in late_end["a"]["words"][:2] + late_end["b"]["words"][:2]:
        word["start"], word["end"] = word["start"] - 5.0, word["end"] - 5.0
    words, rows = pipeline.consensus(late_end, [0.0, 30.0])
    assert len(words) == 11 and words[0]["start"] == 0.0, [(w["text"], w["start"]) for w in words]
    # A block where every decode of the main engine is thin still gets its text: the other engine alone never writes it.
    busy = np.ones(3000, dtype=bool)
    words, rows = pipeline.consensus({"a": voter("only three words"), "w": {**voter(full), "witness": True}}, [0.0, 30.0], busy, 0.01)
    assert [w["text"] for w in words] == ["only", "three", "words"] and pipeline.thin(rows) == [(0.0, 30.0)], rows
    rows = [{"start": 0.0, "end": 30.0, "speech": 20, "voters": 2, "confirmed": 0.9}, {"start": 30.0, "end": 60.0, "speech": 20, "voters": 2, "confirmed": 0.5},
            {"start": 60.0, "end": 90.0, "speech": 20, "voters": 1, "confirmed": 0.0}, {"start": 90.0, "end": 120.0, "speech": 1, "voters": 0, "confirmed": 0.0}]
    assert pipeline.unsettled(rows) == [(30.0, 90.0)]
    # Repairs: context in front, a minimum length, neighbours joined, and different audio every round, also at the
    # very start, where the context that cannot go in front goes behind.
    assert pipeline.repair_windows([(600.0, 630.0), (700.0, 760.0)], 45.0) == [(465.0, 760.0)]
    assert pipeline.repair_windows([(600.0, 630.0)], 90.0) == [(420.0, 630.0)]
    assert [pipeline.repair_windows([(10.0, 40.0)], before) for before in pipeline.REPAIR_CONTEXT] == [[(0.0, 165.0)], [(0.0, 210.0)], [(0.0, 140.0)], [(0.0, 180.0)]]
    assert len({pipeline.repair_windows([(100.0, 130.0)], before)[0] for before in pipeline.REPAIR_CONTEXT}) == 4

    # Words take the speaker who is active at their time; a second active voice marks overlap.
    probs = np.zeros((1000, 2), dtype=np.float32)
    probs[:500, 0], probs[400:, 1] = 0.9, 0.9
    sample = [{"text": w, "start": t, "end": t + 0.4} for w, t in (("a", 1.0), ("b", 1.5), ("c", 4.2), ("d", 8.0), ("e", 8.5))]
    speakers.assign(sample, {"stride": 0.01, "probs": probs})
    assert [w["speaker"] for w in sample][:2] == [0, 0] and [w["speaker"] for w in sample][3:] == [1, 1]
    assert sample[2]["overlap"] and not sample[0]["overlap"]
    assert [len(t["words"]) for t in speakers.turns(sample)] == [2, 1, 2]  # same speaker and close in time = one turn
    # A word in a silent frame takes its neighbour's speaker, and a one-word flicker inside a turn is that turn's.
    flicker = [{"text": w, "start": t, "end": t + 0.2} for w, t in (("a", 1.0), ("b", 1.3), ("c", 1.6), ("d", 1.9), ("e", 2.2))]
    probs = np.zeros((1000, 2), dtype=np.float32)
    probs[:160, 0], probs[160:185, 1], probs[215:, 0] = 0.9, 0.9, 0.9
    speakers.assign(flicker, {"stride": 0.01, "probs": probs})
    assert [w["speaker"] for w in flicker] == [0, 0, 0, 0, 0], [w["speaker"] for w in flicker]

    assert "Hindi in Devanagari, Telugu in Telugu script and English in Latin script" in prompt_for(["hindi", "telugu", "english"])
    assert prompt_for(["english"]).startswith("Audio transcription.") and "Context terms: ESOP." in prompt_for(["hindi"], ["ESOP"])
    from .cli import seconds
    assert seconds("05:10") == 310 and seconds("1:02:03") == 3723
    # Near the start of a recording the extra decodes of `focus` would begin at 0 s more than once: each is made once.
    assert len(focus_plans(600.0, ["hp", "raw"], 8)) == 8 and focus_plans(30.0, ["hp", "raw"], 8) == [("hp", 0.0), ("raw", 0.0)]
    assert "None" not in render_srt([{"text": "hello", "start": 1.0, "end": 1.4, "speaker": None}], {})
    # A recording 40 dB too quiet comes out of the audio step at the standard level, in every variant (needs ffmpeg).
    import tempfile
    import soundfile as sf
    from . import audio
    with tempfile.TemporaryDirectory() as folder:
        rng = np.random.default_rng(0)
        quiet = Path(folder) / "quiet.wav"
        sf.write(str(quiet), (0.001 * rng.standard_normal(3 * audio.SR)).astype(np.float32), audio.SR, subtype="FLOAT")
        wavs = audio.prepare(quiet, Path(folder) / "work", ["raw", "hp"])
        assert abs(audio.level_report(audio.load(wavs["raw"]))["speech_db"] - audio.SPEECH_LEVEL_DB) < 1
        assert audio.level_report(audio.load(wavs["hp"]))["speech_db"] > -30 and 35 < float((Path(folder) / "work" / "gain_db.txt").read_text()) < 45
        # A work folder belongs to one recording: the same one is taken up again, other settings drop the decodes,
        # another recording is refused.
        work = Path(folder) / "work"
        (work / "decode_raw@180.json").write_text("{}")
        with contextlib.redirect_stdout(io.StringIO()):  # claim says what it did; not wanted here
            assert claim(work, quiet, ["hindi"], [])["seconds"] == 0 and (work / "decode_raw@180.json").exists()  # an older folder is adopted
            (work / "run.json").write_text((work / "run.json").read_text().replace('"seconds": 0', '"seconds": 40'))
            assert claim(work, quiet, ["hindi"], [])["seconds"] == 40 and (work / "decode_raw@180.json").exists()
            assert claim(work, quiet, ["hindi"], ["ESOP"])["seconds"] == 0 and not (work / "decode_raw@180.json").exists() and wavs["raw"].exists()
        other = Path(folder) / "other.wav"
        sf.write(str(other), np.zeros(audio.SR, dtype=np.float32), audio.SR)
        try:
            claim(work, other, ["hindi"], ["ESOP"])
            raise AssertionError("another recording was let into the work folder")
        except SystemExit as refused:
            assert "another recording" in str(refused)
    print("selfcheck ok")
    return 0
