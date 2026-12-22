import contextlib
import sys
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from mixscribe_review import RATE, Candidate, Indic, Timeline, Turn, reconcile


def load_audio(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected mono 16 kHz PCM16.")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768


def timed(text):
    return Candidate(text, [dict(text=w, start=i, end=i+.9) for i, w in enumerate(text.split())])


class ReviewTests(unittest.TestCase):
    def test_indic_call(self):
        adapter = Indic.__new__(Indic)
        adapter.model = Mock()
        adapter.model.transcribe.return_value = [SimpleNamespace(
            text="రేపు meeting है", timestamp={"word":[{"word":"రేపు","start":0,"end":.2}]})]
        torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"torch":torch}):
            result = adapter.recognize(np.zeros(RATE, dtype="float32"), tmp)
            self.assertEqual(len(load_audio(Path(tmp) / "input.wav")), RATE)
        opts = adapter.model.transcribe.call_args.kwargs
        self.assertEqual(opts["languages"], ["telugu", "hindi"])
        self.assertTrue(opts["allow_latin"] and opts["timestamps"])
        self.assertEqual(result.words[0]["text"], "రేపు")

    def test_switch_and_absolute_time(self):
        turns = [Turn(100, 101, "one"), Turn(101, 103, "two")]
        tracks = Timeline(turns, turns)
        out = reconcile({"local": timed("రేపు meeting है")}, 100, 103, tracks)
        self.assertEqual([c["speaker"] for c in out["cues"]], ["one", "two"])
        self.assertEqual(out["cues"][1]["text"], "meeting है")
        self.assertEqual(out["cues"][1]["start"], 101)
        self.assertIn("speaker change", out["flags"])

    def test_flag_overlaps_even_outside_aligned_words(self):
        timeline = Timeline([Turn(0, 2, "x")], [Turn(0, 2, "x"), Turn(1.2, 1.4, "y")])
        row = reconcile({"a": timed("hello")}, 0, 2, timeline)
        self.assertIn("overlapping speech", row["flags"])
        self.assertEqual(timeline.assign(2, 3)[0], "Unknown")

    def test_no_false_word_times(self):
        draft = timed("రేపు meeting")
        draft.text += " है"
        row = reconcile({"a": draft, "b": timed(draft.text)}, 0, 3)
        self.assertIn("window timing only", row["flags"])
        self.assertEqual(row["cues"][0]["text"], draft.text)
        self.assertEqual(row["cues"][0]["end"], 3)

    def test_incomplete_or_invalid_word_times(self):
        draft = Candidate("words", [dict(text="words", start=float("nan"), end=2)])
        row = reconcile({"a": draft}, 0, 3)
        self.assertEqual(row["candidates"]["a"]["words"], [])
        self.assertIn("window timing only", row["flags"])

    def test_keep_two_versions_and_check_numbers(self):
        row = reconcile({"a": timed("రేపు 10 बजे"), "b": timed("రేపు 11 बजे")}, 0, 3)
        self.assertIn("check numbers", row["flags"])
        self.assertIn("models disagree", row["flags"])
        self.assertEqual(row["cues"][0]["text"], "రేపు 10 बजे")
        self.assertEqual(row["candidates"]["b"]["text"], "రేపు 11 बजे")

    def test_dropped_scripts_require_review(self):
        row = reconcile({"a": timed("రేపు meeting है"), "b": timed("meeting tomorrow")}, 0, 3)
        self.assertIn("check language switches", row["flags"])

    def test_script_order_and_repeated_switches(self):
        for alternative in ("రేపు है meeting", "రేపు meeting है today"):
            row = reconcile({"a": timed("రేపు meeting है"), "b": timed(alternative)}, 0, 5)
            self.assertIn("check language switches", row["flags"])
        row = reconcile({"a": timed("రేపు meeting है"), "b": timed("రేపు team meeting है")}, 0, 5)
        self.assertNotIn("check language switches", row["flags"])

    def test_number_review_survives_punctuation_normalization(self):
        for first, second in [("1.5", "1 5"), ("1.5", "1,5"), ("10:30", "10.30"),
                              ("-8", "8"), ("१०%", "१०")]:
            row = reconcile({"a": timed("రేపు price " + first + " है"),
                             "b": timed("రేపు price " + second + " है")}, 0, 6)
            self.assertIn("check numbers", row["flags"])
            self.assertIn("models disagree", row["flags"])
        row = reconcile({"a": timed("price 10."), "b": timed("Price 10!")}, 0, 2)
        self.assertFalse(row["flags"])

    def test_word_times_must_intersect_the_window(self):
        for a, b in [(1.1, 1.3), (1, 1.1), (-.5, 0), (.3, .3), (.1, .100001)]:
            draft = Candidate("రేపు", [dict(text="రేపు", start=a, end=b)])
            row = reconcile({"a": draft}, 10, 11)
            self.assertIn("window timing only", row["flags"])
            self.assertEqual(row["candidates"]["a"]["words"], [])
            self.assertEqual((row["cues"][0]["start"], row["cues"][0]["end"]), (10, 11))
        draft = Candidate("రేపు", [dict(text="రేపు", start=-.01, end=1.05)])
        row = reconcile({"a": draft}, 10, 11)
        self.assertEqual((row["cues"][0]["start"], row["cues"][0]["end"]), (10, 11))
        self.assertFalse(row["flags"])

    def test_equal_speaker_coverage_is_ambiguous(self):
        turns = [Turn(0, .25, "first"), Turn(.25, 1, "second")]
        timeline = Timeline(turns, turns)
        speaker, flags = timeline.assign(0, .5)
        self.assertEqual(speaker, "Unknown")
        self.assertIn("uncertain speaker", flags)
        self.assertIn("speaker boundary", flags)
        self.assertEqual(timeline.assign(0, .6)[0], "second")

    def test_primary_empty_is_explicit(self):
        row = reconcile({"a": Candidate(""), "b": timed("okay")}, 9, 10)
        self.assertEqual(row["primary"], "b")
        self.assertIn("primary empty", row["flags"])
        self.assertIn("no transcript", reconcile({"a": Candidate("")}, 0, 2)["flags"])

    def test_review_flags(self):
        flags = reconcile({"a": Candidate("ภาษา"*6)}, 0, 3)["flags"]
        self.assertIn("unexpected script", flags)
        self.assertIn("repeating text", flags)