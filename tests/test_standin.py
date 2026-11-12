"""Tests for the SIMULATED stand-in agent (experiments/standin.py)."""

import builtins
import json
import os
import re
import unittest
from unittest import mock

import support
from experiments import standin
from experiments.schema import AgentResult, DatasetRef

TICKETS = DatasetRef("tickets", "default", support.shipped("tickets"),
                     os.path.join(support.shipped("tickets"), "verify.py"))


def first_tids(n: int) -> list[str]:
    with open(os.path.join(TICKETS.dir, "hidden", "labels.json"), encoding="utf-8") as handle:
        return sorted(json.load(handle))[:n]


class CorruptTest(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(standin.corrupt("R-02"), "R-03-x")      # lenient ID parsers see R-03
        self.assertEqual(standin.corrupt("R-09"), "R-10-x")
        self.assertEqual(standin.corrupt("open"), "open-x")
        self.assertEqual(standin.corrupt(3), 4)
        self.assertEqual(standin.corrupt(1.5), 2.5)
        self.assertIs(standin.corrupt(True), True)
        self.assertIsNone(standin.corrupt(None))
        self.assertEqual(standin.corrupt({"a": ["x", 1, False, None], "b": {"c": "y"}}),
                         {"a": ["x-x", 2, False, None], "b": {"c": "y-x"}})

    def test_input_not_mutated(self):
        answer = {"ids": ["a", "b"]}
        standin.corrupt(answer)
        self.assertEqual(answer, {"ids": ["a", "b"]})


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not available")
class SimulatedAnswerTest(unittest.TestCase):
    def test_deterministic_across_calls(self):
        for tid in first_tids(20):
            standin._LABELS.clear()
            first = standin.simulated_answer(TICKETS, tid, 0.5, 7)
            self.assertEqual(first, standin.simulated_answer(TICKETS, tid, 0.5, 7))

    def test_p1_is_label_and_p0_is_corrupt(self):
        labels = standin._labels(TICKETS)
        for tid in first_tids(20):
            truth = labels[tid]["answer"]
            good = standin.simulated_answer(TICKETS, tid, 1.0)
            bad = standin.simulated_answer(TICKETS, tid, 0.0)
            self.assertEqual(good, truth)
            self.assertEqual(bad, standin.corrupt(truth))
            self.assertNotEqual(good, bad)
            good["mutated"] = True                       # callers get a deep copy
            self.assertNotIn("mutated", labels[tid]["answer"])

    def test_p_between_mixes(self):
        tids = first_tids(1000)
        clean = sum(standin.simulated_answer(TICKETS, t, 0.5, 1) ==
                    standin._labels(TICKETS)[t]["answer"] for t in tids)
        self.assertTrue(0.2 * len(tids) < clean < 0.8 * len(tids), (clean, len(tids)))

    def test_missing_tid(self):
        self.assertIsNone(standin.simulated_answer(TICKETS, "T-no-such-task"))

    def test_verifier_agrees(self):
        try:
            from experiments import grading
            tid = first_tids(1)[0]
            with support.temp_dir() as tmp:
                path = os.path.join(tmp, "answer.json")
                good = grading.grade_now(TICKETS, tid, standin.simulated_answer(TICKETS, tid, 1.0), path)
                bad = grading.grade_now(TICKETS, tid, standin.simulated_answer(TICKETS, tid, 0.0), path)
        except NotImplementedError:
            self.skipTest("grading is still a stub")
        self.assertTrue(good[0], good[1])
        self.assertFalse(bad[0], bad[1])


class MakeStandinTest(unittest.TestCase):
    @unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not available")
    def test_oracle(self):
        tid = first_tids(1)[0]
        with support.temp_dir() as tmp:
            result = standin.make_standin(TICKETS, "oracle")(tmp, {"tid": tid}, False)
            self.assertEqual(os.listdir(tmp), [])        # never writes into the workdir
        self.assertIsInstance(result, AgentResult)
        self.assertEqual(result.answer_source, "standin-oracle")
        self.assertTrue(result.simulated)
        self.assertEqual(result.tool_calls, 0)
        self.assertEqual(result.answer, standin._labels(TICKETS)[tid]["answer"])

    def test_none_opens_no_file(self):
        ref = DatasetRef("tickets", "default", "/nonexistent", None)
        agent = standin.make_standin(ref, "none")
        with mock.patch.object(builtins, "open", side_effect=AssertionError("open called")) as op:
            result = agent("/nonexistent", {"tid": "T-1"}, True)
        op.assert_not_called()
        self.assertIsNone(result.answer)
        self.assertEqual(result.answer_source, "standin-none")
        self.assertFalse(result.simulated)

    def test_replay(self):
        ref = DatasetRef("tickets", "v1", "/nonexistent", None)
        agent = standin.make_standin(ref, "replay", replayed={("tickets", "v1", "T-1"): {"a": 1}})
        hit, miss = agent("/x", {"tid": "T-1"}, False), agent("/x", {"tid": "T-2"}, False)
        self.assertEqual((hit.answer, hit.answer_source, hit.simulated), ({"a": 1}, "standin-replay", False))
        self.assertEqual((miss.answer, miss.answer_source), (None, "standin-replay"))

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            standin.make_standin(TICKETS, "bogus")


class LoadReplayedTest(unittest.TestCase):
    def test_keeps_c0_rows_with_answers(self):
        rows = [
            {"config": "C0", "dataset": "tickets", "variant": "default", "tid": "T-1", "answer": {"r": "R-1"}},
            {"config": "C0", "dataset": "tickets", "variant": "default", "tid": "T-2", "answer": None},
            {"config": "C1", "dataset": "tickets", "variant": "default", "tid": "T-3", "answer": {"r": "R-3"}},
            {"config": "C0", "dataset": "bugs", "variant": "bugs-s9", "tid": "B-1", "answer": {"ids": []}},
        ]
        with support.temp_dir() as tmp:
            with open(os.path.join(tmp, "rows.jsonl"), "w", encoding="utf-8") as handle:
                handle.write("\n".join(json.dumps(row) for row in rows) + "\n\n")
            replayed = standin.load_replayed(tmp)
        self.assertEqual(replayed, {("tickets", "default", "T-1"): {"r": "R-1"},
                                    ("bugs", "bugs-s9", "B-1"): {"ids": []}})


class IsolationTest(unittest.TestCase):
    def test_core_modules_do_not_import_standin(self):
        for name in ("policy.py", "content.py", "minhash.py"):
            path = os.path.join(support.SUBMISSION, name)
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as handle:
                source = handle.read()
            self.assertIsNone(re.search(r"\bstandin\b|\bexperiments\b", source), name)

    def test_note_is_one_sentence(self):
        self.assertTrue(standin.SIMULATED_NOTE.startswith("SIMULATED"))
        self.assertEqual(standin.SIMULATED_NOTE.count(". "), 0)


if __name__ == "__main__":
    unittest.main()
