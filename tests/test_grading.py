"""Tests for experiments/grading.py: verifier subprocess, variant shim, verdict cache (§2.5, §2.12)."""

import os
import unittest
from unittest import mock

import support
from experiments import config, data, grading, standin
from experiments.schema import DatasetRef


def _first_tid(ref: DatasetRef) -> str:
    return data.load_tasks(ref, limit=1)[0]["tid"]


def _oracle(test: unittest.TestCase, ref: DatasetRef, tid: str) -> dict:
    """The stand-in's labelled answer, or skip while standin.py is still a stub (T12)."""
    try:
        return standin.simulated_answer(ref, tid, p=1.0)
    except NotImplementedError:
        test.skipTest("experiments.standin.simulated_answer is still a stub (T12)")


def _variant(name: str) -> DatasetRef | None:
    path = os.path.join(config.VARIANTS_DIR, name)
    if not os.path.isdir(os.path.join(path, "hidden")):
        return None
    return DatasetRef(name=name.split("-")[0], variant=name, dir=path, verify=None)


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class GradingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = support.tree_snapshot(support.UPSTREAM)

    @classmethod
    def tearDownClass(cls):
        """Pristine: grading never writes into upstream (no __pycache__, no edits)."""
        after = support.tree_snapshot(support.UPSTREAM)
        assert after == cls.before, "upstream tree changed during grading tests"
        assert not any("__pycache__" in p for p in after), "__pycache__ created upstream"

    def setUp(self):
        self.tmp = support.temp_dir()
        self.answer_path = os.path.join(self.tmp.name, "answer.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_e2_empty_answer_fails_upstream(self):
        """E-2: {} fails the real verify.py for tickets and hosts."""
        for ref in data.dataset_dirs(("tickets", "hosts")):
            with self.subTest(ref.name):
                self.assertIsNotNone(ref.verify)
                passed, detail = grading.grade_now(ref, _first_tid(ref), {}, self.answer_path)
                self.assertFalse(passed)
                self.assertIn("FAIL", detail)

    def test_e2_oracle_answer_passes_upstream(self):
        """E-2: the stand-in's labelled answer passes the real verify.py."""
        for ref in data.dataset_dirs(("tickets", "hosts")):
            with self.subTest(ref.name):
                tid = _first_tid(ref)
                answer = _oracle(self, ref, tid)
                self.assertEqual(grading.grade_now(ref, tid, answer, self.answer_path)[0], True)

    def test_e3_variant_shim(self):
        """E-3: the shim grades a generated variant against its own hidden labels."""
        ref = _variant("tickets-s101")
        if ref is None:
            self.skipTest("variant tickets-s101 not generated")
        tid = _first_tid(ref)
        passed, detail = grading.grade_now(ref, tid, {}, self.answer_path)
        self.assertFalse(passed, detail)
        self.assertIn("FAIL " + tid, detail)       # graded, not a crash
        answer = _oracle(self, ref, tid)
        passed, detail = grading.grade_now(ref, tid, answer, self.answer_path)
        self.assertTrue(passed, detail)

    def test_shim_text(self):
        """The shim carries its docstring and points HIDDEN at argv[2]."""
        self.assertIn("grades generated variants without copying or editing upstream verify.py",
                      grading.SHIM)
        self.assertIn("mod.HIDDEN = sys.argv[2]", grading.SHIM)

    def test_none_answer_removes_file_and_fails(self):
        """answer None -> missing answer.json -> 'could not read' -> fail."""
        ref = data.dataset_dirs(("tickets",))[0]
        grading.write_answer({"stale": 1}, self.answer_path)
        passed, detail = grading.grade_now(ref, _first_tid(ref), None, self.answer_path)
        self.assertFalse(os.path.exists(self.answer_path))
        self.assertFalse(passed)
        self.assertIn("No such file", detail)   # "could not read ..." (tail-truncated)

    def test_answer_key_is_canonical(self):
        self.assertEqual(grading.answer_key({"a": 1, "b": 2}), grading.answer_key({"b": 2, "a": 1}))
        self.assertNotEqual(grading.answer_key({}), grading.answer_key(None))

    def test_verdict_cache_hits_and_persists(self):
        """Second grade is a hit; save() persists under .cache; a new instance reuses it."""
        ref = data.dataset_dirs(("tickets",))[0]
        tid = _first_tid(ref)
        root = os.path.join(self.tmp.name, "verdicts")
        cache = grading.VerdictCache(root)
        first = cache.grade(ref, tid, {}, self.answer_path)
        second = cache.grade(ref, tid, {}, self.answer_path)
        self.assertEqual((cache.hits, cache.misses), (1, 1))
        self.assertEqual(first, second)
        cache.save()
        files = os.listdir(root)
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].endswith(".json") and len(files[0]) == 21)
        self.assertTrue(os.path.realpath(root).startswith(os.path.realpath(config.CACHE)))
        again = grading.VerdictCache(root)
        self.assertEqual(again.grade(ref, tid, {}, self.answer_path), first)
        self.assertEqual((again.hits, again.misses), (1, 0))


    def test_fail_is_not_cached_when_answer_file_was_overwritten(self):
        """A FAIL graded on a file another run overwrote is not stored (race guard)."""
        ref = DatasetRef(name="tickets", variant="x", dir="/nonexistent/x", verify=None)

        def clobbered(ref, tid, answer, path):
            grading.write_answer({"other": "run"}, path)
            return False, "wrong"

        cache = grading.VerdictCache(os.path.join(self.tmp.name, "verdicts"))
        with mock.patch.object(grading, "grade_now", clobbered):
            cache.grade(ref, "T-1", {"a": 1}, self.answer_path)
            cache.grade(ref, "T-1", {"a": 1}, self.answer_path)
        self.assertEqual((cache.hits, cache.misses), (0, 2))

if __name__ == "__main__":
    unittest.main()
