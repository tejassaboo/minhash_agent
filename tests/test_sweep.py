"""Tests for experiments/sweep.py: grid, task sweep with spot check, retrieval bench (§2.12)."""

import os
import unittest

import support
from experiments import data, stats, sweep
from experiments.schema import BENCH_FIELDS, SWEEP_FIELDS, RunOptions
from policy import PolicyParams

LIMIT = 25        # small task prefix keeps the run well under the 30 s budget


def _skip_if_stub(test: unittest.TestCase, exc: NotImplementedError) -> None:
    """Dependencies are written in parallel; skip clearly while one is still a stub."""
    test.skipTest(f"a dependency of sweep.py is still a stub: {exc!r}")


class CellsTest(unittest.TestCase):
    def test_cells_cover_every_factor_and_default(self):
        """§3.11: one-factor-at-a-time grid, factor name first, shipped defaults included."""
        grid = sweep.cells(taus=(0.5, 0.7), lsh=((16, 8), (64, 2)), seeds=(0, 1))
        factors = {factor for factor, _ in grid}
        self.assertEqual(factors, {"default", "tau", "lsh", "cue", "ids", "window", "decide_on",
                                   "retrieval", "mode"})
        self.assertIn(("default", PolicyParams()), grid)
        taus = [p for f, p in grid if f == "tau"]
        self.assertEqual(len(taus), 2 * 2 * 2)       # tau x gate x seed
        self.assertEqual({p.gate for p in taus}, {True, False})
        self.assertEqual({(p.bands, p.rows) for f, p in grid if f == "lsh"}, {(16, 8), (64, 2)})
        self.assertEqual({p.near_tie_window for f, p in grid if f == "window"}, {None, 0.05})
        self.assertEqual({p.retrieval for f, p in grid if f == "retrieval"}, {"union", "lsh", "key"})

    def test_oracle_reusable_counts_gated_ok(self):
        """oracle_reusable counts tasks with at least one verifying gated candidate."""
        rows = [{"gated_ok": True}, {"gated_ok": False}, {"gated_ok": True}]
        self.assertEqual(sweep.oracle_reusable(rows), 2)


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class SweepRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = support.temp_dir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_sweep_task_default_cell_safe_and_spot_checked(self):
        """§2.12: two cells on a tickets prefix; sweep.csv schema, 0 false reuses, spot check."""
        ref = data.dataset_dirs(("tickets",))[0]
        grid = [("default", PolicyParams()), ("tau", PolicyParams(tau_necessary=0.3, seed=0))]
        opts = RunOptions(mode="offline-task", configs=("C1",), limit=LIMIT)
        out = os.path.join(self.tmp.name, "sweep")
        try:   # _sweep raises RuntimeError if the spot check or the replay disagree
            code = sweep._sweep([ref], out, grid, opts, os.path.join(self.tmp.name, "verdicts"))
        except NotImplementedError as exc:
            _skip_if_stub(self, exc)
        self.assertEqual(code, 0)
        rows = stats.read_csv(os.path.join(out, "sweep.csv"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(tuple(rows[0]), SWEEP_FIELDS)
        default = rows[0]
        self.assertEqual(default["factor"], "default")
        self.assertEqual(int(default["n"]), LIMIT)
        self.assertEqual(int(default["false"]), 0)
        self.assertGreaterEqual(int(default["oracle_reusable"]), int(default["correct"]))
        examples = support.read_jsonl(os.path.join(out, "sweep_examples.jsonl"))
        self.assertTrue(all(e["factor"] == "default" and e["key_match"] for e in examples))

    def test_bench_retrieval_writes_both_methods(self):
        """A5/F4: bench.csv has an lsh and a brute row per index size."""
        try:
            path = sweep.bench_retrieval(os.path.join(self.tmp.name, "bench"), sizes=(50, 100))
        except NotImplementedError as exc:
            _skip_if_stub(self, exc)
        rows = stats.read_csv(path)
        self.assertEqual(tuple(rows[0]), BENCH_FIELDS)
        self.assertEqual({(int(r["n_index"]), r["method"]) for r in rows},
                         {(50, "lsh"), (50, "brute"), (100, "lsh"), (100, "brute")})
        brute = [r for r in rows if r["method"] == "brute"]
        self.assertEqual([float(r["cands_mean"]) for r in brute], [50.0, 100.0])


if __name__ == "__main__":
    unittest.main()
