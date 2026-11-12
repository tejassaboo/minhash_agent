"""CLI parsing and exit codes (content_and_eval §2.14; ARCHITECTURE §3.14).

Dependencies (stream, replay, sweep, variants, report) are monkeypatched, so these tests check only
parsing and dispatch, never the real experiments.
"""

import contextlib
import io
import os
import shlex
import unittest
from unittest import mock

from experiments import __main__ as cli
from experiments import agent, config, data, replay, report, stream, sweep, variants
from experiments.schema import DatasetRef

# Every experiments command of the §2.14 reproduction script (keys stripped from the live lines).
REPRODUCTION = """
run --mode offline-content --datasets all10 --configs C0,C2 --profile seq --out results/offline_content
run --mode offline-content --datasets all10 --configs C0,C2 --profile reread --out results/offline_content_reread
run --mode offline-task --datasets all10 --configs C0,C1,C2,C3 --out results/offline_task
run --mode offline-task --datasets all10 --configs C1 --standin none --out results/offline_task_nostandin
replay --datasets all10 --orders 10 --out results/replay
sweep --datasets all10 --variants dev --out results/sweep
variants --seeds 2001-2010
perturb --seeds 11-15
freeze
variants --seeds 9001-9005
perturb --seeds 901-905
run --mode offline-task --variants test --configs C1 --out results/heldout
replay --perturbed --seeds 901-905 --out results/replay_heldout
report results/
run --mode live --datasets main8 --configs C0,C1,C2,C3 --limit 3 --out results/live_smoke
run --mode live --datasets main8 --configs C0,C1,C2,C3 --out results/live
bench
"""

FAKE_REF = DatasetRef(name="tickets", variant="default", dir="/nonexistent", verify=None)


def _quiet(argv: list[str]) -> int:
    """Run cli.main with stderr captured."""
    with contextlib.redirect_stderr(io.StringIO()):
        return cli.main(argv)


class ParserTest(unittest.TestCase):
    """Parsing only: no command is executed."""

    def test_parser_accepts_every_reproduction_command(self):
        """§2.14: each line of the reproduction script parses."""
        parser = cli.build_parser()
        for line in filter(None, REPRODUCTION.strip().splitlines()):
            with self.subTest(line=line):
                parser.parse_args(shlex.split(line))

    def test_run_defaults_follow_spec(self):
        """run defaults: main8, C0..C3, default variants, repeatable flags start empty."""
        args = cli.build_parser().parse_args(["run", "--mode", "offline-task", "--out", "x"])
        self.assertEqual(args.datasets, config.MAIN8)
        self.assertEqual(args.configs, "C0,C1,C2,C3")
        self.assertEqual(args.variants, "default")
        self.assertEqual(args.content_flag, [])
        self.assertIsNone(args.workers)

    def test_sweep_grids_parse_to_spec_constants(self):
        """sweep defaults expand to the frozen grids of sweep.py."""
        args = cli.build_parser().parse_args(["sweep"])
        self.assertEqual(args.tau, sweep.TAU_GRID)
        self.assertEqual(args.lsh, sweep.LSH_GRID)
        self.assertEqual(tuple(args.minhash_seeds), sweep.MINHASH_SEEDS)
        self.assertEqual(args.out, "results/sweep")

    def test_kv_parsing_valid_and_invalid(self):
        """--content-flag k=v keeps string values; a value without '=' is rejected."""
        self.assertEqual(cli.parse_kv("min_saving=0.3"), ("min_saving", "0.3"))
        self.assertEqual(cli.parse_kv("expr=a=b"), ("expr", "a=b"))
        with self.assertRaises(ValueError):
            cli.parse_kv("novalue")
        self.assertEqual(_quiet(["run", "--mode", "offline-task", "--content-flag", "bad",
                                 "--out", "results/x"]), 2)

    def test_missing_out_is_usage_error(self):
        """run without --out exits 2 via argparse."""
        self.assertEqual(_quiet(["run", "--mode", "offline-task"]), 2)

    def test_unknown_dataset_is_usage_error(self):
        """An unknown dataset name is rejected at parse time."""
        self.assertEqual(_quiet(["replay", "--datasets", "nope", "--out", "results/r"]), 2)


class DispatchTest(unittest.TestCase):
    """main() builds options and calls the right function with patched dependencies."""

    def setUp(self):
        self.calls = []
        for target, name in ((data, "dataset_dirs"), (stream, "run_all"), (replay, "replay"),
                             (sweep, "sweep_task"), (sweep, "cells"), (report, "build")):
            patcher = mock.patch.object(target, name, side_effect=self._record(name))
            patcher.start()
            self.addCleanup(patcher.stop)

    def _record(self, name: str):
        """A fake that records its call and returns a plausible value."""
        def fake(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return {"dataset_dirs": [FAKE_REF], "cells": []}.get(name, 0)
        return fake

    def _called(self, name: str) -> list[tuple]:
        """The recorded calls to one fake."""
        return [call for call in self.calls if call[0] == name]

    def test_run_builds_run_options(self):
        """k=v flags become dicts of strings; argv is recorded; out resolves under submission."""
        argv = ["run", "--mode", "offline-content", "--datasets", "tickets,hosts",
                "--content-flag", "min_saving=0.3", "--policy-flag", "tau_necessary=0.5",
                "--out", "results/t"]
        self.assertEqual(_quiet(argv), 0)
        (_, (refs, opts, out), _), = self._called("run_all")
        self.assertEqual(refs, [FAKE_REF])
        self.assertEqual(opts.content_flags, {"min_saving": "0.3"})
        self.assertEqual(opts.policy_flags, {"tau_necessary": "0.5"})
        self.assertEqual(opts.workers, 4)
        self.assertEqual(opts.argv, tuple(argv))
        self.assertEqual(out, os.path.join(os.path.realpath(config.SUBMISSION), "results", "t"))
        self.assertEqual(self._called("dataset_dirs")[0][1], (("tickets", "hosts"), "default"))

    def test_out_outside_submission_rejected(self):
        """--out that escapes submission/ exits 2 before any work."""
        for out in ("../elsewhere", "/tmp/x"):
            with self.subTest(out=out):
                self.assertEqual(_quiet(["run", "--mode", "offline-task", "--out", out]), 2)
        self.assertEqual(self._called("run_all"), [])

    def test_live_preflight_without_key_exits_2(self):
        """E-10: live mode without a key returns 2 and never calls run_all."""
        env = {k: v for k, v in os.environ.items()
               if k not in ("GEMINI_API_KEY", "SPARTACUS_API_KEY")}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(agent.sp_config, "CONFIG_PATH", os.devnull + ".absent"), \
                mock.patch.object(agent.sp_config, "_loaded", False):
            code = _quiet(["run", "--mode", "live", "--out", "results/live_smoke"])
        self.assertEqual(code, config.EXIT_PREFLIGHT)
        self.assertEqual(self.calls, [])

    def test_freeze_mismatch_exits_4(self):
        """run/replay on the test split refuse to run when check_freeze is not True."""
        commands = (["run", "--mode", "offline-task", "--variants", "test", "--out", "results/h"],
                    ["replay", "--perturbed", "--seeds", "901-905", "--out", "results/rh"])
        for state in (False, None):
            for argv in commands:
                with self.subTest(state=state, argv=argv), \
                        mock.patch.object(variants, "check_freeze", return_value=state):
                    self.assertEqual(_quiet(argv), config.EXIT_FREEZE)
        self.assertEqual(self._called("run_all") + self._called("replay"), [])

    def test_no_freeze_check_bypasses(self):
        """--no-freeze-check runs the test split even with a mismatch."""
        with mock.patch.object(variants, "check_freeze", return_value=False):
            self.assertEqual(_quiet(["run", "--mode", "offline-task", "--variants", "test",
                                     "--no-freeze-check", "--out", "results/h"]), 0)
        self.assertTrue(self._called("run_all")[0][1][1].no_freeze_check)

    def test_replay_perturbed_uses_corpus_dirs(self):
        """replay --perturbed maps corpus datasets x seeds to PERTURBED_DIR/<name>-p<seed>."""
        self.assertEqual(_quiet(["replay", "--perturbed", "--seeds", "1-2", "--out", "results/r"]),
                         0)
        names, selector = self._called("dataset_dirs")[0][1]
        self.assertEqual(set(names), set(config.CORPUS))
        self.assertEqual(len(selector.split(",")), 2 * len(config.CORPUS))
        self.assertIn(os.path.join(config.PERTURBED_DIR, "hosts-p1"), selector.split(","))

    def test_sweep_and_report_dispatch(self):
        """sweep passes the parsed grids to cells; report gets the resolved results root."""
        self.assertEqual(_quiet(["sweep", "--tau", "0.5", "--lsh", "64x2",
                                 "--minhash-seeds", "0"]), 0)
        self.assertEqual(self._called("cells")[0][1], ((0.5,), ((64, 2),), (0,)))
        self.assertEqual(_quiet(["report"]), 0)
        self.assertEqual(self._called("build")[0][1], (os.path.realpath(config.RESULTS),))


if __name__ == "__main__":
    unittest.main()
