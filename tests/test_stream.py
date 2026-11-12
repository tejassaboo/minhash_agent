"""Tests for experiments/stream.py: E-5, E-6, row schema, flag parsing, projection, run_all.

Spec: docs/spec/content_and_eval.md §2.8-2.10, §3.3 (E-5, E-6); ARCHITECTURE §3.9, §4.
Streams use workdir indexes 9900+ so they never collide with real runs.
"""

import json
import os
import unittest
from unittest import mock

import support

import policy
from experiments import stats, variants
from experiments import stream
from experiments.config import EXIT_OK
from experiments.schema import ROW_FIELDS, SUMMARY_FIELDS, DatasetRef, RunOptions


def _tickets() -> DatasetRef:
    """The shipped tickets build."""
    return DatasetRef("tickets", "default", support.shipped("tickets"),
                      os.path.join(support.shipped("tickets"), "verify.py"))


def _landed(call) -> bool:
    """False while a dependency is still a NotImplementedError stub."""
    try:
        call()
    except NotImplementedError:
        return False
    except Exception:
        return True
    return True


class _FakePolicy:
    """Never reuses; records every record() call (E-5)."""

    instances: list = []

    def __init__(self, env_dir, params=None):
        self.calls = []
        _FakePolicy.instances.append(self)

    def lookup(self, task):
        log = {"matched_source": None, "J": None, "Jhat": None, "n_lsh": 0}
        return policy.Decision("agent", None, "no-candidates", log, [])

    def record(self, task, answer, *, verified):
        self.calls.append((task["tid"], verified))
        return verified is True


@unittest.skipUnless(support.HAS_UPSTREAM and support.HAS_SPARTACUS, "needs upstream data")
class TestStreamLoop(unittest.TestCase):
    """E-5 / E-6: the stream loop with the real verifier and the SIMULATED stand-in."""

    def _fake_run(self, p: float) -> tuple[list[dict], list]:
        _FakePolicy.instances = []
        opts = RunOptions(mode="offline-task", limit=4, standin_p=p)
        with mock.patch.object(policy, "TaskReusePolicy", _FakePolicy):
            rows = stream.run_stream(_tickets(), "C1", opts, index=9901)
        return rows, _FakePolicy.instances[0].calls

    def test_record_once_per_task_with_verdict_p1(self):
        """E-5: record() exactly once per task, verified == passed."""
        rows, calls = self._fake_run(1.0)
        self.assertEqual([r["tid"] for r in rows], [tid for tid, _ in calls])
        self.assertEqual([r["passed"] for r in rows], [v for _, v in calls])
        self.assertTrue(all(r["passed"] for r in rows))

    def test_nothing_verified_with_corrupting_standin_p0(self):
        """E-5: with a p=0 stand-in every answer is corrupted, so nothing is verified."""
        rows, calls = self._fake_run(0.0)
        self.assertEqual(len(calls), len(rows))
        self.assertFalse(any(v for _, v in calls))

    def test_offline_task_rows_schema_and_false_reuse(self):
        """E-6: tickets --limit 10 C1 rows have exactly ROW_FIELDS; false_reuse = reused & !passed."""
        rows = stream.run_stream(_tickets(), "C1", RunOptions(mode="offline-task", limit=10),
                                 index=9902, run_id="t")
        self.assertEqual(len(rows), 10)
        for i, row in enumerate(rows):
            self.assertEqual(tuple(row), ROW_FIELDS)
            self.assertEqual(row["false_reuse"], row["reused"] and not row["passed"])
            self.assertIsNotNone(row["decision"])
            self.assertEqual(row["decision"]["verified"], row["passed"])
            self.assertEqual(row["index_build_s"] > 0, i == 0)
            self.assertEqual(row["simulated"], row["answer_source"] == "standin-oracle")
        json.dumps(rows)   # JSON-serialisable

    def test_task_reuse_off_has_null_reuse_fields(self):
        """§4: reuse_*, n_candidates and decision are null when task reuse is off."""
        rows = stream.run_stream(_tickets(), "C0", RunOptions(mode="offline-task", limit=2),
                                 index=9903)
        for row in rows:
            for name in ("reuse_src", "reuse_j", "reuse_jhat", "reuse_reason",
                         "n_candidates", "decision"):
                self.assertIsNone(row[name], name)
            self.assertFalse(row["reused"])

    def test_projection_fills_non_reused_costs(self):
        """§2.10.1: non-reused offline-task rows take the C0 means and are flagged projected."""
        means = dict.fromkeys(stream.COST_FIELDS, 3.0)
        rows = stream.run_stream(_tickets(), "C0", RunOptions(mode="offline-task", limit=2),
                                 index=9904, projection={("tickets", "C0"): means})
        for row in rows:
            self.assertTrue(row["projected"])
            self.assertEqual(row["model_requests"], 3.0)
            self.assertGreaterEqual(row["wall_s"], 3.0 * stream.SIM_REQUEST_S)

    def test_agent_exception_becomes_agent_error(self):
        """ARCHITECTURE §5.7: a crashing agent fails its task, the stream continues."""
        def boom(workdir, task, content_on):
            raise RuntimeError("x")
        with mock.patch.object(stream, "make_agent", lambda ref, opts: boom):
            rows = stream.run_stream(_tickets(), "C0", RunOptions(mode="offline-task", limit=2),
                                     index=9905)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["agent_error"] == "RuntimeError: x" for r in rows))
        self.assertFalse(any(r["passed"] for r in rows))


class TestFlags(unittest.TestCase):
    """--policy-flag / --content-flag parsing and the output-root guard."""

    def test_run_all_refuses_out_dir_outside_submission(self):
        """Style rule 10: outputs only under submission/."""
        with self.assertRaises(ValueError):
            stream.run_all([], RunOptions(mode="offline-task"), "/tmp/elsewhere")

    def test_policy_params_typed_parsing(self):
        """Strings are typed by the PolicyParams field types; seed comes from the argument."""
        params = stream.policy_params({"tau_necessary": "0.6", "use_cue": "false", "bands": "32",
                                       "near_tie_window": "none", "retrieval": "key"}, 7)
        self.assertEqual(params.tau_necessary, 0.6)
        self.assertIs(params.use_cue, False)
        self.assertEqual(params.bands, 32)
        self.assertIsNone(params.near_tie_window)
        self.assertEqual(params.retrieval, "key")
        self.assertEqual(params.seed, 7)
        self.assertEqual(stream.policy_params({}, 580), policy.PolicyParams())

    def test_unknown_or_bad_flag_raises(self):
        """Unknown keys and unparseable values raise ValueError."""
        with self.assertRaises(ValueError):
            stream.policy_params({"nope": "1"}, 0)
        with self.assertRaises(ValueError):
            stream.policy_params({"use_cue": "maybe"}, 0)
        with self.assertRaises(ValueError):
            stream.content_kwargs({"bogus": "1"})

    def test_content_kwargs_typed_parsing(self):
        """Strings are typed by ContentReuse.__init__ annotations."""
        kwargs = stream.content_kwargs({"min_chars": "100", "min_saving": "0", "mask_numbers": "1",
                                        "show_removed": "all"})
        self.assertEqual(kwargs, {"min_chars": 100, "min_saving": 0.0, "mask_numbers": True,
                                  "show_removed": "all"})
        self.assertIsInstance(kwargs["min_saving"], float)


@unittest.skipUnless(_landed(lambda: stats.read_jsonl(os.devnull)), "stats.read_jsonl is a stub")
class TestProjection(unittest.TestCase):
    """load_projection on synthetic offline-content rows."""

    def test_means_per_dataset_and_config(self):
        """Per-(dataset, config) means of the cost fields; {} when missing."""
        self.assertEqual(stream.load_projection(None), {})
        rows = [{"mode": "offline-content", "dataset": "hosts", "config": "C0",
                 **dict.fromkeys(stream.COST_FIELDS, value)} for value in (2, 4)]
        rows.append({"mode": "offline-content", "dataset": "hosts", "config": "C2",
                     **dict.fromkeys(stream.COST_FIELDS, 1)})
        with support.temp_dir() as tmp:
            self.assertEqual(stream.load_projection(tmp), {})
            with open(os.path.join(tmp, "rows.jsonl"), "w", encoding="utf-8") as handle:
                handle.write("".join(json.dumps(r) + "\n" for r in rows))
            proj = stream.load_projection(tmp)
        self.assertEqual(proj[("hosts", "C0")]["input_tokens_est"], 3.0)
        self.assertEqual(proj[("hosts", "C2")]["model_requests"], 1.0)


@unittest.skipUnless(support.HAS_UPSTREAM and support.HAS_SPARTACUS
                     and _landed(lambda: stats.summarize([], {}))
                     and _landed(variants.code_hashes), "stats/variants still stubs")
class TestRunAll(unittest.TestCase):
    """run_all writes rows.jsonl, summary.csv and meta.json."""

    def test_run_all_writes_three_files(self):
        """A tiny offline-task run produces all three outputs and exits 0."""
        opts = RunOptions(mode="offline-task", configs=("C0", "C1"), limit=3,
                          project_from=os.devnull)
        with support.temp_dir() as tmp:
            out = os.path.join(tmp, "run")
            code = stream.run_all([_tickets()], opts, out)
            self.assertEqual(code, EXIT_OK)
            rows = support.read_jsonl(os.path.join(out, "rows.jsonl"))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(tuple(sorted(r)) == tuple(sorted(ROW_FIELDS)) for r in rows))
            with open(os.path.join(out, "summary.csv"), encoding="utf-8") as handle:
                self.assertEqual(handle.readline().strip().split(","), list(SUMMARY_FIELDS))
            with open(os.path.join(out, "meta.json"), encoding="utf-8") as handle:
                meta = json.load(handle)
        self.assertEqual(meta["mode"], "offline-task")
        self.assertIn("policy_knobs", meta)
        self.assertTrue(meta["standin_note"])


if __name__ == "__main__":
    unittest.main()
