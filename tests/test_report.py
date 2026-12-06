"""Smoke tests for experiments/report.py on synthetic results (content_and_eval §2.13)."""

import os
import unittest
import xml.etree.ElementTree as ET

import support
from experiments import report, stats
from experiments.config import EXIT_DEFECT, EXIT_OK
from experiments.schema import (BENCH_FIELDS, REPLAY_EXAMPLE_FIELDS, REPLAY_FIELDS, ROW_FIELDS,
                                SWEEP_EXAMPLE_FIELDS, SWEEP_FIELDS)


def _row(mode: str, config: str, dataset: str, tid: str, **extra) -> dict:
    """A rows.jsonl row with every ROW_FIELDS key."""
    row = dict.fromkeys(ROW_FIELDS)
    row.update(mode=mode, config=config, dataset=dataset, variant="default", tid=tid, seq=0,
               reused=False, passed=True, false_reuse=False, model_requests=3, tool_calls=4,
               input_tokens=900, output_tokens=50, input_tokens_est=900, wall_s=6.0,
               policy_s=0.0, content_s=0.0, overhead_s=0.0, index_build_s=0.0,
               content_outputs=0, content_folds_exact=0, content_folds_diff=0,
               content_chars_in=0, content_chars_out=0, content_fallbacks={},
               roundtrip_fail=0, reconstruct_fail=0, simulated=False, projected=False,
               turn_input_tokens_est=[300, 300, 300], answer_source="stub")
    row.update(extra)
    return row


def _task_rows() -> list[dict]:
    """offline-task C0/C1: one SIMULATED stand-in task and one reused task per config."""
    sim = {"simulated": True, "projected": True, "answer_source": "standin-oracle"}
    return [_row("offline-task", "C0", "tickets", "t1", **sim),
            _row("offline-task", "C0", "tickets", "t2", **sim),
            _row("offline-task", "C1", "tickets", "t1", **sim, policy_s=0.001,
                 overhead_s=0.001, index_build_s=0.2),
            _row("offline-task", "C1", "tickets", "t2", reused=True, model_requests=0,
                 tool_calls=0, input_tokens_est=0, wall_s=0.0, policy_s=0.002,
                 overhead_s=0.002, projected=True)]


def _content_rows() -> list[dict]:
    """offline-content C0/C2 rows for one hosts and one logs task."""
    folded = {"content_outputs": 5, "content_folds_diff": 2, "content_chars_in": 4000,
              "content_chars_out": 2500, "content_s": 0.01, "overhead_s": 0.01,
              "content_fallbacks": {"below_floor": 1}, "turn_input_tokens_est": [300, 250, 200]}
    return [_row("offline-content", cfg, ds, f"{ds}-1", **(folded if cfg == "C2" else {}))
            for ds in ("hosts", "logs") for cfg in ("C0", "C2")]


def _sweep_rows() -> list[dict]:
    """sweep.csv rows: a tau factor over two seeds and gate on/off, plus LSH shapes."""
    base = dict.fromkeys(SWEEP_FIELDS, "")
    base.update(dataset="tickets", variant="default", n=10, oracle_reusable=4, dup_count=5)
    rows = [{**base, "factor": "tau", "tau_necessary": tau, "gate": gate, "minhash_seed": seed,
             "reuses": 4, "correct": 4 - (tau < 0.5 and not gate), "false": int(tau < 0.5),
             "precision": 1.0, "recall": 0.8}
            for tau in (0.3, 0.7, 0.9) for gate in (True, False) for seed in (0, 1)]
    rows += [{**base, "factor": "lsh", "bands": b, "rows": r, "correct": 3, "recall": ""}
             for b, r in ((16, 8), (64, 2))]
    return rows


def _write_results(root: str, defect: bool = False) -> None:
    """Every report input under root, in the layout of ARCHITECTURE §4."""
    stats.write_jsonl(os.path.join(root, "task", "rows.jsonl"), _task_rows())
    stats.write_jsonl(os.path.join(root, "content", "rows.jsonl"), _content_rows())
    stats.write_csv(os.path.join(root, "sweep", "sweep.csv"), _sweep_rows(), SWEEP_FIELDS)
    example = dict(zip(SWEEP_EXAMPLE_FIELDS, ("tickets", "default", "default", "p1", "t9", "h3",
                                              "history", 0.66, 0.64, True, False, "agent",
                                              "agent:veto")))
    stats.write_jsonl(os.path.join(root, "sweep", "sweep_examples.jsonl"), [example])
    bench = [dict(zip(BENCH_FIELDS, (n, m, us, 0.1, 2.0, "synthetic")))
             for n, us in ((140, 30.0), (960, 60.0)) for m in ("lsh", "brute")]
    stats.write_csv(os.path.join(root, "bench", "bench.csv"), bench, BENCH_FIELDS)
    replay = [dict(zip(REPLAY_FIELDS, (ds, "default", "s1", 0, cell, 10, 8, 6, 2, 3, 1000, 600,
                                       0.4, 1.5, {"no_candidate": 2}, 0, int(defect), 1.0)))
              for ds in ("revisions", "logs") for cell in ("default", "mask_numbers=1")]
    stats.write_jsonl(os.path.join(root, "replay", "content_replay.jsonl"), replay)
    examples = [dict(zip(REPLAY_EXAMPLE_FIELDS, ("revisions", "default", "s1", "diff", "diff",
                                                 "#2 read_file", 800, 200,
                                                 "[reuse] #2 = #1 with 1 change\n-a\n+b"))),
                dict(zip(REPLAY_EXAMPLE_FIELDS, ("logs", "default", "s1", "full", "below_floor",
                                                 "#4 read_file", 500, 500, "log ```text```")))]
    stats.write_jsonl(os.path.join(root, "replay", "replay_examples.jsonl"), examples)


def _read(path: str) -> str:
    """A UTF-8 text file's contents."""
    with open(path, encoding="utf-8") as handle:
        return handle.read()


class ReportTest(unittest.TestCase):
    """report.build on synthetic results."""

    def test_build_writes_tables_examples_and_parseable_figures(self):
        """R-1: tables.md, examples.md, every F1-F9 figure parses, flags and examples appear."""
        with support.temp_dir() as root:
            _write_results(root)
            self.assertEqual(report.build(root), EXIT_OK)
            tables = _read(os.path.join(root, "tables.md"))
            examples = _read(os.path.join(root, "examples.md"))
            figures = sorted(os.listdir(os.path.join(root, "figures")))
            for path in figures:
                ET.parse(os.path.join(root, "figures", path))
            self.assertEqual(len(figures), len(report.FIGURES))
            self.assertIn("threshold_tickets.svg", figures)
            self.assertIn("SIMULATED", tables)
            self.assertIn("PROJECTED", tables)
            self.assertIn("Skipped (inputs missing): none", tables)
            self.assertIn("[reuse] #2 = #1 with 1 change", examples)
            self.assertIn("````", examples)              # fence longer than the inner ```
            self.assertIn('"J": 0.66', examples)
            eff = _read(os.path.join(root, "figures", "eff_vs_acc.svg"))
            self.assertIn("SIMULATED", eff)
            self.assertIn("PROJECTED", eff)
            self.assertTrue(os.path.isfile(os.path.join(root, "task", "summary.csv")))

    def test_build_reports_missing_inputs_as_skipped(self):
        """R-2: with only offline-content rows, sweep/replay figures are skipped, not errors."""
        with support.temp_dir() as root:
            stats.write_jsonl(os.path.join(root, "content", "rows.jsonl"), _content_rows())
            self.assertEqual(report.build(root), EXIT_OK)
            tables = _read(os.path.join(root, "tables.md"))
            for label in ("F2 threshold_<ds>", "F5 retrieval_recall", "F9 max_wrong_j"):
                self.assertIn(label, tables)
            self.assertTrue(os.path.isfile(os.path.join(root, "figures",
                                                        "content_cumulative.svg")))
            self.assertIn("Not available.", _read(os.path.join(root, "examples.md")))

    def test_build_empty_root_writes_skeleton(self):
        """R-3: an empty results root still yields tables.md and examples.md."""
        with support.temp_dir() as root:
            self.assertEqual(report.build(root), EXIT_OK)
            self.assertTrue(os.path.isfile(os.path.join(root, "tables.md")))

    def test_derived_report_figures(self):
        """R-5: drift-free reuse shares, history-read proxy and in-trajectory saving by hand."""
        live = [_row("live", "C0", "tickets", "t1", input_tokens=600, model_requests=3,
                     tool_calls=2, wall_s=6.0, passed=False),
                _row("live", "C0", "tickets", "t2", input_tokens=400, model_requests=1,
                     tool_calls=2, wall_s=4.0, turn_input_tokens_est=[100, 8000]),
                _row("live", "C1", "tickets", "t1", reused=True),
                _row("live", "C1", "tickets", "t2", turn_input_tokens_est=[100, 200])]
        # fold at request 1 saves 800 chars in each of the 4 later requests: 3200 chars = 800 tokens
        content = [_row("live", "C2", "revisions", "t3", model_requests=5, input_tokens=7200,
                        tool_log=[[1, "read_file", "exact", 1000, 200],
                                  [3, "grep", "full", 400, 400]])]
        with support.temp_dir() as root:
            stats.write_jsonl(os.path.join(root, "live", "rows.jsonl"), live)
            stats.write_jsonl(os.path.join(root, "live_content_log", "rows.jsonl"), content)
            lines = report._derived(root)
        self.assertIn("| all | 2 | 1 | 60 | 75 | 50 | 60 | 1 | 50 |", lines)
        self.assertIn("| C0 | 1 | 1 | 1 | 100 |  |", lines)
        self.assertIn("| C1 | 1 | 1 | 0 |  | 100 |", lines)
        # C0: turns 300+300+300 (t1) and 100+8000 (t2); jump 7900 carried once: 7900 / 9000
        self.assertTrue(any(line.startswith("First jump") and "87.8 %" in line for line in lines))
        self.assertIn("| v1 logged run | all | 1 | 800 | 7200 | 10 |", lines)

    def test_build_returns_defect_on_reconstruct_fail(self):
        """R-4: a replay row with reconstruct_fail > 0 makes build return EXIT_DEFECT."""
        with support.temp_dir() as root:
            _write_results(root, defect=True)
            self.assertEqual(report.build(root), EXIT_DEFECT)


if __name__ == "__main__":
    unittest.main()
