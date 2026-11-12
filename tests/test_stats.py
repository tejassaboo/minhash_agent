"""Tests for experiments/stats.py (E-8, summarize, CSV I/O) and experiments/svg.py (E-9)."""

import json
import os
import unittest
import xml.etree.ElementTree as ET

import support
from experiments import stats, svg
from experiments.schema import SUMMARY_FIELDS, DatasetRef


def _row(dataset: str, reused: bool, passed: bool, **extra) -> dict:
    """A minimal rows.jsonl row for summarize."""
    row = {"mode": "offline-task", "config": "C1", "dataset": dataset, "variant": "default",
           "reused": reused, "passed": passed, "simulated": False, "projected": False,
           "input_tokens": 10, "wall_s": 0.5, "content_folds_exact": 1,
           "content_folds_diff": 2, "content_chars_in": 100, "content_chars_out": 40}
    row.update(extra)
    return row


class TestWilsonMcnemar(unittest.TestCase):
    """E-8: interval and test against hand-computed values."""

    def test_wilson_hand_computed(self):
        lo, hi = stats.wilson(8, 10)
        self.assertAlmostEqual(lo, 0.4902, delta=1e-3)
        self.assertAlmostEqual(hi, 0.9433, delta=1e-3)

    def test_wilson_edges(self):
        self.assertEqual(stats.wilson(0, 0), (0.0, 1.0))
        lo, hi = stats.wilson(10, 10)
        self.assertLessEqual(hi, 1.0)
        self.assertGreater(lo, 0.6)

    def test_mcnemar_fixed_vectors(self):
        self.assertAlmostEqual(stats.mcnemar([True] * 5, [False] * 5), 0.0625)
        both = [True, False, True, False]
        self.assertEqual(stats.mcnemar(both, [not v for v in both]), 1.0)
        self.assertEqual(stats.mcnemar([True, False], [True, False]), 1.0)
        # b=1, c=4: 2 * (C(5,0) + C(5,1)) / 32 = 0.375
        a = [True] + [False] * 4
        self.assertAlmostEqual(stats.mcnemar(a, [not v for v in a]), 0.375)

    def test_mcnemar_length_mismatch(self):
        with self.assertRaises(ValueError):
            stats.mcnemar([True], [True, False])


class TestSummarize(unittest.TestCase):
    """Grouping, the ALL row, precision/recall math, and the accuracy blanking rules."""

    def test_groups_and_all_row(self):
        rows = [_row("tickets", True, True), _row("tickets", True, False),
                _row("tickets", False, True), _row("bugs", True, True)]
        out = stats.summarize(rows, {("tickets", "default"): 4, ("bugs", "default"): 2})
        by = {r["dataset"]: r for r in out}
        self.assertEqual([r["dataset"] for r in out], ["bugs", "tickets", "ALL"])
        tickets = by["tickets"]
        self.assertEqual((tickets["n"], tickets["reuses"], tickets["correct_reuses"],
                          tickets["false_reuses"]), (3, 2, 1, 1))
        self.assertEqual(tickets["reuse_precision"], 0.5)
        self.assertEqual(tickets["reuse_recall"], 0.25)
        self.assertAlmostEqual(tickets["accuracy"], round(2 / 3, 6))
        self.assertEqual(tickets["acc_lo"], round(stats.wilson(2, 3)[0], 6))
        pooled = by["ALL"]
        self.assertEqual((pooled["variant"], pooled["n"], pooled["dup_count"]), ("ALL", 4, 6))
        self.assertAlmostEqual(pooled["reuse_recall"], round(2 / 6, 6))
        self.assertEqual(pooled["input_tokens"], 40)
        self.assertEqual(pooled["wall_s"], 2.0)
        self.assertEqual(pooled["content_folds"], 12)
        self.assertEqual(pooled["content_chars_saved"], 240)

    def test_blanks(self):
        rows = [_row("tickets", False, True, simulated=True), _row("tickets", True, True)]
        out = stats.summarize(rows, {})
        for r in out:
            self.assertIsNone(r["accuracy"])
            self.assertTrue(r["simulated"])
            self.assertIsNone(r["reuse_recall"])
            self.assertIsNone(r["dup_count"])
        none = stats.summarize([_row("bugs", False, True, mode="offline-content")], {})
        self.assertIsNone(none[0]["accuracy"])
        self.assertIsNone(none[0]["reuse_precision"])

    def test_recall_blank_for_partial_streams_and_configs_without_task_reuse(self):
        """A --limit prefix (fewer tids than MANIFEST incoming) and C0/C2 get no recall."""
        rows = [_row("tickets", True, True, tid="T-1"), _row("tickets", False, True, tid="T-2")]
        dups, incoming = {("tickets", "default"): 4}, {("tickets", "default"): 2}
        full = stats.summarize(rows, dups, incoming)[0]
        self.assertEqual((full["dup_count"], full["reuse_recall"]), (4, 0.25))
        partial = stats.summarize(rows[:1], dups, incoming)
        self.assertTrue(all(r["reuse_recall"] is None and r["dup_count"] is None
                            for r in partial))
        c0 = stats.summarize([_row("tickets", False, True, config="C0", tid="T-1"),
                              _row("tickets", False, True, config="C0", tid="T-2")],
                             dups, incoming)
        self.assertTrue(all(r["reuse_recall"] is None and r["reuse_precision"] is None
                            for r in c0))

    def test_csv_round_trip_and_dup_counts(self):
        rows = [_row("tickets", True, True, simulated=True, content_fallbacks={"x": 1})]
        summary = stats.summarize(rows, {})
        with support.temp_dir() as tmp:
            path = os.path.join(tmp, "a", "summary.csv")
            stats.write_csv(path, summary, SUMMARY_FIELDS)
            back = stats.read_csv(path)
            self.assertEqual(tuple(back[0]), SUMMARY_FIELDS)
            self.assertEqual(back[0]["accuracy"], "")
            self.assertEqual(back[0]["reuses"], "1")
            stats.write_csv(path, rows, ("dataset", "content_fallbacks"))
            self.assertEqual(json.loads(stats.read_csv(path)[0]["content_fallbacks"]), {"x": 1})
            jsonl = os.path.join(tmp, "b", "rows.jsonl")
            stats.write_jsonl(jsonl, rows)
            self.assertEqual(stats.read_jsonl(jsonl), rows)
            with open(os.path.join(tmp, "MANIFEST.json"), "w", encoding="utf-8") as handle:
                json.dump({"counts": {"duplicates": 7}}, handle)
            refs = [DatasetRef("tickets", "default", tmp, None),
                    DatasetRef("bugs", "default", os.path.join(tmp, "none"), None)]
            self.assertEqual(stats.dup_counts(refs), {("tickets", "default"): 7})


class TestSvg(unittest.TestCase):
    """E-9: every chart parses as XML and carries its title and note."""

    def _check(self, doc: str, title: str = "T <&>", note: str = "SIMULATED"):
        root = ET.fromstring(doc)
        texts = [el.text for el in root.iter() if el.tag.endswith("text")]
        self.assertIn(title, texts)
        if note:
            self.assertIn(note, texts)

    def test_all_charts_parse(self):
        series = {"C0": [(0, 1.0), (1, 10.0), (2, 100.0)], "C1": [(0, 2.0), (2, 0.0)]}
        kw = {"title": "T <&>", "note": "SIMULATED"}
        self._check(svg.line_chart(series, xlabel="x", ylabel="y", **kw))
        self._check(svg.line_chart(series, xlabel="x", ylabel="y", logy=True,
                                   band={"C0": ([0.5, 5, 50], [2, 20, 200])},
                                   vlines=(1.5,), **kw))
        self._check(svg.scatter(series, xlabel="x", ylabel="y", logy=True, **kw))
        self._check(svg.grouped_bars(["a", "b"], {"C1": [-0.3, 0.5], "C2": [0.1]}, ylabel="d",
                                     **kw))

    def test_empty_and_degenerate(self):
        kw = {"title": "T <&>", "note": ""}
        self._check(svg.line_chart({}, xlabel="x", ylabel="y", **kw), note="")
        self._check(svg.scatter({"a": []}, xlabel="x", ylabel="y", logy=True, **kw), note="")
        self._check(svg.line_chart({"a": [(1, 1)]}, xlabel="x", ylabel="y", **kw), note="")
        self._check(svg.grouped_bars([], {}, ylabel="y", **kw), note="")

    def test_grid_and_save(self):
        tiles = [svg.scatter({"a": [(i, i)]}, title=f"t{i}", xlabel="x", ylabel="y")
                 for i in range(4)]
        root = ET.fromstring(svg.grid(tiles, cols=3))
        self.assertEqual(root.get("width"), str(3 * svg.WIDTH))
        self.assertEqual(root.get("height"), str(2 * svg.HEIGHT))
        self.assertEqual(sum(1 for el in root.iter() if el.tag.endswith("svg")), 5)
        ET.fromstring(svg.grid([]))
        with support.temp_dir() as tmp:
            path = os.path.join(tmp, "figs", "f.svg")
            svg.save(path, tiles[0])
            with open(path, encoding="utf-8") as handle:
                ET.fromstring(handle.read())


if __name__ == "__main__":
    unittest.main()
