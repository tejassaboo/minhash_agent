"""Tests for experiments/replay.py: grid parsing, mutations, one replayed unit, output files.

Spec: docs/spec/content_and_eval.md §1.9, §2.10.4, §2.12 (content grid); ARCHITECTURE §3.12, §4.
Upstream scenario files are only read; mutations and outputs go under support.temp_dir().
"""

import os
import random
import unittest
from unittest import mock

import support

from experiments import data, replay, stats, stub
from experiments.schema import REPLAY_EXAMPLE_FIELDS, REPLAY_FIELDS


def _skip_if_stub(fn, *args) -> None:
    """Skip the calling test while a dependency is still a NotImplementedError stub."""
    try:
        fn(*args)
    except NotImplementedError:
        raise unittest.SkipTest(f"{fn.__module__}.{fn.__name__} is still a stub")
    except Exception:  # real implementations may reject the probe input; that is fine here
        pass


class ParseGridTest(unittest.TestCase):
    def test_parse_grid_types_values_one_factor_at_a_time(self):
        """§2.12: values are typed from ContentReuse defaults; each cell changes one factor."""
        cells = replay.parse_grid(["min_saving=0,.1", "max_depth=1,3,99", "show_removed=all",
                                   "mask_numbers=0,1", "lsh=16x8"])
        self.assertEqual(cells[0], ("default", {}))
        self.assertIn(("min_saving=0", {"min_saving": 0.0}), cells)
        self.assertIn(("max_depth=99", {"max_depth": 99}), cells)
        self.assertIn(("show_removed=all", {"show_removed": "all"}), cells)
        self.assertIn(("mask_numbers=1", {"mask_numbers": True}), cells)
        self.assertIn(("lsh=16x8", {"bands": 16, "rows": 8}), cells)
        self.assertIsInstance(dict(cells)["min_saving=.1"]["min_saving"], float)
        self.assertIs(dict(cells)["mask_numbers=0"]["mask_numbers"], False)
        self.assertEqual(len(cells), 1 + 2 + 3 + 1 + 2 + 1)
        for name, kwargs in cells[1:]:
            self.assertLessEqual(len(kwargs), 2 if name.startswith("lsh=") else 1, name)

    def test_parse_grid_rejects_unknown_key(self):
        """§2.12: a grid key that is not a ContentReuse parameter is a caller error."""
        with self.assertRaises(ValueError):
            replay.parse_grid(["no_such_knob=1"])
        with self.assertRaises(ValueError):
            replay.parse_grid(["mask_numbers=maybe"])


@unittest.skipUnless(support.HAS_UPSTREAM and support.HAS_SPARTACUS, "upstream data missing")
class ReplayDataTest(unittest.TestCase):
    def setUp(self):
        self.ref = data.dataset_dirs(("hosts",))[0]
        self.unit, self.unit_dir = replay.units(self.ref)[0]
        self.files = replay._unit_files(self.unit_dir, recursive=True)

    def test_units_lists_scenarios_and_record_env(self):
        """§2.10.4: corpus units are scenario dirs; a record dataset is one 'env' unit."""
        names = [name for name, _ in replay.units(self.ref)]
        self.assertEqual(names, sorted(names))
        self.assertGreater(len(names), 1)
        record = data.dataset_dirs(("tickets",))[0]
        self.assertEqual(replay.units(record), [("env", os.path.join(record.dir, "env"))])
        top = replay._unit_files(os.path.join(record.dir, "env"), recursive=False)
        self.assertNotIn("incoming", top)

    def test_mutations_deterministic_and_differ_from_source(self):
        """§2.10.4: three seeded near-copies, each different from its source file."""
        with support.temp_dir() as tmp:
            first = replay.mutations(self.unit_dir, self.files, random.Random(7),
                                     os.path.join(tmp, "a"))
            second = replay.mutations(self.unit_dir, self.files, random.Random(7),
                                      os.path.join(tmp, "b"))
            self.assertEqual(len(first), 3)
            for path_a, path_b in zip(first, second):
                with open(path_a, encoding="utf-8") as a, open(path_b, encoding="utf-8") as b:
                    text = a.read()
                    self.assertEqual(text, b.read())
                source = os.path.basename(path_a).split("-", 1)[1]
                match = [f for f in self.files if os.path.basename(f) == source]
                with open(os.path.join(self.unit_dir, match[0]), encoding="utf-8") as src:
                    self.assertNotEqual(text.splitlines(), src.read().splitlines())

    def test_mutations_refuse_out_dir_outside_cache(self):
        """ARCHITECTURE §6.10: replay writes only under .cache."""
        with self.assertRaises(ValueError):
            replay.mutations(self.unit_dir, self.files, random.Random(0), self.unit_dir)

    def test_replay_unit_on_hosts_scenario_is_lossless(self):
        """§1.9/§2.10.4: no round-trip or rebuild failure; changed critical tokens all shown."""
        _skip_if_stub(stub.rebuild, [])
        with support.temp_dir() as tmp:
            files = self.files + replay.mutations(self.unit_dir, self.files, random.Random(1), tmp)
            counters, examples = replay.replay_unit(self.unit_dir, files, {})
        self.assertEqual(counters["roundtrip_fail"], 0)
        self.assertEqual(counters["reconstruct_fail"], 0)
        self.assertEqual(counters["critical_coverage"], 1.0)
        self.assertGreaterEqual(counters["folds_diff"], 1)
        self.assertEqual(counters["outputs"], len(files))
        self.assertGreater(counters["saving"], 0.0)
        diff = [ex for ex in examples if ex["kind"] == "diff"]
        self.assertTrue(diff and diff[0]["sent"].startswith("[reuse] "))

    def test_replay_writes_both_files_with_schema_keys(self):
        """§4: content_replay.jsonl rows have REPLAY_FIELDS; examples have their own fields."""
        _skip_if_stub(stub.rebuild, [])
        with support.temp_dir() as tmp:
            _skip_if_stub(stats.write_jsonl, os.path.join(tmp, "probe.jsonl"), [])
            with mock.patch.object(replay, "MUTATION_DIR", os.path.join(tmp, "mut")):
                code = replay.replay([self.ref], os.path.join(tmp, "out"), orders=2, seed=0)
            rows = support.read_jsonl(os.path.join(tmp, "out", "content_replay.jsonl"))
            examples = support.read_jsonl(os.path.join(tmp, "out", "replay_examples.jsonl"))
        self.assertEqual(code, 0)
        self.assertEqual(len(rows), 2 * len(replay.units(self.ref)))
        self.assertEqual({row["order"] for row in rows}, {0, 1})
        for row in rows:
            self.assertEqual(set(row), set(REPLAY_FIELDS))
            self.assertEqual((row["cell"], row["variant"]), ("default", "default"))
        self.assertTrue(examples)
        for ex in examples:
            self.assertEqual(set(ex), set(REPLAY_EXAMPLE_FIELDS))


if __name__ == "__main__":
    unittest.main()
