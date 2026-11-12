"""Tests for experiments/data.py: discovery, task loading and staging (content_and_eval §2.2-2.3)."""

import json
import os
import unittest
from unittest import mock

import support
from experiments import config, data
from experiments.schema import DatasetRef

FORBIDDEN = ("incoming", "hidden", "verify.py", "MANIFEST.json")


def _all_paths(root: str) -> list[str]:
    """Every file and directory path under root."""
    found = []
    for base, dirs, names in os.walk(root):
        found += [os.path.join(base, name) for name in dirs + names]
    return found


class ResolveNamesTest(unittest.TestCase):
    def test_groups_and_lists_resolve(self):
        """resolve_names: groups map to config tuples, comma lists are kept in order."""
        self.assertEqual(data.resolve_names("main8"), config.MAIN8)
        self.assertEqual(data.resolve_names("heldout2"), config.HELDOUT2)
        self.assertEqual(data.resolve_names("tickets, hosts"), ("tickets", "hosts"))

    def test_unknown_names_raise(self):
        """resolve_names: unknown or empty specs raise ValueError."""
        for spec in ("nope", "tickets,nope", "", ","):
            with self.assertRaises(ValueError):
                data.resolve_names(spec)


class HelpersTest(unittest.TestCase):
    def test_workdir_for_has_fixed_length(self):
        """A10: every stream workdir path has the same length."""
        paths = [data.workdir_for(i) for i in (0, 7, 42, 999, 9999)]
        self.assertEqual(len({len(path) for path in paths}), 1)
        self.assertTrue(paths[1].endswith(os.path.join("s0007", "task")))
        self.assertTrue(paths[1].startswith(config.WORK_DIR))

    def test_workdir_for_differs_between_processes(self):
        """Concurrent runs (different pids) never share a stream workdir."""
        with mock.patch.object(os, "getpid", return_value=1234):
            first = data.workdir_for(0)
        with mock.patch.object(os, "getpid", return_value=98765):
            second = data.workdir_for(0)
        self.assertNotEqual(first, second)
        self.assertEqual(len(first), len(second))

    def test_alnum_lower_strips_punctuation(self):
        """alnum_lower normalises scenario names like FLT-1646 and FLT1646 alike."""
        self.assertEqual(data.alnum_lower("FLT-1646"), "flt1646")
        self.assertEqual(data.alnum_lower(" a_B.c "), "abc")


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not present")
class UpstreamTest(unittest.TestCase):
    def test_default_refs_point_at_upstream(self):
        """§2.2: 'default' -> UPSTREAM/<name> with its verify.py."""
        refs = data.dataset_dirs(("tickets", "hosts"))
        self.assertEqual([ref.name for ref in refs], ["tickets", "hosts"])
        for ref in refs:
            self.assertEqual(ref.variant, "default")
            self.assertEqual(ref.dir, support.shipped(ref.name))
            self.assertEqual(ref.verify, os.path.join(ref.dir, "verify.py"))
        self.assertEqual(data.manifest(refs[0])["dataset"], "tickets")

    def test_explicit_paths_have_no_verify(self):
        """§2.2: explicit comma paths keep their basename; only UPSTREAM/<name> gets verify."""
        refs = data.dataset_dirs(("tickets",), support.shipped("tickets"))
        self.assertEqual(refs[0].verify, os.path.join(support.shipped("tickets"), "verify.py"))
        with support.temp_dir() as tmp:
            build = os.path.join(tmp, "tickets-p3")
            os.makedirs(os.path.join(build, "env"))
            ref = data.dataset_dirs(("tickets",), build)[0]
            self.assertEqual((ref.name, ref.variant, ref.verify), ("tickets", "tickets-p3", None))
            self.assertEqual(data.manifest(ref), {})
            with self.assertRaises(FileNotFoundError):
                data.dataset_dirs(("tickets",), tmp)

    def test_load_tasks_sorted_and_limited(self):
        """§2.2: tasks come back sorted by (seq, tid); limit keeps the first N."""
        ref = data.dataset_dirs(("tickets",))[0]
        tasks = data.load_tasks(ref)
        keys = [(task["seq"], task["tid"]) for task in tasks]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(tasks), len(os.listdir(os.path.join(ref.dir, "env", "incoming"))))
        self.assertEqual(data.load_tasks(ref, limit=3), tasks[:3])

    def test_stage_record_and_corpus_tasks(self):
        """E-1: staging copies env files and the scenario tree, never labels, and no symlinks."""
        for name in ("tickets", "hosts"):
            ref = data.dataset_dirs((name,))[0]
            task = data.load_tasks(ref, limit=1)[0]
            with support.temp_dir() as tmp:
                workdir = os.path.join(tmp, "task")
                result = data.stage(ref, task, workdir)
                self.assertIsNone(result["stage_warning"], name)
                with open(os.path.join(workdir, "task.json"), encoding="utf-8") as handle:
                    self.assertEqual(json.load(handle), task)
                self.assertTrue(os.path.isfile(os.path.join(workdir, "INSTRUCTIONS.md")))
                self.assertTrue(os.path.isfile(os.path.join(workdir, "history.jsonl")))
                for path in _all_paths(workdir):
                    self.assertFalse(os.path.islink(path), path)
                    self.assertNotIn(os.path.basename(path), FORBIDDEN, path)
                self.assertFalse(os.path.exists(os.path.join(workdir, "scenarios")))
                if name == "hosts":
                    self._assert_scenario_tree(ref, task, workdir)

    def _assert_scenario_tree(self, ref: DatasetRef, task: dict, workdir: str):
        """The matching scenario's contents sit at the workdir root, and nothing else."""
        scenarios = os.path.join(ref.dir, "env", "scenarios")
        match = [d for d in os.listdir(scenarios)
                 if data.alnum_lower(d) == data.alnum_lower(task["scenario"])]
        self.assertEqual(len(match), 1)
        source = os.path.join(scenarios, match[0])
        for path in _all_paths(source):
            rel = os.path.relpath(path, source)
            self.assertTrue(os.path.exists(os.path.join(workdir, rel)), rel)
        others = [d for d in os.listdir(scenarios) if d != match[0]]
        self.assertTrue(all(not os.path.exists(os.path.join(workdir, d)) for d in others))

    def test_stage_unmatched_scenario_warns_and_resets(self):
        """§2.3: an unknown scenario warns; restaging wipes files left by an earlier task."""
        ref = data.dataset_dirs(("hosts",))[0]
        task = dict(data.load_tasks(ref, limit=1)[0], scenario="no-such-scenario")
        with support.temp_dir() as tmp:
            workdir = os.path.join(tmp, "task")
            os.makedirs(workdir)
            with open(os.path.join(workdir, "answer.json"), "w", encoding="utf-8") as handle:
                handle.write("{}")
            self.assertEqual(data.stage(ref, task, workdir)["stage_warning"],
                             "scenario-unmatched")
            self.assertFalse(os.path.exists(os.path.join(workdir, "answer.json")))
            self.assertTrue(os.path.isfile(os.path.join(workdir, "task.json")))


@unittest.skipUnless(os.path.isdir(config.VARIANTS_DIR), "no generated variants in .cache")
class VariantsTest(unittest.TestCase):
    def test_dev_discovery_excludes_held_out_seeds(self):
        """§5.2: dev takes <name>-s<N> outside val/test seeds and <group>/<name> builds."""
        held = {f"s{seed}" for seeds in config.SEED_SPLITS.values() for seed in seeds}
        refs = data.dataset_dirs(config.ALL10, "dev")
        for ref in refs:
            self.assertIn(ref.name, config.ALL10)
            self.assertIsNone(ref.verify)
            self.assertTrue(os.path.isdir(os.path.join(ref.dir, "env")))
            self.assertNotIn(ref.variant.rsplit("-", 1)[-1], held)
            if "/" in ref.variant:
                self.assertEqual(ref.dir, os.path.join(config.VARIANTS_DIR, ref.variant))
        only = data.dataset_dirs(("tickets",), "dev")
        self.assertTrue(all(ref.name == "tickets" for ref in only))

    def test_missing_split_names_variants_command(self):
        """§5.2: a missing val/test build raises FileNotFoundError naming the variants command."""
        missing = [n for n in config.ALL10 for seed in config.SEED_SPLITS["test"]
                   if not os.path.isdir(os.path.join(config.VARIANTS_DIR, f"{n}-s{seed}"))]
        if not missing:
            self.skipTest("all test-split variants exist")
        with self.assertRaises(FileNotFoundError) as caught:
            data.dataset_dirs(config.ALL10, "test")
        self.assertIn("python3 -B -m experiments variants --seeds 9001-9005", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
