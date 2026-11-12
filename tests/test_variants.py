"""Tests for experiments/variants.py: E-7 (no --out outside .cache), seeds, perturbation, freeze."""

import json
import os
import random
import re
import time
import unittest
from unittest import mock

import support
from experiments import variants


class AssertUnderCacheTest(unittest.TestCase):
    def test_rejects_paths_outside_cache(self):
        for bad in ("/tmp/x", "../..", os.path.join(variants.CACHE, "..", "x"), variants.CACHE):
            with self.assertRaises(ValueError, msg=bad):
                variants.assert_under_cache(bad)

    def test_accepts_paths_inside_cache(self):
        inside = os.path.join(variants.CACHE, "variants", "tickets-s1")
        self.assertEqual(variants.assert_under_cache(inside), os.path.realpath(inside))

    def test_generate_spawns_nothing_on_bad_out(self):          # E-7
        with mock.patch.object(variants.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                variants.generate(("tickets",), [1], tag="/../../../../escape")
            with mock.patch.object(variants, "VARIANTS_DIR", "/tmp/elsewhere"):
                with self.assertRaises(ValueError):
                    variants.generate(("tickets",), [1])
            run.assert_not_called()

    def test_generate_rejects_out_of_range_history(self):
        with mock.patch.object(variants.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                variants.generate(("bugs",), [1], history_size=161)
            run.assert_not_called()

    @unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not present")
    def test_generate_command_line(self):
        with support.temp_dir() as tmp, mock.patch.object(variants, "VARIANTS_DIR", tmp), \
                mock.patch.object(variants.subprocess, "run") as run:
            outs = variants.generate(("tickets",), [7], dup_rate=0.25, history_size=400, tag="-t")
            self.assertEqual(outs, [os.path.join(os.path.realpath(tmp), "tickets-s7-t")])
            cmd, kwargs = run.call_args.args[0], run.call_args.kwargs
            self.assertEqual(cmd[1], "-B")
            self.assertEqual(cmd[3:], ["--seed", "7", "--out", outs[0], "--dup-rate", "0.25",
                                       "--history-size", "400"])
            self.assertEqual(kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1")
            self.assertTrue(kwargs["check"])


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not present")
class RealGenerateTest(unittest.TestCase):
    def test_tickets_variant_upstream_untouched(self):
        root = support.shipped("tickets")
        before = support.tree_snapshot(root)
        with support.temp_dir() as tmp, mock.patch.object(variants, "VARIANTS_DIR", tmp):
            start = time.monotonic()
            out, = variants.generate(("tickets",), [4242])
            self.assertTrue(os.path.isfile(os.path.join(out, "MANIFEST.json")))
            self.assertTrue(os.path.isfile(os.path.join(out, "env", "INSTRUCTIONS.md")))
            with mock.patch.object(variants.subprocess, "run") as run:   # second call is a no-op
                variants.generate(("tickets",), [4242])
                run.assert_not_called()
            if time.monotonic() - start > 10:
                print("note: tickets generation took > 10 s")
        self.assertEqual(support.tree_snapshot(root), before)
        found = [b for b, d, _ in os.walk(support.UPSTREAM) if "__pycache__" in d]
        self.assertEqual(found, [], "a __pycache__ appeared upstream")


class ParseSeedsTest(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(variants.parse_seeds("9001-9005"), [9001, 9002, 9003, 9004, 9005])
        self.assertEqual(variants.parse_seeds("1,3,5"), [1, 3, 5])
        self.assertEqual(variants.parse_seeds("7"), [7])
        self.assertEqual(variants.parse_seeds("1-2,9"), [1, 2, 9])


class PerturbTextTest(unittest.TestCase):
    TEXT = "".join(f"host api-{i:02d} port {8000 + i} status ok\n" for i in range(30))
    TOKENS = [f"api-{i:02d}" for i in range(30)]

    def test_deterministic(self):
        for seed in range(50):
            a = variants.perturb_text(self.TEXT, random.Random(seed), self.TOKENS)
            b = variants.perturb_text(self.TEXT, random.Random(seed), self.TOKENS)
            self.assertEqual(a, b)

    def test_changes_something_over_many_seeds(self):
        outs = [variants.perturb_text(self.TEXT, random.Random(s), self.TOKENS) for s in range(200)]
        changed = [o for o in outs if o != self.TEXT]
        self.assertGreater(len(changed), 50)
        self.assertTrue(any("\r\n" in o for o in outs))
        self.assertTrue(any(not o.isascii() for o in outs))
        renamed = [o for o in outs if re.search(r"\bapi-\d\dx\d+\b", o)]
        self.assertTrue(renamed)
        for out in renamed:                                    # the renamed token is gone everywhere
            old = re.search(r"\b(api-\d\d)x\d+\b", out).group(1)
            self.assertIsNone(re.search(rf"\b{old}\b(?!x)", out))

    def test_edge_cases(self):
        for seed in range(100):
            self.assertIsInstance(variants.perturb_text("", random.Random(seed), []), str)
            self.assertIsInstance(variants.perturb_text("one", random.Random(seed), ["one"]), str)


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not present")
class PerturbTest(unittest.TestCase):
    def test_hosts_one_seed(self):
        before = support.tree_snapshot(support.shipped("hosts"))
        with support.temp_dir() as tmp, mock.patch.object(variants, "PERTURBED_DIR", tmp):
            outs = variants.perturb(("hosts", "tickets"), [3])     # record datasets are ignored
            self.assertEqual(len(outs), 1)
            env = os.path.join(outs[0], "env")
            self.assertTrue(os.path.isfile(os.path.join(env, "INSTRUCTIONS.md")))
            self.assertFalse(os.path.exists(os.path.join(env, "incoming")))
            with open(os.path.join(outs[0], "MANIFEST.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"dataset": "hosts", "perturb_seed": 3})
            src = os.path.join(support.shipped("hosts"), "env", "scenarios")
            got = support.tree_snapshot(os.path.join(env, "scenarios"))
            self.assertEqual(set(got), set(support.tree_snapshot(src)))
            first = {p: self._read(os.path.join(env, "scenarios", p)) for p in got}
            self.assertTrue(any(first[p] != self._read(os.path.join(src, p)) for p in got))
            variants.perturb(("hosts",), [3])                      # rerun is identical
            self.assertEqual(first, {p: self._read(os.path.join(env, "scenarios", p)) for p in got})
        self.assertEqual(support.tree_snapshot(support.shipped("hosts")), before)

    @staticmethod
    def _read(path):
        with open(path, "rb") as handle:
            return handle.read()


class FreezeTest(unittest.TestCase):
    def test_freeze_roundtrip(self):
        with support.temp_dir() as tmp:
            core = os.path.join(tmp, "core")
            os.makedirs(core)
            for name in variants.CORE_FILES:
                with open(os.path.join(core, name), "w", encoding="utf-8") as handle:
                    handle.write(f"# {name}\n")
            frozen = os.path.join(tmp, "results", "FROZEN.json")
            with mock.patch.object(variants, "SUBMISSION", core), \
                    mock.patch.object(variants, "FROZEN_PATH", frozen):
                self.assertIsNone(variants.check_freeze())
                record = variants.freeze()
                self.assertEqual(set(record["sha256"]), set(variants.CORE_FILES))
                self.assertTrue(all(len(h) == 64 for h in record["sha256"].values()))
                self.assertIn("timestamp", record)
                self.assertTrue(variants.check_freeze())
                with open(os.path.join(core, variants.CORE_FILES[0]), "a", encoding="utf-8") as handle:
                    handle.write("# edited\n")
                self.assertFalse(variants.check_freeze())

    def test_code_hashes_real_files(self):
        hashes = variants.code_hashes()
        self.assertEqual(set(hashes), set(variants.CORE_FILES))


if __name__ == "__main__":
    unittest.main()
