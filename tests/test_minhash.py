"""Acceptance tests T1-T18 for minhash.py (docs/spec/minhash.md §5).

Statistical tests use planted pairs: string sets built directly (no shingling) with an exact
Jaccard of m/n, and a fresh tag per trial so every trial hashes new inputs. All seeds are fixed
(minhash.SEED = 580), so every result is deterministic. Thresholds come from the spec and must
never be tuned, nor the seed changed, to make a test pass.
"""

import math
import os
import statistics
import subprocess
import sys
import time
import unittest

import minhash
import support

P = minhash.MERSENNE_P
K = minhash.NUM_PERM
FIXED_TEXT = "E-1042: database locked on Windows after the nightly backup overlaps login"


def planted_parts(tag: str, j: float, n: int) -> tuple[set[str], set[str], set[str]]:
    """(shared, A-only, B-only) string sets of a planted pair: n strings, round(j * n) shared."""
    m = round(j * n)
    d_a = (n - m) // 2
    shared = {f"{tag}|s{i}" for i in range(m)}
    a_only = {f"{tag}|a{i}" for i in range(d_a)}
    b_only = {f"{tag}|b{i}" for i in range(n - m - d_a)}
    return shared, a_only, b_only


def planted_pair(tag: str, j: float, n: int) -> tuple[set[str], set[str]]:
    """Two string sets with |A ∪ B| = n and |A ∩ B| = round(j * n), unique to `tag`."""
    shared, a_only, b_only = planted_parts(tag, j, n)
    return shared | a_only, shared | b_only


def planted_signatures(hasher, tag: str, j: float, n: int) -> tuple[tuple, tuple]:
    """Signatures of a planted pair, hashing the shared part once.

    A signature is a per-function minimum, so sig(X ∪ Y) is the element-wise min of sig(X) and
    sig(Y); this hashes n strings instead of n + m and keeps T13 inside the 10 s budget.
    """
    shared, a_only, b_only = (hasher.signature(part) for part in planted_parts(tag, j, n))
    return tuple(map(min, shared, a_only)), tuple(map(min, shared, b_only))


def sd_theory(j: float) -> float:
    """Standard deviation of the MinHash estimate at Jaccard j with K hash functions."""
    return math.sqrt(j * (1 - j) / K)


class TestTokensAndShingles(unittest.TestCase):
    """T1-T4: normalisation, shingling and exact Jaccard."""

    def test_tokens_match_generator_rules(self):
        """T1: tokens parity, raw and number-masked."""
        self.assertEqual(minhash.tokens("E-1042: DB locked!"), ["e", "1042", "db", "locked"])
        self.assertEqual(minhash.tokens("req 7f3a9 at 12:30 deadbeef", True),
                         ["req", "0", "at", "0", "0", "deadbeef"])

    def test_shingles_basic_dedup_and_normalisation(self):
        """T2: shingles basics: 3-token windows, no duplicates, punctuation and case ignored."""
        self.assertEqual(minhash.shingles("a b c d"), {"a b c", "b c d"})
        self.assertEqual(minhash.shingles("x y z x y z x y z"), {"x y z", "y z x", "z x y"})
        self.assertEqual(minhash.shingles("A, b... C!! d?"), minhash.shingles("a b c d"))

    def test_shingles_short_and_empty_text(self):
        """T3: short and empty text: no tokens gives set(), < 3 tokens gives one shingle."""
        self.assertEqual(minhash.shingles(""), set())
        self.assertEqual(minhash.shingles("!!!"), set())
        self.assertEqual(minhash.shingles("hi"), {"hi"})
        self.assertEqual(minhash.shingles("hi there"), {"hi there"})
        self.assertEqual(minhash.shingles("hi there you"), {"hi there you"})

    def test_jaccard_exact_values(self):
        """T4: exact jaccard, with the empty set never matching (not even itself)."""
        self.assertEqual(minhash.jaccard({1, 2}, {2, 3}), 1 / 3)
        self.assertEqual(minhash.jaccard(set(), set()), 0.0)
        s = {"a b c", "b c d"}
        self.assertEqual(minhash.jaccard(s, s), 1.0)


class TestSignatures(unittest.TestCase):
    """T5-T11: hash family, signatures and estimator accuracy."""

    @classmethod
    def setUpClass(cls):
        cls.hasher = minhash.MinHasher()

    def test_signature_deterministic_in_process(self):
        """T5: determinism (in process): same seed agrees, a different seed differs."""
        s = minhash.shingles(FIXED_TEXT)
        self.assertEqual(minhash.MinHasher().signature(s), minhash.MinHasher().signature(s))
        self.assertNotEqual(minhash.MinHasher(seed=1).signature(s), self.hasher.signature(s))

    def test_signature_deterministic_across_processes(self):
        """T6: determinism (cross process): PYTHONHASHSEED=1 and =2 match in-process."""
        expected = repr(self.hasher.text_signature(FIXED_TEXT))
        code = f"import minhash; print(repr(minhash.MinHasher().text_signature({FIXED_TEXT!r})))"
        for hash_seed in ("1", "2"):
            env = dict(os.environ, PYTHONHASHSEED=hash_seed)
            out = subprocess.run([sys.executable, "-B", "-c", code], cwd=support.SUBMISSION,
                                 env=env, capture_output=True, text=True, check=True)
            self.assertEqual(out.stdout.strip(), expected, f"PYTHONHASHSEED={hash_seed}")

    def test_signature_shape_and_empty_sentinel(self):
        """T7: signature shape: 128 values in [0, P); the empty set gives (P,)*128."""
        sig = self.hasher.signature(minhash.shingles(FIXED_TEXT))
        self.assertIsInstance(sig, tuple)
        self.assertEqual(len(sig), K)
        self.assertTrue(all(0 <= v < P for v in sig))
        self.assertEqual(self.hasher.signature(set()), (P,) * K)

    def test_estimate_identity_and_disjoint(self):
        """T8: identity and disjoint: estimate(s, s) == 1 and disjoint sets estimate <= 0.05."""
        sig = self.hasher.signature(minhash.shingles(FIXED_TEXT))
        self.assertEqual(minhash.estimate(sig, sig), 1.0)
        a = self.hasher.signature({f"t8|a{i}" for i in range(500)})
        b = self.hasher.signature({f"t8|b{i}" for i in range(500)})
        self.assertLessEqual(minhash.estimate(a, b), 0.05)

    def test_estimate_empty_never_matches(self):
        """T9: empty never matches: the empty sentinel estimates 0.0 against anything."""
        empty = self.hasher.signature(set())
        other = self.hasher.signature(minhash.shingles(FIXED_TEXT))
        self.assertEqual(minhash.estimate(empty, empty), 0.0)
        self.assertEqual(minhash.estimate(empty, other), 0.0)
        self.assertEqual(minhash.estimate(other, empty), 0.0)

    def test_estimate_per_pair_within_4_sigma(self):
        """T10: per-pair accuracy: every |J_hat - J| <= 4*sd + 1/128 (50 pairs per J, n = 200)."""
        for j in (0.1, 0.2, 0.5, 0.8, 0.9):
            bound = 4 * sd_theory(j) + 1 / K
            for trial in range(50):
                a, b = planted_pair(f"t10-{j}-{trial}", j, 200)
                j_hat = minhash.estimate(self.hasher.signature(a), self.hasher.signature(b))
                self.assertLessEqual(abs(j_hat - j), bound, f"J={j} trial={trial} J_hat={j_hat}")

    def test_estimate_unbiased_with_binomial_variance(self):
        """T11: unbiased, right variance: |mean - J| < 0.015, sd within ±25% (200 pairs per J)."""
        for j in (0.2, 0.5, 0.8):
            estimates = []
            for trial in range(200):
                a, b = planted_pair(f"t11-{j}-{trial}", j, 100)
                estimates.append(minhash.estimate(self.hasher.signature(a),
                                                  self.hasher.signature(b)))
            self.assertLess(abs(statistics.fmean(estimates) - j), 0.015, f"J={j}")
            ratio = statistics.stdev(estimates) / sd_theory(j)
            self.assertTrue(0.75 <= ratio <= 1.25, f"J={j} sd ratio={ratio:.3f}")


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets/common.py not found")
class TestGeneratorAgreement(unittest.TestCase):
    """T12: our shingling equals the generator's on real ticket text (env/ only)."""

    def test_shingles_and_jaccard_match_common(self):
        """T12: agreement with generator on the first 25 tickets/env/history.jsonl texts."""
        cache = os.path.join(support.UPSTREAM, "__pycache__")
        had_cache = os.path.isdir(cache)
        common = support.import_upstream_common()
        rows = support.read_jsonl(os.path.join(support.shipped("tickets"), "env", "history.jsonl"))
        texts = [f"{row['subject']} {row['body']}" for row in rows[:25]]
        self.assertEqual(len(texts), 25)
        for text in texts:
            self.assertGreaterEqual(len(minhash.tokens(text)), minhash.SHINGLE_K)
            self.assertEqual(minhash.shingles(text), common.shingles(text))
            self.assertEqual(minhash.shingles(text, mask_numbers=True),
                             common.content_shingles(text))
        for a, b in zip(texts, texts[1:]):
            self.assertEqual(minhash.jaccard(minhash.shingles(a), minhash.shingles(b)),
                             common.jaccard_3shingles(a, b))
        self.assertEqual(os.path.isdir(cache), had_cache, "bytecode written upstream")


class TestLSH(unittest.TestCase):
    """T13-T15: banded LSH behaviour and errors."""

    @classmethod
    def setUpClass(cls):
        cls.hasher = minhash.MinHasher()

    def test_lsh_hit_rate_follows_s_curve(self):
        """T13: LSH S-curve: hit rate within ±0.07 of s_curve(J, b, r) over 500 pairs per cell."""
        a, b = planted_pair("t13-check", 0.4, 100)
        composed = planted_signatures(self.hasher, "t13-check", 0.4, 100)
        self.assertEqual(composed, (self.hasher.signature(a), self.hasher.signature(b)))
        configs = ((minhash.TASK_BANDS, minhash.TASK_ROWS),
                   (minhash.CONTENT_BANDS, minhash.CONTENT_ROWS))
        for j in (0.2, 0.4, 0.6, 0.8):
            hits = dict.fromkeys(configs, 0)
            # Signatures dominate the run time, so both configs band the same 500 pairs.
            for trial in range(500):
                sig_a, sig_b = planted_signatures(self.hasher, f"t13-{j}-{trial}", j, 100)
                for bands, rows in configs:
                    index = minhash.LSHIndex(bands, rows)
                    index.add(0, sig_a)
                    hits[bands, rows] += index.query(sig_b) == [0]
            for (bands, rows), count in hits.items():
                expected = minhash.s_curve(j, bands, rows)
                self.assertLess(abs(count / 500 - expected), 0.07,
                                f"J={j} b={bands} r={rows} rate={count / 500} expected={expected}")

    def test_lsh_basics(self):
        """T14: LSH basics: J = 1 always found, sorted results, len/in/get."""
        index = minhash.LSHIndex(minhash.CONTENT_BANDS, minhash.CONTENT_ROWS)
        sig = self.hasher.text_signature(FIXED_TEXT)
        for key in ("k3", "k1", "k2"):
            self.assertTrue(index.add(key, sig))
        result = index.query(self.hasher.text_signature(FIXED_TEXT))
        self.assertIsInstance(result, list)
        self.assertEqual(result, ["k1", "k2", "k3"])
        self.assertEqual(len(index), 3)
        self.assertIn("k2", index)
        self.assertNotIn("k9", index)
        self.assertEqual(index.get("k1"), sig)
        with self.assertRaises(KeyError):
            index.get("k9")
        for trial in range(20):
            a, _ = planted_pair(f"t14-{trial}", 0.5, 60)
            task_index = minhash.LSHIndex(minhash.TASK_BANDS, minhash.TASK_ROWS)
            task_index.add(trial, self.hasher.signature(a))
            self.assertEqual(task_index.query(self.hasher.signature(set(a))), [trial])

    def test_lsh_errors_and_empty_signature(self):
        """T15: LSH errors: wrong length and duplicate key raise; empty never stored."""
        index = minhash.LSHIndex(minhash.TASK_BANDS, minhash.TASK_ROWS)
        sig = self.hasher.text_signature(FIXED_TEXT)
        with self.assertRaises(ValueError):
            index.add("short", sig[:-1])
        with self.assertRaises(ValueError):
            index.query(sig + (1,))
        index.add("k", sig)
        with self.assertRaises(ValueError):
            index.add("k", sig)
        empty = self.hasher.signature(set())
        self.assertFalse(index.add("e", empty))
        self.assertNotIn("e", index)
        self.assertEqual(index.query(empty), [])
        self.assertEqual(len(index), 1)


class TestMisc(unittest.TestCase):
    """T16-T18: argument validation, S-curve values and a speed smoke test."""

    def test_constructor_errors(self):
        """T16: constructor errors: num_perm, bands and k below 1 raise ValueError."""
        with self.assertRaises(ValueError):
            minhash.MinHasher(num_perm=0)
        with self.assertRaises(ValueError):
            minhash.LSHIndex(0, 2)
        with self.assertRaises(ValueError):
            minhash.shingles("a b", k=0)

    def test_s_curve_values(self):
        """T17: s_curve values at the endpoints and two reference points."""
        for bands, rows in ((64, 2), (32, 4), (1, 1)):
            self.assertEqual(minhash.s_curve(0, bands, rows), 0)
            self.assertEqual(minhash.s_curve(1, bands, rows), 1)
        self.assertLess(abs(minhash.s_curve(0.7, 32, 4) - 0.99985), 1e-4)
        self.assertLess(abs(minhash.s_curve(0.2, 64, 2) - 0.92666), 1e-4)

    def test_signature_speed_smoke(self):
        """T18: speed smoke test: a 150-shingle signature takes < 20 ms (median of 5 runs)."""
        hasher = minhash.MinHasher()
        s = {f"t18|{i}" for i in range(150)}
        times = []
        for _ in range(5):
            start = time.perf_counter()
            hasher.signature(s)
            times.append(time.perf_counter() - start)
        self.assertLess(statistics.median(times), 0.020)


if __name__ == "__main__":
    unittest.main()
