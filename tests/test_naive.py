"""Tests for experiments/naive.py: the similarity-only baseline stream and its summary."""

import unittest

import support
from experiments import data, naive
from minhash import MinHasher, shingles

HASHER = MinHasher()


def _item(iid, text, key, answer=None):
    S = frozenset(shingles(text))
    return {"id": iid, "key": key, "S": S, "sig": HASHER.signature(S), "answer": answer,
            "record": {"tid": iid}}


TEXT = "the payment service returns error code 504 on android after the update"
HISTORY = [_item("H-1", TEXT, ("a",), {"x": 1})]
# Same text, different key and answer: a hard negative that only the key gate can reject.
TASKS = [_item("T-1", TEXT, ("b",)), _item("T-2", TEXT, ("a",))]
TRUTH = {"T-1": {"x": 2}, "T-2": {"x": 1}}


def _run(gate, tau):
    solved = []

    def solve(record):
        solved.append(record["tid"])
        return TRUTH[record["tid"]]

    out = naive.simulate(HISTORY, TASKS, gate, tau, solve, lambda tid, a: a == TRUTH[tid])
    return out, solved


class SimulateTest(unittest.TestCase):
    def test_naive_reuses_identical_text_and_is_wrong(self):
        out, solved = _run(gate=False, tau=1.0)
        self.assertEqual([r["reused"] for r in out], [True, True])
        self.assertEqual([r["passed"] for r in out], [False, True])
        self.assertEqual(solved, [])
        self.assertEqual(naive.counts(out, 1), {"reuses": 2, "correct": 1, "false": 1,
                                                "precision": 0.5, "recall": 1.0,
                                                "coincidental": 0})

    def test_recall_is_bounded_and_excess_is_coincidental(self):
        """Correct reuses beyond the duplicate count never push recall above 1."""
        out, _ = _run(gate=False, tau=1.0)
        out[0]["passed"] = True          # both reuses verify, but only 1 duplicate exists
        self.assertEqual(naive.counts(out, 1), {"reuses": 2, "correct": 2, "false": 0,
                                                "precision": 1.0, "recall": 1.0,
                                                "coincidental": 1})

    def test_key_gate_rejects_the_hard_negative(self):
        out, solved = _run(gate=True, tau=0.0)
        self.assertEqual(solved, ["T-1"])
        self.assertEqual(naive.counts(out, 1)["false"], 0)
        self.assertTrue(out[1]["key_match"] and out[1]["J"] == 1.0)

    def test_never_threshold_solves_and_indexes_everything(self):
        out, solved = _run(gate=False, tau=naive.NEVER)
        self.assertEqual(solved, ["T-1", "T-2"])
        self.assertEqual(out[1]["best"]["id"], "H-1")      # tie on Jhat: lowest id wins

    def test_safe_tau_needs_zero_false_at_every_higher_tau(self):
        rows = [{"tau": 0.5, "false": 0}, {"tau": 0.6, "false": 1}, {"tau": 0.7, "false": 0},
                {"tau": 0.8, "false": 0}]
        self.assertEqual(naive.safe_tau(rows)["tau"], 0.7)
        self.assertIsNone(naive.safe_tau([{"tau": 1.0, "false": 2}]))


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not present")
class ItemsTest(unittest.TestCase):
    def test_items_load_a_shipped_build_with_history_answers(self):
        history, tasks = naive.items(data.dataset_dirs(("tickets",))[0])
        self.assertTrue(history and tasks)
        self.assertTrue(all(h["answer"] for h in history))
        self.assertTrue(all(t["answer"] is None and t["key"] is not None for t in tasks))


if __name__ == "__main__":
    unittest.main()
