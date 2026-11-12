"""Unit tests U6-U16 for policy.py (spec: docs/spec/policy.md §9.1).

Every test is label-free: expectations come from the public history answers shipped in env/ and
from synthetic fixtures, never from a dataset's hidden/ directory. Shipped envs are read in place
through the policy; modified envs are written under submission/.cache/tmp via support.temp_dir().
"""

import ast
import builtins
import copy
import json
import os
import shutil
import subprocess
import sys
import unittest
from unittest import mock

import support

import minhash
import policy
from policy import Decision, PolicyParams, TaskReusePolicy

RECORD_SETS = ("tickets", "bugs", "docs", "citations")
CORPUS_SETS = ("hosts", "configs", "code", "threads", "revisions", "logs")
ALL_SETS = RECORD_SETS + CORPUS_SETS
# Answer fields of a history record, per dataset kind (policy.md §3.2); corpus sets share one.
ANSWER_FIELDS = {"tickets": ("resolution_id",), "bugs": ("component", "root_cause"),
                 "docs": ("category",), "citations": ("verdict",), "corpus": ("answer",)}
LABEL_IGNORE = {"docs": ("duplicate_of",)}
REASONS = {"unknown-kind", "key-unparseable", "empty-text", "no-candidates", "below-threshold",
           "conflicting-answers", "near-tie-conflict", "reuse:key", "reuse:tau", "reuse:cue"}
PRE_DECIDE = {"unknown-kind", "key-unparseable", "empty-text"}   # reasons decide() never returns


# ---------------------------------------------------------------- helpers (test-only)

def kind_of(name: str) -> str:
    """Dataset kind of a shipped dataset directory name."""
    return "corpus" if name in CORPUS_SETS else name


def env_of(name: str) -> str:
    """The shipped env/ directory of a dataset (never its hidden/ sibling)."""
    return os.path.join(support.shipped(name), "env")


def history(name: str) -> list[dict]:
    """Public history records of a shipped dataset."""
    return support.read_jsonl(os.path.join(env_of(name), "history.jsonl"))


def task_paths(name: str) -> list[str]:
    """Incoming task files of a shipped dataset, sorted by name."""
    inc = os.path.join(env_of(name), "incoming")
    return [os.path.join(inc, f) for f in sorted(os.listdir(inc)) if f.endswith(".json")]


def tasks_in_seq(name: str) -> list[dict]:
    """Incoming tasks of a shipped dataset as dicts, in stream (seq) order."""
    tasks = []
    for path in task_paths(name):
        with open(path, encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    return sorted(tasks, key=lambda t: t["seq"])


def answer_of(name: str, rec: dict) -> dict:
    """The verified answer a history record carries (docs adds duplicate_of = its hid)."""
    kind = kind_of(name)
    if kind == "corpus":
        return copy.deepcopy(rec["answer"])
    if kind == "citations":
        return copy.deepcopy(rec["verdict"])
    ans = {f: rec[f] for f in ANSWER_FIELDS[kind]}
    if kind == "docs":
        ans["duplicate_of"] = rec["hid"]
    return ans


def label(name: str, ans: dict | None):
    """Canonical answer minus the keys the label ignores (policy.md §3.4)."""
    ignore = LABEL_IGNORE.get(kind_of(name), ())
    return policy.canon({k: v for k, v in (ans or {}).items() if k not in ignore})


def as_task(name: str, rec: dict, tid: str = "T-test", seq: int = 0) -> dict:
    """A history record turned into an incoming task: answer fields and hid removed."""
    drop = set(ANSWER_FIELDS[kind_of(name)]) | {"hid"}
    task = {k: copy.deepcopy(v) for k, v in rec.items() if k not in drop}
    task.update(tid=tid, seq=seq)
    return task


def write_env(env_dir: str, source: str, records: list[dict]) -> str:
    """Write an env with `source`'s INSTRUCTIONS.md (and db.json if any) plus the given history."""
    os.makedirs(env_dir, exist_ok=True)
    for name in ("INSTRUCTIONS.md", "db.json"):
        src = os.path.join(env_of(source), name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(env_dir, name))
    with open(os.path.join(env_dir, "history.jsonl"), "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")
    return env_dir


def unique_key_record(pol: TaskReusePolicy, recs: list[dict]) -> dict:
    """First history record whose validation key no other record shares."""
    keys = [policy.validation_key(pol.kind, r, pol._ctx) for r in recs]
    for rec, key in zip(recs, keys):
        if key is not None and keys.count(key) == 1:
            return rec
    raise AssertionError("no history record with a unique key")


def replay_rows(d: Decision, params: PolicyParams) -> tuple[dict, list[dict], list[dict]]:
    """Rebuild decide()'s (query, cands, veto) from Decision.log and Decision.candidates (§7)."""
    query = {"cue": frozenset(d.log.get("q_cue") or ())}
    rows = [dict(row) for row in d.candidates]
    retrieved = {"lsh": lambda r: r["in_lsh"], "key": lambda r: r["in_bucket"],
                 "union": lambda r: r["in_lsh"] or r["in_bucket"]}[params.retrieval]
    cands = [r for r in rows if retrieved(r) and (r["key_match"] or not params.gate)]
    return query, cands, [r for r in rows if r["in_bucket"]]


def memo_signature():
    """A memoised MinHasher.signature (a pure function) so leave-one-out rebuilds stay fast."""
    real, cache = minhash.MinHasher.signature, {}

    def signature(hasher, shingle_set):
        key = (hasher.num_perm, hasher._ab[0], frozenset(shingle_set))
        if key not in cache:
            cache[key] = real(hasher, shingle_set)
        return cache[key]
    return signature


# ------------------------------------------------------------------- synthetic fixtures

PARA_HIST = {
    "hid": "H-000001", "product": "Tallyboard", "error_code": "E-6155", "platform": "android",
    "resolution_id": "R-07", "subject": "E-6155: token rejected on Android",
    "body": "Hello support team. We run Tallyboard 1.9.5 on Android 15. Whenever I log in since "
            "last week, the app shows 'E-6155: authentication token rejected'.\n\nIt only happens "
            "on the office network; on my phone hotspot it works. IT installed a new web proxy "
            "for all staff this month.\n\nRegards, Mei Lin, Meridian Schools",
    "opened": "2025-01-06"}
PARA_TASK = {
    "tid": "T-para01", "seq": 0, "product": "TALLYBOARD", "error_code": "e6155",
    "platform": "Android", "subject": "E-6155: token rejected on Android",
    "body": "Hi, Omar Haddad from Harbour Freight here. Since Monday the app shows 'E-6155: "
            "authentication token rejected' whenever I log in to Tallyboard 1.9.4 on Android 14."
            "\n\nIt only happens on the office network; at home it works. IT installed a new web "
            "proxy for all staff this month.\n\nThanks, Omar",
    "opened": "2026-02-01"}
OTHER_TICKET = {
    "hid": "H-000002", "product": "MeshMail", "error_code": "E-3196", "platform": "macos",
    "resolution_id": "R-15", "subject": "E-3196: TLS handshake failed on macOS",
    "body": "We run MeshMail on macOS. The operating system is several years old.",
    "opened": "2025-01-07"}
NEW_TICKET = {
    "tid": "T-new0A", "seq": 1, "product": "SyncVault", "error_code": "E-1211",
    "platform": "windows", "subject": "E-1211: database locked on Windows",
    "body": "Whenever I open SyncVault the app shows 'E-1211: local database is locked'. A "
            "colleague says two instances run at the same time on the terminal server.",
    "opened": "2026-02-02"}


def doc_record(hid: str, ident: str, status: str, category: str | None = None) -> dict:
    """A synthetic docs memo whose body carries exactly the given status sentence."""
    rec = {"hid": hid, "title": f"{ident}: change to the Billing Gateway",
           "body": "Summary\n\nThe Billing Gateway change below touches nine production hosts. "
                   f"{status}\n\nDetails\n\nSplit the shared config file into one file per "
                   "environment and archive old records to cold storage.",
           "filed": "2025-01-10"}
    if category is not None:
        rec["category"] = category
    return rec


def doc_task(tid: str, rec: dict) -> dict:
    """A docs task built from a synthetic record (category and hid removed)."""
    return as_task("docs", rec, tid=tid, seq=0)


def cand(cid: str, j: float, cue_eq: bool, answer: dict) -> dict:
    """A §7 candidate row (key match, equal ids) with the given score, cue equality and answer."""
    return {"id": cid, "source": "history", "J": j, "Jhat": j, "key_match": True,
            "in_lsh": True, "in_bucket": True, "cue_eq": cue_eq, "ids_eq": True,
            "answer": answer, "consensus": policy.canon(answer)}


# --------------------------------------------------------------------------------- tests

@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class HardNegativeTests(unittest.TestCase):
    """U6-U7: real hard negatives and the leave-one-out sweep, label-free."""

    PAIRS = (("tickets", "H-a3db45", "H-34d4de"), ("tickets", "H-449df6", "H-f34f2b"),
             ("tickets", "H-3d382d", "H-769322"), ("docs", "H-09657a", "H-c4e1e0"))

    def test_real_hard_negatives_abstain(self):
        """U6: query B against shipped history minus B; never reuse, never return A's answer."""
        for name, hid_a, hid_b in self.PAIRS:
            with self.subTest(dataset=name, pair=(hid_a, hid_b)), support.temp_dir() as tmp:
                recs = history(name)
                rec_a = next(r for r in recs if r["hid"] == hid_a)
                rec_b = next(r for r in recs if r["hid"] == hid_b)
                env = write_env(tmp, name, [r for r in recs if r["hid"] != hid_b])
                d = TaskReusePolicy(env).lookup(as_task(name, rec_b))
                self.assertEqual(d.action, "agent", d.log)
                self.assertIsNone(d.answer)
                self.assertNotEqual(d.log.get("matched_id"), rec_a["hid"])
                if name == "docs":
                    self.assertEqual(d.reason, "no-candidates")

    def test_cue_swap_of_a_history_ticket_is_not_reused(self):
        """Same key and near-identical text, but the cue 'clock' becomes 'captive portal'."""
        import re
        rec = next(r for r in history("tickets") if r["hid"] == "H-769322")
        task = as_task("tickets", dict(rec, body=re.sub("clock", "captive portal", rec["body"],
                                                          flags=re.I)))
        d = TaskReusePolicy(env_of("tickets")).lookup(task)
        self.assertEqual(d.log["q_cue"], ["captive portal"])
        self.assertEqual(d.action, "agent", d.log)
        self.assertIsNone(d.answer)

    def test_dropped_cue_of_a_history_ticket_is_not_reused(self):
        """The cue check is symmetric: a task with no cue never matches a record with one."""
        import re
        pol = TaskReusePolicy(env_of("tickets"))
        rec = next(r for r in history("tickets")
                   if policy.cue_signature(policy.text_for_similarity("tickets", r), pol.lexicon))
        text = policy.text_for_similarity("tickets", rec)
        body = rec["body"]
        for phrase in policy.cue_signature(text, pol.lexicon):
            body = re.sub(r"\s+".join(map(re.escape, phrase.split())), "weather", body, flags=re.I)
        task = as_task("tickets", dict(rec, subject="Help needed", body=body))
        d = pol.lookup(task)
        self.assertEqual(d.log["q_cue"], [], d.log)
        self.assertEqual(d.action, "agent", d.log)

    def test_leave_one_out_has_no_label_violations(self):
        """U7: for every history record r of all 10 sets, a reuse of r must carry r's label."""
        with mock.patch.object(minhash.MinHasher, "signature", memo_signature()):
            for name in ALL_SETS:
                with self.subTest(dataset=name), support.temp_dir() as tmp:
                    recs = history(name)
                    violations, reused = [], 0
                    for i, rec in enumerate(recs):
                        env = write_env(tmp, name, recs[:i] + recs[i + 1:])
                        d = TaskReusePolicy(env).lookup(as_task(name, rec, tid=f"T-loo{i:03d}"))
                        self.assertIn(d.reason, REASONS)
                        if d.action == "reuse":
                            reused += 1
                            if label(name, d.answer) != label(name, answer_of(name, rec)):
                                violations.append((rec["hid"], d.log.get("matched_id")))
                    self.assertEqual(violations, [], f"{name}: {reused} reused")


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class PositiveTests(unittest.TestCase):
    """U8-U9: true duplicates are reused, with the right answer and path."""

    def test_exact_copy_reuses_by_tau_in_tickets_and_by_key_in_hosts(self):
        """U8: an exact copy of a unique-key history record is reused with its answer."""
        for name, reason in (("tickets", "reuse:tau"), ("hosts", "reuse:key")):
            with self.subTest(dataset=name):
                pol = TaskReusePolicy(env_of(name))
                rec = unique_key_record(pol, history(name))
                d = pol.lookup(as_task(name, rec))
                self.assertEqual((d.action, d.reason), ("reuse", reason), d.log)
                self.assertEqual(d.answer, answer_of(name, rec))
                self.assertEqual(d.log["matched_id"], rec["hid"])
                if name == "tickets":
                    self.assertEqual(d.log["J"], 1.0)

    def test_paraphrase_with_same_cue_reuses_by_cue(self):
        """U8: a reworded ticket with the same key and cue (J in [0.2, 0.7)) is reused via cue."""
        text = policy.text_for_similarity("tickets", PARA_TASK)
        j = minhash.jaccard(minhash.shingles(text),
                            minhash.shingles(policy.text_for_similarity("tickets", PARA_HIST)))
        self.assertTrue(0.2 <= j < 0.7, j)
        with support.temp_dir() as tmp:
            pol = TaskReusePolicy(write_env(tmp, "tickets", [PARA_HIST, OTHER_TICKET]))
            self.assertIn("office network", pol.lexicon)
            d = pol.lookup(PARA_TASK)
            self.assertEqual((d.action, d.reason), ("reuse", "reuse:cue"), d.log)
            self.assertEqual(d.answer, {"resolution_id": "R-07"})

    def test_paraphrase_with_swapped_cue_is_below_threshold(self):
        """U8: the same paraphrase with a different lexicon phrase is not reused."""
        task = dict(PARA_TASK, body=PARA_TASK["body"].replace("office network", "password reset"))
        with support.temp_dir() as tmp:
            pol = TaskReusePolicy(write_env(tmp, "tickets", [PARA_HIST, OTHER_TICKET]))
            self.assertIn("password reset", pol.lexicon)
            d = pol.lookup(task)
            self.assertEqual((d.action, d.reason), ("agent", "below-threshold"), d.log)

    def test_docs_history_match_returns_category_and_hid(self):
        """U9: a docs history match answers {"category", "duplicate_of": <hid>}."""
        rec = doc_record("H-d00001", "CHG-4412", "The board has approved it.", "change-approved")
        with support.temp_dir() as tmp:
            pol = TaskReusePolicy(write_env(tmp, "docs", [rec]))
            d = pol.lookup(doc_task("T-doc001", rec))
            self.assertEqual((d.action, d.reason), ("reuse", "reuse:key"), d.log)
            self.assertEqual(d.answer, {"category": "change-approved", "duplicate_of": "H-d00001"})

    def test_docs_task_match_returns_recorded_answer_verbatim(self):
        """U9: a match on an earlier recorded task returns its verified answer, incl. null."""
        other = doc_record("H-d00002", "INC-2001", "The incident is resolved.", "incident-resolved")
        new = doc_record("unused", "POL-310", "This policy is now in force.")
        answer = {"category": "policy-final", "duplicate_of": None}
        with support.temp_dir() as tmp:
            pol = TaskReusePolicy(write_env(tmp, "docs", [other]))
            self.assertTrue(pol.record(doc_task("T-doc00A", new), answer, verified=True))
            d = pol.lookup(doc_task("T-doc00B", new))
            self.assertEqual(d.action, "reuse", d.log)
            self.assertEqual(d.answer, answer)
            self.assertEqual(d.log["matched_source"], "task")

    def test_docs_same_key_different_hids_conflict(self):
        """U9: two history twins with one key but different hids give conflicting-answers."""
        recs = [doc_record(h, "CHG-5150", "The board has approved it.", "change-approved")
                for h in ("H-d00003", "H-d00004")]
        with support.temp_dir() as tmp:
            pol = TaskReusePolicy(write_env(tmp, "docs", recs))
            d = pol.lookup(doc_task("T-doc002", recs[0]))
            self.assertEqual((d.action, d.reason), ("agent", "conflicting-answers"), d.log)

    def test_docs_unparseable_keys_abstain(self):
        """U9: no identifier, two status classes, or an out-of-family class -> key-unparseable."""
        base = doc_record("H-d00005", "CHG-4412", "The board has approved it.", "change-approved")
        bad = {"no identifier": dict(base, title="Change to the Billing Gateway"),
               "two classes": doc_record("x", "CHG-4412", "It was approved, then rejected."),
               "wrong family": doc_record("x", "INC-4412", "The board has approved it.")}
        with support.temp_dir() as tmp:
            pol = TaskReusePolicy(write_env(tmp, "docs", [base]))
            for case, rec in bad.items():
                with self.subTest(case=case):
                    d = pol.lookup(doc_task("T-doc003", rec))
                    self.assertEqual((d.action, d.reason), ("agent", "key-unparseable"), d.log)


class DefaultsTests(unittest.TestCase):
    """policy.md §11: the shipped defaults adopted from the 311-build evaluation."""

    def test_shipped_defaults(self):
        """retrieval='union' and near_tie_window=None are the defaults; thresholds unchanged."""
        p = PolicyParams()
        self.assertEqual((p.retrieval, p.near_tie_window), ("union", None))
        self.assertEqual((p.tau_necessary, p.tau_cue, p.tau_hist_margin), (0.70, 0.20, 0.10))


class DecideTests(unittest.TestCase):
    """U10: consensus and near-tie vetoes, on a synthetic tickets bucket through decide()."""

    Q = {"cue": frozenset({"office network"})}

    def _bucket(self) -> tuple[dict, dict]:
        a = cand("H-a", 0.30, True, {"resolution_id": "R-07"})
        b = cand("H-b", 0.25, False, {"resolution_id": "R-12"})
        return a, b

    def test_close_disagreeing_key_mate_is_near_tie_conflict(self):
        """U10: a passes via cue at J 0.30, b disagrees at J 0.25 -> near-tie-conflict."""
        a, b = self._bucket()
        action, reason, best = policy.decide(self.Q, [a, b], [a, b], "necessary", 0.70,
                                             PolicyParams(near_tie_window=0.10))
        self.assertEqual((action, reason, best), ("agent", "near-tie-conflict", None))

    def test_window_off_reuses_best(self):
        """U10: with near_tie_window=None the same bucket reuses a via the cue path."""
        a, b = self._bucket()
        action, reason, best = policy.decide(self.Q, [a, b], [a, b], "necessary", 0.70,
                                             PolicyParams(near_tie_window=None))
        self.assertEqual((action, reason, best["id"]), ("reuse", "reuse:cue", "H-a"))

    def test_two_passing_with_different_answers_conflict(self):
        """U10: two passing candidates that disagree give conflicting-answers."""
        a = cand("H-a", 0.90, True, {"resolution_id": "R-07"})
        b = cand("H-b", 0.80, True, {"resolution_id": "R-12"})
        for window in (None, 0.10):
            action, reason, _ = policy.decide({"cue": frozenset()}, [a, b], [a, b], "necessary",
                                              0.70, PolicyParams(near_tie_window=window))
            self.assertEqual((action, reason), ("agent", "conflicting-answers"))

    def test_high_similarity_with_a_different_cue_does_not_pass_tau(self):
        """A cue set that differs from the candidate's blocks the tau path too, in both directions
        (an empty query cue passes only against an empty candidate cue, where cue_eq is True)."""
        a = cand("H-a", 0.95, False, {"resolution_id": "R-12"})
        for query in (self.Q, {"cue": frozenset()}):
            action, reason, _ = policy.decide(query, [a], [a], "necessary", 0.70, PolicyParams())
            self.assertEqual((action, reason), ("agent", "below-threshold"))
        same = cand("H-a", 0.95, True, {"resolution_id": "R-12"})
        action, reason, _ = policy.decide({"cue": frozenset()}, [same], [same], "necessary", 0.70,
                                          PolicyParams())
        self.assertEqual((action, reason), ("reuse", "reuse:tau"))


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class IndexAfterVerifyTests(unittest.TestCase):
    """U11: only record(..., verified=True) grows the index."""

    def setUp(self):
        self._tmp = support.temp_dir()
        self.env = write_env(self._tmp.name, "tickets", [OTHER_TICKET])
        self.task_a = NEW_TICKET
        self.task_b = dict(NEW_TICKET, tid="T-new0B", seq=2)
        self.answer = {"resolution_id": "R-19"}

    def tearDown(self):
        self._tmp.cleanup()

    def test_only_verified_true_indexes(self):
        """U11: lookup before record is AGENT; only verified=True makes the copy reusable."""
        pol = TaskReusePolicy(self.env)
        self.assertEqual(pol.lookup(self.task_b).action, "agent")
        self.assertFalse(pol.record(self.task_a, self.answer, verified=False))
        self.assertFalse(pol.record(self.task_a, self.answer, verified="yes"))
        self.assertFalse(pol.record(self.task_a, self.answer, verified=1))
        self.assertEqual(pol.lookup(self.task_b).action, "agent")
        self.assertTrue(pol.record(self.task_a, self.answer, verified=True))
        d = pol.lookup(self.task_b)
        self.assertEqual((d.action, d.answer), ("reuse", self.answer), d.log)
        self.assertEqual((d.log["matched_source"], d.log["matched_id"]), ("task", "T-new0A"))

    def test_verified_keyword_is_required(self):
        """U11: record without the verified keyword raises TypeError."""
        with self.assertRaises(TypeError):
            TaskReusePolicy(self.env).record(self.task_a, self.answer)
        with self.assertRaises(TypeError):
            TaskReusePolicy(self.env).record(self.task_a, self.answer, True)

    def test_duplicate_record_returns_false(self):
        """U11: recording the same tid twice returns False the second time."""
        pol = TaskReusePolicy(self.env)
        self.assertTrue(pol.record(self.task_a, self.answer, verified=True))
        self.assertFalse(pol.record(self.task_a, self.answer, verified=True))

    def test_reused_answer_indexing_follows_index_reused(self):
        """U11: a verified reused answer is indexed by default, not with index_reused=False."""
        for flag in (True, False):
            with self.subTest(index_reused=flag):
                pol = TaskReusePolicy(self.env, PolicyParams(index_reused=flag))
                pol.record(self.task_a, self.answer, verified=True)
                d = pol.lookup(self.task_b)
                self.assertEqual(d.action, "reuse")
                self.assertEqual(pol.record(self.task_b, d.answer, verified=True), flag)


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class RobustnessTests(unittest.TestCase):
    """U12: empty, short and malformed inputs abstain and never raise."""

    def setUp(self):
        self._tmp = support.temp_dir()
        self.pol = TaskReusePolicy(write_env(self._tmp.name, "tickets", [PARA_HIST]))

    def tearDown(self):
        self._tmp.cleanup()

    def test_punctuation_only_text_is_empty_text(self):
        """U12: subject and body of only punctuation give empty-text."""
        d = self.pol.lookup(dict(PARA_TASK, subject="!!! ???", body="... -- ;;"))
        self.assertEqual((d.action, d.reason), ("agent", "empty-text"))

    def test_short_text_does_not_raise(self):
        """U12: a one-word ticket is handled (any closed-set reason)."""
        d = self.pol.lookup(dict(PARA_TASK, subject="help", body=""))
        self.assertIn(d.reason, REASONS)

    def test_missing_field_is_key_unparseable(self):
        """U12: a task missing a validation field gives key-unparseable."""
        task = {k: v for k, v in PARA_TASK.items() if k != "platform"}
        self.assertEqual(self.pol.lookup(task).reason, "key-unparseable")

    def test_internal_error_becomes_agent(self):
        """U12: an exception inside lookup becomes AGENT 'error:RuntimeError' without raising."""
        copy_task = as_task("tickets", PARA_HIST)
        with mock.patch.object(policy, "jaccard", side_effect=RuntimeError("boom")):
            d = self.pol.lookup(copy_task)
        self.assertEqual((d.action, d.reason, d.answer), ("agent", "error:RuntimeError", None))

    def test_missing_task_file_becomes_agent(self):
        """U12: a task path that does not exist gives an error reason, not an exception."""
        d = self.pol.lookup(os.path.join(self._tmp.name, "absent.json"))
        self.assertEqual(d.action, "agent")
        self.assertTrue(d.reason.startswith("error:"), d.reason)


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class NoHiddenAccessTests(unittest.TestCase):
    """U13-U14: the policy opens only ENV_FILES and task files, and never names hidden data."""

    def _run_all_envs(self, opened: list[str], listed: list[str]) -> set[str]:
        """Drive every shipped env through the policy under the patches; return task basenames."""
        tasks = {name: task_paths(name) for name in ALL_SETS}
        real_open = builtins.open

        def spy_open(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                opened.append(os.fsdecode(file))
            return real_open(file, *args, **kwargs)

        def spy_list(fn_name):
            def deny(*args, **kwargs):
                listed.append(fn_name)
                raise AssertionError(f"policy called os.{fn_name}")
            return deny

        with mock.patch("builtins.open", spy_open), mock.patch("io.open", spy_open), \
                mock.patch("os.listdir", spy_list("listdir")), \
                mock.patch("os.scandir", spy_list("scandir")), \
                mock.patch("os.walk", spy_list("walk")):
            for name in ALL_SETS:
                pol = TaskReusePolicy(env_of(name))
                for path in tasks[name]:
                    d = pol.lookup(path)
                    pol.record(path, d.answer or {"placeholder": "x"}, verified=True)
        return {os.path.basename(p) for paths in tasks.values() for p in paths}

    def test_runtime_opens_only_env_files_and_tasks(self):
        """U13: no hidden path, no directory listing, opened basenames within the allowed set."""
        opened, listed = [], []
        task_names = self._run_all_envs(opened, listed)
        self.assertEqual(listed, [])
        self.assertTrue(opened)
        self.assertEqual([p for p in opened if "hidden" in p], [])
        allowed = set(policy.ENV_FILES) | task_names
        self.assertEqual({os.path.basename(p) for p in opened} - allowed, set())

    def test_source_has_no_forbidden_strings(self):
        """U14: policy.py never names hidden data, the verifier, subprocesses or dataset paths."""
        with open(policy.__file__, encoding="utf-8") as handle:
            src = handle.read()
        for word in ("hidden", "MANIFEST", "labels.json", "subprocess"):
            self.assertNotIn(word, src)
        names, strings = _code_names_and_strings(ast.parse(src))
        self.assertFalse({n for n in names if "verify" in n.lower()})
        for s in strings:
            low = s.lower()
            self.assertNotIn("verify", low)
            self.assertNotIn("datasets", low)
            for ds in ALL_SETS:
                self.assertFalse(f"/{ds}" in low or f"{ds}/" in low, f"path-like {s!r}")
                if ds in CORPUS_SETS:
                    self.assertNotEqual(low, ds, f"dataset name {s!r} in policy.py")


def _code_names_and_strings(tree: ast.AST) -> tuple[set[str], list[str]]:
    """Identifiers and non-docstring string literals of a module."""
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    names, strings = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.name for a in node.names)
            names.add(getattr(node, "module", None) or "")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                strings.append(node.value)
    return names, strings


_DETERMINISM_SCRIPT = """
import json, sys
import policy
pol = policy.TaskReusePolicy(sys.argv[1])
rows = []
for path in sys.argv[2:]:
    d = pol.lookup(path)
    rows.append([d.log.get("tid"), d.action, d.reason, d.log.get("matched_id")])
print(json.dumps(rows))
"""


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class DeterminismTests(unittest.TestCase):
    """U15-U16: decisions are independent of PYTHONHASHSEED, and decide() is pure."""

    def _decisions(self, hash_seed: str, paths: list[str]) -> list:
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        out = subprocess.run([sys.executable, "-B", "-c", _DETERMINISM_SCRIPT, env_of("tickets"),
                              *paths], cwd=support.SUBMISSION, env=env, capture_output=True,
                             text=True, timeout=120, check=True)
        return json.loads(out.stdout)

    def test_tickets_stream_same_under_two_hash_seeds(self):
        """U15: PYTHONHASHSEED=1 and =2 give identical (tid, action, reason, matched_id) lists."""
        order = {t["tid"]: t["seq"] for t in tasks_in_seq("tickets")}
        paths = sorted(task_paths("tickets"),
                       key=lambda p: order[os.path.basename(p)[:-len(".json")]])
        first = self._decisions("1", paths)
        self.assertEqual(len(first), len(paths))
        self.assertEqual(first, self._decisions("2", paths))

    def test_decide_replay_reproduces_every_tickets_decision(self):
        """U16: decide() on Decision.candidates reproduces (action, reason, matched_id)."""
        params = PolicyParams()
        pol = TaskReusePolicy(env_of("tickets"), params)
        for task in tasks_in_seq("tickets"):
            d = pol.lookup(task)
            if d.reason in PRE_DECIDE or d.reason.startswith("error:"):
                continue  # abstained before decide() ran
            with self.subTest(tid=task["tid"]):
                query, cands, veto = replay_rows(d, params)
                action, reason, best = policy.decide(query, cands, veto, pol.mode, pol.tau_eff,
                                                     params)
                self.assertEqual((action, reason, best and best["id"]),
                                 (d.action, d.reason, d.log.get("matched_id")))


if __name__ == "__main__":
    unittest.main()
