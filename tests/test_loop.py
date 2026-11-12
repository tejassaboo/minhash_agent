"""L-1 to L-4 (content_and_eval §3.2): the real Spartacus loop, the scripted stub, content reuse.

No network: provider.complete is replaced from our side by agent.METER over a StubModel and is
restored in tearDown. Tasks are staged from the shipped datasets into support.temp_dir().
Also unit-tests stub.plan and stub.rebuild on hand-made folds.
"""

import json
import os
import unittest

import support

import content
from experiments import agent, data, stub
from experiments.config import MODEL, TASK_PROMPT

EXACT = ("[reuse] identical to earlier tool result #%d (read_file a.txt); "
         "treat this result as that full output.")
DIFF = ("[reuse] earlier tool result #%d (read_file a.txt) with the changes below; "
        "every other line is identical.")


def _write(root: str, rel: str, text: str) -> None:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


class PlanTest(unittest.TestCase):
    """stub.plan: content-independent call plans from the workdir listing (§2.10.2)."""

    def setUp(self):
        self.tmp = support.temp_dir()
        self.wd = self.tmp.name
        for rel in ("INSTRUCTIONS.md", "history.jsonl", "inv/b.txt", "inv/a.txt", "inv/c.txt"):
            _write(self.wd, rel, "x\n")
        _write(self.wd, "task.json", json.dumps({"tid": "T-1", "kind": "k.1", "target": None}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_seq_plan_order_and_string_args(self):
        """§2.10.2 seq: top files, list_files, nested files one per turn, grep, write, final."""
        turns = stub.plan(self.wd, "seq")
        reads = [t[0]["args"]["path"] for t in turns if t and t[0]["name"] == "read_file"]
        self.assertEqual(reads, ["INSTRUCTIONS.md", "task.json", "history.jsonl",
                                 "inv/a.txt", "inv/b.txt", "inv/c.txt"])
        self.assertEqual(turns[3], [{"name": "list_files", "args": {"pattern": "**/*"}}])
        self.assertEqual(turns[-3][0], {"name": "grep", "args": {"regex": r"k\.1", "pattern": "*"}})
        self.assertEqual(turns[-2][0]["name"], "write_file")
        self.assertEqual(turns[-1], [])
        args = [v for turn in turns for call in turn for v in call["args"].values()]
        self.assertTrue(all(isinstance(v, str) for v in args))

    def test_batch_and_reread_profiles_differ_from_seq(self):
        """batch puts nested files in one turn; reread re-reads two of them and history."""
        batch = stub.plan(self.wd, "batch")
        self.assertIn(3, [len(turn) for turn in batch])
        seq, reread = stub.plan(self.wd, "seq"), stub.plan(self.wd, "reread")
        extra = [t[0]["args"]["path"] for t in reread[len(seq) - 2:-2]]
        self.assertEqual(extra, ["inv/a.txt", "inv/b.txt", "history.jsonl"])

    def test_unknown_profile_raises(self):
        """A profile outside PROFILES is a caller bug."""
        with self.assertRaises(ValueError):
            stub.plan(self.wd, "nope")


class RebuildTest(unittest.TestCase):
    """stub.rebuild on hand-made folds: transcript-only, recursive, strict."""

    def test_rebuild_chain_of_diff_and_exact_numbered(self):
        """A diff fold of a numbered read, then an exact fold of the fold, rebuild exactly."""
        first = content.render(["a", "b", "c", "d"], True)
        second = content.render(["a", "B", "c", "d", "e"], True)
        fold = content.encode(["a", "B", "c", "d", "e"], ["a", "b", "c", "d"], DIFF % 1, True)
        self.assertEqual(stub.rebuild([first, "short", fold, EXACT % 3]),
                         [first, "short", second, second])

    def test_rebuild_plain_class_preserved(self):
        """A plain (un-numbered) reference rebuilds as plain text with its trailing newline."""
        first = "x\ny\nz\n"
        fold = content.encode(["x", "Y", "z", ""], ["x", "y", "z", ""], DIFF % 1, False)
        self.assertEqual(stub.rebuild([first, fold]), [first, "x\nY\nz\n"])

    def test_rebuild_bad_references_raise(self):
        """Forward/self references, malformed folds and missing texts raise ValueError."""
        for texts in ([EXACT % 1], ["a", EXACT % 3], ["a", "[reuse] garbage"], [None, "a"]):
            with self.assertRaises(ValueError, msg=texts):
                stub.rebuild(texts)


class StubModelTest(unittest.TestCase):
    """StubModel reply shape without a loop."""

    def test_tools_none_returns_summary_and_counts_it(self):
        """A tools=None call (compaction or wrap-up) gets '[stub summary]' and no calls."""
        with support.temp_dir() as wd:
            _write(wd, "task.json", json.dumps({"tid": "T-1"}))
            model = stub.StubModel(wd)
            reply = model(MODEL, "sys", [{"role": "user", "text": "t"}], None)
        self.assertEqual((reply["text"], reply["tool_calls"]), ("[stub summary]", []))
        self.assertEqual((model.summaries, model.turns), (1, 0))
        self.assertEqual(set(reply["usage"]), {"input", "output"})


@unittest.skipUnless(support.HAS_UPSTREAM and support.HAS_SPARTACUS, "needs datasets + Spartacus")
class LoopTest(unittest.TestCase):
    """L-1 to L-4: the real loop driven by the stub, with and without content reuse."""

    def setUp(self):
        self.tmp = support.temp_dir()
        agent.METER.reset()

    def tearDown(self):
        agent.provider.complete = agent.ORIGINAL_COMPLETE
        self.tmp.cleanup()

    def _stage(self, name: str) -> tuple[str, dict]:
        """Stage the first task of a shipped dataset into a fresh workdir."""
        ref = data.dataset_dirs((name,))[0]
        task = data.load_tasks(ref, 1)[0]
        workdir = os.path.join(self.tmp.name, name, "task")
        data.stage(ref, task, workdir)
        return workdir, task

    def _run(self, name: str, content_on: bool, profile: str = "seq", **kwargs):
        """run_stub_agent's body, keeping the StubModel so its counters can be read."""
        workdir, task = self._stage(name)
        model = stub.StubModel(workdir, profile)
        agent.METER.reset()
        agent.METER.install(model)
        result = agent.run_agent(workdir, task, content_on, **kwargs)
        self._skip_if_unimplemented(result.agent_error)
        self.assertIsNone(result.agent_error)
        return model, result, agent.METER.requests, agent.METER.input_tokens_est

    def _skip_if_unimplemented(self, error: str | None) -> None:
        if error and error.startswith("NotImplementedError"):
            self.skipTest("a dependency is still a stub: %s" % error)

    def test_seq_c2_reconstructs_every_fold_hosts_revisions(self):
        """L-1: seq profile, C2: reconstruct_fail == 0, roundtrip_fail == 0, >= 1 diff fold."""
        for name in ("hosts", "revisions"):
            with self.subTest(dataset=name):
                model, result, _, _ = self._run(name, True)
                self.assertEqual(model.reconstruct_fail, 0)
                self.assertGreaterEqual(model.checked, 1)
                self.assertEqual(result.content["roundtrip_fail"], 0)
                self.assertGreaterEqual(result.content["folds_diff"], 1)

    def test_same_plan_c0_c2_same_calls_fewer_tokens(self):
        """L-2: same tool_calls/requests; est tokens C2 < C0 (hosts, code, revisions), <= logs."""
        for name in ("hosts", "code", "revisions", "logs"):
            with self.subTest(dataset=name):
                _, off, req_off, est_off = self._run(name, False)
                _, on, req_on, est_on = self._run(name, True)
                self.assertEqual((off.tool_calls, req_off), (on.tool_calls, req_on))
                if name == "logs":
                    self.assertLessEqual(est_on, est_off)
                else:
                    self.assertLess(est_on, est_off)

    def test_forced_compaction_keeps_folds_resolvable(self):
        """L-3: budget 2000, reread, attach: no live fold refers to a non-live ordinal."""
        workdir, _ = self._stage("hosts")
        cr = content.ContentReuse()
        harness = agent.build_harness(workdir, MODEL, cr, lambda kind, payload: None,
                                      budget_tokens=2000)
        model = stub.StubModel(workdir, "reread")
        dangling = []

        def checked_model(name, system, messages, tools=None):
            if tools is not None:          # after this turn's before_turn (and any compaction)
                dangling.extend(self._dangling(cr, messages))
            return model(name, system, messages, tools)

        agent.METER.install(checked_model)
        harness.run(TASK_PROMPT)
        self.assertEqual(dangling, [])
        self.assertGreaterEqual(cr.stats["compactions"], 1)
        self.assertGreaterEqual(model.summaries, 1)
        self.assertEqual(model.reconstruct_fail, 0)
        self.assertEqual(cr.stats["roundtrip_fail"], 0)

    @staticmethod
    def _dangling(cr: content.ContentReuse, messages: list) -> list[int]:
        """Ordinals referenced by live [reuse] tool messages whose referent text is not live."""
        live = {m.get("text") for m in messages if m.get("role") == "tool"}
        sent = {e.k: e.sent for e in cr.entries}
        bad = []
        for text in live:
            match = text and (content.HEADER_EXACT.match(text) or content.HEADER_DIFF.match(text))
            if match and sent.get(int(match.group(1))) not in live:
                bad.append(int(match.group(1)))
        return bad

    def test_unbound_content_still_exact(self):
        """L-4: no attach -> stats['unbound'] is True and every fold is still exact."""
        workdir, _ = self._stage("revisions")
        cr = content.ContentReuse()
        harness = agent.Harness(workdir, model=MODEL, policy=agent.LeakGuard(workdir),
                                extra_tools=cr.tools(workdir), persist=False,
                                enable_subagents=False)
        # Unbound, #k counts only routed calls (the plan's BLOCKED list_files is invisible), so
        # transcript ordinals need attach(); the stub's transcript check is therefore off here.
        model = stub.StubModel(workdir, "reread", check=False)
        agent.METER.install(model)
        harness.run(TASK_PROMPT)
        stats = cr.stats
        self.assertIs(stats["unbound"], True)
        self.assertGreaterEqual(stats["folds_diff"] + stats["folds_exact"], 1)
        self.assertEqual(stats["roundtrip_fail"], 0)
        self.assertTrue(all(cr.expand(e.sent) == e.output for e in cr.entries))

    def test_corrupted_fold_is_counted_as_reconstruct_fail(self):
        """L-1 control: a fold altered in the transcript makes the stub's check fail."""
        workdir, _ = self._stage("hosts")
        cr = content.ContentReuse()
        harness = agent.build_harness(workdir, MODEL, cr, lambda kind, payload: None)
        model = stub.StubModel(workdir, "seq")

        def tampering_model(name, system, messages, tools=None):
            bogus = "\n@@ -9999,0 +1,0 @@"         # a hunk past the end of any reference
            for message in messages:
                text = message.get("text") or ""
                if message.get("role") == "tool" and text.startswith("[reuse]"):
                    message["text"] = text if text.endswith(bogus) else text + bogus
            return model(name, system, messages, tools)

        agent.METER.install(tampering_model)
        harness.run(TASK_PROMPT)
        self.assertGreaterEqual(cr.stats["folds_diff"], 1)
        self.assertGreaterEqual(model.reconstruct_fail, 1)

    def test_run_stub_agent_never_claims_an_answer(self):
        """run_stub_agent: answer None, answer_source 'stub', reconstruct_fail copied (0)."""
        workdir, task = self._stage("code")
        result = stub.run_stub_agent(workdir, task, True, profile="batch")
        self._skip_if_unimplemented(result.agent_error)
        self.assertIsNone(result.answer)
        self.assertEqual((result.answer_source, result.reconstruct_fail), ("stub", 0))
        self.assertGreater(result.tool_calls, 0)


if __name__ == "__main__":
    unittest.main()
