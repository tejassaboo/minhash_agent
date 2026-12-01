"""Tests for experiments/agent.py: LeakGuard, Meter, build_harness, run_agent, preflight.

No network: every model call goes to a small scripted fake installed under the Meter.
Spec IDs: E-4, E-10 (content_and_eval §3.3), L-5, L-6 (§3.2).
"""

import json
import os
import unittest
from unittest import mock

import support
import content
from experiments import agent
from spartacus import context  # importable once experiments.agent put Spartacus on sys.path

FAKE_USAGE = {"input": 100, "output": 7}


def _call(name: str, **args) -> dict:
    """One tool call in the neutral Spartacus reply format."""
    return {"name": name, "args": args}


def _reply(calls: list | None = None, text: str = "") -> dict:
    """A neutral provider reply with fixed usage."""
    return {"text": text, "tool_calls": calls or [], "usage": dict(FAKE_USAGE)}


class ScriptedModel:
    """Plays a fixed list of model turns; answers compaction summaries separately."""

    def __init__(self, turns: list[list[dict]]) -> None:
        self.turns = list(turns)
        self.model_turns = 0
        self.summaries = 0

    def __call__(self, model, system, messages, tools=None):
        if system == context.SUMMARY_SYSTEM:
            self.summaries += 1
            return _reply(text="summary of earlier work")
        self.model_turns += 1
        return _reply(self.turns.pop(0) if self.turns else None, text="done")


class AgentTestCase(unittest.TestCase):
    """Restores the real provider and a zeroed meter around every test."""

    def setUp(self) -> None:
        self.tmp = support.temp_dir()
        self.workdir = self.tmp.name
        agent.METER.reset()

    def tearDown(self) -> None:
        agent.provider.complete = agent.ORIGINAL_COMPLETE
        agent.METER.reset()
        self.tmp.cleanup()


class LeakGuardTest(AgentTestCase):
    """E-4: the evaluation guard blocks paths outside the task and allows task files."""

    def test_blocks_parent_and_outside_paths(self) -> None:
        """E-4: '..', absolute paths outside the workdir, hidden and verify.py are blocked."""
        guard = agent.LeakGuard(self.workdir)
        blocked = [_call("bash", command="cat ../x"), _call("bash", command="ls .."),
                   _call("read_file", path="/etc/passwd"),
                   _call("read_file", path="hidden/labels.json"),
                   _call("grep", pattern="x", path="hidden"),
                   _call("bash", command="python3 verify.py --tid t1"),
                   _call("read_file", path="MANIFEST.json")]
        for call in blocked:
            with self.subTest(call=call):
                self.assertIsNotNone(guard.check(call))

    def test_allows_task_files_and_inside_absolute_paths(self) -> None:
        """E-4: relative task paths, absolute paths inside the workdir and ellipses pass."""
        guard = agent.LeakGuard(self.workdir)
        inside = os.path.join(os.path.realpath(self.workdir), "inventory", "a.txt")
        allowed = [_call("read_file", path="inventory/a.txt"),
                   _call("read_file", path=inside),
                   _call("write_file", path="answer.json", content='{"note": "wait..."}'),
                   _call("list_files")]
        for call in allowed:
            with self.subTest(call=call):
                self.assertIsNone(guard.check(call))

    def test_keeps_spartacus_deny_patterns(self) -> None:
        """E-4: the base deny list still applies under the yolo mode."""
        self.assertIsNotNone(agent.LeakGuard(self.workdir).check(_call("bash", command="sudo ls")))


class EnvGuardTest(AgentTestCase):
    """Live traces showed a bare `env`: dumps are blocked and secret values never reach the model."""

    def test_blocks_environment_dumps(self) -> None:
        """Bare env/printenv/set/export, os.environ, /proc environ and $..KEY are blocked."""
        guard = agent.LeakGuard(self.workdir)
        for cmd in ["env", "env | grep A", "printenv", "ls; env", "set", "export", "export -p",
                    "python3 -c 'import os; print(os.environ)'", "cat /proc/self/environ",
                    "echo $OPENROUTER_API_KEY", "echo ${GEMINI_API_KEY}"]:
            with self.subTest(cmd=cmd):
                self.assertIsNotNone(guard.check(_call("bash", command=cmd)))

    def test_allows_ordinary_commands(self) -> None:
        """Words that merely contain env/set, `set -e` and grep patterns pass."""
        guard = agent.LeakGuard(self.workdir)
        for cmd in ["set -e; ls", "grep -c environment inventory/a.txt", "cat settings.txt",
                    "python3 -c 'print(1)'", "ls inventory | wc -l", "echo $HOME_DIR"]:
            with self.subTest(cmd=cmd):
                self.assertIsNone(guard.check(_call("bash", command=cmd)))

    def test_redacts_secret_values_in_tool_output(self) -> None:
        """redacting(): a secret-named variable's value is replaced; other output is unchanged."""
        secret = "sk-test-0123456789abcdef"
        os.environ["A2_TEST_API_KEY"] = secret
        try:
            tools = agent.redacting(agent.sp_tools.core_tools(self.workdir))
            bash = {t.name: t for t in tools}["bash"]
            out = bash.run(command="echo key=%s; echo plain" % secret)
            self.assertNotIn(secret, out)
            self.assertIn(agent.REDACTED, out)
            self.assertIn("plain", out)
        finally:
            del os.environ["A2_TEST_API_KEY"]

    def test_redact_is_identity_without_secrets(self) -> None:
        """Ordinary text passes through unchanged (no effect on token counts)."""
        self.assertEqual(agent.redact("hello world\n"), "hello world\n")


class MeterTest(AgentTestCase):
    """Meter counts requests, estimated and reported tokens, and per-request estimates."""

    def test_counts_requests_and_tokens_with_fake_inner(self) -> None:
        """Meter: two calls -> requests, usage sums, est tokens and per_request in order."""
        meter = agent.Meter()
        complete = meter.wrap(lambda model, system, messages, tools: _reply())
        messages = [{"role": "user", "text": "x" * 40}]
        tools = [{"schema": {"name": "t", "description": "d"}}]
        complete("m", "s" * 8, messages)
        complete("m", "s" * 8, messages, tools)
        first = agent.est_tokens("s" * 8, messages, None)
        second = agent.est_tokens("s" * 8, messages, tools)
        self.assertGreater(second, first)
        self.assertEqual(meter.requests, 2)
        self.assertEqual(meter.per_request, [first, second])
        self.assertEqual(meter.input_tokens_est, first + second)
        self.assertEqual((meter.input_tokens, meter.output_tokens), (200, 14))
        meter.reset()
        self.assertEqual((meter.requests, meter.per_request, meter.model_s), (0, [], 0.0))

    def test_est_tokens_accepts_tool_objects_and_spec_dicts(self) -> None:
        """est_tokens: a Tool object and its spec dict give the same estimate."""
        harness = agent.build_harness(self.workdir, "fake", None, lambda kind, payload: None)
        objects = list(harness.tools.values())
        specs = [t.spec for t in objects]
        self.assertEqual(agent.est_tokens("s", [], objects), agent.est_tokens("s", [], specs))

    def test_counts_compaction_summary_calls(self) -> None:
        """L-5: requests == model turns + compaction summaries under a tiny budget."""
        with open(os.path.join(self.workdir, "big.txt"), "w", encoding="utf-8") as handle:
            handle.write("word " * 2000)
        fake = ScriptedModel([[_call("read_file", path="big.txt")] for _ in range(6)])
        agent.METER.install(fake)
        harness = agent.build_harness(self.workdir, "fake", None, lambda kind, payload: None,
                                      budget_tokens=500)
        harness.run("read big.txt repeatedly")
        self.assertGreaterEqual(fake.summaries, 1)
        self.assertEqual(agent.METER.requests, fake.model_turns + fake.summaries)
        self.assertEqual(len(agent.METER.per_request), agent.METER.requests)


class HarnessTest(AgentTestCase):
    """build_harness and run_agent wiring."""

    def test_tool_specs_identical_with_and_without_content(self) -> None:
        """L-6: C0 and C2 harnesses send byte-identical tool specs."""
        cr = content.ContentReuse()
        plain = agent.build_harness(self.workdir, "fake", None, lambda kind, payload: None)
        wrapped = agent.build_harness(self.workdir, "fake", cr, lambda kind, payload: None)
        self.assertEqual([t.spec for t in plain.tools.values()],
                         [t.spec for t in wrapped.tools.values()])

    def test_subagents_disabled(self) -> None:
        """build_harness: no spawn_agent tool, and the policy is a LeakGuard."""
        harness = agent.build_harness(self.workdir, "fake", None, lambda kind, payload: None)
        self.assertNotIn("spawn_agent", harness.tools)
        self.assertIsInstance(harness.policy, agent.LeakGuard)
        self.assertFalse(harness.persist)

    def test_run_agent_reads_answer_and_counts_tools(self) -> None:
        """run_agent: answer.json is read back, tool_start events counted, no turn limit."""
        answer = json.dumps({"tid": "t1", "answer": 42})
        agent.METER.install(ScriptedModel([[_call("write_file", path="answer.json",
                                                  content=answer)],
                                           [_call("list_files")]]))
        result = agent.run_agent(self.workdir, {"tid": "t1"}, False, model="fake")
        self.assertEqual(result.answer, {"tid": "t1", "answer": 42})
        self.assertEqual((result.tool_calls, result.agent_error), (2, None))
        self.assertFalse(result.hit_turn_limit)
        self.assertIsNone(result.content)
        self.assertEqual(agent.METER.requests, 3)

    def test_run_agent_turn_limit_and_errors(self) -> None:
        """run_agent: turn limit is detected; a raising model becomes agent_error."""
        agent.METER.install(ScriptedModel([[_call("list_files")]] * 5))
        result = agent.run_agent(self.workdir, {}, False, model="fake", max_turns=2)
        self.assertTrue(result.hit_turn_limit)
        self.assertIsNone(result.answer)

        def boom(model, system, messages, tools=None):
            raise RuntimeError("no network")
        agent.METER.reset()
        agent.METER.install(boom)
        result = agent.run_agent(self.workdir, {}, False, model="fake")
        self.assertEqual(result.agent_error, "RuntimeError: no network")
        self.assertEqual(agent.METER.requests, 1)   # the failed request is still counted

    def test_run_agent_with_content(self) -> None:
        """run_agent: content on returns ContentReuse stats."""
        agent.METER.install(ScriptedModel([[_call("list_files")]]))
        result = agent.run_agent(self.workdir, {}, True, model="fake")
        self.assertIsNone(result.agent_error)
        self.assertIsInstance(result.content, dict)


class PreflightTest(unittest.TestCase):
    """E-10: live mode refuses to start without an API key."""

    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.config_path = os.path.join(self._tmp.name, "env")
        patches = (mock.patch.object(agent.sp_config, "CONFIG_PATH", self.config_path),
                   mock.patch.object(agent.sp_config, "_loaded", False))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self._tmp.cleanup)

    def test_message_without_key_and_none_with_key(self) -> None:
        """E-10: both key variables unset (and no config file) -> message; either set -> None."""
        clean = {k: v for k, v in os.environ.items() if k not in agent.KEY_ENV}
        with mock.patch.dict(os.environ, clean, clear=True):
            self.assertIn("GEMINI_API_KEY", agent.preflight_live())
        for name in agent.KEY_ENV:
            with mock.patch.dict(os.environ, {**clean, name: "k"}, clear=True):
                self.assertIsNone(agent.preflight_live())

    def test_key_in_spartacus_config_file_is_accepted(self) -> None:
        """A key only in ~/.config/spartacus/env passes, as it would for the harness."""
        with open(self.config_path, "w", encoding="utf-8") as handle:
            handle.write("GEMINI_API_KEY=k\n")
        clean = {k: v for k, v in os.environ.items() if k not in agent.KEY_ENV}
        with mock.patch.dict(os.environ, clean, clear=True):
            self.assertIsNone(agent.preflight_live())


if __name__ == "__main__":
    unittest.main()
