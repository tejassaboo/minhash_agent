"""Offline scripted model for the real Spartacus loop (content_and_eval §2.10.2).

The stub's call plan depends only on the profile and the staged workdir, never on tool outputs, so
C0 and C2 issue identical calls. On every call it takes the tool messages the loop appended since
its previous turn, rebuilds each [reuse] fold from the live transcript alone (content.decode /
raw_lines / render) and compares it with the real output, re-run through the UNWRAPPED Spartacus
tool. Ordinals follow ARCHITECTURE A11. It never answers the task; offline accuracy is not claimed.
"""

import json
import os
import re

import content
from experiments import agent
from experiments.config import BUDGET_TOKENS
from experiments.schema import AgentResult

PROFILES = ("seq", "batch", "reread")
TOP_FILES = ("INSTRUCTIONS.md", "task.json", "history.jsonl", "db.json")
ANSWER_CALL = {"name": "write_file", "args": {"path": "answer.json", "content": "{}"}}
FINAL_TEXT = "done"
SUMMARY_TEXT = "[stub summary]"
CHARS_PER_OUTPUT_TOKEN = 4


def _read(path: str) -> dict:
    return {"name": "read_file", "args": {"path": path}}


def _nested_files(workdir: str) -> list[str]:
    """Sorted relative paths of every file below a subdirectory of workdir (the scenario)."""
    found = []
    for base, dirs, names in os.walk(workdir):
        dirs.sort()
        if base != workdir:
            found += [os.path.relpath(os.path.join(base, n), workdir) for n in sorted(names)]
    return sorted(found)


def _grep_target(workdir: str) -> str | None:
    """First non-null of task target, kind, tid, from the staged task.json."""
    with open(os.path.join(workdir, "task.json"), encoding="utf-8") as handle:
        task = json.load(handle)
    value = next((task[k] for k in ("target", "kind", "tid") if task.get(k) is not None), None)
    return None if value is None else str(value)


def plan(workdir: str, profile: str = "seq") -> list[list[dict]]:
    """Turns of {"name", "args"} tool calls for the staged workdir; the last turn is empty."""
    if profile not in PROFILES:
        raise ValueError("unknown stub profile %r (expected one of %s)" % (profile, PROFILES))
    top = [name for name in TOP_FILES if os.path.isfile(os.path.join(workdir, name))]
    nested = _nested_files(workdir)
    turns = [[_read(name)] for name in top]
    turns.append([{"name": "list_files", "args": {"pattern": "**/*"}}])
    if profile == "batch":
        turns += [[_read(path) for path in nested]] if nested else []
    else:
        turns += [[_read(path)] for path in nested]
    target = _grep_target(workdir)
    if target is not None:
        turns.append([{"name": "grep", "args": {"regex": re.escape(target), "pattern": "*"}}])
    if profile == "reread":
        again = nested[:2] + [name for name in top if name == "history.jsonl"]
        turns += [[_read(path)] for path in again]
    return turns + [[ANSWER_CALL], []]


def _rebuild_known(texts: list[str | None]) -> list[str | None]:
    """rebuild(), where a None text (absent from the transcript) makes its dependants None."""
    out: list[str | None] = []
    for k, text in enumerate(texts, 1):
        if text is None or not text.startswith("[reuse]"):
            out.append(text)
            continue
        match = content.HEADER_EXACT.match(text) or content.HEADER_DIFF.match(text)
        if match is None:
            raise ValueError("ordinal %d: malformed [reuse] header" % k)
        j = int(match.group(1))
        if not 1 <= j < k:
            raise ValueError("ordinal %d refers to #%d, which is not an earlier output" % (k, j))
        ref = out[j - 1]
        if ref is None:
            out.append(None)
            continue
        ref_lines, numbered = content.raw_lines(ref)   # folds never cross render classes (§1.4)
        out.append(content.render(content.decode(text, ref_lines), numbered))
    return out


def rebuild(texts: list[str]) -> list[str]:
    """Original outputs of the tool messages, from the transcript only (A11).

    texts[k-1] is the k-th tool message of the trajectory (any tool, BLOCKED and ERROR results
    included). A fold "#j" is decoded against the rebuilt output j, recursively. Raises ValueError
    on a malformed fold or a bad reference.
    """
    if any(text is None for text in texts):
        raise ValueError("every ordinal needs its transcript text")
    return _rebuild_known(texts)


class StubModel:
    """A provider.complete stand-in that replays plan() and checks reconstruction."""

    def __init__(self, workdir: str, profile: str = "seq", check: bool = True) -> None:
        self.workdir = workdir
        self.check = check
        self._plan = plan(workdir, profile)
        self._pending: list[dict] = []          # calls of the previous turn, not yet ingested
        self._calls: list[dict] = []            # per ordinal: the call that produced it
        self._texts: list[str | None] = []      # per ordinal: the text the model received
        self._truth: dict[int, str] = {}        # per ordinal: unwrapped re-run (cached)
        self._core: dict | None = None          # unwrapped Spartacus core tools, built lazily
        self.turns = self.summaries = self.checked = self.reconstruct_fail = 0

    def __call__(self, model: str, system: str, messages: list, tools: list | None = None) -> dict:
        """Next planned turn as a provider reply (text, tool_calls, usage)."""
        if tools is None:                       # compaction summary or turn-limit wrap-up
            self.summaries += 1
            return self._reply(SUMMARY_TEXT, [], system, messages, tools)
        self._ingest(messages)
        calls = self._plan[self.turns] if self.turns < len(self._plan) else []
        self.turns += 1
        self._pending = list(calls)
        return self._reply("" if calls else FINAL_TEXT, calls, system, messages, tools)

    @staticmethod
    def _reply(text: str, calls: list, system: str, messages: list, tools: list | None) -> dict:
        usage = {"input": agent.est_tokens(system, messages, tools),
                 "output": len(json.dumps(calls)) // CHARS_PER_OUTPUT_TOKEN}
        return {"text": text, "tool_calls": calls, "usage": usage}

    def _ingest(self, messages: list) -> None:
        """Give ordinals to the previous turn's tool messages, then check the new folds."""
        tail = []
        for message in reversed(messages):
            if message.get("role") != "tool":
                break
            tail.insert(0, message)
        # Compaction keeps all of a turn's results or none of them (context.compact).
        visible = len(tail) == len(self._pending)
        start = len(self._texts)
        for i, call in enumerate(self._pending):
            text = tail[i]["text"] if visible else None
            self._calls.append(call)
            self._texts.append(text)
        self._pending = []
        if self.check:
            self._check(messages, range(start, len(self._texts)))

    def _check(self, messages: list, new: range) -> None:
        """Rebuild each new fold from the live transcript and compare it with the truth."""
        folds = [i for i in new if (self._texts[i] or "").startswith("[reuse]")]
        if not folds:
            return
        live = {m.get("text") for m in messages if m.get("role") == "tool"}
        present = [text if text in live else None for text in self._texts]
        try:
            rebuilt = _rebuild_known(present)
        except ValueError:
            self.reconstruct_fail += len(folds)
            return
        for i in folds:
            if rebuilt[i] is None:              # referent chain no longer in the transcript
                continue
            self.checked += 1
            self.reconstruct_fail += rebuilt[i] != self._truth_of(i)

    def _truth_of(self, i: int) -> str:
        """Output of the unwrapped Spartacus tool re-run with ordinal i's args (cached)."""
        if self._core is None:
            from spartacus import tools as sp_tools   # on sys.path once experiments.agent loads
            self._core = {tool.name: tool for tool in sp_tools.core_tools(self.workdir)}
        if i not in self._truth:
            call = self._calls[i]
            self._truth[i] = str(self._core[call["name"]].run(**call["args"]))
        return self._truth[i]


def run_stub_agent(workdir: str, task: dict, content_on: bool, *, profile: str = "seq",
                   content_kwargs: dict | None = None,
                   budget_tokens: int = BUDGET_TOKENS) -> AgentResult:
    """Run the real loop with a fresh StubModel installed under agent.METER."""
    stub = StubModel(workdir, profile)
    agent.METER.install(stub)
    result = agent.run_agent(workdir, task, content_on, budget_tokens=budget_tokens,
                             content_kwargs=content_kwargs)
    result.answer = None
    result.answer_source = "stub"
    result.reconstruct_fail = stub.reconstruct_fail
    return result
