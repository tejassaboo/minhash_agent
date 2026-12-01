"""Adapter to the unmodified Spartacus harness.

Spec: docs/spec/content_and_eval.md §2.4, §2.6, §2.7, §2.10.3. Puts Spartacus on sys.path without
writing bytecode (ARCHITECTURE A8), meters provider.complete by monkeypatching it from our side,
guards tool calls with LeakGuard, and builds every Harness through one function, so live runs and
stub runs share one code path (ARCHITECTURE §5.5-5.6). Nothing in Spartacus is edited.
"""

import dataclasses
import json
import os
import re
import sys
from collections.abc import Callable
from time import perf_counter

import content
from experiments.config import BUDGET_TOKENS, CHARS_PER_TOKEN, MAX_TURNS, MODEL, SPARTACUS, \
    TASK_PROMPT
from experiments.schema import AgentResult

sys.dont_write_bytecode = True
if SPARTACUS not in sys.path:
    sys.path.insert(0, SPARTACUS)
from spartacus import config as sp_config, models as sp_models, provider, security  # noqa: E402
from spartacus import tools as sp_tools  # noqa: E402
from spartacus.harness import Harness  # noqa: E402

ORIGINAL_COMPLETE = provider.complete

KEY_ENV = ("GEMINI_API_KEY", "SPARTACUS_API_KEY", "OPENROUTER_API_KEY")
OPENROUTER = "openrouter/"   # e.g. openrouter/google/gemini-3.5-flash-lite (follow-up runs)
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
PREFLIGHT_MESSAGE = ("live mode needs GEMINI_API_KEY (or SPARTACUS_API_KEY) in the environment "
                     "or in ~/.config/spartacus/env; offline modes need no key")
TURN_LIMIT_TEXT = "Turn limit reached; wrap up now."     # spartacus.loop's wrap-up prompt
ANSWER_FILE = "answer.json"
TRACE_ENV = "A2_TRACE_DIR"   # opt-in: write one JSON trace per agent run into this directory

# §2.4. The '..' rule also catches a bare '..' argument ("ls ..") but not an ellipsis ("...").
LEAK_RE = re.compile(r"hidden|verify\.py|MANIFEST|labels\.json|(?<!\.)\.\.(?=/|\\|\"|\s|$)")
ABS_PATH_RE = re.compile(r"(?<![\w.])/[^\s\"']+")
# Commands that dump the environment; live traces showed the agent running a bare `env`.
ENV_DUMP_RE = re.compile(
    r"(?:^|[\s;&|(`$])(?:(?:env|printenv|export\s+-p|declare\s+-x)(?=$|[\s;&|)`])"
    r"|(?:set|export|declare)(?=$|[;&|)`]))|os\.environ|/proc/\S*environ|getenv|process\.env|ENV\["
    r"|\$\{?\w*(?:KEY|TOKEN|SECRET)")
SECRET_NAME_RE = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.I)
REDACTED = "[redacted]"


def preflight_live() -> str | None:
    """Error message when no GEMINI_API_KEY / SPARTACUS_API_KEY is set, else None.

    Loads ~/.config/spartacus/env first, as spartacus.provider.api_key() does.
    """
    sp_config.load()
    if any(os.environ.get(name) for name in KEY_ENV):
        return None
    return PREFLIGHT_MESSAGE


def route(model: str) -> str:
    """Model id for Harness. 'openrouter/<id>' goes through Spartacus' unchanged OpenAI-compatible
    backend with its base URL pointed at OpenRouter (set here at runtime; no Spartacus file edited).
    Every other name is returned unchanged, so the graded runs use the direct Gemini API."""
    if not model.startswith(OPENROUTER):
        return model
    sp_config.load()
    os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    sp_models.PROVIDERS["openai"]["base"] = OPENROUTER_BASE
    return "openai:" + model[len(OPENROUTER):]


class ExactOnlyContentReuse(content.ContentReuse):
    """Ablation (--content-flag exact_only=True): fold exact repeats only, never line diffs."""

    def _near(self, entry, live):
        return self._store(entry, entry.output, None, "full", "diff_off", None, 0)


def _schema(tool) -> dict:
    """The JSON schema of one tool, given a Tool object or a {"schema": ...} spec dict."""
    spec = getattr(tool, "spec", tool)
    return spec.get("schema", spec) if isinstance(spec, dict) else spec


def est_tokens(system: str, messages: list, tools: list | None) -> int:
    """chars/4 estimate of one request: system + tool schemas + messages."""
    spec = json.dumps([_schema(t) for t in tools], default=str) if tools else ""
    chars = len(system) + len(spec) + sum(len(str(m)) for m in messages)
    return chars // CHARS_PER_TOKEN


class Meter:
    """Counts requests, tokens and model time for every provider.complete call in this process."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Zero every counter."""
        self.requests = self.input_tokens = self.output_tokens = self.input_tokens_est = 0
        self.model_s = 0.0
        self.per_request: list[int] = []

    def wrap(self, inner: Callable) -> Callable:
        """A provider.complete-compatible function that meters inner."""
        def complete(model, system, messages, tools=None):
            # Count before the call, so a request that raises is still billed.
            estimate = est_tokens(system, messages, tools)
            self.requests += 1
            self.input_tokens_est += estimate
            self.per_request.append(estimate)
            start = perf_counter()
            try:
                reply = inner(model, system, messages, tools)
            finally:
                self.model_s += perf_counter() - start
            usage = reply.get("usage") or {}
            self.input_tokens += int(usage.get("input", 0) or 0)
            self.output_tokens += int(usage.get("output", 0) or 0)
            return reply
        return complete

    def install(self, inner: Callable) -> None:
        """Set spartacus.provider.complete = self.wrap(inner)."""
        # loop.py and context.py look up provider.complete at call time, so this one patch also
        # meters compaction summaries and the turn-limit wrap-up, which on_event never sees.
        provider.complete = self.wrap(inner)


METER = Meter()


class LeakGuard(security.Policy):
    """Yolo policy plus a deny rule for hidden/, verify.py, MANIFEST, '..' and outside paths."""

    def __init__(self, workdir: str) -> None:
        super().__init__("yolo")
        self.root = os.path.realpath(workdir)

    def check(self, call: dict) -> str | None:
        """None to allow, else the reason the call is blocked."""
        reason = super().check(call)       # keeps Spartacus's own deny-pattern list
        if reason:
            return reason
        blob = json.dumps(call.get("args", {}))
        if call.get("name") == "bash" and ENV_DUMP_RE.search(str(call["args"].get("command", ""))):
            return "blocked by the evaluation guard: environment dump"
        if LEAK_RE.search(blob):
            return "blocked by the evaluation guard: path outside the task"
        for path in ABS_PATH_RE.findall(blob):
            if not self._inside(path):
                return "blocked by the evaluation guard: absolute path"
        return None

    def _inside(self, path: str) -> bool:
        """True when path resolves to the workdir or below it."""
        full = os.path.realpath(path)
        return full == self.root or full.startswith(self.root + os.sep)


def redact(text: str) -> str:
    """text with the value of every secret-named environment variable replaced."""
    for name, value in os.environ.items():
        if len(value) >= 8 and SECRET_NAME_RE.search(name) and value in text:
            text = text.replace(value, REDACTED)
    return text


def redacting(tools: list) -> list:
    """Same-name, same-spec tools whose output passes through redact (backstop to the guard)."""
    def wrap(run):
        return lambda **args: redact(str(run(**args)))
    return [dataclasses.replace(t, run=wrap(t.run)) for t in tools]


def build_harness(workdir: str, model: str, cr, on_event: Callable,
                  max_turns: int = MAX_TURNS, budget_tokens: int = BUDGET_TOKENS) -> Harness:
    """The one Harness constructor for live and stub runs (cr: a ContentReuse, or None)."""
    base = redacting(sp_tools.core_tools(workdir))
    harness = Harness(workdir, model=model, policy=LeakGuard(workdir),
                      extra_tools=cr.wrap(base) if cr else base,
                      on_event=on_event, budget_tokens=budget_tokens, max_turns=max_turns,
                      persist=False, enable_subagents=False)
    if cr:
        cr.attach(harness)
    return harness


def _write_trace(trace_dir: str, task: dict, content_on: bool, harness, cr) -> None:
    """Full message history (and, with content reuse, every original tool output) of one run, so
    content designs can be replayed offline on real trajectories. Opt-in via $A2_TRACE_DIR."""
    os.makedirs(trace_dir, exist_ok=True)
    name = "%s-%s-%d-%d.json" % (task.get("tid"), "C2" if content_on else "C0", os.getpid(),
                                 int(perf_counter() * 1e6))
    originals = [{"k": e.k, "label": e.label, "output": e.output} for e in cr.entries] if cr else []
    with open(os.path.join(trace_dir, name), "w", encoding="utf-8") as handle:
        json.dump({"tid": task.get("tid"), "content_on": content_on, "requests": METER.requests,
                   "messages": harness.messages, "originals": originals}, handle, default=str)


def _read_answer(workdir: str) -> dict | None:
    """The JSON object in workdir/answer.json, or None if it is missing or not a JSON object."""
    try:
        with open(os.path.join(workdir, ANSWER_FILE), encoding="utf-8") as handle:
            answer = json.load(handle)
    except (OSError, ValueError):
        return None
    return answer if isinstance(answer, dict) else None


def _hit_turn_limit(messages: list) -> bool:
    """True when the last user message is the loop's turn-limit wrap-up prompt."""
    users = [m for m in messages if m.get("role") == "user"]
    return bool(users) and users[-1].get("text") == TURN_LIMIT_TEXT


def run_agent(workdir: str, task: dict, content_on: bool, *, model: str = MODEL,
              max_turns: int = MAX_TURNS, budget_tokens: int = BUDGET_TOKENS,
              content_kwargs: dict | None = None) -> AgentResult:
    """Run the agent on a staged workdir and read answer.json; never raises."""
    # task is already staged as workdir/task.json; the prompt is the same in every config (§2.7).
    counts = {"tool_calls": 0}
    cr, harness, error = None, None, None

    def on_event(kind: str, payload) -> None:
        counts["tool_calls"] += kind == "tool_start"

    try:
        kwargs = dict(content_kwargs or {})
        cls = ExactOnlyContentReuse if kwargs.pop("exact_only", False) else content.ContentReuse
        cr = cls(**kwargs) if content_on else None
        if cr:   # stamp each content event with the requests already made (per-turn log)
            process = cr.process

            def stamped(*args, **kw):
                sent = process(*args, **kw)
                cr.events[-1]["req"] = METER.requests
                return sent
            cr.process = stamped
        harness = build_harness(workdir, route(model), cr, on_event, max_turns, budget_tokens)
        harness.run(TASK_PROMPT)
    except Exception as e:  # per-task failure isolation (ARCHITECTURE §5.7)
        error = "%s: %s" % (type(e).__name__, e)
    if os.environ.get(TRACE_ENV) and harness:
        _write_trace(os.environ[TRACE_ENV], task, content_on, harness, cr)
    return AgentResult(
        answer=_read_answer(workdir), answer_source="agent", tool_calls=counts["tool_calls"],
        agent_error=error,
        hit_turn_limit=_hit_turn_limit(harness.messages) if harness else False,
        content=(cr.stats or None) if cr else None,
        content_events=(cr.events or []) if cr else [])
