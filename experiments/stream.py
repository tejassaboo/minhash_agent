"""The per-stream evaluation loop and run orchestration.

Spec: docs/spec/content_and_eval.md §2.8-2.10; ARCHITECTURE §3.9, §4, §5. One stream is one
(config, dataset, variant, rep) processed in (seq, tid) order in one process:
stage -> lookup -> reuse or agent -> grade -> record(verified=passed). Grading time is excluded from
wall_s; record time is included. run_all fans streams out over processes and writes rows.jsonl,
summary.csv and meta.json. Offline-task costs of non-reused tasks are PROJECTED from an
offline-content run (§2.10.1) and flagged `projected`.
"""

import contextlib
import functools
import inspect
import json
import os
import platform
import shutil
import sys
import typing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from time import perf_counter

import content
import policy
from experiments import agent, data, grading, standin, stats, stub, variants
from experiments.config import (CONFIGS, EXIT_DEFECT, EXIT_FALSE_REUSE, EXIT_OK, RESULTS,
                                SIM_REQUEST_S, SUBMISSION)
from experiments.grading import Grader
from experiments.schema import ROW_FIELDS, SUMMARY_FIELDS, Agent, AgentResult, DatasetRef, \
    RunOptions
from policy import PolicyParams

COST_FIELDS = ("model_requests", "tool_calls", "input_tokens", "input_tokens_est", "output_tokens")
DEFAULT_PROJECTION = os.path.join(RESULTS, "offline_content")
_BOOLS = {"true": True, "1": True, "false": False, "0": False}
_LIVE = {"installed": False}          # agent.METER over ORIGINAL_COMPLETE, once per process


@dataclass
class _Stream:
    """Fixed state of one stream, shared by its task iterations."""

    ref: DatasetRef
    config: str
    opts: RunOptions
    policy: "policy.TaskReusePolicy | None"
    agent: Agent
    grader: Grader
    projection: dict
    run_id: str
    workdir: str
    content_on: bool


def run_stream(ref: DatasetRef, config: str, opts: RunOptions, *, index: int = 0,
               params: PolicyParams | None = None, grader: Grader | None = None,
               projection: dict | None = None, rep: int = 0, run_id: str = "") -> list[dict]:
    """Rows (exactly ROW_FIELDS) for one stream."""
    task_on, content_on = CONFIGS[config]
    if opts.mode == "live" and not _LIVE["installed"]:
        agent.METER.install(agent.ORIGINAL_COMPLETE)
        _LIVE["installed"] = True
    pol, build_s = None, 0.0
    if task_on:
        start = perf_counter()
        pol = policy.TaskReusePolicy(os.path.join(ref.dir, "env"),
                                     params or policy_params(opts.policy_flags, opts.minhash_seed))
        build_s = perf_counter() - start
    if opts.reps > 1:
        run_id = f"{run_id}:rep{rep}"
    ctx = _Stream(ref, config, opts, pol, make_agent(ref, opts), grader or grading.grade_now,
                  projection or {}, run_id, data.workdir_for(index), content_on)
    rows = []
    for task in data.load_tasks(ref, opts.limit):
        try:
            row = _run_task(ctx, task)
        except Exception as e:  # failure isolation (ARCHITECTURE §5.7)
            row = _make_row(ctx, task, None, AgentResult(None, agent_error=_err(e)), False, "")
        row["index_build_s"] = build_s if not rows else 0.0     # §4: first row only
        rows.append(row)
    # The per-process stream dir (data.workdir_for) is scratch; drop it, and the pid dir if empty.
    shutil.rmtree(os.path.dirname(ctx.workdir), ignore_errors=True)
    with contextlib.suppress(OSError):
        os.rmdir(os.path.dirname(os.path.dirname(ctx.workdir)))
    return rows


def _err(e: Exception) -> str:
    """The reason string recorded for an exception."""
    return "%s: %s" % (type(e).__name__, e)


def _run_task(ctx: _Stream, task: dict) -> dict:
    """One task of the stream (§2.8): lookup, reuse or agent, grade, record."""
    stage_warning = data.stage(ctx.ref, task, ctx.workdir)["stage_warning"]
    agent.METER.reset()
    start, policy_s, decision = perf_counter(), 0.0, None
    if ctx.policy:
        decision = ctx.policy.lookup(task)
        policy_s += perf_counter() - start
    if decision is not None and decision.action == "reuse":
        result = AgentResult(decision.answer, "reuse")
    else:
        try:
            result = ctx.agent(ctx.workdir, task, ctx.content_on)
        except Exception as e:  # a crashing agent fails the task only
            result = AgentResult(None, agent_error=_err(e))
    wall_s = perf_counter() - start
    answer_path = os.path.join(ctx.workdir, "answer.json")
    passed, detail = ctx.grader(ctx.ref, task["tid"], result.answer, answer_path)
    if ctx.policy:
        # Index-after-verify (§5.4): exactly once per task, with the real verdict.
        start = perf_counter()
        ctx.policy.record(task, result.answer, verified=passed)
        recorded = perf_counter() - start
        policy_s, wall_s = policy_s + recorded, wall_s + recorded
    row = _make_row(ctx, task, decision, result, passed, detail,
                    wall_s=wall_s, policy_s=policy_s, stage_warning=stage_warning)
    _project(ctx, row)
    return row


def _make_row(ctx: _Stream, task: dict, decision, result: AgentResult, passed: bool,
              detail: str, *, wall_s: float = 0.0, policy_s: float = 0.0,
              stage_warning: str | None = None) -> dict:
    """One rows.jsonl object with exactly ROW_FIELDS (§2.9, A12)."""
    log, cstats, meter = (decision.log if decision else {}), result.content or {}, agent.METER
    reused = decision is not None and decision.action == "reuse"
    content_s = cstats.get("content_ms", 0.0) / 1000
    row = {
        "run_id": ctx.run_id, "mode": ctx.opts.mode, "config": ctx.config,
        "dataset": ctx.ref.name, "variant": ctx.ref.variant, "tid": task.get("tid"),
        "seq": task.get("seq"), "reused": reused,
        "reuse_src": log.get("matched_source"), "reuse_j": log.get("J"),
        "reuse_jhat": log.get("Jhat"), "reuse_reason": decision.reason if decision else None,
        "n_candidates": log.get("n_lsh") if decision else None,
        "passed": passed, "false_reuse": reused and not passed, "verify_detail": detail[-400:],
        "answer": result.answer, "answer_source": result.answer_source,
        "model_requests": meter.requests, "tool_calls": result.tool_calls,
        "input_tokens": meter.input_tokens, "output_tokens": meter.output_tokens,
        "input_tokens_est": meter.input_tokens_est,
        "turn_input_tokens_est": list(meter.per_request),
        "wall_s": wall_s, "policy_s": policy_s, "content_s": content_s, "model_s": meter.model_s,
        "overhead_s": policy_s + content_s, "index_build_s": 0.0,
        "content_outputs": cstats.get("outputs", 0),
        "content_folds_exact": cstats.get("folds_exact", 0),
        "content_folds_diff": cstats.get("folds_diff", 0),
        "content_folds_contain": cstats.get("folds_contain", 0),
        "content_chars_in": cstats.get("chars_in", 0),
        # [requests made before the output was sent, tool, kind, original chars, sent chars]
        "tool_log": [[e.get("req"), e["tool"], e["kind"], e["orig_chars"], e["sent_chars"]]
                     for e in result.content_events],
        "content_chars_out": cstats.get("chars_out", 0),
        "content_fallbacks": dict(cstats.get("fallbacks", {})),
        "roundtrip_fail": cstats.get("roundtrip_fail", 0),
        "reconstruct_fail": result.reconstruct_fail, "agent_error": result.agent_error,
        "hit_turn_limit": result.hit_turn_limit, "stage_warning": stage_warning,
        "simulated": result.simulated, "projected": False,
        "decision": {**log, "verified": passed} if decision else None,
    }
    return {name: row[name] for name in ROW_FIELDS}     # exact schema, in schema order


def _project(ctx: _Stream, row: dict) -> None:
    """Offline-task: replace a non-reused task's zero costs by offline-content means (§2.10.1)."""
    if ctx.opts.mode != "offline-task" or row["reused"]:
        return
    base = "C0" if ctx.config in ("C0", "C1") else "C2"   # C3 offline = C1 decisions + C2 costs
    means = ctx.projection.get((row["dataset"], base))
    if not means:
        return
    row.update({name: means[name] for name in COST_FIELDS})
    row["wall_s"] += means["model_requests"] * SIM_REQUEST_S
    row["projected"] = True


def make_agent(ref: DatasetRef, opts: RunOptions) -> Agent:
    """The Agent for opts.mode: live run_agent, stub run_stub_agent, or a stand-in."""
    if opts.mode == "live":
        return functools.partial(agent.run_agent, model=opts.model, max_turns=opts.max_turns,
                                 budget_tokens=opts.budget_tokens,
                                 content_kwargs=content_kwargs(opts.content_flags))
    if opts.mode == "offline-content":
        return functools.partial(stub.run_stub_agent, profile=opts.profile,
                                 content_kwargs=content_kwargs(opts.content_flags),
                                 budget_tokens=opts.budget_tokens)
    if opts.mode == "offline-task":
        if opts.replay_answers:
            return standin.make_standin(ref, "replay", opts.standin_p, opts.standin_seed,
                                        replayed=standin.load_replayed(opts.replay_answers))
        return standin.make_standin(ref, opts.standin, opts.standin_p, opts.standin_seed)
    raise ValueError(f"unknown mode: {opts.mode!r}")


def _coerce(raw: str, hint) -> object:
    """Parse one flag string into the first type of hint (a type or a union) that accepts it."""
    text = str(raw).strip()
    kinds = typing.get_args(hint) or (hint,)
    if type(None) in kinds and text.lower() == "none":
        return None
    for kind in kinds:
        if kind is bool and text.lower() in _BOOLS:
            return _BOOLS[text.lower()]
        if kind in (int, float, str):
            try:
                return kind(text)
            except ValueError:
                continue
    raise ValueError(f"cannot parse {raw!r} as {hint}")


def _parse_flags(flags: dict[str, str], hints: dict, what: str) -> dict:
    """Typed keyword arguments from k=v strings; unknown keys raise ValueError."""
    unknown = sorted(set(flags) - set(hints))
    if unknown:
        raise ValueError(f"unknown {what} flag(s) {unknown}; known: {sorted(hints)}")
    return {key: _coerce(value, hints[key]) for key, value in flags.items()}


def policy_params(flags: dict[str, str], seed: int) -> PolicyParams:
    """PolicyParams from --policy-flag strings, typed by the dataclass fields."""
    hints = typing.get_type_hints(PolicyParams)
    hints = {f.name: hints[f.name] for f in fields(PolicyParams)}
    return PolicyParams(**{"seed": seed, **_parse_flags(flags, hints, "policy")})


def content_kwargs(flags: dict[str, str]) -> dict:
    """ContentReuse keyword arguments from --content-flag strings, typed by its defaults."""
    hints = typing.get_type_hints(content.ContentReuse.__init__)
    hints.pop("return", None)
    hints["exact_only"] = bool      # ablation: agent.ExactOnlyContentReuse (core file unchanged)
    return _parse_flags(flags, hints, "content")


def load_projection(results_dir: str | None) -> dict[tuple[str, str], dict]:
    """Per-(dataset, config) per-task cost means from an offline-content run, or {}."""
    path = os.path.join(results_dir, "rows.jsonl") if results_dir else ""
    if not os.path.isfile(path):
        return {}
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in stats.read_jsonl(path):
        if row.get("mode") == "offline-content":
            groups.setdefault((row["dataset"], row["config"]), []).append(row)
    return {key: {name: sum(r[name] for r in rows) / len(rows) for name in COST_FIELDS}
            for key, rows in groups.items()}


def _under_submission(path: str) -> str:
    """Real path of path, or ValueError when it is outside submission/ (style rule 10)."""
    real, root = os.path.realpath(path), os.path.realpath(SUBMISSION)
    if real != root and not real.startswith(root + os.sep):
        raise ValueError(f"output directory must be inside {root}: {path}")
    return real


def _worker(job: tuple) -> list[dict]:
    """Top-level (picklable) process-pool entry: one stream."""
    ref, config, opts, index, rep, run_id, projection = job
    return run_stream(ref, config, opts, index=index, rep=rep, run_id=run_id,
                      projection=projection)


def _execute(jobs: list[tuple], workers: int) -> list[list[dict]]:
    """Run every job (in a pool when workers > 1); results in job order, progress to stderr."""
    results: list[list[dict] | None] = [None] * len(jobs)

    def done(i: int, rows: list[dict]) -> None:
        results[i] = rows
        ref, config, rep = jobs[i][0], jobs[i][1], jobs[i][4]
        n_done = sum(r is not None for r in results)
        print(f"[{n_done}/{len(jobs)}] {config} {ref.name}/{ref.variant} "
              f"rep{rep}: {len(rows)} tasks, {sum(r['reused'] for r in rows)} reused, "
              f"{sum(r['passed'] for r in rows)} passed", file=sys.stderr, flush=True)

    if workers <= 1:
        for i, job in enumerate(jobs):
            done(i, _worker(job))
        return results
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_worker, job): i for i, job in enumerate(jobs)}
        for future in futures:     # .result() re-raises a stream-level exception (§5.7)
            done(futures[future], future.result())
    return results


def _meta(refs: list[DatasetRef], opts: RunOptions, rows: list[dict], started: str) -> dict:
    """meta.json content (§2.9 keys plus standin_note)."""
    defaults = {name: p.default for name, p in
                inspect.signature(content.ContentReuse.__init__).parameters.items()
                if name != "self"}
    knobs = policy_params(opts.policy_flags, opts.minhash_seed)
    return {
        "argv": list(opts.argv), "mode": opts.mode, "model": opts.model,
        "configs": list(opts.configs), "datasets": sorted({r.name for r in refs}),
        "variants": [r.variant for r in refs], "workers": opts.workers, "reps": opts.reps,
        "limit": opts.limit, "python": sys.version, "platform": platform.platform(),
        "started": started, "finished": _now(), "sha256": variants.code_hashes(),
        "minhash_seed": opts.minhash_seed,
        "content_constants": {**defaults, **content_kwargs(opts.content_flags)},
        "policy_knobs": {**asdict(knobs), "params_id": policy.params_id(knobs)},
        "standin": {"kind": "replay" if opts.replay_answers else opts.standin,
                    "p": opts.standin_p, "seed": opts.standin_seed},
        "profile": opts.profile, "project_from": opts.project_from,
        "flags": {"simulated": any(r["simulated"] for r in rows),
                  "projected": any(r["projected"] for r in rows)},
        "frozen_match": variants.check_freeze(), "no_freeze_check": opts.no_freeze_check,
        "standin_note": standin.SIMULATED_NOTE if opts.mode == "offline-task" else None,
    }


def _now() -> str:
    """Current UTC time, ISO 8601 to the second."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_all(refs: list[DatasetRef], opts: RunOptions, out_dir: str) -> int:
    """Run every stream, write rows.jsonl, summary.csv and meta.json; return the exit code."""
    out_dir = _under_submission(out_dir)
    started = _now()
    run_id = f"{os.path.basename(out_dir)}-{started}"
    projection = {}
    if opts.mode == "offline-task":
        projection = load_projection(opts.project_from or DEFAULT_PROJECTION)
    # Dataset-major, configs interleaved: streams of every config are submitted side by side, so
    # all configs run in the same time window (config-major order let provider drift between
    # windows masquerade as a config effect in the first live run).
    combos = [(config, ref, rep) for ref in refs for rep in range(opts.reps)
              for config in opts.configs]
    jobs = [(ref, config, opts, index, rep, run_id, projection)
            for index, (config, ref, rep) in enumerate(combos)]
    rows = [row for stream_rows in _execute(jobs, opts.workers) for row in stream_rows]
    os.makedirs(out_dir, exist_ok=True)
    stats.write_jsonl(os.path.join(out_dir, "rows.jsonl"), rows)
    summary = stats.summarize(rows, stats.dup_counts(refs), stats.incoming_counts(refs))
    stats.write_csv(os.path.join(out_dir, "summary.csv"), summary, SUMMARY_FIELDS)
    _write_json(os.path.join(out_dir, "meta.json"), _meta(refs, opts, rows, started))
    if any(r["roundtrip_fail"] or r["reconstruct_fail"] for r in rows):
        return EXIT_DEFECT
    if opts.strict and any(r["false_reuse"] for r in rows):
        return EXIT_FALSE_REUSE
    return EXIT_OK


def _write_json(path: str, obj: dict) -> None:
    """Write one sorted-key, indented JSON object (ARCHITECTURE §4)."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
