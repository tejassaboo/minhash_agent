"""Tables, figures and mined examples from results/ (docs/spec/content_and_eval.md §2.13).

`build` walks every results directory (sorted), aggregates rows.jsonl with stats.summarize, and
writes tables.md, examples.md and figures/*.svg. Each table is headed by its source directory and
mode, and each figure carries a note naming its sources. SIMULATED (stand-in answers) and PROJECTED
(offline token/time projections) are printed wherever an input row has the flag. A figure whose
inputs are missing is listed as skipped, never an error. MANIFEST duplicate counts and similarity
bands (public metadata) are read here only, for recall and the LSH S-curve figure. The naive
similarity-only baseline (experiments/naive.py: a sweep.csv with an `arm` column, plus pairs.csv)
feeds the optional figures. report/build_pdf.sh turns figures/*.svg into PDFs via svg.to_pdf.
"""

import json
import math
import os
import re
from collections import Counter

from experiments import stats, svg
from experiments.config import (ALL10, CHARS_PER_TOKEN, EXIT_DEFECT, EXIT_OK, HELDOUT2, SEED_SPLITS,
                                UPSTREAM, VARIANTS_DIR)
from experiments.schema import SUMMARY_FIELDS, DatasetRef

FIGURES = ("eff_vs_acc.svg", "threshold_<ds>.svg", "savings_by_dataset.svg",
           "overhead_vs_saved.svg", "retrieval_recall.svg", "content_cumulative.svg",
           "content_ratio.svg", "generalization.svg", "max_wrong_j.svg", "lsh_scurve.svg")
OPTIONAL_FIGURES = ("naive_threshold.svg", "naive_j_hist.svg")   # only once results/naive exists
INPUTS = ("rows.jsonl", "sweep.csv", "sweep_examples.jsonl", "bench.csv", "content_replay.jsonl",
          "replay_examples.jsonl", "naive_sweep.csv", "pairs.csv")
CHOSEN_TAU = 0.70                 # policy.TAU_NECESSARY (report may not import core modules)
REUSE_CONFIGS = ("C1", "C3")
DELTA_CONFIGS = ("C1", "C2", "C3")
DELTA_METRICS = (("input tokens", None), ("requests", "model_requests"),
                 ("tool calls", "tool_calls"), ("time", "wall_s"))
PER_TASK = ("model_requests", "tool_calls", "input_tokens_est", "input_tokens", "wall_s",
            "overhead_s")
CUMULATIVE_DATASETS = ("hosts", "logs")
# LSH shapes (bands, rows) of minhash.TASK_BANDS/ROWS and content.py; report may not import core.
LSH_SHAPES = {"task LSH 128x1": (128, 1), "content LSH 32x4": (32, 4)}
KINDS = {"exact/format": ("exact", "format"), "reorder": ("reorder",), "edit": ("edit",),
         "paraphrase": ("paraphrase",), "hard_negative": ("hard_negative",),
         "unrelated": ("confusable", "random")}       # MANIFEST similarity bands, grouped
QUANTILES = (("min", 0.0), ("p10", 0.1), ("p50", 0.5), ("p90", 0.9), ("max", 1.0))
NAIVE_ARMS = ("naive", "naive+key")
NAIVE_NOTE = "source: naive similarity-only baseline (real verifier, SIMULATED stand-in)"
MASKED_CELL = re.compile(r"mask_numbers=(1|true)$", re.IGNORECASE)
SEED_VARIANT = re.compile(r"-s(\d+)$")
SWEEP_NOTE = "sweep (offline-task, real verifier, SIMULATED stand-in for non-reused tasks)"


def build(results_root: str) -> int:
    """Write tables.md, examples.md and figures/*.svg under results_root; return the exit code."""
    found = _discover(results_root)
    runs = [_run(results_root, rel, rows) for rel, rows in found["rows.jsonl"]]
    ctx = {"runs": runs, **{name: [row for _, rows in found[name] for row in rows]
                            for name in INPUTS[1:]}}
    written, skipped, absent = [], [], []
    for label, builder in FIGURE_BUILDERS + OPTIONAL_BUILDERS:
        figures = builder(ctx)
        if not figures:
            (absent if (label, builder) in OPTIONAL_BUILDERS else skipped).append(label)
        for name, chart in figures:
            svg.save(os.path.join(results_root, "figures", name), chart)
            written.append(name)
    lines = _tables(found, runs, ctx) + _derived(results_root)
    lines += ["## Figures", "", f"Written: {', '.join(written) or 'none'}",
              f"Skipped (inputs missing): {', '.join(skipped) or 'none'}",
              f"Optional, not written (no naive baseline results): {', '.join(absent) or 'none'}",
              ""]
    _write(os.path.join(results_root, "tables.md"), lines)
    _write(os.path.join(results_root, "examples.md"), _examples(ctx))
    rows = [r for run in runs for r in run["rows"]] + ctx["content_replay.jsonl"]
    bad = any(_num(r.get("roundtrip_fail")) or _num(r.get("reconstruct_fail")) for r in rows)
    return EXIT_DEFECT if bad else EXIT_OK


def _discover(root: str) -> dict[str, list[tuple[str, list[dict]]]]:
    """{input file name: [(relative dir, parsed rows)]} over a sorted walk of root."""
    found = {name: [] for name in INPUTS}
    for base, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(set(names) & set(INPUTS)):
            path = os.path.join(base, name)
            rows = (stats.read_csv if name.endswith(".csv") else stats.read_jsonl)(path)
            naive = name == "sweep.csv" and bool(rows) and "arm" in rows[0]   # naive.py's sweep
            found["naive_sweep.csv" if naive else name].append((os.path.relpath(base, root), rows))
    return found


def _run(root: str, rel: str, rows: list[dict]) -> dict:
    """One rows.jsonl directory: rows, summaries (summary.csv written if missing), mode, flags."""
    refs = [DatasetRef(name, variant, os.path.join(UPSTREAM, name) if variant == "default"
                       else os.path.join(VARIANTS_DIR, variant), None)
            for name, variant in sorted({(r["dataset"], r["variant"]) for r in rows})]
    summary = stats.summarize(rows, stats.dup_counts(refs), stats.incoming_counts(refs))
    path = os.path.join(root, rel, "summary.csv")
    if not os.path.exists(path):
        stats.write_csv(path, summary, SUMMARY_FIELDS)
    mode = ",".join(sorted({r["mode"] for r in rows}))
    return {"dir": rel, "rows": rows, "summary": summary, "mode": mode,
            "label": f"{rel} ({mode}){_flags(rows)}"}


def _flags(rows: list[dict]) -> str:
    """' SIMULATED'/' PROJECTED' suffixes for the flags any row carries."""
    return "".join(f" {flag.upper()}" for flag in ("simulated", "projected")
                   if any(_bool(r.get(flag)) for r in rows))


# ---- tables -------------------------------------------------------------------------------------

def _tables(found: dict, runs: list[dict], ctx: dict) -> list[str]:
    """All tables.md sections, each table headed by its source dir and mode."""
    lines = ["# Results tables", "", "Per-task means unless stated; blank = not applicable. "
             "Offline tables show only input_tokens_est (chars/4): the offline stub's "
             "'reported' tokens are that same estimate.", ""]
    for title, make in (("Main", _main_rows), ("Reuse safety", _safety_rows),
                        ("Overhead", _overhead_rows), ("Content (runs)", _run_content_rows),
                        ("McNemar vs C0 (live, paired)", _mcnemar_rows)):
        lines += [f"## {title}", ""]
        sections = [(run["label"], *make(run)) for run in runs]
        sections = [[f"### {label}", ""] + _md(head, body)
                    for label, head, body in sections if body]
        lines += [line for section in sections for line in section] or ["No input rows.", ""]
    lines += ["## Reuse safety at the chosen tau (sweep, mean over seeds)", ""]
    for rel, rows in found["sweep.csv"]:
        lines += [f"### {rel}: {SWEEP_NOTE}", ""] + _md(*_sweep_rows(rows))
    lines += ["## Content (replay)", ""]
    for rel, rows in found["content_replay.jsonl"]:
        head, body = _content_rows(rows, ("dataset", "variant", "cell"), "")
        lines += [f"### {rel} (replay of real files)", ""] + _md(head, body)
    return lines


def _main_rows(run: dict) -> tuple[list, list]:
    """Dataset x config x metric table with Wilson CI on accuracy.

    Offline, the stub reports usage.input = the chars/4 estimate, so the provider-reported
    input_tokens column would only echo input_tokens_est and is dropped.
    """
    per_task = PER_TASK if run["mode"] == "live" else tuple(
        name for name in PER_TASK if name != "input_tokens")
    head = ["dataset", "variant", "config", "n", "accuracy [95% CI]", "reuses", "false",
            "precision", "recall"] + [f"{name}/task" for name in per_task]
    body = []
    for s in run["summary"]:
        acc = "" if s.get("accuracy") is None else \
            f"{s['accuracy']:.3f} [{s['acc_lo']:.3f}, {s['acc_hi']:.3f}]"
        body.append([s["dataset"], s["variant"], s["config"], s["n"], acc, s["reuses"],
                     s["false_reuses"], s["reuse_precision"], s["reuse_recall"]]
                    + [s[name] / (s["n"] or 1) for name in per_task])
    return head, body


def _safety_rows(run: dict) -> tuple[list, list]:
    """Reuses, false reuses, precision and recall of the task-reuse configs."""
    keys = ("dataset", "variant", "config", "reuses", "correct_reuses", "false_reuses",
            "reuse_precision", "reuse_recall", "dup_count")
    return list(keys), [[s[k] for k in keys] for s in run["summary"]
                        if s["config"] in REUSE_CONFIGS]


def _overhead_rows(run: dict) -> tuple[list, list]:
    """Index build seconds, policy seconds per lookup and content ms per output."""
    body = [[s["dataset"], s["variant"], s["config"], s["index_build_s"],
             s["policy_s"] / s["n"] if s["config"] in REUSE_CONFIGS and s["n"] else None,
             1000 * s["content_s"] / s["content_outputs"] if s["content_outputs"] else None]
            for s in run["summary"]]
    return ["dataset", "variant", "config", "index_build_s", "policy_s/lookup",
            "content_ms/output"], body


def _run_content_rows(run: dict) -> tuple[list, list]:
    """Content table over the rows that processed at least one tool output."""
    rows = [r for r in run["rows"] if _num(r.get("content_outputs"))]
    return _content_rows(rows, ("dataset", "variant", "config"), "content_")


def _content_rows(rows: list[dict], keys: tuple, prefix: str) -> tuple[list, list]:
    """Outputs, folds, fallbacks by reason, sent/orig ratio, failures and critical coverage."""
    body = []
    for key, grp in _group(rows, keys).items():
        def total(field: str) -> float:
            """Sum of one counter over the group."""
            return sum(_num(r.get(prefix + field)) for r in grp)
        falls = Counter()
        for r in grp:
            falls.update(_obj(r.get(prefix + "fallbacks")) or {})
        cover = [_num(r["critical_coverage"]) for r in grp
                 if r.get("critical_coverage") is not None]
        body.append([*key, total("outputs"),
                     total("folds_exact") + total("folds_diff") + total("folds_contain"),
                     ", ".join(f"{k}={v}" for k, v in sorted(falls.items())),
                     total("chars_out") / total("chars_in") if total("chars_in") else None,
                     sum(_num(r.get("roundtrip_fail")) for r in grp),
                     sum(_num(r.get("reconstruct_fail")) for r in grp),
                     min(cover) if cover else None])
    return [*keys, "outputs", "folds", "fallbacks", "sent/orig", "roundtrip_fail",
            "reconstruct_fail", "critical_coverage(min)"], body


def _mcnemar_rows(run: dict) -> tuple[list, list]:
    """Exact McNemar p for C0 vs C1/C2/C3 on tasks present in both (live rows only)."""
    live = [r for r in run["rows"] if r["mode"] == "live"]
    by_config = {cfg: {(r["dataset"], r["variant"], r["tid"]): _bool(r["passed"]) for r in grp}
                 for (cfg,), grp in _group(live, ("config",)).items()}
    base, body = by_config.get("C0", {}), []
    for cfg in DELTA_CONFIGS:
        pairs = sorted(set(base) & set(by_config.get(cfg, {})))
        if pairs:
            a, b = [base[k] for k in pairs], [by_config[cfg][k] for k in pairs]
            body.append([cfg, len(pairs), sum(a) / len(a), sum(b) / len(b), stats.mcnemar(a, b)])
    return ["config", "pairs", "C0 accuracy", "config accuracy", "p (exact two-sided)"], body


def _sweep_rows(rows: list[dict]) -> tuple[list, list]:
    """Mean reuse counts per build at tau = CHOSEN_TAU with the gate on."""
    keep = [r for r in rows if r["factor"] == "tau" and _bool(r["gate"])
            and abs(_num(_float(r["tau_necessary"])) - CHOSEN_TAU) < 1e-9]
    cols = ("n", "reuses", "correct", "false", "precision", "recall", "oracle_reusable")
    body = [[*key, *(_mean([_float(r[c]) for r in grp]) for c in cols)]
            for key, grp in _group(keep, ("dataset", "variant")).items()]
    return ["dataset", "variant", *cols], body


# ---- figures quoted in the report that need a custom aggregation (REPORT.md §4) ------------------

MAIN_LIVE = "live"                                          # main run, config-major windows
CONTENT_RUNS = (("v1 logged run", "live_content_log/rows.jsonl"),
                ("v2 screen, old code", "live_content_v2/screen_old_rows.jsonl"),
                ("v2 screen, new code", "live_content_v2/screen_new_rows.jsonl"))
HISTORY_JUMP = 7000      # estimated tokens added between two requests: about one history.jsonl read


def _derived(root: str) -> list[str]:
    """Drift-free task-reuse effect, history-read drift proxy and in-trajectory content saving."""
    lines = []
    main = os.path.join(root, MAIN_LIVE, "rows.jsonl")
    if os.path.exists(main):
        rows = _jsonl(main)
        lines += _reuse_removed(rows) + _history_reads(rows)
    paths = [(label, os.path.join(root, rel)) for label, rel in CONTENT_RUNS]
    body = [row for label, path in paths if os.path.exists(path)
            for row in _content_saving(label, _jsonl(path))]
    if body:
        lines += ["## In-trajectory content saving (live C2)", "",
                  "Per fold: characters saved x requests after the fold that carried it, /4 for "
                  "tokens. Share = saved / (live input tokens + saved).", ""]
        lines += _md(["run", "dataset", "tasks", "saved tokens (est)", "live input tokens",
                      "share %"], body)
    return lines


def _reuse_removed(rows: list[dict]) -> list[str]:
    """What C0 spent on the tasks C1 reused: the effect of task reuse without time-window drift."""
    reused = {(r["dataset"], r["tid"]) for r in rows if r["config"] == "C1" and r["reused"]}
    c0 = [r for r in rows if r["config"] == "C0"]
    groups = [("all", c0)] + [(ds, [r for r in c0 if r["dataset"] == ds])
                              for ds in dict.fromkeys(r["dataset"] for r in c0)]
    body = []
    for name, group in groups:
        hit = [r for r in group if (r["dataset"], r["tid"]) in reused]
        row = [name, len(group), len(hit)]
        for field in ("input_tokens", "model_requests", "tool_calls", "wall_s"):
            total = sum(r[field] for r in group)
            row.append(round(100 * sum(r[field] for r in hit) / total, 1) if total else None)
        # a reused answer already passed verify.py, so each reused task that C0 failed is a gain
        gain = sum(not r["passed"] for r in hit)
        row += [gain, round(100 * gain / len(group), 1) if group else None]
        body.append(row)
    head = ["dataset", "C0 tasks", "reused in C1", "% input tokens removed", "% requests removed",
            "% tool calls removed", "% time removed", "answers gained", "accuracy gain (pt)"]
    return (["## Task reuse without drift (main live run)", "",
             "Share of C0's own cost spent on the tasks that C1 reused.", ""] + _md(head, body))


def _history_reads(rows: list[dict]) -> list[str]:
    """Drift proxy: on the tasks C1 did not reuse, how often a request jumps by a history read."""
    reused = {(r["dataset"], r["tid"]) for r in rows if r["config"] == "C1" and r["reused"]}
    body = []
    for config in ("C0", "C1", "C2", "C3"):
        group = [r for r in rows
                 if r["config"] == config and (r["dataset"], r["tid"]) not in reused]
        jump = [r for r in group if _jumps(r.get("turn_input_tokens_est") or [])]
        rest = [r for r in group if r not in jump]
        body.append([config, len(group), sum(r["passed"] for r in group), len(jump),
                     _rate(jump), _rate(rest)])
    head = ["config", "tasks", "passed", f"tasks with a jump >= {HISTORY_JUMP}",
            "pass % with jump", "pass % without"]
    c0 = [r.get("turn_input_tokens_est") or [] for r in rows if r["config"] == "C0"]
    total = sum(sum(turns) for turns in c0)
    share = 100 * sum(_first_jump_carried(turns) for turns in c0) / total if total else 0.0
    return (["## History-read drift proxy (main live run, tasks not reused)", ""]
            + _md(head, body)
            + [f"First jump and its repeats in later requests: {share:.1f} % of C0's estimated "
               "input tokens (all C0 tasks).", ""])


def _content_saving(label: str, rows: list[dict]) -> list[list]:
    """Per-dataset and total in-trajectory saving rows of one live C2 run."""
    c2 = [r for r in rows if r["config"] == "C2"]
    groups = [(ds, [r for r in c2 if r["dataset"] == ds])
              for ds in sorted({r["dataset"] for r in c2})]
    out = []
    for name, group in groups + [("all", c2)]:
        saved = sum(_carried(r) for r in group) / CHARS_PER_TOKEN
        live = sum(r["input_tokens"] for r in group)
        out.append([label, name, len(group), round(saved), live,
                    round(100 * saved / (live + saved), 1) if live + saved else None])
    return out


def _carried(row: dict) -> int:
    """Characters a trajectory did not resend: each fold's saving times the later requests."""
    # tool_log entries: [request that issued the call, tool, kind, original chars, sent chars]
    return sum((orig - sent) * (row["model_requests"] - req)
               for req, _tool, _kind, orig, sent in row.get("tool_log") or [] if req is not None)


def _jumps(turns: list) -> bool:
    """True when consecutive per-request token estimates grow by HISTORY_JUMP or more."""
    return any(b - a >= HISTORY_JUMP for a, b in zip(turns, turns[1:]))


def _first_jump_carried(turns: list) -> int:
    """Estimated tokens of the first HISTORY_JUMP-sized jump times the requests that carry it."""
    for i, (a, b) in enumerate(zip(turns, turns[1:])):
        if b - a >= HISTORY_JUMP:
            return (b - a) * (len(turns) - 1 - i)
    return 0


def _rate(rows: list[dict]) -> float | None:
    """Pass rate in percent."""
    return round(100 * sum(r["passed"] for r in rows) / len(rows), 1) if rows else None


def _jsonl(path: str) -> list[dict]:
    """Parsed lines of a JSONL file."""
    return [json.loads(line) for line in _read(path).splitlines() if line.strip()]


def _md(head: list, body: list) -> list[str]:
    """A markdown table."""
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in body]
    return lines + [""]


# ---- figures ------------------------------------------------------------------------------------

def _fig_eff(ctx: dict) -> list[tuple[str, str]]:
    """F1: per dataset and config, input tokens as % of C0 next to accuracy (pooled over builds).

    Uses the largest live run when one exists (never pooled with offline runs); otherwise the
    offline-task runs, whose accuracy is the verifier pass rate with SIMULATED stand-in answers for
    non-reused tasks, so only reuse mistakes can lower it. offline-content answers are ungraded.
    """
    live_runs = [run for run in ctx["runs"] if run["mode"] == "live"]
    pool = ([max(live_runs, key=lambda run: len(run["rows"]))] if live_runs
            else [run for run in ctx["runs"] if run["mode"] == "offline-task"])
    cells, used = {}, []                  # (dataset, config) -> [tokens, C0 tokens, passed, n]
    for run in pool:
        tok = _token_field(run)
        base = {(s["dataset"], s["variant"]): s[tok] for s in run["summary"] if s["config"] == "C0"}
        by_cell = _group(run["rows"], ("dataset", "variant", "config"))
        for (ds, variant, cfg), grp in by_cell.items():
            if base.get((ds, variant)):
                cell = cells.setdefault((ds, cfg), [0.0, 0.0, 0, 0])
                cell[0] += sum(_num(r[tok]) for r in grp)
                cell[1] += base[(ds, variant)]
                cell[2] += sum(_bool(r["passed"]) for r in grp)
                cell[3] += len(grp)
                used.append(run)
    if not cells:
        return []
    groups, configs = sorted({ds for ds, _ in cells}), sorted({cfg for _, cfg in cells})
    def bars(value) -> dict[str, list[float]]:
        """{config: [value(cell) per dataset]} (0 where a config did not run)."""
        return {cfg: [value(cells[(g, cfg)]) if (g, cfg) in cells else 0.0 for g in groups]
                for cfg in configs}
    live = all(r["mode"] == "live" for r in used)
    return [("eff_vs_acc.svg", svg.grid([
        svg.grouped_bars(groups, bars(lambda c: 100 * c[0] / c[1]), ylabel="% of C0",
                         title="Input tokens (% of C0)",
                         note=_note(used) + ("" if live else " (offline: PROJECTED estimate)")),
        svg.grouped_bars(groups, bars(lambda c: c[2] / c[3]), ylabel="accuracy",
                         title="Accuracy (verifier pass rate)",
                         note=_note(used) + ("" if live else " (offline: stand-in answers)"))],
        cols=2))]


def _fig_threshold(ctx: dict) -> list[tuple[str, str]]:
    """F2: correct and false reuses vs tau, gate on/off, min-max band over MinHash seeds."""
    rows, out = [r for r in ctx["sweep.csv"] if r["factor"] == "tau"], []
    for (ds,), grp in _group(rows, ("dataset",)).items():
        series, band = {}, {}
        for (gate,), cell in _group(grp, ("gate",)).items():
            for metric in ("correct", "false"):
                sums = Counter()         # (tau, seed) summed over variants
                for r in cell:
                    sums[(_float(r["tau_necessary"]), r["minhash_seed"])] += _num(_float(r[metric]))
                taus = sorted({tau for tau, _ in sums})
                vals = [[v for (t, _), v in sums.items() if t == tau] for tau in taus]
                name = f"{metric} (gate {'on' if _bool(gate) else 'off'})"
                series[name] = [(t, sum(v) / len(v)) for t, v in zip(taus, vals)]
                band[name] = ([min(v) for v in vals], [max(v) for v in vals])
        out.append((f"threshold_{ds}.svg", svg.line_chart(
            series, title=f"Reuses vs tau: {ds}", xlabel="tau_necessary", ylabel="reuses",
            note=f"source: {SWEEP_NOTE}; dashed = chosen tau", band=band, vlines=(CHOSEN_TAU,))))
    return out


def _fig_savings(ctx: dict) -> list[tuple[str, str]]:
    """F3: per dataset, % change vs C0 per metric (series = config and run directory), then reuse
    recall and false reuses of the task-reuse configs. Offline-content wall time is stub time with
    no model latency, so it is left out of the time tile."""
    tiles, used = [], []
    for metric, field in DELTA_METRICS:
        deltas = {}                       # series -> {dataset: delta %}
        for run in ctx["runs"]:
            if field == "wall_s" and run["mode"] == "offline-content":
                continue
            f = field or _token_field(run)
            base = {s["dataset"]: s[f] for s in run["summary"]
                    if s["config"] == "C0" and s["variant"] in ("default", "ALL")}
            for s in run["summary"]:
                if s["config"] in DELTA_CONFIGS and base.get(s["dataset"]) \
                        and s["variant"] in ("default", "ALL"):
                    deltas.setdefault(f"{s['config']} {run['dir']}", {})[s["dataset"]] = \
                        100 * (s[f] - base[s["dataset"]]) / base[s["dataset"]]
                    used.append(run)
        groups = sorted({ds for d in deltas.values() for ds in d})
        if groups:
            tiles.append(svg.grouped_bars(groups, {k: [d.get(g, 0.0) for g in groups]
                                                   for k, d in deltas.items()},
                                          title=f"Change in {metric} vs C0", ylabel="% vs C0",
                                          note=_note(used)))
    for metric, title in (("reuse_recall", "Reuse recall"), ("false_reuses", "False reuses")):
        values, runs = {}, []
        for run in ctx["runs"]:
            for s in run["summary"]:
                if s["config"] in REUSE_CONFIGS and s["variant"] in ("default", "ALL"):
                    values.setdefault(f"{s['config']} {run['dir']}", {})[s["dataset"]] = \
                        _num(s[metric])
                    runs.append(run)
        groups = sorted({ds for d in values.values() for ds in d})
        total = sum(v for d in values.values() for v in d.values())
        if groups:
            tiles.append(svg.grouped_bars(groups, {k: [d.get(g, 0.0) for g in groups]
                                                   for k, d in values.items()},
                                          title=f"{title} (C1/C3; sum {total:g})", ylabel=metric,
                                          note=_note(runs)))
    return [("savings_by_dataset.svg", svg.grid(tiles, cols=2))] if tiles else []


def _fig_overhead(ctx: dict) -> list[tuple[str, str]]:
    """F4: per-task MinHash overhead ms (log) vs agent time saved, plus the bench scaling curve."""
    series, used = {}, []
    for run in ctx["runs"]:
        c0 = {(r["dataset"], r["variant"], r["tid"]): _num(r["wall_s"]) for r in run["rows"]
              if r["config"] == "C0"}
        for r in run["rows"]:
            key = (r["dataset"], r["variant"], r["tid"])
            if r["config"] in REUSE_CONFIGS and key in c0 and _num(r.get("overhead_s")) > 0:
                series.setdefault(r["config"], []).append(
                    (c0[key] - _num(r["wall_s"]), 1000 * _num(r["overhead_s"])))
                used.append(run)
    tiles = [svg.scatter(series, title="Overhead vs time saved", xlabel="agent time saved (s)",
                         ylabel="MinHash overhead (ms)", note=_note(used), logy=True)] \
        if series else []
    bench = {}
    for r in ctx["bench.csv"]:
        bench.setdefault(r["method"], []).append((_float(r["n_index"]),
                                                  _float(r["lookup_us_median"])))
    if bench:
        tiles.append(svg.line_chart({k: sorted(v) for k, v in bench.items()}, logy=True,
                                    title="Lookup time vs index size", xlabel="records indexed",
                                    ylabel="median lookup (us)", note="source: bench.csv"))
    return [("overhead_vs_saved.svg", svg.grid(tiles, cols=2))] if tiles else []


def _fig_recall(ctx: dict) -> list[tuple[str, str]]:
    """F5: reuse recall per retrieval: LSH alone at each band shape, the key bucket, and both."""
    names = {"key": "key bucket only", "union": "LSH 64x2 + key bucket",
             "lsh": "LSH 128x1 (shipped)"}
    series = {}
    for r in ctx["sweep.csv"]:
        if r["factor"] == "lsh" or (r["factor"] == "retrieval" and r["retrieval"] in names):
            name = (f"LSH {r['bands']}x{r['rows']} only" if r["factor"] == "lsh"
                    else names[r["retrieval"]])
            recall = _float(r["recall"])
            if recall is None and _float(r["oracle_reusable"]):
                recall = _num(_float(r["correct"])) / _float(r["oracle_reusable"])
            if recall is not None:
                series.setdefault(name, {}).setdefault(r["dataset"], []).append(recall)
    groups = sorted({ds for d in series.values() for ds in d})
    if not groups:
        return []
    bars = {k: [_mean(d.get(g, [0.0])) for g in groups] for k, d in series.items()}
    return [("retrieval_recall.svg", svg.grouped_bars(
        groups, bars, title="Reuse recall by retrieval", ylabel="recall",
        note=f"source: {SWEEP_NOTE}"))]


def _fig_cumulative(ctx: dict) -> list[tuple[str, str]]:
    """F6: cumulative estimated input tokens per request, C0 vs C2, one hosts and one logs task."""
    rows = [r for run in ctx["runs"] for r in run["rows"]
            if r["mode"] == "offline-content" and r.get("turn_input_tokens_est")]
    series = {}
    for ds in CUMULATIVE_DATASETS:
        by_cfg = {cfg: {(r["variant"], r["tid"]): r for r in grp}
                  for (cfg,), grp in _group([r for r in rows if r["dataset"] == ds],
                                            ("config",)).items()}
        common = sorted(set(by_cfg.get("C0", {})) & set(by_cfg.get("C2", {})))
        for cfg in ("C0", "C2") if common else ():
            turns, total, points = by_cfg[cfg][common[0]]["turn_input_tokens_est"], 0, []
            for i, tokens in enumerate(turns, 1):
                total += tokens
                points.append((i, total))
            series[f"{ds} {common[0][1]} {cfg}"] = points
    if not series:
        return []
    return [("content_cumulative.svg", svg.line_chart(
        series, title="Cumulative input tokens", xlabel="model request",
        ylabel="input tokens (est, cumulative)", note=_note(rows, "offline-content stub loop")))]


def _fig_ratio(ctx: dict) -> list[tuple[str, str]]:
    """F7: per dataset sent/orig chars raw vs mask_numbers, with fold and attempt rates (raw)."""
    rows = ctx["content_replay.jsonl"]
    raw, masked = _group([r for r in rows if r["cell"] == "default"], ("dataset",)), \
        _group([r for r in rows if MASKED_CELL.match(str(r["cell"]))], ("dataset",))
    groups = sorted(ds for (ds,) in raw)
    if not groups:
        return []
    def rate(grp: list[dict], num: tuple, den: str) -> float:
        """Sum of the num fields over the sum of den."""
        total = sum(_num(r[den]) for r in grp)
        return sum(_num(r.get(f)) for r in grp for f in num) / total if total else 0.0
    bars = {"sent/orig (raw)": [rate(raw[(g,)], ("chars_out",), "chars_in") for g in groups],
            "sent/orig (masked)": [rate(masked.get((g,), []), ("chars_out",), "chars_in")
                                   for g in groups],
            "fold rate (raw)": [rate(raw[(g,)], ("folds_exact", "folds_diff", "folds_contain"),
                                     "outputs")
                                for g in groups],
            "attempt rate (raw)": [rate(raw[(g,)], ("attempts",), "outputs") for g in groups]}
    return [("content_ratio.svg", svg.grouped_bars(
        groups, bars, title="Content reuse ratio", ylabel="fraction",
        note="source: content replay over real files (masked 0 = cell not run)"))]


def _fig_generalization(ctx: dict) -> list[tuple[str, str]]:
    """F8: false reuses and recall of the reuse configs by variant split, plus configs/threads."""
    agg, used = {}, []
    for run in ctx["runs"]:
        for s in run["summary"]:
            if s["config"] in REUSE_CONFIGS and s["variant"] != "ALL":
                cell = agg.setdefault(_split(s["dataset"], s["variant"]), Counter())
                cell.update(false=s["false_reuses"], correct=s["correct_reuses"],
                            dups=s["dup_count"] or 0)
                used.append(run)
    if not agg:
        return []
    groups = sorted(agg)
    bars = {"false reuses": [agg[g]["false"] for g in groups],
            "recall": [agg[g]["correct"] / agg[g]["dups"] if agg[g]["dups"] else 0.0
                       for g in groups]}
    return [("generalization.svg", svg.grouped_bars(
        groups, bars, title="Generalization by split", ylabel="count / recall",
        note=_note(used) + " (recall 0 = no duplicate count)"))]


def _fig_max_wrong(ctx: dict) -> list[tuple[str, str]]:
    """F9: max J of a gated wrong-answer candidate vs number of builds pooled, tau marked."""
    wrong = [r for r in ctx["sweep_examples.jsonl"]
             if _bool(r["key_match"]) and not _bool(r["verdict"])]
    per_build = {key: max(_num(r["J"]) for r in grp)
                 for key, grp in _group(wrong, ("dataset", "variant")).items()}
    if not per_build:
        return []
    points, best = [], 0.0
    for i, key in enumerate(sorted(per_build), 1):
        best = max(best, per_build[key])
        points.append((i, best))
    series = {"max wrong J": points, "chosen tau": [(1, CHOSEN_TAU), (len(points), CHOSEN_TAU)]}
    return [("max_wrong_j.svg", svg.line_chart(
        series, title="Max J of a gated wrong candidate", xlabel="builds pooled",
        ylabel="exact Jaccard", note=f"source: {SWEEP_NOTE}"))]


def _fig_scurve(ctx: dict) -> list[tuple[str, str]]:
    """F10: LSH candidate probability 1-(1-J^r)^b next to the observed J of each pair kind.

    The right tile is the n-weighted mixture, over the shipped datasets, of each MANIFEST's
    piecewise-linear CDF through its (min, p10, p50, p90, max) similarity band.
    """
    grid_j = [i / 50 for i in range(51)]
    curves = {name: [(j, 1 - (1 - j ** rows) ** bands) for j in grid_j]
              for name, (bands, rows) in LSH_SHAPES.items()}
    cdfs = {}
    for ds in ALL10:
        path = os.path.join(UPSTREAM, ds, "MANIFEST.json")
        bands = _obj(_read(path)).get("similarity", {}) if os.path.isfile(path) else {}
        for label, kinds in KINDS.items():
            for kind in kinds:
                band = bands.get(kind) or {}
                knots = [(band.get(q), p) for q, p in QUANTILES]
                if band.get("n") and None not in (x for x, _ in knots):
                    cdfs.setdefault(label, []).append((band["n"], knots))
    if not cdfs:
        return []
    observed = {label: [(j, sum(n * _cdf(j, k) for n, k in parts) / sum(n for n, _ in parts))
                        for j in grid_j] for label, parts in cdfs.items()}
    return [("lsh_scurve.svg", svg.grid([
        svg.line_chart(curves, title="LSH candidate probability", xlabel="Jaccard similarity J",
                       ylabel="P(candidate)", vlines=(CHOSEN_TAU,),
                       note="P = 1-(1-J^r)^b; dashed = policy tau_necessary"),
        svg.line_chart(observed, title="Observed J by pair kind (CDF)", xlabel="exact Jaccard J",
                       ylabel="fraction of pairs <= J",
                       note="source: shipped MANIFEST.json similarity bands (public), n-weighted")],
        cols=2))]


def _cdf(j: float, knots: list[tuple[float, float]]) -> float:
    """Piecewise-linear CDF through (value, quantile) knots, 0 below and 1 above them."""
    if j < knots[0][0]:
        return 0.0
    for (x0, p0), (x1, p1) in zip(knots, knots[1:]):
        if j < x1:
            return p0 + (p1 - p0) * (j - x0) / (x1 - x0)
    return 1.0


def _fig_naive_threshold(ctx: dict) -> list[tuple[str, str]]:
    """Naive similarity-only reuse vs tau, summed over builds: counts, then precision and recall.

    The shipped policy (no tau) is drawn flat for reference.
    """
    rows = ctx["naive_sweep.csv"]
    if not rows:
        return []
    def sums(grp: list[dict]) -> dict:
        """Summed counts with pooled precision and recall."""
        tot = {k: sum(_num(_float(r[k])) for r in grp)
               for k in ("reuses", "correct", "false", "dup_count")}
        bounded = sum(min(_num(_float(r["correct"])), _num(_float(r["dup_count"]))) for r in grp)
        return {**tot, "precision": tot["correct"] / tot["reuses"] if tot["reuses"] else None,
                "recall": bounded / tot["dup_count"] if tot["dup_count"] else None}
    by_tau = {arm: sorted((_float(tau), sums(grp)) for (a, tau), grp in
                          _group([r for r in rows if r["arm"] == arm], ("arm", "tau")).items())
              for arm in NAIVE_ARMS}
    shipped = sums([r for r in rows if r["arm"] == "shipped"])
    taus = [t for arm in NAIVE_ARMS for t, _ in by_tau[arm]] or [0.0, 1.0]
    span = [min(taus), max(taus)]
    tiles = []
    for metrics, ylabel in ((("correct", "false"), "reuses (all builds)"),
                            (("precision", "recall"), "pooled rate")):
        series = {f"{arm} {m}": [(t, c[m]) for t, c in by_tau[arm] if c[m] is not None]
                  for arm in NAIVE_ARMS for m in metrics}       # naive+key = validation-key gate
        series.update({f"shipped {m}": [(t, shipped[m]) for t in span]
                       for m in metrics if shipped[m] is not None})
        tiles.append(svg.line_chart(series, title=f"Similarity-only reuse: {' / '.join(metrics)}",
                                    xlabel="tau (reuse iff estimated J >= tau)", ylabel=ylabel,
                                    note=f"{NAIVE_NOTE}; {_builds(rows)}"))
    return [("naive_threshold.svg", svg.grid(tiles, cols=2))]


def _fig_naive_hist(ctx: dict) -> list[tuple[str, str]]:
    """Histogram of exact J of each task's top-1 match, split by whether its answer passes."""
    tiles = []
    labels = [f"{b / 10:.1f}" for b in range(10)]
    for arm in NAIVE_ARMS:
        pairs = [r for r in ctx["pairs.csv"] if r["arm"] == arm and _float(r["J"]) is not None]
        if pairs:
            counts = {"answer passes": [0] * 10, "answer fails": [0] * 10}
            for r in pairs:
                name = "answer passes" if _bool(r["same_answer"]) else "answer fails"
                counts[name][min(9, int(math.floor(_float(r["J"]) * 10)))] += 1
            tiles.append(svg.grouped_bars(labels, counts, title=f"Top-1 match J ({arm})",
                                          ylabel="tasks per J bin (bin start)",
                                          note=f"{NAIVE_NOTE}; {_builds(pairs)}"))
    return [("naive_j_hist.svg", svg.grid(tiles, cols=2))] if tiles else []


def _builds(rows: list[dict]) -> str:
    """'N builds (splits)' for a naive figure note."""
    builds = {(r["dataset"], r["variant"]) for r in rows}
    splits = ",".join(sorted({r.get("split") or "?" for r in rows}))
    return f"{len(builds)} builds ({splits})"


FIGURE_BUILDERS = (("F1 eff_vs_acc", _fig_eff), ("F2 threshold_<ds>", _fig_threshold),
                   ("F3 savings_by_dataset", _fig_savings), ("F4 overhead_vs_saved", _fig_overhead),
                   ("F5 retrieval_recall", _fig_recall), ("F6 content_cumulative", _fig_cumulative),
                   ("F7 content_ratio", _fig_ratio), ("F8 generalization", _fig_generalization),
                   ("F9 max_wrong_j", _fig_max_wrong), ("F10 lsh_scurve", _fig_scurve))
OPTIONAL_BUILDERS = (("N1 naive_threshold", _fig_naive_threshold),
                     ("N2 naive_j_hist", _fig_naive_hist))


# ---- examples -----------------------------------------------------------------------------------

def _examples(ctx: dict) -> list[str]:
    """examples.md: Q2 highest-J rejected wrong candidate; Q4 a revisions diff, a logs fallback."""
    lines = ["# Mined examples", "", "## Q2: highest-J gated candidate the policy rejected "
             "(its answer fails the verifier)", ""]
    wrong = [r for r in ctx["sweep_examples.jsonl"] if _bool(r["key_match"])
             and not _bool(r["verdict"]) and r["action"] != "reuse"]
    best = max(wrong, key=lambda r: _num(r["J"]), default=None)
    lines += _fenced(json.dumps(best, indent=2, sort_keys=True, ensure_ascii=False)) \
        if best else ["Not available.", ""]
    for title, ds, kinds in (("Q4: a revisions [reuse] diff, verbatim", "revisions", ("diff",)),
                             ("Q4: a logs fallback", "logs", ("full",))):
        hits = [r for r in ctx["replay_examples.jsonl"]
                if r["dataset"] == ds and r["kind"] in kinds]
        lines += [f"## {title}", ""]
        if hits:
            ex = hits[0]
            lines += [f"{ex['variant']} / {ex['unit']}: {ex['label']} (reason {ex['reason']}, "
                      f"{ex['orig_chars']} -> {ex['sent_chars']} chars)", ""] + _fenced(ex["sent"])
        else:
            lines += ["Not available.", ""]
    return lines


def _fenced(text: str) -> list[str]:
    """A fenced block whose fence is longer than any backtick run inside text."""
    fence = "`" * max(3, 1 + max((len(m) for m in re.findall(r"`+", text)), default=0))
    return [fence, text, fence, ""]


# ---- small helpers ------------------------------------------------------------------------------

def _note(rows_or_runs: list[dict], label: str = "") -> str:
    """Figure note naming the source mode(s) with SIMULATED/PROJECTED flags."""
    rows = [r for item in rows_or_runs for r in item.get("rows", [item])]
    modes = ",".join(sorted({r["mode"] for r in rows}))
    return f"source: {label or modes}{_flags(rows)}"


def _token_field(run: dict) -> str:
    """Provider token counts for live runs, the estimate otherwise."""
    return "input_tokens" if run["mode"] == "live" else "input_tokens_est"


def _split(dataset: str, variant: str) -> str:
    """Seed split of a build: default, dev, val, test, or the held-out datasets."""
    if dataset in HELDOUT2:
        return "configs/threads"
    if variant == "default":
        return "default"
    match = SEED_VARIANT.search(variant)
    seed = int(match.group(1)) if match else None
    return next((name for name, seeds in SEED_SPLITS.items() if seed in seeds), "dev")


def _group(rows: list[dict], keys: tuple) -> dict[tuple, list[dict]]:
    """Rows grouped by the tuple of key fields, in sorted key order."""
    out = {}
    for row in rows:
        out.setdefault(tuple(str(row[k]) for k in keys), []).append(row)
    return dict(sorted(out.items()))


def _float(value) -> float | None:
    """A numeric cell (CSV string or number) as float; None when blank."""
    return None if value in (None, "") else float(value)


def _num(value) -> float:
    """A numeric value with None/blank/non-numbers counted as 0."""
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _bool(value) -> bool:
    """A bool cell that may be a CSV string."""
    return value.lower() in ("true", "1") if isinstance(value, str) else bool(value)


def _obj(value) -> dict | None:
    """A dict cell that may be JSON text."""
    return json.loads(value) if isinstance(value, str) and value else value or None


def _mean(values: list) -> float | None:
    """Mean of the non-None values."""
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _cell(value) -> str:
    """Markdown cell text: blank for None, 4 significant figures for floats."""
    if value is None:
        return ""
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _read(path: str) -> str:
    """A UTF-8 text file's contents."""
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _write(path: str, lines: list[str]) -> None:
    """Write lines as a UTF-8 text file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
