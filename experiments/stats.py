"""Statistics and table I/O for the results.

Spec: docs/spec/content_and_eval.md §2.9 (summary columns) and §2.13 (Wilson, McNemar). Wilson gives
the 95 % interval on accuracy; McNemar is the exact two-sided binomial test on discordant pairs,
so it stays valid for the small paired samples of one dataset. `summarize` turns rows.jsonl rows
into summary.csv rows: one per (mode, config, dataset, variant) plus a pooled ALL row per
(mode, config).
"""

import csv
import json
import math
import os

from experiments.config import CONFIGS
from experiments.schema import DatasetRef

ALL = "ALL"
DECIMALS = 6
SUM_FIELDS = (
    "model_requests", "tool_calls", "input_tokens", "input_tokens_est", "output_tokens",
    "wall_s", "policy_s", "content_s", "overhead_s", "index_build_s", "content_outputs",
    "roundtrip_fail", "reconstruct_fail",
)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials; (0.0, 1.0) when n is 0."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided McNemar p-value on paired outcomes (1.0 when no pair is discordant)."""
    if len(a) != len(b):
        raise ValueError(f"mcnemar needs paired outcomes, got {len(a)} and {len(b)}")
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def read_jsonl(path: str) -> list[dict]:
    """Parse a JSON-lines file, skipping blank lines."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> None:
    """Write rows as sorted-key JSON lines, creating parent directories."""
    _mkdir_for(path)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def write_csv(path: str, rows: list[dict], fields: tuple[str, ...]) -> None:
    """Write rows with exactly these columns (dict/list cells as JSON, None as empty)."""
    _mkdir_for(path)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def recall(correct: int, dup_count: int | None) -> float | None:
    """min(correct, dup_count) / dup_count, or None without a duplicate count.

    Recall is measured against the MANIFEST duplicate count. A correct reuse beyond that count can
    only be coincidental (a non-duplicate whose verified answer happens to be the same, e.g. an
    ungated reuse of a common resolution), so it is reported as `coincidental`, never as recall > 1.
    """
    return min(correct, dup_count) / dup_count if dup_count else None


def coincidental(correct: int, dup_count: int | None) -> int | None:
    """Correct reuses beyond the duplicate count (a lower bound on coincidental-correct reuses)."""
    return max(0, correct - dup_count) if dup_count else None


def read_csv(path: str) -> list[dict]:
    """Parse a CSV written by write_csv (values as strings)."""
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dup_counts(refs: list[DatasetRef]) -> dict[tuple[str, str], int]:
    """(dataset, variant) -> MANIFEST counts.duplicates (public metadata); missing files skipped."""
    return _manifest_counts(refs, "duplicates")


def incoming_counts(refs: list[DatasetRef]) -> dict[tuple[str, str], int]:
    """(dataset, variant) -> MANIFEST counts.incoming (tasks in a complete stream)."""
    return _manifest_counts(refs, "incoming")


def _manifest_counts(refs: list[DatasetRef], name: str) -> dict[tuple[str, str], int]:
    """(dataset, variant) -> MANIFEST counts[name]; builds without the file or field skipped."""
    counts = {}
    for ref in refs:
        path = os.path.join(ref.dir, "MANIFEST.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle).get("counts", {}).get(name)
        if value is not None:
            counts[(ref.name, ref.variant)] = int(value)
    return counts


def summarize(rows: list[dict], dups: dict[tuple[str, str], int],
              incoming: dict[tuple[str, str], int] | None = None) -> list[dict]:
    """SUMMARY_FIELDS rows per (mode, config, dataset, variant) plus ALL per (mode, config).

    Recall needs the whole stream: a group that covers fewer distinct tasks than its MANIFEST
    counts.incoming (a --limit run) gets no dup_count, so its recall is left blank.
    """
    groups: dict[tuple[str, str, str, str], list[dict]] = {}
    for row in rows:
        key = (row["mode"], row["config"], row["dataset"], row["variant"])
        groups.setdefault(key, []).append(row)
    incoming = incoming or {}
    out = []
    for mode, config in sorted({key[:2] for key in groups}):
        keys = sorted(key for key in groups if key[:2] == (mode, config))
        counts = []
        for key in keys:
            full = len({row.get("tid") for row in groups[key]}) >= incoming.get(key[2:], 0)
            counts.append(dups.get(key[2:]) if full else None)
            out.append(_summary_row(key, groups[key], counts[-1]))
        pooled = [row for key in keys for row in groups[key]]
        total = None if None in counts else sum(counts)   # partial totals would inflate recall
        out.append(_summary_row((mode, config, ALL, ALL), pooled, total))
    return out


def _summary_row(key: tuple[str, str, str, str], rows: list[dict], dup_count: int | None) -> dict:
    """Aggregate one group of task rows into one summary row (spec §2.9)."""
    mode, config, dataset, variant = key
    n = len(rows)
    passed = sum(1 for row in rows if row.get("passed"))
    reuses = sum(1 for row in rows if row.get("reused"))
    correct = sum(1 for row in rows if row.get("reused") and row.get("passed"))
    simulated = any(row.get("simulated") for row in rows)
    task_on = CONFIGS.get(config, (True, False))[0]   # no task reuse: precision/recall n/a
    out = {
        "mode": mode, "config": config, "dataset": dataset, "variant": variant, "n": n,
        "reuses": reuses, "correct_reuses": correct, "false_reuses": reuses - correct,
        "reuse_precision": correct / reuses if reuses and task_on else None,
        "reuse_recall": recall(correct, dup_count) if task_on else None,
        "dup_count": dup_count, "accuracy": None, "acc_lo": None, "acc_hi": None,
        "simulated": simulated, "projected": any(row.get("projected") for row in rows),
    }
    # The stand-in's accuracy is never reported, nor is offline-content's (no real agent answers).
    if n and not simulated and mode != "offline-content":
        out["accuracy"] = passed / n
        out["acc_lo"], out["acc_hi"] = wilson(passed, n)
    for field in SUM_FIELDS:
        out[field] = sum(_num(row.get(field)) for row in rows)
    out["content_folds"] = sum(_num(row.get("content_folds_" + kind)) for row in rows
                               for kind in ("exact", "diff", "contain"))
    out["content_chars_saved"] = sum(_num(row.get("content_chars_in"))
                                     - _num(row.get("content_chars_out")) for row in rows)
    return {name: round(value, DECIMALS) if isinstance(value, float) else value
            for name, value in out.items()}


def _num(value) -> float:
    """A numeric cell, with None (or any non-number) counted as 0."""
    return value if isinstance(value, (int, float)) else 0


def _cell(value):
    """CSV cell: JSON for containers, empty for None, the value otherwise."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return value


def _mkdir_for(path: str) -> None:
    """Create the parent directory of path if it has one."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
