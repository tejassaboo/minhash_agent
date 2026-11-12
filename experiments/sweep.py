"""Task-reuse sweeps (threshold, LSH shape, seeds, ablations) and a retrieval benchmark.

Spec: docs/spec/content_and_eval.md §2.12, docs/spec/policy.md §7, §9.2 A4/A5; ARCHITECTURE A3/A7.
Each grid cell re-runs the real offline-task stream (config C1) with a verdict cache, so
index-after-verify is replayed exactly. A parallel policy, fed the same verdicts in the same order,
exposes each lookup's candidate rows; their answers are graded to get the oracle-reusable bound and
the rejected-candidate examples. Labels are read only through the verifier subprocess.
"""

import contextlib
import json
import os
import random
import re
import shutil
import statistics
import sys
from time import perf_counter

import policy
from experiments import data, grading, stats, stream
from experiments.config import EXIT_OK, SUBMISSION, UPSTREAM, VERDICT_DIR
from experiments.schema import (BENCH_FIELDS, SWEEP_EXAMPLE_FIELDS, SWEEP_FIELDS, DatasetRef,
                                RunOptions)
from minhash import TASK_BANDS, TASK_ROWS, LSHIndex, MinHasher, estimate, shingles
from policy import PolicyParams

TAU_GRID = tuple(round(0.05 * i, 2) for i in range(21))
LSH_GRID = ((16, 8), (32, 4), (64, 2), (128, 1))
MINHASH_SEEDS = (0, 1, 2, 3, 4)
PARAM_COLUMNS = ("tau_necessary", "bands", "rows", "gate", "use_cue", "use_ids",
                 "near_tie_window", "decide_on", "retrieval", "force_mode")
EXAMPLE_FACTORS = ("default",)   # rejected-candidate examples only at the shipped settings (Q2, F9)
SWEEP_INDEX_BASE = 5000          # workdir slots s5000+ never collide with run_all's s0000+
BENCH_QUERIES = 50
BENCH_SENTENCES = (3, 6)         # sentences per synthetic record
BENCH_SOURCE = "synthetic-tickets-history"
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def cells(taus: tuple = TAU_GRID, lsh: tuple = LSH_GRID,
          seeds: tuple = MINHASH_SEEDS) -> list[tuple[str, PolicyParams]]:
    """One-factor-at-a-time grid of (factor name, params); PolicyParams.seed is the MinHash seed."""
    grid = [("default", PolicyParams())]
    grid += [("tau", PolicyParams(tau_necessary=t, gate=g, seed=s))
             for t in taus for g in (True, False) for s in seeds]
    grid += [("lsh", PolicyParams(bands=b, rows=r, retrieval="lsh")) for b, r in lsh]   # LSH only
    grid += [("cue", PolicyParams(use_cue=False)), ("ids", PolicyParams(use_ids=False))]
    grid += [("window", PolicyParams(near_tie_window=w)) for w in (None, 0.05)]
    grid += [("decide_on", PolicyParams(decide_on="estimate", seed=s)) for s in seeds]
    grid += [("retrieval", PolicyParams(retrieval=m)) for m in ("union", "lsh", "key")]
    grid += [("mode", PolicyParams(force_mode=m)) for m in ("sufficient", "necessary")]
    return grid


def sweep_task(refs: list[DatasetRef], out_dir: str, cell_list: list | None = None,
               standin_p: float = 1.0) -> int:
    """Write sweep.csv and sweep_examples.jsonl; return the exit code."""
    opts = RunOptions(mode="offline-task", configs=("C1",), standin_p=standin_p)
    return _sweep(refs, out_dir, cells() if cell_list is None else cell_list, opts)


def _sweep(refs: list[DatasetRef], out_dir: str, cell_list: list, opts: RunOptions,
           verdict_root: str = VERDICT_DIR) -> int:
    """sweep_task with explicit RunOptions and cache root (tests pass a `limit` and a temp dir)."""
    out_dir = _under_submission(out_dir)
    cache, summary, examples = grading.VerdictCache(verdict_root), [], []
    try:
        for i, ref in enumerate(refs):
            index = SWEEP_INDEX_BASE + i
            for j, (factor, params) in enumerate(cell_list):
                rows = stream.run_stream(ref, "C1", opts, index=index, params=params,
                                         grader=cache.grade)
                tasks = _replay(ref, opts, params, rows, cache, index)
                summary.append(_summary_row(ref, factor, params, rows, tasks))
                if factor in EXAMPLE_FACTORS:
                    examples += _examples(ref, factor, params, tasks)
                if factor == "default":
                    _spot_check(ref, opts, index, cache, rows)
                last = summary[-1]
                print(f"[sweep {ref.name}/{ref.variant} {j + 1}/{len(cell_list)}] {factor} "
                      f"{last['params_id']}: {last['reuses']} reuses, {last['false']} false",
                      file=sys.stderr, flush=True)
            scratch = os.path.dirname(data.workdir_for(index))
            shutil.rmtree(scratch, ignore_errors=True)
            with contextlib.suppress(OSError):
                os.rmdir(os.path.dirname(scratch))   # the pid dir, once empty
    finally:
        cache.save()
    os.makedirs(out_dir, exist_ok=True)
    stats.write_csv(os.path.join(out_dir, "sweep.csv"), summary, SWEEP_FIELDS)
    stats.write_jsonl(os.path.join(out_dir, "sweep_examples.jsonl"), examples)
    return EXIT_OK


def _replay(ref: DatasetRef, opts: RunOptions, params: PolicyParams, rows: list[dict],
            cache: grading.VerdictCache, index: int) -> list[dict]:
    """Per-task records with graded key-matching candidates (a policy fed the stream's verdicts)."""
    pol = policy.TaskReusePolicy(os.path.join(ref.dir, "env"), params)
    scratch = os.path.dirname(data.workdir_for(index))
    os.makedirs(scratch, exist_ok=True)
    path, records = os.path.join(scratch, "candidate.json"), []
    for task, row in zip(data.load_tasks(ref, opts.limit), rows, strict=True):
        decision = pol.lookup(task)
        if task["tid"] != row["tid"] or (decision.action == "reuse") != row["reused"]:
            raise RuntimeError(f"sweep replay diverged from the stream at {row['tid']}")
        # The oracle ignores LSH: every exact-key candidate counts (upper bound for recall, F5).
        gated = [(c, cache.grade(ref, task["tid"], c["answer"], path)[0])
                 for c in decision.candidates if c["key_match"]]
        records.append({"tid": task["tid"], "action": decision.action, "reason": decision.reason,
                        "matched_id": decision.log["matched_id"], "gated": gated,
                        "gated_ok": any(ok for _, ok in gated)})
        pol.record(task, row["answer"], verified=row["passed"])
    return records


def oracle_reusable(rows: list[dict]) -> int:
    """Tasks for which some gated candidate's answer verifies (recall upper bound)."""
    return sum(1 for row in rows if row["gated_ok"])


def _summary_row(ref: DatasetRef, factor: str, params: PolicyParams, rows: list[dict],
                 tasks: list[dict]) -> dict:
    """One SWEEP_FIELDS row for a (ref, cell) stream."""
    reused = [r for r in rows if r["reused"]]
    correct = sum(1 for r in reused if r["passed"])
    dup_count = data.manifest(ref).get("counts", {}).get("duplicates")
    return {
        "dataset": ref.name, "variant": ref.variant, "factor": factor,
        "params_id": policy.params_id(params),
        **{name: getattr(params, name) for name in PARAM_COLUMNS}, "minhash_seed": params.seed,
        "n": len(rows), "reuses": len(reused), "correct": correct, "false": len(reused) - correct,
        "precision": _ratio(correct, len(reused)),
        "recall": _round(stats.recall(correct, dup_count)),
        "coincidental": stats.coincidental(correct, dup_count),
        "oracle_reusable": oracle_reusable(tasks), "dup_count": dup_count,
        "lookup_us_mean": _mean([r["policy_s"] * 1e6 for r in rows], 1),
        "cands_mean": _mean([r["n_candidates"] or 0 for r in rows], 2),
        "bucket_missed": sum((r["decision"] or {}).get("n_bucket_missed_by_lsh", 0)
                             for r in rows),
    }


def _examples(ref: DatasetRef, factor: str, params: PolicyParams, tasks: list[dict]) -> list[dict]:
    """SWEEP_EXAMPLE_FIELDS rows: gated candidates the policy did not reuse, with their verdict."""
    pid, out = policy.params_id(params), []
    for task in tasks:
        for cand, ok in task["gated"]:
            if task["action"] == "reuse" and cand["id"] == task["matched_id"]:
                continue
            out.append({"dataset": ref.name, "variant": ref.variant, "factor": factor,
                        "params_id": pid, "tid": task["tid"], "cand_id": cand["id"],
                        "cand_source": cand["source"], "J": cand["J"], "Jhat": cand["Jhat"],
                        "key_match": cand["key_match"], "verdict": ok,
                        "action": task["action"], "reason": task["reason"]})
    return out


def _spot_check(ref: DatasetRef, opts: RunOptions, index: int, cache: grading.VerdictCache,
                rows: list[dict]) -> None:
    """The default cell must equal a direct C1 stream built from RunOptions (§2.12 spot check)."""
    direct = stream.run_stream(ref, "C1", opts, index=index, grader=cache.grade)
    if _counts(direct) != _counts(rows):
        raise RuntimeError(f"spot check failed on {ref.variant}: sweep {_counts(rows)} "
                           f"!= direct run {_counts(direct)}")


def _counts(rows: list[dict]) -> tuple[int, int]:
    """(reuses, false reuses) of a stream."""
    return sum(r["reused"] for r in rows), sum(r["false_reuse"] for r in rows)


def _ratio(num: int, den: int | None) -> float | None:
    """num/den rounded, or None when undefined."""
    return round(num / den, 4) if den else None


def _round(value: float | None) -> float | None:
    """value rounded to 4 places, None kept."""
    return None if value is None else round(value, 4)


def _mean(values: list[float], digits: int) -> float | None:
    """Rounded mean, or None for an empty list."""
    return round(statistics.fmean(values), digits) if values else None


def _under_submission(path: str) -> str:
    """Real path of path, or ValueError when it is outside submission/ (style rule 10)."""
    real, root = os.path.realpath(path), os.path.realpath(SUBMISSION)
    if real != root and not real.startswith(root + os.sep):
        raise ValueError(f"output directory must be inside {root}: {path}")
    return real


def bench_retrieval(out_dir: str, sizes: tuple = (140, 400, 960), seed: int = 0) -> str:
    """Time LSH query vs brute-force estimate at several index sizes; return the bench.csv path."""
    out_dir = _under_submission(out_dir)
    rng, hasher = random.Random(seed), MinHasher()
    pool = _sentences(os.path.join(UPSTREAM, "tickets", "env", "history.jsonl"))
    rows = []
    for n in sizes:
        records = [_synthetic(pool, rng) for _ in range(n)]
        # Half the queries are near-duplicates (one sentence swapped), half are fresh records.
        queries = [_swap_one(rng.choice(records), pool, rng) if q % 2 else _synthetic(pool, rng)
                   for q in range(BENCH_QUERIES)]
        rows += _bench_size(n, records, queries, hasher)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "bench.csv")
    stats.write_csv(path, rows, BENCH_FIELDS)
    return path


def _sentences(history_path: str) -> list[str]:
    """Sentences of at least three words from the subjects and bodies of a public history file."""
    pool = []
    with open(history_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                text = f"{record.get('subject', '')}\n{record.get('body', '')}"
                pool += [s.strip() for s in _SENTENCE_RE.split(text) if len(s.split()) >= 3]
    return sorted(set(pool))


def _synthetic(pool: list[str], rng: random.Random) -> list[str]:
    """A synthetic record: a few distinct sentences drawn from the pool."""
    return rng.sample(pool, rng.randint(*BENCH_SENTENCES))


def _swap_one(record: list[str], pool: list[str], rng: random.Random) -> list[str]:
    """A near-duplicate of record with one sentence replaced."""
    swapped = list(record)
    swapped[rng.randrange(len(swapped))] = rng.choice(pool)
    return swapped


def _bench_size(n: int, records: list[list[str]], queries: list[list[str]],
                hasher: MinHasher) -> list[dict]:
    """Two BENCH_FIELDS rows (lsh, brute) for one index size."""
    start = perf_counter()
    sigs = [hasher.signature(shingles(" ".join(r))) for r in records]
    sig_s = perf_counter() - start
    index = LSHIndex(TASK_BANDS, TASK_ROWS)
    for i, sig in enumerate(sigs):
        index.add(i, sig)
    lsh_build_s = perf_counter() - start
    qsigs = [hasher.signature(shingles(" ".join(q))) for q in queries]
    lsh_us, brute_us, cands = [], [], []
    for qsig in qsigs:
        start = perf_counter()
        hits = index.query(qsig)
        max((estimate(qsig, sigs[i]) for i in hits), default=0.0)   # rank as the policy would
        lsh_us.append((perf_counter() - start) * 1e6)
        cands.append(len(hits))
        start = perf_counter()
        max(estimate(qsig, sig) for sig in sigs)
        brute_us.append((perf_counter() - start) * 1e6)
    return [{"n_index": n, "method": "lsh", "lookup_us_median": round(statistics.median(lsh_us), 1),
             "build_s": round(lsh_build_s, 4), "cands_mean": _mean(cands, 2),
             "source": BENCH_SOURCE},
            {"n_index": n, "method": "brute",
             "lookup_us_median": round(statistics.median(brute_us), 1),
             "build_s": round(sig_s, 4), "cands_mean": float(n), "source": BENCH_SOURCE}]
