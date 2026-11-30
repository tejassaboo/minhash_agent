"""Similarity-only reuse baseline (report Q2/Q3): is a high MinHash score enough to reuse an answer?

Each build's incoming tasks run in (seq, tid) order against its history plus every task verified so
far (index-after-verify, as in stream.py). Three arms:
  naive      top-1 LSH candidate (64x2 bands over policy.text_for_similarity) by MinHash estimate;
             reuse its answer iff Jhat >= tau. No validation key, no cue, no consensus, no veto.
  naive+key  the same, among candidates whose validation key equals the task's (gate, no cue).
  shipped    the real C1 stream of the shipped TaskReusePolicy (reference point, no tau).
Non-reused tasks get the SIMULATED stand-in answer (stream.make_agent, oracle p=1). Every answer is
graded by the real verify.py subprocess through the verdict cache; no label is ever read here.
Outputs: sweep.csv (build x arm x tau), pairs.csv (each task's top-1 match in the no-reuse stream,
for the "J of correct vs wrong top matches" histogram) and summary.csv (per dataset and split).
"""

import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import policy
from experiments import data, grading, stats, stream
from experiments.schema import RunOptions
from minhash import NUM_PERM, SEED, LSHIndex, MinHasher, estimate, \
    jaccard, shingles

NAIVE_LSH = (64, 2)   # the baseline's own banding (results/naive), independent of the policy's

ARMS = {"naive": False, "naive+key": True}       # arm -> validation-key gate
TAUS = tuple(round(0.05 * i, 2) for i in range(21))
NEVER = 2.0                                      # no estimate reaches it: the no-reuse stream
INDEX_BASE = 7000                                # workdir slots s7000+ (sweep uses s5000+)
OPTS = RunOptions(mode="offline-task", configs=("C1",), standin_p=1.0)
SWEEP_FIELDS = ("dataset", "variant", "split", "arm", "tau", "n", "dup_count", "reuses",
                "correct", "false", "precision", "recall", "coincidental")
PAIR_FIELDS = ("dataset", "variant", "split", "arm", "tid", "matched_id", "J", "Jhat",
               "same_answer", "key_match")
SUMMARY_FIELDS = ("dataset", "split", "builds", "dup_count", "naive_false_at_0.9",
                  "naive_safe_tau", "naive_recall", "key_safe_tau", "key_recall",
                  "shipped_reuses", "shipped_false", "shipped_recall")


def items(ref) -> tuple[list[dict], list[dict]]:
    """(history, tasks) as dicts: id, validation key, shingle set S, signature, answer, record."""
    pol = policy.TaskReusePolicy(os.path.join(ref.dir, "env"))   # only for kind and key context
    hasher = MinHasher(NUM_PERM, SEED)

    def item(iid, record, answer=None):
        S = frozenset(shingles(policy.text_for_similarity(pol.kind, record)))
        return {"id": iid, "key": policy.validation_key(pol.kind, record, pol._ctx), "S": S,
                "sig": hasher.signature(S), "answer": answer, "record": record}

    with open(os.path.join(ref.dir, "env", "history.jsonl"), encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    history = [item(r["hid"], r, policy.DATASET_RULES[pol.kind].answer(r)) for r in records]
    return history, [item(t["tid"], t) for t in data.load_tasks(ref)]


def top1(query: dict, pool: dict, lsh: LSHIndex, gate: bool) -> tuple[float | None, dict | None]:
    """(Jhat, entry) of the best LSH candidate by (estimate desc, id); gate keeps key-mates only."""
    cands = [pool[i] for i in lsh.query(query["sig"])
             if not gate or (query["key"] is not None and pool[i]["key"] == query["key"])]
    scored = [(estimate(query["sig"], c["sig"]), c) for c in cands]
    return min(scored, key=lambda s: (-s[0], s[1]["id"]), default=(None, None))


def simulate(history: list[dict], tasks: list[dict], gate: bool, tau: float, solve, grade
             ) -> list[dict]:
    """One stream: reuse the top-1 answer iff Jhat >= tau, else solve; index verified answers."""
    lsh, pool, out = LSHIndex(*NAIVE_LSH), {}, []

    def add(entry):
        if lsh.add(entry["id"], entry["sig"]):   # False for an empty text (never retrievable)
            pool[entry["id"]] = entry

    for entry in history:
        add(entry)
    for task in tasks:
        jhat, best = top1(task, pool, lsh, gate)
        reused = best is not None and jhat >= tau
        answer = best["answer"] if reused else solve(task["record"])
        passed = grade(task["id"], answer)
        if passed:
            add({**task, "answer": answer})
        out.append({"tid": task["id"], "best": best, "Jhat": jhat, "reused": reused,
                    "passed": passed, "J": best and jaccard(task["S"], best["S"]),
                    "key_match": best is not None and task["key"] is not None
                    and best["key"] == task["key"]})
    return out


def counts(results: list[dict], dup_count: int | None) -> dict:
    """reuses, correct, false, precision, recall and coincidental (stats.recall) of one stream."""
    reuses = sum(r["reused"] for r in results)
    correct = sum(r["reused"] and r["passed"] for r in results)
    return {"reuses": reuses, "correct": correct, "false": reuses - correct,
            "precision": round(correct / reuses, 4) if reuses else None,
            "recall": round(stats.recall(correct, dup_count), 4) if dup_count else None,
            "coincidental": stats.coincidental(correct, dup_count)}


def run_ref(job: tuple) -> tuple[list[dict], list[dict]]:
    """(sweep rows, pair rows) of one build; the shipped stream runs last (it clears workdir)."""
    i, ref, split = job
    cache, workdir = grading.VerdictCache(), data.workdir_for(INDEX_BASE + i)
    os.makedirs(workdir, exist_ok=True)
    agent, path = stream.make_agent(ref, OPTS), os.path.join(workdir, "answer.json")
    solve = lambda record: agent(workdir, record, False).answer          # noqa: E731
    grade = lambda tid, answer: cache.grade(ref, tid, answer, path)[0]   # noqa: E731
    history, tasks = items(ref)
    dup = data.manifest(ref).get("counts", {}).get("duplicates")
    base = {"dataset": ref.name, "variant": ref.variant, "split": split, "n": len(tasks),
            "dup_count": dup}
    rows, pairs = [], []
    try:
        for arm, gate in ARMS.items():
            rows += [{**base, "arm": arm, "tau": tau,
                      **counts(simulate(history, tasks, gate, tau, solve, grade), dup)}
                     for tau in TAUS]
            pairs += [{**base, "arm": arm, "tid": r["tid"], "matched_id": r["best"]["id"],
                       "J": round(r["J"], 4), "Jhat": r["Jhat"], "key_match": r["key_match"],
                       "same_answer": grade(r["tid"], r["best"]["answer"])}
                      for r in simulate(history, tasks, gate, NEVER, solve, grade) if r["best"]]
        shipped = stream.run_stream(ref, "C1", OPTS, index=INDEX_BASE + i, grader=cache.grade)
        rows.append({**base, "arm": "shipped", **counts(shipped, dup)})
    finally:
        cache.save()
    return rows, pairs


def safe_tau(rows: list[dict]) -> dict | None:
    """The lowest-tau row from which every higher tau has 0 false reuses (None if none is safe)."""
    ordered, safe = sorted(rows, key=lambda r: r["tau"]), None
    for row in reversed(ordered):
        if row["false"]:
            break
        safe = row
    return safe


def summarize(rows: list[dict]) -> list[dict]:
    """SUMMARY_FIELDS rows: per (dataset, split), arm counts summed over builds at each tau."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    builds = defaultdict(set)
    for r in rows:
        builds[r["dataset"], r["split"]].add(r["variant"])
        cell = groups[r["dataset"], r["split"]][r["arm"], r.get("tau")]
        for name in ("reuses", "correct", "false", "dup_count"):
            cell[name] += r[name] or 0
        cell["bounded"] += min(r["correct"] or 0, r["dup_count"] or 0)   # recall <= 1 per build
    out = []
    for (name, split), cells in groups.items():
        def arm(a):
            return [{"tau": t, **c} for (k, t), c in cells.items() if k == a]
        ship, dup = cells["shipped", None], cells["shipped", None]["dup_count"]
        row = {"dataset": name, "split": split, "builds": len(builds[name, split]),
               "dup_count": dup, "naive_false_at_0.9": cells["naive", 0.9]["false"],
               "shipped_reuses": ship["reuses"], "shipped_false": ship["false"],
               "shipped_recall": round(ship["bounded"] / dup, 4) if dup else None}
        for a, col in (("naive", "naive"), ("naive+key", "key")):
            safe = safe_tau(arm(a))
            row[col + "_safe_tau"] = safe and safe["tau"]
            row[col + "_recall"] = safe and dup and round(safe["bounded"] / dup, 4)
        out.append(row)
    return out


def run(names: tuple[str, ...], splits: tuple[str, ...], out_dir: str, workers: int = 4
        ) -> list[str]:
    """Run every build of names x splits; write the three CSVs and return their paths."""
    refs = [(ref, split) for split in splits for ref in data.dataset_dirs(names, split)]
    jobs = [(i, ref, split) for i, (ref, split) in enumerate(refs)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_ref, jobs))
    rows = [r for rs, _ in results for r in rs]
    pairs = [p for _, ps in results for p in ps]
    paths = [os.path.join(out_dir, f) for f in ("sweep.csv", "pairs.csv", "summary.csv")]
    stats.write_csv(paths[0], rows, SWEEP_FIELDS)
    stats.write_csv(paths[1], pairs, PAIR_FIELDS)
    stats.write_csv(paths[2], summarize(rows), SUMMARY_FIELDS)
    return paths
