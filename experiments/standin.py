"""SIMULATED stand-in agent for offline task-reuse evaluation (eval-only).

Spec: docs/spec/content_and_eval.md §2.10.1 and §2.10.3 (--replay-answers); ARCHITECTURE §3.8.
Without an API key there is no LLM to solve non-reused tasks, so this module stands in for the LLM
agent: it hands back a labelled (optionally corrupted) answer so that the real policy, the real
verifier and index-after-verify can be exercised offline. It is the ONLY code in the submission
that opens a hidden/ file. Only experiments/stream.py imports it; nothing in policy, content or
minhash imports it or can reach its answers. The stand-in never writes into the task workdir.
"""

import copy
import json
import os
import random
import re
import zlib

from experiments.schema import Agent, AgentResult, DatasetRef

SIMULATED_NOTE = ("SIMULATED: answers for non-reused tasks come from verifier labels "
                  "(corrupted with probability 1-p) to exercise index-after-verify offline; "
                  "policy, content and minhash never see them.")

_LAST_DIGITS = re.compile(r"(\d+)(\D*)$")
_LABELS: dict[str, dict] = {}   # labels.json path -> parsed labels (read once per build)


def _labels(ref: DatasetRef) -> dict:
    path = os.path.join(ref.dir, "hidden", "labels.json")
    if path not in _LABELS:
        with open(path, encoding="utf-8") as handle:
            _LABELS[path] = json.load(handle)
    return _LABELS[path]


def simulated_answer(ref: DatasetRef, tid: str, p: float = 1.0, seed: int = 0) -> dict | None:
    """SIMULATED: the labelled answer, corrupted with probability 1 - p (stable per (seed, tid)).

    Stands in for the LLM agent; the only function in the submission that reads hidden labels.
    """
    entry = _labels(ref).get(tid)
    if entry is None:
        return None
    answer = copy.deepcopy(entry["answer"])
    rng = random.Random(zlib.crc32(f"{seed}|{tid}".encode("utf-8")))
    return answer if rng.random() < p else corrupt(answer)


def corrupt(answer):
    """Recursively append '-x' to strings and add 1 to numbers; bools and None unchanged.

    A string's last digit run is also incremented ('R-07' -> 'R-08-x'): verifiers parse IDs
    leniently (common.norm_rid keeps only the digits), so a suffix alone would still pass.
    """
    if isinstance(answer, bool) or answer is None:
        return answer
    if isinstance(answer, str):
        return _LAST_DIGITS.sub(_bump, answer) + "-x"
    if isinstance(answer, (int, float)):
        return answer + 1
    if isinstance(answer, dict):
        return {key: corrupt(value) for key, value in answer.items()}
    if isinstance(answer, list):
        return [corrupt(value) for value in answer]
    return answer


def _bump(match: re.Match) -> str:
    digits, tail = match.groups()
    return str(int(digits) + 1).zfill(len(digits)) + tail


def load_replayed(results_dir: str) -> dict[tuple[str, str, str], dict]:
    """(dataset, variant, tid) -> answer of the C0 rows (with a non-null answer) of a live run."""
    replayed = {}
    with open(os.path.join(results_dir, "rows.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("config") == "C0" and row.get("answer") is not None:
                replayed[(row["dataset"], row["variant"], row["tid"])] = row["answer"]
    return replayed


def make_standin(ref: DatasetRef, kind: str = "oracle", p: float = 1.0, seed: int = 0,
                 replayed: dict | None = None) -> Agent:
    """An Agent callable for kind 'oracle' | 'none' | 'replay'.

    Costs (tool calls, tokens) are left at zero here; the stream projects them (§2.10.1).
    """
    if kind not in ("oracle", "none", "replay"):
        raise ValueError(f"unknown stand-in kind: {kind!r}")
    replayed = replayed or {}

    def standin(workdir: str, task: dict, content_on: bool) -> AgentResult:
        tid = task["tid"]
        if kind == "oracle":
            answer = simulated_answer(ref, tid, p, seed)
            return AgentResult(answer, "standin-oracle", simulated=True)
        if kind == "replay":
            answer = copy.deepcopy(replayed.get((ref.name, ref.variant, tid)))
            return AgentResult(answer, "standin-replay")
        return AgentResult(None, "standin-none")

    return standin
