"""Frozen data shapes shared by the evaluation modules (docs/ARCHITECTURE.md §2, §4).

Dataclasses passed between modules and the exact column lists of every output file. Changing
anything here changes a file format, so only the architect edits this module.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from experiments.config import BUDGET_TOKENS, MAX_TURNS, MODEL
from minhash import SEED


@dataclass(frozen=True)
class DatasetRef:
    """One dataset build: upstream default, a generated variant, or a perturbed copy."""

    name: str                # MANIFEST["dataset"], e.g. "tickets"
    variant: str             # "default" | directory basename, e.g. "tickets-s9001"
    dir: str                 # contains env/ (plus grader-only data for graded builds)
    verify: str | None       # upstream verify.py path; None -> grading shim (variants)


@dataclass
class AgentResult:
    """What one non-reused task produced: an answer plus the agent-side counters."""

    answer: dict | None
    answer_source: str = "agent"     # agent | stub | standin-oracle | standin-none | standin-replay
    tool_calls: int = 0
    agent_error: str | None = None
    hit_turn_limit: bool = False
    content: dict | None = None      # ContentReuse.stats, or None when content reuse is off
    content_events: list = field(default_factory=list)
    reconstruct_fail: int = 0
    simulated: bool = False


Agent = Callable[[str, dict, bool], AgentResult]   # (workdir, task, content_on) -> result


@dataclass(frozen=True)
class RunOptions:
    """Everything a stream needs from the CLI; picklable for ProcessPoolExecutor."""

    mode: str                                    # live | offline-task | offline-content
    configs: tuple[str, ...] = ("C0", "C1", "C2", "C3")
    profile: str = "seq"                         # stub plan (offline-content)
    standin: str = "oracle"                      # oracle | none (offline-task)
    standin_p: float = 1.0
    standin_seed: int = 0
    replay_answers: str | None = None            # results dir of a live run
    project_from: str | None = None              # results dir of an offline-content run
    model: str = MODEL
    max_turns: int = MAX_TURNS
    budget_tokens: int = BUDGET_TOKENS
    limit: int | None = None
    reps: int = 1
    workers: int = 1
    minhash_seed: int = SEED
    content_flags: dict = field(default_factory=dict)   # raw "k" -> "v" strings
    policy_flags: dict = field(default_factory=dict)    # raw "k" -> "v" strings
    strict: bool = False
    no_freeze_check: bool = False
    argv: tuple[str, ...] = ()


ROW_FIELDS = (
    "run_id", "mode", "config", "dataset", "variant", "tid", "seq",
    "reused", "reuse_src", "reuse_j", "reuse_jhat", "reuse_reason", "n_candidates",
    "passed", "false_reuse", "verify_detail", "answer", "answer_source",
    "model_requests", "tool_calls", "input_tokens", "output_tokens", "input_tokens_est",
    "turn_input_tokens_est",
    "wall_s", "policy_s", "content_s", "model_s", "overhead_s", "index_build_s",
    "content_outputs", "content_folds_exact", "content_folds_diff", "content_folds_contain",
    "content_chars_in", "content_chars_out", "content_fallbacks",
    "roundtrip_fail", "reconstruct_fail", "tool_log",
    "agent_error", "hit_turn_limit", "stage_warning", "simulated", "projected", "decision",
)

SUMMARY_FIELDS = (
    "mode", "config", "dataset", "variant", "n", "accuracy", "acc_lo", "acc_hi",
    "reuses", "correct_reuses", "false_reuses", "reuse_precision", "reuse_recall", "dup_count",
    "model_requests", "tool_calls", "input_tokens", "input_tokens_est", "output_tokens",
    "wall_s", "policy_s", "content_s", "overhead_s", "index_build_s",
    "content_outputs", "content_folds", "content_chars_saved",
    "roundtrip_fail", "reconstruct_fail", "simulated", "projected",
)

SWEEP_FIELDS = (
    "dataset", "variant", "factor", "params_id",
    "tau_necessary", "bands", "rows", "gate", "use_cue", "use_ids", "near_tie_window",
    "decide_on", "retrieval", "force_mode", "minhash_seed",
    "n", "reuses", "correct", "false", "precision", "recall", "coincidental", "oracle_reusable",
    "dup_count",
    "lookup_us_mean", "cands_mean", "bucket_missed",
)

SWEEP_EXAMPLE_FIELDS = (
    "dataset", "variant", "factor", "params_id", "tid", "cand_id", "cand_source",
    "J", "Jhat", "key_match", "verdict", "action", "reason",
)

REPLAY_FIELDS = (
    "dataset", "variant", "unit", "order", "cell", "outputs", "eligible", "attempts",
    "folds_exact", "folds_diff", "chars_in", "chars_out", "saving", "content_ms",
    "fallbacks", "roundtrip_fail", "reconstruct_fail", "critical_coverage", "folds_contain",
)

REPLAY_EXAMPLE_FIELDS = (
    "dataset", "variant", "unit", "kind", "reason", "label", "orig_chars", "sent_chars", "sent",
)

BENCH_FIELDS = ("n_index", "method", "lookup_us_median", "build_s", "cands_mean", "source")
