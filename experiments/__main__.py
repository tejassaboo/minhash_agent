"""CLI: python3 -B -m experiments {run,replay,perturb,variants,sweep,naive,bench,freeze,report}.

Spec: docs/spec/content_and_eval.md §2.14; ARCHITECTURE §3.14. This module only parses arguments,
builds RunOptions and DatasetRefs, and dispatches. Its own logic is limited to three guards: --out
must resolve under submission/, live mode runs the API-key preflight before any other work (exit 2),
and test-split runs check results/FROZEN.json (exit 4). Upstream locations come from the A2_DATASETS
and A2_SPARTACUS environment variables (ARCHITECTURE A6), not from flags.
"""

import argparse
import os
import sys

from experiments import data, naive, replay, report, stream, sweep, variants
from experiments.config import (CORPUS, EXIT_FREEZE, EXIT_PREFLIGHT, FROZEN_PATH, PERTURB_SPLITS,
                                PERTURBED_DIR, RESULTS, SUBMISSION)
from experiments.schema import RunOptions

EXIT_USAGE = 2               # argparse's own code for a bad command line
EPILOG = ("Environment: A2_DATASETS overrides the upstream datasets directory and A2_SPARTACUS "
          "the Spartacus checkout (ARCHITECTURE A6). Live mode needs GEMINI_API_KEY.")


class UsageError(Exception):
    """A command-line value that cannot be used (reported with exit code 2)."""


def _arg(parse):
    """Wrap a parser so its ValueError becomes an argparse error that keeps the message."""
    def convert(text: str):
        try:
            return parse(text)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
    convert.__name__ = parse.__name__
    return convert


def parse_kv(text: str) -> tuple[str, str]:
    """'key=value' -> ('key', 'value'); the value stays a string (stream parses its type)."""
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"expected key=value, got {text!r}")
    return key.strip(), value.strip()


def parse_taus(spec: str) -> tuple[float, ...]:
    """'0:1:0.05' (inclusive range) or '0.3,0.5' -> threshold grid."""
    if ":" not in spec:
        return tuple(float(part) for part in spec.split(","))
    lo, hi, step = (float(part) for part in spec.split(":"))
    if step <= 0:
        raise ValueError(f"tau step must be > 0 in {spec!r}")
    return tuple(round(lo + i * step, 4) for i in range(int(round((hi - lo) / step)) + 1))


def parse_lsh(spec: str) -> tuple[tuple[int, int], ...]:
    """'16x8,64x2' -> ((16, 8), (64, 2)) as (bands, rows)."""
    pairs = [part.lower().split("x") for part in spec.split(",") if part.strip()]
    return tuple((int(bands), int(rows)) for bands, rows in pairs)


def out_path(path: str) -> str:
    """Resolve an output directory against submission/; it must stay under submission/."""
    full = os.path.realpath(os.path.join(SUBMISSION, path))
    if os.path.commonpath([full, os.path.realpath(SUBMISSION)]) != os.path.realpath(SUBMISSION):
        raise UsageError(f"--out {path!r} resolves outside {SUBMISSION}")
    return full


def _in_path(path: str | None) -> str | None:
    """Resolve an input results directory against submission/ (None stays None)."""
    return path and os.path.join(SUBMISSION, path)


def _check_freeze(needed: bool, skip: bool) -> int | None:
    """EXIT_FREEZE (with a message) when a test split runs on code that differs from FROZEN.json."""
    if not needed or skip:
        return None
    state = variants.check_freeze()
    if state is True:
        return None
    reason = "results/FROZEN.json is missing" if state is None else "core hashes changed"
    print(f"freeze check failed: {reason}; run `freeze` first or pass --no-freeze-check",
          file=sys.stderr)
    return EXIT_FREEZE


def _refs(datasets: tuple[str, ...], selector: str) -> list:
    """DatasetRefs for names x variant selector; a missing split is a usage error."""
    try:
        return data.dataset_dirs(datasets, selector)
    except FileNotFoundError as e:
        raise UsageError(str(e)) from None


def cmd_run(args: argparse.Namespace) -> int:
    """`run`: live preflight, freeze check, then stream.run_all."""
    live = args.mode == "live"
    if live:
        from experiments import agent          # lazy: importing it puts Spartacus on sys.path
        message = agent.preflight_live()
        if message:
            print(message, file=sys.stderr)
            return EXIT_PREFLIGHT
    frozen = _check_freeze(args.variants == "test", args.no_freeze_check)
    if frozen is not None:
        return frozen
    out = out_path(args.out)
    project = args.project_from
    default_project = os.path.join(RESULTS, "offline_content")
    if project is None and args.mode == "offline-task" and os.path.isdir(default_project):
        project = default_project
    opts = RunOptions(
        mode=args.mode, configs=tuple(c.strip() for c in args.configs.split(",")),
        profile=args.profile, standin=args.standin, standin_p=args.standin_p,
        standin_seed=args.standin_seed, replay_answers=_in_path(args.replay_answers),
        project_from=_in_path(project), model=args.model, max_turns=args.max_turns,
        budget_tokens=args.budget_tokens, limit=args.limit, reps=args.reps,
        workers=args.workers or (1 if live else 4), minhash_seed=args.minhash_seed,
        content_flags=dict(args.content_flag), policy_flags=dict(args.policy_flag),
        strict=args.strict, no_freeze_check=args.no_freeze_check, argv=args.argv)
    return stream.run_all(_refs(args.datasets, args.variants), opts, out)


def cmd_replay(args: argparse.Namespace) -> int:
    """`replay`: content replay on upstream/variant builds or on perturbed corpus copies."""
    test = args.variants == "test" or (args.perturbed and
                                       set(args.seeds) & set(PERTURB_SPLITS["test"]))
    frozen = _check_freeze(bool(test), args.no_freeze_check)
    if frozen is not None:
        return frozen
    out = out_path(args.out)
    if args.perturbed:
        names = tuple(name for name in args.datasets if name in CORPUS)
        dirs = [os.path.join(PERTURBED_DIR, f"{n}-p{s}") for n in names for s in args.seeds]
        refs = _refs(names, ",".join(dirs))
    else:
        refs = _refs(args.datasets, args.variants)
    grid = replay.parse_grid(args.grid) if args.grid else None
    return replay.replay(refs, out, orders=args.orders, seed=args.seed, grid=grid)


def cmd_sweep(args: argparse.Namespace) -> int:
    """`sweep`: one-factor-at-a-time task-reuse sweep over the requested grids."""
    cell_list = sweep.cells(args.tau, args.lsh, tuple(args.minhash_seeds))
    return sweep.sweep_task(_refs(args.datasets, args.variants), out_path(args.out),
                            cell_list=cell_list, standin_p=args.standin_p)


def _done(paths) -> int:
    """Print what a generating command wrote (to stderr) and return 0."""
    for path in paths:
        print(path, file=sys.stderr)
    return 0


COMMANDS = {
    "run": cmd_run,
    "replay": cmd_replay,
    "sweep": cmd_sweep,
    "perturb": lambda a: _done(variants.perturb(a.datasets, a.seeds)),
    "variants": lambda a: _done(variants.generate(a.datasets, a.seeds, a.dup_rate,
                                                     a.history_size, a.tag)),
    "naive": lambda a: _done(naive.run(a.datasets, tuple(a.splits.split(",")), out_path(a.out),
                                       a.workers)),
    "bench": lambda a: _done([sweep.bench_retrieval(out_path(a.out))]),
    "freeze": lambda a: _done([FROZEN_PATH, str(variants.freeze()["sha256"])]),
    "report": lambda a: report.build(out_path(a.results)),
}


def _add_run(sub) -> None:
    """Flags of `run` (content_and_eval §2.14, plus --strict and --budget-tokens)."""
    p = sub.add_parser("run", help="run streams of tasks under configs C0-C3", epilog=EPILOG)
    p.add_argument("--mode", required=True, choices=("offline-task", "offline-content", "live"))
    p.add_argument("--datasets", type=_arg(data.resolve_names), default="main8")
    p.add_argument("--configs", default="C0,C1,C2,C3")
    p.add_argument("--variants", default="default", help="default|dev|val|test|PATH,...")
    p.add_argument("--profile", default=RunOptions.profile, choices=("seq", "batch", "reread"))
    p.add_argument("--standin", default=RunOptions.standin, choices=("oracle", "none"))
    p.add_argument("--standin-p", type=float, default=RunOptions.standin_p)
    p.add_argument("--standin-seed", type=int, default=RunOptions.standin_seed)
    p.add_argument("--replay-answers", metavar="DIR")
    p.add_argument("--project-from", metavar="DIR",
                   help="default results/offline_content for offline-task, if it exists")
    p.add_argument("--model", default=RunOptions.model)
    p.add_argument("--max-turns", type=int, default=RunOptions.max_turns)
    p.add_argument("--budget-tokens", type=int, default=RunOptions.budget_tokens)
    p.add_argument("--limit", type=int)
    p.add_argument("--reps", type=int, default=RunOptions.reps)
    p.add_argument("--workers", type=int, help="default 4 offline, 1 live")
    p.add_argument("--minhash-seed", type=int, default=RunOptions.minhash_seed)
    p.add_argument("--content-flag", type=_arg(parse_kv), action="append", default=[])
    p.add_argument("--policy-flag", type=_arg(parse_kv), action="append", default=[])
    p.add_argument("--strict", action="store_true", help="exit 3 on any false reuse")
    p.add_argument("--no-freeze-check", action="store_true")
    p.add_argument("--out", required=True)


def _add_others(sub) -> None:
    """Flags of every command except `run`."""
    seeds = _arg(variants.parse_seeds)
    p = sub.add_parser("replay", help="replay real tool outputs through content reuse")
    p.add_argument("--datasets", type=_arg(data.resolve_names), default="all10")
    p.add_argument("--variants", default="default")
    p.add_argument("--orders", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--perturbed", action="store_true", help="use .cache/perturbed copies")
    p.add_argument("--seeds", type=seeds, default=list(PERTURB_SPLITS["dev"]))
    p.add_argument("--grid", action="append", default=[], metavar="k=v1,v2")
    p.add_argument("--no-freeze-check", action="store_true")
    p.add_argument("--out", required=True)
    p = sub.add_parser("perturb", help="write seeded perturbed corpus copies")
    p.add_argument("--seeds", type=seeds, required=True)
    p.add_argument("--datasets", type=_arg(data.resolve_names), default="corpus6")
    p = sub.add_parser("variants", help="generate held-out dataset variants")
    p.add_argument("--seeds", type=seeds, required=True)
    p.add_argument("--datasets", type=_arg(data.resolve_names), default="all10")
    p.add_argument("--dup-rate", type=float)
    p.add_argument("--history-size", type=int)
    p.add_argument("--tag", default="")
    p = sub.add_parser("sweep", help="task-reuse threshold / LSH / seed sweep")
    p.add_argument("--datasets", type=_arg(data.resolve_names), default="main8")
    p.add_argument("--variants", default="dev")
    p.add_argument("--tau", type=_arg(parse_taus), default="0:1:0.05")
    p.add_argument("--lsh", type=_arg(parse_lsh), default="16x8,32x4,64x2,128x1")
    p.add_argument("--minhash-seeds", type=seeds, default="0-4")
    p.add_argument("--standin-p", type=float, default=1.0)
    p.add_argument("--out", default="results/sweep")
    p = sub.add_parser("naive", help="similarity-only reuse baseline (top-1 Jhat >= tau)")
    p.add_argument("--datasets", type=_arg(data.resolve_names), default="all10")
    p.add_argument("--splits", default="default,val", help="variant selectors, comma-separated")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results/naive")
    sub.add_parser("bench", help="LSH vs brute-force retrieval timing").add_argument(
        "--out", default="results/bench")
    sub.add_parser("freeze", help="record core-file hashes in results/FROZEN.json")
    sub.add_parser("report", help="tables, figures and examples").add_argument(
        "results", nargs="?", default="results")


def build_parser() -> argparse.ArgumentParser:
    """The full argument parser with one subparser per command."""
    parser = argparse.ArgumentParser(prog="python3 -B -m experiments", epilog=EPILOG,
                                     description="COMP 480/580 Assignment 2 experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_run(sub)
    _add_others(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse argv, run the command, return its exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:                    # --help (0) or a usage error (2)
        return e.code if isinstance(e.code, int) else EXIT_USAGE
    try:
        args.argv = tuple(argv)
        return COMMANDS[args.command](args)
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
