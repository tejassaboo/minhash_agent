# MinHash for Efficient Agent Trajectories (COMP 480/580, Assignment 2)

The submission is three core files plus an evaluation package:

- `minhash.py`: MinHash written from scratch (3-word shingles, 128 hash functions, seed 580) and LSH
  banding (128×1 for tasks, 32×4 for tool outputs).
- `policy.py`: task-level reuse. Before the agent runs, an incoming task is compared with verified
  history through LSH, a validation-field gate, an exact-Jaccard threshold and conflict checks. It
  reuses an answer only when every guard passes, and it indexes new answers only after `verify.py`
  accepts them.
- `content.py`: content-level reuse. It wraps the Spartacus tools so that a repeated or near-repeated
  tool output is sent as a `[reuse]` reference plus the exact line differences, and as the original
  output whenever the fold is unsafe or saves too little.
- `experiments/`: the runner, graders, offline stand-ins, sweeps and report builder. The core files
  never import it.

The harness, datasets and verifiers are used unchanged.

## Layout

```
submission/
├── minhash.py  policy.py  content.py     core (the graded implementation)
├── experiments/                          evaluation package: python3 -B -m experiments ...
│   ├── config.py  schema.py              paths, constants, file formats
│   ├── data.py  grading.py  agent.py     staging, verify.py subprocess, Spartacus adapter
│   ├── stub.py  standin.py               offline scripted model, SIMULATED stand-in agent
│   ├── stream.py  variants.py            per-stream loop; held-out variants, perturbation, freeze
│   ├── replay.py  sweep.py               content replay; task threshold/LSH sweeps, bench
│   └── stats.py  svg.py  report.py       statistics, SVG charts, tables and figures
├── tests/                                stdlib unittest (incl. test_rules.py: rule enforcement)
├── docs/ARCHITECTURE.md, docs/spec/      design: interfaces, algorithms, constants
├── results/                              generated outputs (one directory per run)
└── .cache/                               generated scratch (work dirs, variants, verdict cache)
```

## Requirements

- Python ≥ 3.10 for the runner and tests (tested on 3.11 and 3.14); the three core files also import
  on 3.9. Standard library only (plots are written as SVG by `experiments/svg.py`).
- The Spartacus harness and the assignment dataset repository, cloned next to `submission/`:
  `../Spartacus/` and `../Assignment2_COMP_580/assignment2/datasets/`. Set `A2_SPARTACUS` and
  `A2_DATASETS` to use other locations.
- Live runs only: `GEMINI_API_KEY` (or `SPARTACUS_API_KEY`), in the environment or in
  `~/.config/spartacus/env` as Spartacus reads it. The model is `gemini-3.5-flash-lite`.

## Setup

Clone this repository as `submission/`, next to the two upstream repositories:

```sh
mkdir a2 && cd a2
git clone https://github.com/sahiljoshi515/Spartacus.git
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580.git
git clone https://github.com/tejassaboo/minhash_agent.git submission
cd submission
```

## Quickstart

Run everything from `submission/`:

```sh
make test              # unit tests, about 1 minute, no network
make all-offline       # test, offline-content, offline-task, replay, sweep, report
make val freeze heldout report   # pre-registered validation, then frozen held-out runs
GEMINI_API_KEY=... make live-smoke   # 3 tasks per dataset, configs C0-C3
GEMINI_API_KEY=... make live         # full live comparison on the 8 evaluated datasets
```

`make help` lists every target. Each target is one or more `python3 -B -m experiments ...` commands;
`make -n <target>` prints them. Without a key, the live targets stop at once with exit code 2.
Runs may overlap safely: each process stages its tasks under its own
`.cache/work/p<pid>/s<stream>/task` workdir (same path length in every run, so prompt sizes match).

## Using the three files in your own harness

The core files need nothing from `experiments/`. Per dataset environment:

```python
from policy import TaskReusePolicy
from content import ContentReuse
from spartacus import Harness

policy = TaskReusePolicy("datasets/tickets/env")   # indexes history.jsonl
for task_path in incoming_tasks_in_seq_order:
    decision = policy.lookup(task_path)
    if decision.action == "reuse":
        answer = decision.answer                   # agent is not run
    else:
        cr = ContentReuse()                        # one per trajectory
        harness = Harness(workdir, model="gemini-3.5-flash-lite",
                          extra_tools=cr.tools(workdir), enable_subagents=False)
        cr.attach(harness)                         # liveness + compaction safety
        answer = run_agent(harness)                # your loop; writes answer.json
    passed = verify(task_path, answer)             # the provided verify.py
    policy.record(task_path, answer, verified=passed)   # indexed only if passed
```

Drop the `ContentReuse` lines for task reuse only, or the `policy` lines for content reuse only.
`experiments/agent.py` (`build_harness`) and `experiments/stream.py` are the exact versions used for
the results.

## Results at a glance

Live run (`results/live`, `gemini-3.5-flash-lite`, 8 datasets, 420 tasks per config; details in
`report/REPORT.pdf`):

| config | accuracy | input tokens | requests / task | false reuses |
|---|---|---|---|---|
| C0 baseline | 0.862 | 64.99M | 13.51 | – |
| C1 task reuse | 0.933 | 29.73M (−54 %) | 8.67 | 0 / 160 |
| C2 content reuse | 0.869 | 69.66M (+7 %) | 14.14 | – |
| C3 both | 0.898 | 38.27M (−41 %) | 9.09 | 0 / 160 |

The configs of that run executed in separate time windows and the agent drifted between them, so
the drift-free effect of task reuse is −39.8 % input tokens (the baseline's tokens on the 160
reused tasks) and +2.9 accuracy points (reused answers the baseline got wrong). Content reuse,
measured in one window (`results/live_content_log`, revisions + code, C0 and C2 interleaved),
saves 4.7 % of input tokens within each trajectory (7.8 % on revisions) at unchanged accuracy
(66 vs 64 of 80). The runner now interleaves configs so they share a time window.

Content reuse v2 (shipped) adds containment folds: an output whose lines already appeared in an
earlier output (e.g. a grep of records already read) is sent as `=m` markers to those lines, the
reference chosen by MinHash over line sets. Replayed on 68 recorded live trajectories it raises the
in-trajectory saving from 13.3 % to 18.4 % (tickets 18.9 % → 27.0 %), with 0 round-trip failures
and no accuracy loss in a same-window screen (32 vs 25 of 60). Evidence: `results/live_content_v2`.

## What is real, SIMULATED or PROJECTED offline

The offline runs (threshold sweeps, generalisation splits, baselines) label each number by where
it comes from:

| evidence | status |
|---|---|
| Task reuse decisions, false reuses, reuse precision/recall, lookup/record overhead | **real**: real policy, graded by the real `verify.py` (subprocess) |
| Answers of non-reused tasks in `offline-task` | **SIMULATED**: a stand-in in `experiments/standin.py` (eval only, never imported by the core) returns the label so index-after-verify can be exercised; the `--standin none` arm shows reuse without it, and a `--standin-p 0.8` run shows that wrong answers never enter the index |
| Requests, tokens, tool calls of non-reused tasks in `offline-task` | **PROJECTED** from the `offline-content` C0 means (`projected=true` on rows and figures) |
| Content reuse token savings, requests, tool calls, folds, fallbacks | **real**: the unchanged Spartacus loop with a scripted stub model injected by the runner; C0 and C2 issue identical calls |
| Lossless reconstruction of every folded output | **real**: checked on every call (`reconstruct_fail` and `roundtrip_fail` must be 0) |
| Task accuracy with content reuse | **not claimed offline**: the stub never answers; measured live in `results/live` |

Figures that use simulated or projected data say so on the figure.

## Rules honoured

- `minhash.py`, `policy.py` and `content.py` never read any `hidden/` directory, `MANIFEST.json` or
  `verify.py`. The policy opens only `INSTRUCTIONS.md`, `history.jsonl` and `db.json` in the staged
  `env/`. `tests/test_rules.py` checks this by source grep, import graph and a runtime file-access trace.
- Grading only runs `verify.py` as a subprocess (`experiments/grading.py`). The only reader of hidden
  labels is the SIMULATED stand-in, which is eval-only.
- The agent's workdir holds only the staged task. A `LeakGuard` security policy blocks any tool call
  that names `hidden`, `verify.py`, `MANIFEST` or a path outside the workdir.
- Answers are indexed only after they verify. There are no hard-coded answers and no dataset-specific
  answer tables. Dataset kinds are detected from field names; the per-kind validation fields
  (`DATASET_RULES` in `policy.py`) are transcribed from the public INSTRUCTIONS "Validation"
  sections. Read from `INSTRUCTIONS.md` at runtime: the necessary/sufficient mode, the cue lexicon
  and the memo (docs) categories, status words and identifier pattern.
- Spartacus, the datasets and the verifiers are unchanged. Content reuse plugs in through
  `Harness(extra_tools=...)`, and the offline model through the runner. `python3 -B` and
  `sys.dont_write_bytecode` keep `__pycache__` out of both clones, and a test compares file snapshots.
- Fixed seeds everywhere. Held-out seeds (9001–9005, perturbations 901–905) are generated only after
  `make freeze`. Test-split runs refuse to start (exit 4) if a core file changed since the freeze.

## Outputs

| file | content |
|---|---|
| `results/<run>/rows.jsonl` | one row per task: config, decision log, verdict, tokens, requests, tool calls, timings |
| `results/<run>/summary.csv` | per (mode, config, dataset, variant), plus pooled `ALL` rows |
| `results/<run>/meta.json` | command line, seeds, versions, code hashes, simulated/projected notes |
| `results/sweep/sweep.csv`, `sweep_examples.jsonl` | threshold/LSH/ablation sweep and rejected hard negatives |
| `results/bench/bench.csv` | LSH query vs brute-force retrieval timing |
| `results/replay*/content_replay.jsonl`, `replay_examples.jsonl` | content replay counters and `[reuse]` examples |
| `results/FROZEN.json` | sha256 of the three core files at freeze time |
| `results/tables.md`, `results/examples.md`, `results/figures/*.svg` | report tables, mined examples, figures (a figure appears once its source results exist: the sweep/bench figures need `make sweep`) |

Exit codes: 0 ok, 1 round-trip/reconstruction failure or upstream change, 2 no API key (live),
3 `--strict` with a false reuse, 4 freeze mismatch.

## Caveat

Content folds are guaranteed exact while every referenced output is still in the context. With
`attach`, a compaction expands surviving references back to the full text. With the default budget
(600K tokens) our tasks never compact.

## More

- `report/REPORT.md` / `report/REPORT.pdf`: the report. `docs/REPORT_full.md`: the longer evidence log
  (offline projections, generalisation splits, ablations, decision logs).
- `docs/ARCHITECTURE.md`: layout, frozen interfaces, file formats and commands.
- `docs/spec/`: algorithms and constants for `minhash.py`, `policy.py`, `content.py` and the runner.
- `docs/INTEGRATION.md`: the build and integration log (historical; current numbers are in
  `results/` and `report/REPORT.md`).
