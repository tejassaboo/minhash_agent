# ARCHITECTURE: code organisation, frozen interfaces, style and commands

Status: **FROZEN** on 2026-11-12. This file decides names, signatures, file ownership and file formats.
The three specs in `docs/spec/` decide **algorithms and constants**:

- `minhash.md`: minhash.py
- `policy.md`: policy.py
- `content_and_eval.md`: content.py and the evaluation package

Precedence: on a **name, signature, module location or file format**, this document wins over a spec.
On **algorithm behaviour, constants or acceptance criteria**, the spec wins. When a signature you need is
missing here, add a private helper (`_name`) inside your own file. Never change a public name that
another task's file uses. If a frozen interface is truly unworkable, raise it in your final report;
do not silently change it.

Every path below is relative to `submission/`
(``).

---

## 0. Resolutions of conflicts between the specs

| # | Conflict | Decision |
|---|---|---|
| A1 | The task brief says `eval/`; content_and_eval §2.1 says `experiments/` with 5 big modules | Package **`experiments/`**, because `eval` shadows a builtin. The 5 modules are split into 14 small ones (§1), so each implementation task owns disjoint files and no module goes over ~220 LOC. |
| A2 | Content shingles: minhash.md §0 R4/§4 says `mask_numbers=True`; content_and_eval §0.1 R1 says raw | **`ContentReuse(mask_numbers=False)` is the default** (the content spec owns content behaviour). Masked shingles are a replay grid flag. The note in minhash.md §4 is informative only. |
| A3 | Sweep knob names: content_and_eval §2.12 (`tau`, `use_gate`, `key_blocking`, ...) vs `PolicyParams` (policy.md §2) | **`PolicyParams` field names win.** Mapping: `tau`→`tau_necessary`, `use_gate`→`gate`, `key_blocking`→`retrieval="key"`. |
| A4 | Policy constructor: `TaskReusePolicy(dir, **knobs)` vs `TaskReusePolicy(env_dir, params)` | **`TaskReusePolicy(env_dir, params=PolicyParams())`**, with `env_dir = os.path.join(ref.dir, "env")`. The policy opens only `ENV_FILES` there, never lists the directory, so `hidden/` is unreachable. |
| A5 | `d.reuse` (content_and_eval §2.8) vs `Decision.action` | Use **`decision.action == "reuse"`**. There is no `reuse` attribute. |
| A6 | `--spartacus` / `--datasets-root` CLI flags | Replaced by the **environment variables `A2_SPARTACUS` and `A2_DATASETS`**, read once in `experiments/config.py`. (Spartacus has to be on `sys.path` before `experiments.agent` is imported, so a CLI flag would arrive too late.) |
| A7 | Task sweep: replay `policy.decide()` (policy.md §7) vs re-run streams with a verdict cache (content_and_eval §2.12) | **Re-run the real stream** (`stream.run_stream`) for every grid cell, grading through `grading.VerdictCache`. This keeps exact index-after-verify semantics. `decide()` replay is used only by policy test U16. The grid is **one factor at a time** (§3.11), not a full product. |
| A8 | Bytecode in upstream directories | `experiments/agent.py` sets `sys.dont_write_bytecode = True` **before** it imports `spartacus`. Every test or tool that imports upstream `common.py` does the same (`tests/support.py`). The Makefile runs `python3 -B`. Nothing may create a `__pycache__` under `Spartacus/` or `Assignment2_COMP_580/`. |
| A9 | Files allowed to contain the string `hidden` (rule test G-2) | Exactly **`experiments/standin.py`** (the SIMULATED stand-in reads labels), **`experiments/grading.py`** (the variant shim points `verify.HIDDEN` at a variant's `hidden/` directory), and **`experiments/agent.py`** (the LeakGuard deny regex). Tests and docs are exempt. |
| A10 | Per-stream workdir | `.cache/work/s{index:04d}/task`, one per stream (config × dataset × variant × rep). Every path has the same length, so the system prompt has the same token count in every config. Streams never share a workdir, so parallel workers cannot collide. |
| A11 | Transcript ordinals (`#k` in `[reuse]` headers) | `#k` is the k-th tool result of the trajectory: every `role == "tool"` message, any tool, `BLOCKED`/`ERROR` results included (fixes finding "ordinal drift"). When attached, `ContentReuse` takes k from `harness.messages` plus the tool messages compaction has dropped; unattached (replay), k counts routed calls, a raising call included. The header says "earlier tool result #k". `stub.rebuild` uses the same rule. |
| A12 | Rows needed by plots F4/F6 and example mining | `rows.jsonl` gains `decision` (the full `Decision.log`), `turn_input_tokens_est` (a per-request list from `Meter`) and `answer_source`. The sweep also writes `sweep_examples.jsonl` and `bench.csv`, and replay writes `replay_examples.jsonl` (§4). |

---

## 1. Layout

```
submission/
├── minhash.py                 # CORE  MinHash + LSH                                       [T01]
├── policy.py                  # CORE  task-level reuse (TaskReusePolicy)                  [T03]
├── content.py                 # CORE  content-level reuse (ContentReuse, encode/decode)   [T06]
├── README.md                  # how to run, results pointer, rules                        [T19]
├── Makefile                   # one-word targets for every command                        [T19]
├── experiments/               # evaluation package; imports core, never imported by core
│   ├── __init__.py            # docstring only                                            [ARCH, frozen]
│   ├── __main__.py            # argparse CLI: run|replay|perturb|variants|sweep|bench|freeze|report [T16]
│   ├── config.py              # paths, constants, dataset groups, seed splits, exit codes [ARCH, frozen]
│   ├── schema.py              # DatasetRef, AgentResult, RunOptions, all CSV/JSONL field lists [ARCH, frozen]
│   ├── data.py                # dataset discovery, task loading, staging                  [T08]
│   ├── grading.py             # verify.py subprocess, variant shim, VerdictCache          [T09]
│   ├── agent.py               # Spartacus adapter: Meter, LeakGuard, run_agent, preflight [T10]
│   ├── stub.py                # offline StubModel, plans, transcript rebuild              [T11]
│   ├── standin.py             # SIMULATED stand-in agent (the ONLY hidden-label reader)   [T12]
│   ├── stream.py              # the per-stream loop, rows, run_all (pool, outputs, meta)  [T13]
│   ├── variants.py            # held-out variant generation, perturbation, freeze         [T14]
│   ├── replay.py              # content replay over real files + mutations, grid          [T15]
│   ├── sweep.py               # task threshold/LSH/seed sweeps, retrieval benchmark       [T17]
│   ├── naive.py               # similarity-only reuse baseline (top-1 Jhat >= tau)
│   ├── stats.py               # Wilson, McNemar, summary aggregation, csv/jsonl io        [T18]
│   ├── svg.py                 # stdlib SVG charts                                         [T18]
│   └── report.py              # tables.md, figures/*.svg, mined examples                  [T18]
├── tests/                     # stdlib unittest; run from submission/
│   ├── support.py             # shared paths/helpers (not a test module)                 [ARCH, frozen]
│   ├── test_minhash.py        # T1–T18 of minhash.md                                      [T02]
│   ├── test_policy_keys.py    # U1–U5, U17, docs stems (key/kind/mode/lexicon)            [T04]
│   ├── test_policy.py         # U6–U16 (decisions, index-after-verify, leaks, determinism) [T05]
│   ├── test_content.py        # C-1–C-15                                                  [T07]
│   ├── test_data.py           # E-1, dataset discovery                                    [T08]
│   ├── test_grading.py        # E-2, E-3, verdict cache                                   [T09]
│   ├── test_agent.py          # E-4, L-5, L-6, E-10 (preflight), Meter                    [T10]
│   ├── test_loop.py           # L-1–L-4 (real loop + stub + content)                      [T11]
│   ├── test_standin.py        # stand-in determinism/corruption                           [T12]
│   ├── test_stream.py         # E-5, E-6, row schema, projection                          [T13]
│   ├── test_variants.py       # E-7, perturb determinism, freeze                          [T14]
│   ├── test_replay.py         # replay row, mutations, critical coverage                  [T15]
│   ├── test_cli.py            # argument parsing, exit codes                              [T16]
│   ├── test_sweep.py          # grid, spot check vs stream, bench                         [T17]
│   ├── test_stats.py          # E-8 (Wilson/McNemar), E-9 (SVG parses), summarize        [T18]
│   ├── test_report.py         # report.build smoke on synthetic results                  [T20]
│   └── test_rules.py          # G-1–G-5 (rule enforcement)                                [T19]
├── report/
│   └── PLAN.md                # report outline, figure/table map, Q1–Q6 evidence plan    [T19]
├── docs/                      # ARCHITECTURE.md (this), spec/, council/
├── results/                   # outputs, one directory per run name (§4). Generated.
└── .cache/                    # work/, variants/, perturbed/, verdicts/, tmp/. Generated scratch.
```

`.scratch/` (council experiments) is not part of the submission. It is deleted or ignored before handing in;
no module imports from it.

### 1.1 Import rules (enforced by tests/test_rules.py G-3)

```
minhash      <- stdlib (re, random, hashlib)
policy       <- stdlib + minhash
content      <- stdlib + minhash        (spartacus imported lazily, only inside ContentReuse.tools)
experiments.config, experiments.schema   <- stdlib only
experiments.* <- stdlib + config + schema + core modules + other experiments modules (acyclic, below)
```

Allowed experiments edges (an arrow means "may import"):

```
data      -> config, schema
grading   -> config, schema
agent     -> config, schema, content           (imports spartacus at module top, after A8)
stub      -> config, schema, agent, content
standin   -> config, schema
stream    -> config, schema, data, grading, agent, stub, standin, variants, stats, policy, content
variants  -> config, schema
replay    -> config, schema, data, agent, stub, content, stats
sweep     -> config, schema, data, grading, stream, stats, policy, minhash
naive     -> config, schema, data, grading, stream, stats, policy, minhash
stats     -> config, schema
svg       -> (stdlib only)
report    -> config, schema, stats, svg
__main__  -> everything above
```

Core modules never import `experiments` or upstream code. Nothing imports `.scratch/`.

---

## 2. Shared, frozen modules (already fully written by the architect; do not edit)

- `experiments/config.py`: every path and constant. Paths: `SUBMISSION, ROOT, UPSTREAM, SPARTACUS, CACHE,
  WORK_DIR, VARIANTS_DIR, PERTURBED_DIR, VERDICT_DIR, TMP_DIR, RESULTS, FROZEN_PATH`. Run constants: `MODEL,
  TASK_PROMPT, MAX_TURNS, BUDGET_TOKENS, CHARS_PER_TOKEN, SIM_REQUEST_S`. Datasets: `MAIN8, HELDOUT2, ALL10,
  CORPUS, RECORD, DATASET_GROUPS`. Then `CONFIGS, SEED_SPLITS, PERTURB_SPLITS, CORE_FILES` and the exit codes
  `EXIT_OK, EXIT_DEFECT, EXIT_PREFLIGHT, EXIT_FALSE_REUSE, EXIT_FREEZE`.
- `experiments/schema.py`: `DatasetRef`, `AgentResult`, `RunOptions`, `Agent` (type alias), and the field lists
  `ROW_FIELDS, SUMMARY_FIELDS, SWEEP_FIELDS, SWEEP_EXAMPLE_FIELDS, REPLAY_FIELDS, REPLAY_EXAMPLE_FIELDS,
  BENCH_FIELDS`.
- `tests/support.py`: `SUBMISSION, UPSTREAM, SPARTACUS, HAS_UPSTREAM, HAS_SPARTACUS, shipped(name)`,
  `temp_dir()` (under `.cache/tmp`), `import_upstream_common()` (bytecode-safe),
  `tree_snapshot(root)`, `read_jsonl(path)`.

Read them before writing code: they are short and normative.

---

## 3. Frozen interfaces

Every public name below is frozen. Stub files with these exact signatures exist and raise
`NotImplementedError`. Replace each body, keep every signature, and do not add public names other
modules would need without listing them in your report. Type hints use the Python 3.14 syntax.

### 3.1 `minhash.py` (spec: minhash.md, complete; summary only)

```python
SHINGLE_K = 3; NUM_PERM = 128; SEED = 580; MERSENNE_P = (1 << 61) - 1
TASK_BANDS, TASK_ROWS = 64, 2; CONTENT_BANDS, CONTENT_ROWS = 32, 4
def tokens(text: str, mask_numbers: bool = False) -> list[str]
def shingles(text: str, k: int = SHINGLE_K, mask_numbers: bool = False) -> set[str]
def jaccard(a: set, b: set) -> float
def estimate(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float
def s_curve(j: float, bands: int, rows: int) -> float
class MinHasher:
    def __init__(self, num_perm: int = NUM_PERM, seed: int = SEED) -> None
    def signature(self, shingle_set: set[str]) -> tuple[int, ...]
    def text_signature(self, text: str, mask_numbers: bool = False) -> tuple[int, ...]
class LSHIndex:
    def __init__(self, bands: int, rows: int) -> None
    def add(self, key, sig: tuple[int, ...]) -> bool
    def query(self, sig: tuple[int, ...]) -> list
    def get(self, key) -> tuple[int, ...]
    def __len__(self) -> int
    def __contains__(self, key) -> bool
```

### 3.2 `policy.py` (spec: policy.md, complete)

Public: `TAU_NECESSARY, TAU_CUE, TAU_HIST_MARGIN, NEAR_TIE_WINDOW, NECESSARY_PHRASE, ENV_FILES`,
`PolicyParams` (frozen dataclass, fields exactly as policy.md §2), `Decision` (dataclass: `action, answer,
reason, log, candidates`), `TaskReusePolicy(env_dir, params=PolicyParams())` with `lookup(task) -> Decision`,
`record(task, answer, *, verified) -> bool`, read-only attributes `kind, mode, mode_reason, tau_eff, tau_hist,
lexicon, stats`. Module functions: `decide, validation_key, text_for_similarity, cue_lexicon, cue_signature,
id_tokens, detect_kind, validation_section`, and the normalisers `norm_text, norm_code, norm_frame,
norm_version, norm_doi, norm_author, canon`. The normalisers are public because test_policy_keys.py uses them.

Additional frozen helper (needed by stream/sweep, not in the spec):
```python
def params_id(params: PolicyParams) -> str     # first 8 hex of blake2b(json.dumps(asdict(p), sort_keys=True))
```

### 3.3 `content.py` (spec: content_and_eval §1, complete)

Public constants: `WRAPPED, OBSERVED, MIN_CHARS, MIN_SAVED_CHARS, MIN_SAVING_FRAC, MAX_DEPTH, TOP_K, BANDS,
ROWS, LABEL_MAX, TRUNC_RE, CRITICAL_RE, HEADER_EXACT, HEADER_DIFF, HUNK, LEGEND_PREFIX`.
`LEGEND_PREFIX = "(@@ -a,b +c,d @@:"`. `HEADER_EXACT`, `HEADER_DIFF` and `HUNK` are compiled `re.Pattern`
objects with exactly the patterns in §1.6.
```python
@dataclass
class Entry: k, tool, label, path, numbered, lines, output, sent, digest, sig, depth, stale=False
class ContentReuse:
    def __init__(self, min_chars=MIN_CHARS, min_saving=MIN_SAVING_FRAC, min_saved_chars=MIN_SAVED_CHARS,
                 max_depth=MAX_DEPTH, top_k=TOP_K, bands=BANDS, rows=ROWS, show_removed="net",
                 mask_numbers=False, quote_aware=False, enabled=True) -> None
    entries: list[Entry]; events: list[dict]
    def wrap(self, tools: list) -> list
    def tools(self, workdir: str) -> list
    def attach(self, harness) -> None
    def process(self, name: str, args: dict, output: str) -> str
    def expand(self, text: str) -> str
    @property
    def stats(self) -> dict
def encode(new_lines, ref_lines, header, numbered, show_removed="net") -> str
def decode(text: str, ref_lines: list[str]) -> list[str]
def raw_lines(output: str) -> tuple[list[str], bool]
def render(lines: list[str], numbered: bool) -> str
def quote(lines: list[str]) -> list[str]
def critical_tokens(text: str) -> set[str]
def make_label(name: str, args: dict) -> str
```
`ContentReuse(**kwargs)` keyword names are what `--content-flag k=v` and the replay grid use.

### 3.4 `experiments/data.py` [T08]

```python
def resolve_names(spec: str) -> tuple[str, ...]
    """'main8'|'heldout2'|'all10'|'corpus6'|'record4' or 'a,b,c' -> dataset names (validated against ALL10)."""
def dataset_dirs(names: tuple[str, ...], variants: str = "default") -> list[DatasetRef]
    """'default' -> UPSTREAM/<name>; 'dev'|'val'|'test' -> VARIANTS_DIR dirs (§5.2); 'p1,p2' -> explicit dirs."""
def load_tasks(ref: DatasetRef, limit: int | None = None) -> list[dict]
    """env/incoming/*.json sorted by (seq, tid); first `limit`."""
def stage(ref: DatasetRef, task: dict, workdir: str) -> dict
    """content_and_eval §2.3 exactly; returns {"stage_warning": str | None}."""
def workdir_for(index: int) -> str
    """WORK_DIR/s{index:04d}/task (A10)."""
def alnum_lower(text: str) -> str
def manifest(ref: DatasetRef) -> dict
    """Public MANIFEST.json of the ref ({} if absent)."""
```

### 3.5 `experiments/grading.py` [T09]

```python
SHIM: str                                    # the python -c program, content_and_eval §2.5
def verify(ref: DatasetRef, tid: str, answer_path: str) -> tuple[bool, str]
def write_answer(answer: dict | None, answer_path: str) -> None
    """json.dump the answer (indent=2, sort_keys=True); answer None -> remove any existing file."""
def answer_key(answer) -> str                # sha1 of json.dumps(answer, sort_keys=True)
class VerdictCache:
    def __init__(self, root: str = VERDICT_DIR) -> None
    def grade(self, ref: DatasetRef, tid: str, answer: dict | None, answer_path: str) -> tuple[bool, str]
        """Cached verify: on miss write_answer + verify; persist on save()."""
    def save(self) -> None
    hits: int; misses: int
Grader = Callable[[DatasetRef, str, dict | None, str], tuple[bool, str]]
def grade_now(ref: DatasetRef, tid: str, answer: dict | None, answer_path: str) -> tuple[bool, str]
    """Uncached Grader: write_answer then verify. stream's default."""
```

### 3.6 `experiments/agent.py` [T10]

```python
# module top (A8): sys.dont_write_bytecode = True; sys.path.insert(0, SPARTACUS) if absent;
#                  from spartacus import provider, security, tools as sp_tools; from spartacus.harness import Harness
ORIGINAL_COMPLETE: Callable                       # provider.complete captured at import
def preflight_live() -> str | None                # message if no GEMINI_API_KEY / SPARTACUS_API_KEY, else None
def est_tokens(system: str, messages: list, tools: list | None) -> int
class Meter:
    requests: int; input_tokens: int; output_tokens: int; input_tokens_est: int; model_s: float
    per_request: list[int]                        # input_tokens_est of each request, in order
    def reset(self) -> None
    def wrap(self, inner: Callable) -> Callable
    def install(self, inner: Callable) -> None    # provider.complete = self.wrap(inner)
METER: Meter                                      # the per-process meter used by stream/stub (stub file has None)
class LeakGuard(security.Policy):
    def __init__(self, workdir: str) -> None
    def check(self, call: dict) -> str | None
def build_harness(workdir: str, model: str, content: "ContentReuse | None", on_event: Callable,
                  max_turns: int = MAX_TURNS, budget_tokens: int = BUDGET_TOKENS) -> Harness
    """Harness(workdir, model, policy=LeakGuard, extra_tools=content.tools() if content, persist=False,
    enable_subagents=False, ...); attaches content. One constructor for live and stub runs."""
def run_agent(workdir: str, task: dict, content_on: bool, *, model: str = MODEL,
              max_turns: int = MAX_TURNS, budget_tokens: int = BUDGET_TOKENS,
              content_kwargs: dict | None = None) -> AgentResult
    """content_and_eval §2.7. Does NOT install a provider; the caller installs METER first."""
```

### 3.7 `experiments/stub.py` [T11]

```python
PROFILES = ("seq", "batch", "reread")
def plan(workdir: str, profile: str = "seq") -> list[list[dict]]
    """Turns of {"name", "args"} calls from the staged workdir + task.json (content_and_eval §2.10.2)."""
def rebuild(texts: list[str]) -> list[str]
    """Transcript-only reconstruction: texts are the tool messages in order (A11);
    returns each one's original output using only content.decode/raw_lines/render. Raises ValueError."""
class StubModel:
    def __init__(self, workdir: str, profile: str = "seq", check: bool = True) -> None
    def __call__(self, model: str, system: str, messages: list, tools: list | None = None) -> dict
    turns: int; summaries: int; checked: int; reconstruct_fail: int
def run_stub_agent(workdir: str, task: dict, content_on: bool, *, profile: str = "seq",
                   content_kwargs: dict | None = None, budget_tokens: int = BUDGET_TOKENS) -> AgentResult
    """Install METER over a fresh StubModel, call agent.run_agent, copy reconstruct_fail;
    answer is None and answer_source "stub" (accuracy is never claimed offline)."""
```

### 3.8 `experiments/standin.py` [T12]

```python
SIMULATED_NOTE: str        # one sentence printed into meta.json and on every figure using it
def simulated_answer(ref: DatasetRef, tid: str, p: float = 1.0, seed: int = 0) -> dict | None
    """SIMULATED. The only function in the submission that opens a hidden/ file (labels.json)."""
def corrupt(answer)        # str + "-x", number + 1, recursively; bool and None unchanged
def load_replayed(results_dir: str) -> dict[tuple[str, str, str], dict]
    """(dataset, variant, tid) -> answer from a live run's rows.jsonl (C0 rows with an answer)."""
def make_standin(ref: DatasetRef, kind: str = "oracle", p: float = 1.0, seed: int = 0,
                 replayed: dict | None = None) -> Agent
    """kind 'oracle' | 'none' | 'replay'; returns an Agent (schema.Agent) with simulated set correctly."""
```

### 3.9 `experiments/stream.py` [T13]

```python
def run_stream(ref: DatasetRef, config: str, opts: RunOptions, *, index: int = 0,
               params: "PolicyParams | None" = None, grader: Grader | None = None,
               projection: dict | None = None, rep: int = 0, run_id: str = "") -> list[dict]
    """content_and_eval §2.8 for one (config, dataset, variant, rep). Returns rows with exactly ROW_FIELDS."""
def make_agent(ref: DatasetRef, opts: RunOptions) -> Agent
    """mode -> live run_agent | stub run_stub_agent | standin.make_standin."""
def policy_params(flags: dict[str, str], seed: int) -> PolicyParams
    """Parse --policy-flag k=v using the PolicyParams field types; unknown key -> ValueError."""
def content_kwargs(flags: dict[str, str]) -> dict
    """Parse --content-flag k=v using ContentReuse.__init__ defaults' types; unknown key -> ValueError."""
def load_projection(results_dir: str | None) -> dict[tuple[str, str], dict]
    """(dataset, config) -> per-task means of model_requests, tool_calls, input_tokens, input_tokens_est,
    output_tokens from an offline-content rows.jsonl; {} if missing."""
def run_all(refs: list[DatasetRef], opts: RunOptions, out_dir: str) -> int
    """All streams (ProcessPoolExecutor(opts.workers) when > 1), write rows.jsonl, meta.json, summary.csv;
    return exit code (EXIT_DEFECT on any roundtrip/reconstruct fail, EXIT_FALSE_REUSE if opts.strict and any)."""
```

### 3.10 `experiments/variants.py` [T14]

```python
def generate(names: tuple[str, ...], seeds: list[int], dup_rate: float | None = None,
             history_size: int | None = None, tag: str = "") -> list[str]
    """Run the unchanged upstream generate.py with --seed and --out VARIANTS_DIR/<name>-s<seed><tag>."""
def assert_under_cache(path: str) -> str          # realpath, or ValueError if not under CACHE
def perturb(names: tuple[str, ...], seeds: list[int]) -> list[str]
    """PERTURBED_DIR/<name>-p<seed>/env/scenarios/... with seeded edits (content_and_eval §2.10.4)."""
def perturb_text(text: str, rng: random.Random, tokens: list[str]) -> str
def code_hashes() -> dict[str, str]               # sha256 of each CORE_FILES file
def freeze() -> dict                              # write FROZEN_PATH; return its content
def check_freeze() -> bool | None                 # None if FROZEN_PATH missing
def parse_seeds(spec: str) -> list[int]           # "9001-9005" | "1,3,5" | "7"
```

### 3.11 `experiments/sweep.py` [T17]

```python
TAU_GRID = tuple(round(0.05 * i, 2) for i in range(21))
LSH_GRID = ((16, 8), (32, 4), (64, 2), (128, 1))
MINHASH_SEEDS = (0, 1, 2, 3, 4)
def cells(taus=TAU_GRID, lsh=LSH_GRID, seeds=MINHASH_SEEDS) -> list[tuple[str, PolicyParams]]
    """One factor at a time: ("tau", τ × gate{on,off} × seeds at 64x2), ("lsh", each b×r at defaults),
    ("cue"/"ids"/"window"/"decide_on"/"retrieval"/"mode" ablations at defaults). Factor name first."""
def sweep_task(refs: list[DatasetRef], out_dir: str, cell_list=None, standin_p: float = 1.0) -> int
    """Each cell × ref: stream.run_stream(mode offline-task, config C1, grader=VerdictCache.grade);
    writes sweep.csv (SWEEP_FIELDS) and sweep_examples.jsonl. Returns exit code."""
def oracle_reusable(rows: list[dict]) -> int
def bench_retrieval(out_dir: str, sizes=(140, 400, 960), seed: int = 0) -> str
    """LSH query vs brute-force estimate timing on synthetic + tickets-variant records -> bench.csv."""
```

### 3.12 `experiments/replay.py` [T15]

```python
def units(ref: DatasetRef) -> list[tuple[str, str]]          # (unit name, dir): scenarios or env top level
def mutations(unit_dir: str, files: list[str], rng: random.Random, out_dir: str) -> list[str]
def replay_unit(unit_dir: str, files: list[str], cr_kwargs: dict) -> tuple[dict, list[dict]]
    """Feed read_file outputs through ContentReuse.process; check expand + stub.rebuild + critical tokens;
    return (row counters, example records)."""
def parse_grid(items: list[str]) -> list[tuple[str, dict]]  # ["min_saving=0,.3", ...] -> one-at-a-time cells
def replay(refs: list[DatasetRef], out_dir: str, orders: int = 10, seed: int = 0,
           grid: list[tuple[str, dict]] | None = None) -> int
    """Writes content_replay.jsonl (REPLAY_FIELDS) + replay_examples.jsonl; exit 1 on any failure."""
```

### 3.13 `experiments/stats.py`, `svg.py` [T18] and `report.py` [T20]

```python
# stats.py
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]
def mcnemar(a: list[bool], b: list[bool]) -> float          # exact two-sided binomial p on discordant pairs
def read_jsonl(path: str) -> list[dict]
def write_jsonl(path: str, rows: list[dict]) -> None
def write_csv(path: str, rows: list[dict], fields: tuple[str, ...]) -> None
def read_csv(path: str) -> list[dict]
def dup_counts(refs: list[DatasetRef]) -> dict[tuple[str, str], int]   # MANIFEST counts.duplicates
def summarize(rows: list[dict], dups: dict[tuple[str, str], int]) -> list[dict]   # SUMMARY_FIELDS rows
# svg.py
def line_chart(series: dict[str, list[tuple[float, float]]], *, title: str, xlabel: str, ylabel: str,
               note: str = "", logy: bool = False, band: dict | None = None, vlines: tuple = ()) -> str
def scatter(series: dict[str, list[tuple[float, float]]], *, title: str, xlabel: str, ylabel: str,
            note: str = "", logy: bool = False) -> str
def grouped_bars(groups: list[str], series: dict[str, list[float]], *, title: str, ylabel: str,
                 note: str = "") -> str
def grid(svgs: list[str], cols: int = 3) -> str
def save(path: str, svg: str) -> None
# report.py
FIGURES: tuple[str, ...]                                   # F1..F9 filenames (content_and_eval §2.13)
def build(results_root: str) -> int                        # tables.md + figures/ + examples.md; exit code
```

### 3.14 `experiments/__main__.py` [T16]

```python
def build_parser() -> argparse.ArgumentParser
def main(argv: list[str] | None = None) -> int
```
Subcommands and flags are exactly content_and_eval §2.14, minus `--spartacus/--datasets-root` (A6), plus
`bench [--out results/bench]` and `run --strict`. `__main__` only parses, builds `RunOptions`/refs, and
dispatches. It holds no logic of its own beyond the freeze check and the live preflight (exit 4 / exit 2).

---

## 4. File formats (all UTF-8; JSON with `sort_keys=True`, `ensure_ascii=False`)

| file | writer | content |
|---|---|---|
| `results/<name>/rows.jsonl` | stream.run_all | one object per task, keys exactly `schema.ROW_FIELDS` (content_and_eval §2.9, plus A12) |
| `results/<name>/summary.csv` | stream.run_all → stats.summarize | `schema.SUMMARY_FIELDS`; one row per (mode, config, dataset, variant) plus `ALL` per (mode, config) |
| `results/<name>/meta.json` | stream.run_all | content_and_eval §2.9 meta keys, plus `standin_note` |
| `results/sweep/sweep.csv` | sweep.sweep_task | `schema.SWEEP_FIELDS` |
| `results/sweep/sweep_examples.jsonl` | sweep.sweep_task | `schema.SWEEP_EXAMPLE_FIELDS`: gated candidates the policy rejected, with their verdict |
| `results/bench/bench.csv` | sweep.bench_retrieval | `schema.BENCH_FIELDS` |
| `results/replay*/content_replay.jsonl` | replay.replay | `schema.REPLAY_FIELDS` |
| `results/replay*/replay_examples.jsonl` | replay.replay | `schema.REPLAY_EXAMPLE_FIELDS`: first diff, first exact and one fallback per dataset |
| `results/FROZEN.json` | variants.freeze | `{"sha256": {file: hex}, "timestamp": iso}` |
| `.cache/verdicts/<sha1(ref.dir)[:16]>.json` | grading.VerdictCache | `{"<tid>|<answer_key>": [passed, detail]}` |
| `results/tables.md`, `results/examples.md`, `results/figures/*.svg` | report.build | content_and_eval §2.13 |

Row conventions: `index_build_s` is set on the **first** row of a stream and is 0.0 elsewhere, so sums are
right. `reuse_*`, `n_candidates` and `decision` are null when the config has task reuse off. `answer_source`
∈ {`agent`, `stub`, `reuse`, `standin-oracle`, `standin-none`, `standin-replay`}. `simulated` is true iff
`answer_source == "standin-oracle"`.

---

## 5. Behavioural contracts that span modules

1. **Stream order**: the tasks of one stream run strictly in `(seq, tid)` order in one process. Streams run in
   parallel only across processes (`--workers`).
2. **Variant discovery** (`data.dataset_dirs`). `dev` takes every directory under `VARIANTS_DIR` that is
   either `<name>-s<N>` with N not in `SEED_SPLITS["val"] ∪ SEED_SPLITS["test"]`, or `<group>/<name>` for any
   group directory. `val`/`test` take `<name>-s<N>` for N in that split. Missing test/val dirs raise
   `FileNotFoundError` telling the user to run `variants`. The ref name comes from `MANIFEST["dataset"]`, or
   the leading part of the directory name. For variants, `verify` is None, so the grading shim runs.
3. **Grading** happens only through `grading` (subprocess). No module imports an upstream `verify.py`
   in-process; the shim runs it in a child process.
4. **Index-after-verify**: the stream calls `policy.record(task, answer, verified=passed)` exactly once per task,
   after grading, in every config with task reuse on.
5. **Meter**: one `agent.METER` per process. The stream calls `METER.reset()` before each task and reads it after.
   Live mode installs `ORIGINAL_COMPLETE`, and offline-content installs a fresh `StubModel` per task (inside
   `stub.run_stub_agent`). Offline-task never calls a model.
6. **Content in the loop** is always built through `agent.build_harness`, so live and stub runs use one code
   path. `enable_subagents=False` and `persist=False` always.
7. **Failure isolation**: an exception inside one task becomes `agent_error` on its row, and the stream continues.
   An exception that escapes a whole stream is re-raised by `run_all`, which exits non-zero (no silent loss).

---

## 6. Style rules (all code)

1. **Python 3.14, stdlib only.** numpy/matplotlib are not installed: plots are SVG (`experiments/svg.py`).
2. **Module docstring** first: 3–10 lines on what the module does, its key choices, and (core) references.
   **Every public function, class and method has a docstring** whose first line is one sentence. Private
   helpers get one too when the name is not self-explanatory.
3. **Type hints** on every public signature, exactly as frozen in §3. Use built-in generics
   (`list[str]`, `dict | None`). No `typing.Any` on public signatures unless frozen so.
4. **Function length ≤ 40 lines** (body, excluding docstring). Core modules aim for ≤ 30. Split by meaning,
   not arbitrarily.
5. **Line length ≤ 100.** 4-space indent. Double quotes. f-strings or `%`, consistently within a file.
6. **Naming**: `snake_case` functions and variables, `CapWords` classes, `UPPER_CASE` module constants,
   `_leading_underscore` for private helpers. No single-letter names except loop indices, `k`/`b`/`r` in
   MinHash math, and `e` for an exception.
7. **No dead code**: no commented-out code, no unused imports, functions or parameters, no `TODO`/`FIXME`,
   no debugging prints. Core modules never print. Experiments print progress only to `sys.stderr`, from
   `stream.run_all`, `replay.replay`, `sweep.sweep_task` and `__main__`.
8. **Errors**: raise `ValueError`/`KeyError`/`FileNotFoundError` with a message for caller bugs.
   `except Exception` is allowed only where a spec says "never raise" (policy.lookup, content.process,
   per-task agent run), and it must record the exception type in a reason field.
9. **Determinism**: never the builtin `hash()`. Every RNG is `random.Random(explicit_seed)`. Use `zlib.crc32`
   or `hashlib` for stable per-item seeds. Sort every directory listing.
10. **I/O boundaries**: core modules do no file I/O, except policy's `ENV_FILES` and task paths. Experiments
    write only under `RESULTS`, `CACHE`, or an explicit `--out` that resolves under `SUBMISSION`.
    `assert_under_cache`/`_under_submission` checks guard every write root.
11. **Constants** live at the top of their module (or in `config.py` if shared). No magic numbers inside
    functions, except 0/1 and the formula constants of the spec.
12. **Comments** explain *why*, never *what*. Cite the spec section for non-obvious rules, e.g. `# policy.md §5`.
13. **Imports** are grouped stdlib, then core, then experiments. Import modules rather than many names in
    experiments (`from experiments import grading`), so tests can monkeypatch.
14. **LOC budgets** (code lines, excluding docstrings, comments and blanks): minhash ≤ 120, policy ≤ 400,
    content ≤ 330 (raised at integration from 250/250). Experiments total ≤ 1,500: data 90, grading 90, agent 130, stub 150, standin 70,
    stream 220, variants 130, replay 150, sweep 160, stats 110, svg 140, report 220, `__main__` 120.
    Going over by more than 10 % needs a one-line justification in your report.

## 7. Test rules

- stdlib `unittest` only, in `tests/test_*.py`. Run from `submission/`:
  `python3 -B -m unittest discover -s tests` (the `-m` puts `submission/` on `sys.path`; `-B` writes no bytecode).
- Import shared paths from `tests/support.py` (`from support import ...`; `tests/` is on `sys.path` under discover).
- Tests that need upstream data use `@unittest.skipUnless(support.HAS_UPSTREAM, ...)`. Tests never write outside
  `submission/.cache/tmp` (use `support.temp_dir()`), never touch the network, and never read `hidden/`, except
  through `grading.verify` (a subprocess) or `standin` in tests that are about the stand-in.
- Each test file runs in ≤ 30 s; the whole suite ≤ 3 min. Use `--limit`-style small inputs. Long acceptance runs
  (A1–A3, §3.5 end-to-end) are Makefile targets, not unit tests.
- Statistical tests use fixed seeds. Never tune a seed to make a test pass.
- Every test method name says what it checks: `test_<behaviour>_<condition>`. Put the spec ID in the docstring
  (`"""U11: ..."""`).

## 8. Commands

From `submission/` (see the Makefile, owned by T19). Every target runs `python3 -B`:

```sh
make test                 # python3 -B -m unittest discover -s tests
make offline-content      # run --mode offline-content --datasets all10 --configs C0,C2 --profile seq (and reread)
make offline-task         # run --mode offline-task --datasets all10 --configs C0,C1,C2,C3 (+ --standin none arm)
make replay               # replay --datasets all10 --orders 10
make sweep                # sweep --datasets all10 --variants dev ; bench
make val                  # variants --seeds 2001-2010 ; perturb --seeds 11-15 ; runs on val
make freeze               # freeze
make heldout              # variants/perturb test seeds; run on test; replay --perturbed (freeze-checked)
make report               # report results/
make all-offline          # test offline-content offline-task replay sweep report
make live-smoke           # needs GEMINI_API_KEY: live, main8, C0..C3, --limit 3
make live                 # needs GEMINI_API_KEY: live, main8, C0..C3
make clean                # rm -rf .cache/work .cache/tmp (never results/ or variants/)
```

Equivalent raw form: `python3 -B -m experiments <subcommand> ...` (content_and_eval §2.14).

## 9. Work breakdown (each task owns disjoint files; ARCH = frozen, architect-owned)

| task | owns | spec sections |
|---|---|---|
| T01 | `minhash.py` | minhash.md §1–§4, §6 |
| T02 | `tests/test_minhash.py` | minhash.md §5 (T1–T18) |
| T03 | `policy.py` | policy.md §1–§8, §10 |
| T04 | `tests/test_policy_keys.py` | policy.md §3, §9.1 U1–U5, U17 |
| T05 | `tests/test_policy.py` | policy.md §5, §9.1 U6–U16 |
| T06 | `content.py` | content_and_eval §0.2, §1 |
| T07 | `tests/test_content.py` | content_and_eval §3.1 (C-1–C-15) |
| T08 | `experiments/data.py`, `tests/test_data.py` | content_and_eval §2.2–2.3; ARCH §5.2 |
| T09 | `experiments/grading.py`, `tests/test_grading.py` | content_and_eval §2.5, §2.12 verdict cache |
| T10 | `experiments/agent.py`, `tests/test_agent.py` | content_and_eval §2.4, §2.6, §2.7, §2.10.3 |
| T11 | `experiments/stub.py`, `tests/test_loop.py` | content_and_eval §2.10.2, §3.2 |
| T12 | `experiments/standin.py`, `tests/test_standin.py` | content_and_eval §2.10.1, §2.10.3 replay-answers |
| T13 | `experiments/stream.py`, `tests/test_stream.py` | content_and_eval §2.8–2.10, §2.9 |
| T14 | `experiments/variants.py`, `tests/test_variants.py` | content_and_eval §2.10.4–2.11 |
| T15 | `experiments/replay.py`, `tests/test_replay.py` | content_and_eval §2.10.4, §2.12 content grid |
| T16 | `experiments/__main__.py`, `tests/test_cli.py` | content_and_eval §2.14 |
| T17 | `experiments/sweep.py`, `tests/test_sweep.py` | content_and_eval §2.12; policy.md §7, §9.2 |
| T18 | `experiments/stats.py`, `experiments/svg.py`, `tests/test_stats.py` | content_and_eval §2.9, §2.13 |
| T19 | `README.md`, `Makefile`, `report/PLAN.md`, `tests/test_rules.py` | content_and_eval §3.4, §2.14; ARCH §8 |
| T20 | `experiments/report.py`, `tests/test_report.py` | content_and_eval §2.13 |
