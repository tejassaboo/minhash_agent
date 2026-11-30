# Spec: `policy.py` (dataset-agnostic task-level reuse)

Owner: spec writer "policy". Inputs: council R1 and R2 (`docs/council/r1_*`, `r2_*`), the 10 shipped
INSTRUCTIONS.md files, the generators' `validation_tuple` / `text_for_similarity` (read-only, used
only to cross-check), and `docs/spec/minhash.md` (the API this module consumes). Budget: **≤ 400 code lines** (tests/test_rules.py; 336 after the §11 refactor),
stdlib only (`json`, `re`, `os`, `time`, `copy`, `dataclasses`) plus `minhash`.

Verification for this spec: `$SCRATCH/final_rule.py` (session scratchpad, eval-style calibration
that reads variant hidden labels, not shipped) replays the final rule (§5) over 40 dev builds with
exact-key retrieval:

| dataset | rule | ok | false | reusable | recall |
|---|---|---|---|---|---|
| tickets | §5 with the near-tie window (default) | 1128 | **0** | 1464 | 0.770 |
| tickets | §5 without the window (ablation) | 1168 | **0** | 1464 | 0.798 |
| bugs | §5 with or without the window | 1213 / 1214 | **0** | 1268 | 0.957 |

**Current default (supersedes §11 on retrieval).** `retrieval="lsh"` with LSH 128 bands × 1 row:
MinHash/LSH is the sole task retriever and the exact-key bucket is only the veto/consensus set.
A pair with Jaccard J is a candidate with probability 1 − (1 − J)^128, ≈ 1 at J ≈ 0.07–0.1, so
the decisions equal the earlier 64×2 ∪ key-bucket default on every gated build.

**Default changes after the council (§11, policy-polish).** `retrieval="union"` and
`near_tie_window=None` were then the shipped defaults: both gave 0 false reuses on all 311 builds and
higher recall (evidence table in §11). P2 and P3 below record the original decision; §11 supersedes it.

---

## 0. Resolutions of the remaining council disagreements

| # | Question | Decision | One-line rationale |
|---|---|---|---|
| P1 | Necessary-mode τ: one global 0.70 (task_reuse R2) or per-dataset 0.65 / 0.45 (critic, algorithms, eval) | **One global `TAU_NECESSARY = 0.70` on exact J**, raised at runtime to `τ_hist + 0.10` | The worst wrong J kept growing as builds were pooled (0.538 → 0.553 → 0.566), so we take the 3σ margin over that tail. Recall cost: tickets −1.8 points, bugs 0. No per-dataset number to overfit. |
| P2 (superseded by §11) | Retrieval: LSH 64×2 only (task_reuse R2, eval) or LSH ∪ exact-key bucket (critic, algorithms) | **Acceptance candidates come from LSH 64×2 only.** The exact-key bucket is used **only to veto** (consensus and near-tie checks). `retrieval="union"` is an ablation flag. | The handout asks for "your MinHash-based search method". The measured cost is 0–4.3 recall points on the sufficient datasets and 0 on tickets and bugs. Using the bucket for vetoes can only make the policy safer. |
| P3 (superseded by §11) | Near-tie conflict window (critic F6, algorithms D-e) or passing-consensus only (task_reuse X6) | **Window ON in necessary mode** (`NEAR_TIE_WINDOW = 0.10`, applied over the whole key bucket). Off is an ablation. | One wrong reuse fails the task. A close disagreeing twin means the score is not separating. It costs 2.8 points of tickets recall and 0.1 of bugs, and it is the generic guard for held-out drift. |
| P4 | Cue-lexicon path: default or ablation-only | **Default ON**, conditional on acceptance test A2: 0 false reuses on validation seeds 2001–2010. If A2 fails, set `use_cue=False` as the default and report it. | It is the largest recall gain (tickets 0.63 → 0.80) with 0 collisions in 888 + 430 risky pairs. It is parsed from INSTRUCTIONS and switches itself off when there are no `*phrases*`. |
| P5 | Lexicon parser scope | **Only bullet lines, with inline code spans removed first**, and `*x*` not bold. | The council's regex picked up junk: `cue` from "(the *cue*)", and `and lattice core settings` from the `` `lattice.core.config.*` and `lattice.core.settings.*` `` span. Tickets has 39 phrases, bugs 29, and every other dataset 0. |
| P6 | Dataset identity | **Detected from the history record's field names** (task field names if history is empty). An unknown signature means never reuse. | TAs may stage env anywhere. Never key on the directory name. |
| P7 | Mode | **`necessary` if any of these holds:** the Validation section contains "necessary, not sufficient"; there is no Validation section; history holds a same-key pair with different labels. Otherwise `sufficient`. | The safe direction always wins. On shipped data: tickets and bugs are necessary, the other 8 sufficient. |
| P8 | Sufficient-mode τ | **0** (key equality plus consensus decides) | The sufficient datasets show 0 key-matched wrong candidates on every build, so any τ only loses paraphrases. |
| P9 | Decide on J or Ĵ | **Exact J** on the shortlist. Ĵ is logged. `decide_on="estimate"` is an ablation. | 2 real false reuses came from Ĵ at τ = 0.60. This is the MMDS candidate-then-verify step. |
| P10 | Identifier-token equality | **On in necessary mode only** | It cost 0 recall in tickets and bugs. In sufficient mode it cost 1–2 points and blocked nothing. |
| P11 | Docs status class | **Exactly one class over all stems, and it must belong to the identifier's family.** Otherwise the key is unparseable, so AGENT. | The generator takes the first class it finds. Requiring exactly one, in the right family, is the strict superset of safety. 0 of 60 shipped tasks and 0 history records are affected. |
| P12 | Index reused answers | **Yes**, once they verify (always on; the `index_reused` switch was removed) | An extra phrasing helps tickets recall. It is safe because indexing is gated on `verified is True`. |
| P13 | `PolicyParams` vs constants | Module constants are the defaults. A frozen `PolicyParams` dataclass carries every knob for sweeps. | This gives one place to read the shipped values and one hook for the eval. |

---

## 1. Constants (module level, exact values)

```python
from minhash import MinHasher, LSHIndex, shingles, jaccard, estimate, NUM_PERM, SEED, TASK_BANDS, TASK_ROWS
TAU_NECESSARY    = 0.70   # exact-J threshold, necessary mode
TAU_CUE          = 0.20   # J floor for the cue-lexicon path
TAU_HIST_MARGIN  = 0.10   # tau_eff = max(TAU_NECESSARY, tau_hist + TAU_HIST_MARGIN)
NEAR_TIE_WINDOW  = None   # off (§11); 0.10 = abstain if a disagreeing key-mate has J >= best_J - 0.10
NECESSARY_PHRASE = "necessary not sufficient"     # matched against norm_text(Validation section)
ENV_FILES        = ("INSTRUCTIONS.md", "history.jsonl", "db.json")   # the ONLY files policy opens
_IDENTIFIER = re.compile(r"\b[A-Za-z]{2,}-?\d{2,}\b")                  # identifier tokens (necessary mode)
_EMPHASIS = re.compile(r"(?<![*\w])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![*\w])")
_BULLET = re.compile(r"^\s*[-*+]\s")
_INLINE_CODE = re.compile(r"`[^`]*`")
```
`TASK_BANDS, TASK_ROWS = 128, 1` and `SEED = 580` come from `minhash.py`. Do not redefine them.

---

## 2. Public interface (exact signatures)

```python
@dataclass(frozen=True)
class PolicyParams:
    tau_necessary: float = TAU_NECESSARY
    tau_cue: float = TAU_CUE
    tau_hist_margin: float = TAU_HIST_MARGIN
    near_tie_window: float | None = NEAR_TIE_WINDOW   # None = off (default since §11); 0.10 = ablation
    use_cue: bool = True
    use_ids: bool = True
    retrieval: str = "lsh"            # "lsh" (default, 128x1) | "union" = lsh ∪ key bucket | "key"
    decide_on: str = "exact"          # "exact" | "estimate"
    bands: int = TASK_BANDS
    rows: int = TASK_ROWS
    seed: int = SEED
    force_mode: str | None = None     # None | "sufficient" | "necessary"  (sweep "gate only" / "gate+tau")
    gate: bool = True                 # False = ablation "similarity only": key equality NOT required (eval sweep only)

@dataclass
class Decision:
    action: str                       # "reuse" | "agent"
    answer: dict | None               # deep copy, ready to json.dump to answer.json; None for "agent"
    reason: str                       # see §6 reason codes
    log: dict                         # §6 decision-log row (JSON-serialisable)
    candidates: list[dict]            # §7 feature rows for sweep replay (JSON-serialisable)

class TaskReusePolicy:
    def __init__(self, env_dir: str, params: PolicyParams = PolicyParams()) -> None
    def lookup(self, task: dict | str | os.PathLike) -> Decision
    def record(self, task: dict | str | os.PathLike, answer: dict, *, verified: bool) -> bool
    # read-only attributes:
    kind: str | None                  # "tickets"|"bugs"|"docs"|"citations"|"corpus"|None
    mode: str                         # "necessary" | "sufficient"
    mode_reason: str                  # "instructions" | "no-validation-section" | "history-conflict" | "forced"
    tau_eff: float                    # 0.0 in sufficient mode
    tau_hist: float                   # max J of same-key, different-label history pairs (0.0 if none)
    lexicon: frozenset[str]

def decide(query: dict, cands: list[dict], veto: list[dict], mode: str, tau_eff: float,
           params: PolicyParams) -> tuple[str, str, dict | None]
    """Pure: (action, reason, chosen_candidate_or_None). Used by lookup() and by the eval sweep."""

def validation_key(kind: str, record: dict, ctx: dict) -> tuple | None
def text_for_similarity(kind: str, record: dict) -> str
def cue_lexicon(instructions_text: str) -> frozenset[str]
def cue_signature(text: str, lexicon: frozenset[str]) -> frozenset[str]
def id_tokens(text: str) -> frozenset[str]
def detect_kind(records: list[dict]) -> str | None
def validation_section(instructions_text: str) -> str | None
```
`record` returns True iff the task was added to the index. `verified` is **keyword-only, has no
default**, and the check is `verified is True`, so the string `"yes"` or the integer `1` is a no-op.
`lookup` and `record` both accept either a dict or a path to a task JSON.

Typical runner use (eval code, not policy):
```python
pol = TaskReusePolicy(staged_env_dir)
for task in sorted(tasks, key=lambda t: t["seq"]):
    d = pol.lookup(task)
    answer = d.answer if d.action == "reuse" else run_agent(task)
    ok = run_verify_subprocess(task["tid"], answer)        # verify.py, once, never retried
    pol.record(task, answer, verified=ok)
    log_row({**d.log, "verified": ok})
```

---

## 3. Dataset kinds (the only dataset-specific code: data, no answers, no labels)

### 3.1 Detection
`detect_kind(records)` takes the field-name set `F` of the **first** history record (or, if history is
empty, of the first task passed to `lookup`, using the task column). The first matching row wins:

| kind | history signature (⊆ F) | task signature (⊆ F) |
|---|---|---|
| `tickets` | `resolution_id`, `error_code`, `platform`, `product` | `error_code`, `platform`, `product` |
| `bugs` | `root_cause`, `component`, `exception`, `top_frame`, `version` | `exception`, `top_frame`, `version` |
| `citations` | `verdict`, `citation`, `raw` | `citation`, `raw` |
| `corpus` | `scenario`, `kind`, `answer` | `scenario`, `kind` |
| `docs` | `category`, `title`, `body` | `title`, `body` (and none of the above) |

No match gives `kind=None`. Every lookup then returns AGENT `unknown-kind`, and `record` returns False.

### 3.2 Validation key, text, answer and label per kind

`ctx` holds `venue_aliases` (citations only), built from `db.json`. All normalisers are
re-implemented in `policy.py`, mirroring `common.py`. Policy never imports upstream code.

| kind | `validation_key(record)` (any missing field, or None → **None**) | `text_for_similarity` | `answer_of(history record)` | label-ignore keys |
|---|---|---|---|---|
| tickets | `(norm_text(product), norm_code(error_code), norm_text(platform))` | `subject + "\n" + body` | `{"resolution_id": r["resolution_id"]}` | – |
| bugs | `(str(exception).split(".")[-1].lower(), norm_frame(top_frame), norm_version(version))` | `title + "\n" + body + "\n" + stacktrace` | `{"component": r["component"], "root_cause": r["root_cause"]}` | – |
| docs | `(IDENT.upper(), status_class)`. IDENT = `doc_rules(INSTRUCTIONS)['id_re'].search(title)`; status class per §3.3; None if either is missing | `title + "\n" + body` | `{"category": r["category"], "duplicate_of": r["hid"]}` | `duplicate_of` |
| citations | `(norm_doi(c.get("doi") or ""), norm_text(c["title"]), tuple(norm_author(a) for a in c["authors"]), norm_venue(c["venue"]), str(c["year"]))` with `c = record["citation"]` | `raw` | `copy(r["verdict"])` | – |
| corpus | `(norm_code(scenario), norm_text(kind), norm_code(record.get("target") or ""))` | `subject + "\n" + body` | `copy(r["answer"])` | – |

The answer stored for an **indexed task** (from `record`) is the verified answer **verbatim**, deep-copied.
For docs this is what makes `duplicate_of` correct. A history match gives that record's `hid`. A match
on an earlier task gives that task's own verified `duplicate_of`, which is a history hid or `null`.
`duplicate_of` is never a task id.

Normalisers, which must equal `common.py` on every input:
- `norm_text(s)`: `" ".join(re.findall(r"[a-z0-9]+", str(s).lower()))`
- `norm_code(s)`: `re.sub(r"[^a-z0-9]", "", str(s).lower())`
- `norm_frame(s)`: lowercase and strip, then `.py::` → `.`, then `/` and `::` → `.`, then drop the trailing `:\d+`
- `norm_version(s)`: first `(\d+)\.(\d+)` gives `"a.b"`, otherwise `norm_text(s)`
- `norm_doi(s)`: lowercase and strip, drop the `(https?://)?(dx\.)?doi\.org/` and `doi:\s*` prefixes, then `rstrip(". ")`
- `norm_author(s)`: with a comma, `surname, given`; otherwise the last token is the surname. Returns `(norm_text(surname), norm_text(given)[:1])`
- `norm_venue(v)`: `aliases.get(norm_text(v), norm_text(v))`. Aliases map `norm_text(name)` and each
  `norm_text(abbrev)` to `abbrev[0]` for every venue in `db.json["venues"]`. If `db.json` is missing or
  invalid, aliases is `{}`. The log notes this. It is safe, because it only makes keys stricter.

### 3.3 Docs status class (parsed from the staged INSTRUCTIONS.md "Categories" section at runtime)
`doc_rules(instructions)` reads three kinds of line: `**Family** (`CHG-nnnn`)` opens a family,
``- `category`: ... Status words: a, b.`` adds a category of that family whose stems are the status
words with a final "ed" dropped ("approved" -> "approv"; phrases kept whole; `(none)` gives no stems),
and `Identifier pattern ...: `regex`` gives the identifier regex. The docs key is
`(IDENT upper-cased, status class)`, where the class is the category suffix ("change-approved" ->
"approved") or "none" for a stemless category. It is None unless exactly one category's stems occur
in `norm_text(title + " " + body)` (or none occur and the family has a stemless category) and that
category belongs to the identifier's family. Without parsable rules every docs key is None (abstain).
Revised from a transcribed table (fix log, docs/INTEGRATION.md "Fixes"); keys are identical on the
shipped docs build and 9 variants (1,700 records).

### 3.4 Mode and lexicon (parsed from the staged INSTRUCTIONS.md at runtime)
- `validation_section(text)`: the text from the first line starting with `## Validation` up to the next line
  starting with `## `, or None.
- Mode is set by P7. The `history-conflict` check runs over the history entries:
  `any(a.key == b.key and a.label != b.label)`. The same pass sets
  `tau_hist = max(jaccard(a.S, b.S))` over those pairs, or 0.0 if there are none.
  `tau_eff = max(p.tau_necessary, tau_hist + p.tau_hist_margin)` in necessary mode, and 0.0 in sufficient mode.
- `cue_lexicon(text)`: for each line matching `_BULLET_RE`, remove `_CODE_RE` spans, then
  `norm_text(m.group(1))` for each `_EMPH_RE` match. Empty strings are dropped. Expected on the shipped
  data: tickets 39, bugs 29, all others 0.
- `cue_signature(text, lex)`: `t = " " + norm_text(text) + " "`, then `frozenset(p for p in lex if " "+p+" " in t)`.
- `id_tokens(text)`: `frozenset(norm_code(m) for m in _ID_RE.findall(text))`.

`label(entry) = canon(answer minus label-ignore keys)`. `consensus(entry) = canon(full answer)`.
`canon(v)` works recursively: a dict becomes `tuple(sorted((k.lower(), canon(x)) ...))`, a list becomes
`tuple(sorted(map(canon, v), key=repr))`, a str becomes `norm_code(v)`, a bool stays as it is, an int or
float becomes `float(v)`, and None stays None. Formatting differences that the verifier ignores do not
count as conflicts, while real differences do.

---

## 4. Index

```python
@dataclass
class _Entry:
    id: str          # hid or tid (unique; history first, in file order)
    source: str      # "history" | "task" | "reuse"  (task = agent answer verified, reuse = reused answer verified)
    key: tuple
    S: frozenset[str]          # minhash.shingles(text_for_similarity)
    sig: tuple[int, ...]
    cue: frozenset[str]
    ids: frozenset[str]
    answer: dict               # returned verbatim (deep copy) on reuse
    label: tuple               # canon(answer minus ignore keys)
    consensus: tuple           # canon(answer)
```
- `self._entries: dict[str, _Entry]`, `self._by_key: dict[tuple, list[str]]`, `self._lsh = LSHIndex(p.bands, p.rows)`,
  and `self._mh = MinHasher(NUM_PERM, p.seed)`.
- Build: read `history.jsonl`. Skip blank lines. A malformed JSON line is
  skipped. Records with `key is None` are skipped, and so are
  records with an empty `S` (`lsh.add` returns False). History records lacking an answer field are skipped.
- `record(task, answer, *, verified)`. Returns False with no change when any of these holds:
  `verified is not True`, `kind is None`, `answer` is not a dict, the tid is already indexed, the key is
  None, or `S` is empty. Otherwise it creates the
  `_Entry` (source `"reuse"` if the tid was answered by reuse, else `"task"`), adds it to all three
  structures, and returns True. Exceptions are caught: it returns False.
- **Nothing is ever indexed from a lookup.** Only `record(..., verified=True)` grows the index.

---

## 5. Decision pipeline

```
lookup(task):
  try:
    task = load json if path
    if kind is None                        -> AGENT "unknown-kind"
    q.key = validation_key(kind, task, ctx); if q.key is None -> AGENT "key-unparseable"
    q.text = text_for_similarity(kind, task); q.S = shingles(q.text); if not q.S -> AGENT "empty-text"
    q.sig = mh.signature(q.S); q.cue = cue_signature(q.text, lexicon); q.ids = id_tokens(q.text)
    lsh_ids  = lsh.query(q.sig)                                  # MinHash/LSH retrieval
    bucket   = by_key.get(q.key, [])                             # exact-key bucket (veto evidence)
    retrieved = {"lsh": lsh_ids, "union": lsh_ids ∪ bucket, "key": bucket}[p.retrieval]
    cands = [e for e in retrieved if (e.key == q.key or not p.gate)]
    veto  = bucket if p.gate else cands
    for e in cands ∪ veto: e.J = jaccard(q.S, e.S); e.Jhat = estimate(q.sig, e.sig)
    action, reason, best = decide(q, cands, veto, mode, tau_eff, p)
  except Exception as exc:                 -> AGENT "error:" + type(exc).__name__
  build Decision (answer = deepcopy(best.answer) if reuse), log row (§6), candidates (§7)
  if reuse: self._reused_tids.add(tid)

decide(q, cands, veto, mode, tau_eff, p):
  score = (lambda c: c["Jhat"]) if p.decide_on == "estimate" else (lambda c: c["J"])
  if not cands: return ("agent", "no-candidates", None)
  if mode == "sufficient":
      passing = cands; path = "key"
  else:
      passing = []
      for c in cands:
          if p.use_ids and c["ids"] != q["ids"]: continue
          if p.use_cue and c["cue"] != q["cue"]: continue   # different story (empty == empty only)
          if score(c) >= tau_eff:                                   c["path"] = "tau"
          elif p.use_cue and q["cue"] and c["cue"] == q["cue"] and score(c) >= p.tau_cue:
                                                                    c["path"] = "cue"
          else: continue
          passing.append(c)
      if not passing: return ("agent", "below-threshold", None)
  passing.sort(key=lambda c: (-score(c), c["id"]))
  best = passing[0]
  if len({c["consensus"] for c in passing}) > 1:          return ("agent", "conflicting-answers", None)
  if mode == "sufficient" and any(v["consensus"] != best["consensus"] for v in veto):
                                                           return ("agent", "conflicting-answers", None)
  if mode == "necessary" and p.near_tie_window is not None and any(
        v["consensus"] != best["consensus"] and score(v) >= score(best) - p.near_tie_window for v in veto):
                                                           return ("agent", "near-tie-conflict", None)
  return ("reuse", "reuse:" + (best.get("path") or "key"), best)
```
Notes:
- In necessary mode, consensus covers *passing* candidates, and the window covers the *whole key bucket*.
  In sufficient mode, every key-mate must agree, so docs history twins that share a key abstain.
- `decide` gets plain dicts (§7 rows plus `answer` / `consensus`), so the eval can replay it without the index.
- Ties: sort by `(-score, id)`, so the result is deterministic. Python `hash()` is never used.
- `gate=False` exists only for the "similarity alone" sweep figure. It is never a shipped setting.
- **Abstention is the default.** Every abnormal state returns AGENT with a reason. `lookup` never raises.

### 5.1 Why each guard exists (for the report)
| guard | hard negative it stops |
|---|---|
| validation key (exact, normalised) | platform, code, frame, series, scenario, kind, target, DOI, title, author, venue and year flips; docs same identifier with a different status class |
| `tau_eff = 0.70` (exact J) | tickets cue flips at J 0.50–0.57 (e.g. shipped `H-a3db45`/`H-34d4de` at J 0.528, R-01 vs R-20) |
| cue signature equal and non-empty | paraphrase recall at J 0.2–0.35 without admitting cue flips (the cue differs, so the signature differs) |
| `tau_cue = 0.20` floor | boilerplate-only overlap when the cue phrase is shared by coincidence |
| id tokens equal | a different ticket or host identifier embedded in free text |
| consensus and near-tie window | history twins: two key-mates with different verified answers |
| `tau_hist + 0.10` | held-out builds with stronger twins raise τ automatically, with no labels |

---

## 6. Decision log

### 6.1 Row schema (`Decision.log`, one per `lookup`, JSON-serialisable; the runner appends `verified`). Values below are illustrative.
```json
{"tid": "T-06c521", "seq": 44, "kind": "tickets", "mode": "necessary", "action": "reuse",
 "reason": "reuse:cue", "matched_id": "H-5e45f5", "matched_source": "history",
 "J": 0.312, "Jhat": 0.297, "n_lsh": 37, "n_bucket_missed_by_lsh": 0, "q_cue": ["office network"]}
```
- Only fields a consumer reads are kept (§11): `matched_source`, `J`, `Jhat`, `n_lsh` feed
  `experiments/stream.py` row columns; `matched_id` and `n_bucket_missed_by_lsh` feed `experiments/sweep.py`
  (the latter is the report's "price of LSH" row); `q_cue` lets tests replay `decide()`.
- `matched_*`, `J` and `Jhat` are null when the action is `agent`; the acceptance path is the suffix of `reason`.
- `params_id(params)` (module function, used by the eval) is the first 8 hex digits of
  `blake2b(json.dumps(asdict(params), sort_keys=True))`.

### 6.2 Reason codes (closed set)
`unknown-kind`, `key-unparseable`, `empty-text`, `no-candidates`, `below-threshold`,
`conflicting-answers`, `near-tie-conflict`, `error:<ExceptionName>`, `reuse:key`, `reuse:tau`, `reuse:cue`.

### 6.3 Timing and counters
Removed from the policy (§11): no consumer read `TaskReusePolicy.stats`. Index build, lookup and record
times are measured by the eval around those calls (`experiments/stream.py`).

---

## 7. Sweep hooks (eval only; policy reads no labels)

`Decision.candidates` holds one row per candidate in `cands ∪ veto`:
`{"id", "source", "J", "Jhat", "key_match": bool, "in_lsh": bool, "in_bucket": bool, "cue_eq": bool,
"ids_eq": bool, "consensus": <canon as list>, "answer": {...}}` plus a query row in
`Decision.log` (`q_cue`, `q_ids` count). `eval/sweep.py` caches, per task, `(candidates, query)` and the
verifier outcome of each candidate's answer, then **replays `decide()`** over a grid of
`tau_necessary ∈ {0.0, 0.05, …, 1.0}`, `tau_cue`, `use_cue`, `use_ids`, `near_tie_window ∈ {None, 0.05, 0.10}`,
`decide_on`, `force_mode`, and `gate`. Index-after-verify is replayed in seq order in the eval, not in policy.
A change of `bands`, `rows`, or `seed` requires a fresh `TaskReusePolicy(env_dir, params)`. Index build is
cheap (≤ 400 records × 128 hashes).

---

## 8. Hard rules this module must satisfy
1. It opens only `os.path.join(env_dir, f) for f in ENV_FILES`, plus task paths passed to `lookup` and `record`. It never lists a directory.
2. The strings `hidden`, `MANIFEST`, and `labels.json` never appear in `policy.py`.
3. No hard-coded answers, hids, tids, scenario names, or dataset directory names. The kind table is a transcription of public INSTRUCTIONS text; the docs vocabulary is parsed at runtime.
4. It never calls `verify.py` and never uses verifier output except the boolean passed to `record`.
5. It is deterministic across `PYTHONHASHSEED` values.

---

## 9. Acceptance tests

### 9.1 Unit tests (`tests/test_policy.py`, stdlib `unittest`, offline, < 20 s)
Temporary env dirs are created with `tempfile.TemporaryDirectory(dir=<submission>/.cache/tmp)`, so nothing is written outside `submission/`.
Shipped env dirs are read in place, and only through the policy.

| id | test | expectation |
|---|---|---|
| U1 | normalisers on the INSTRUCTIONS examples | `norm_code("E-1042") == norm_code("e1042") == "e1042"`; `norm_frame("lattice/net/http.py::fetch") == norm_frame("lattice.net.http.fetch") == "lattice.net.http.fetch"`; `norm_version("v3.1.4") == "3.1"`; docs `chg-4412` → `CHG-4412`; venue `NIPS` == `NeurIPS` via shipped `db.json`; `norm_code("FLT1234") == norm_code("FLT-1234")`; `norm_author("Nair, P.") == norm_author("Priya Nair") == ("nair","p")`; `norm_doi("https://doi.org/10.5555/X.") == "10.5555/x"` |
| U2 | **key parity with the generators** | For each of the 10 shipped datasets and 2 dev variants, for every history record and incoming task, `validation_key` equals upstream `SPEC.validation_tuple` (imported read-only with `sys.dont_write_bytecode = True`). Docs: ours is never None on shipped records, and when non-None it equals the upstream key. Our key may only be *stricter* (None), never different. |
| U3 | kind detection | The 10 shipped envs map to tickets, bugs, docs, citations, and corpus×6. A history with fields `{"hid","foo","answerX"}` gives `kind None`, every lookup gives `unknown-kind`, and `record` returns False. |
| U4 | mode detection | tickets and bugs: `necessary`/`instructions`. The other 8: `sufficient`. A synthetic env whose INSTRUCTIONS lacks a Validation section gives `necessary`/`no-validation-section`. A synthetic corpus history with two same-key records that have different answers gives `necessary`/`history-conflict`. |
| U5 | lexicon | Tickets has 39 phrases and includes `office network` and `right after updating`. Bugs has 29, includes `latin 1`, and has no phrase containing `lattice` or equal to `cue`. The other 8 are empty. Synthetic INSTRUCTIONS without `*x*` give an empty lexicon, and a paraphrase at J 0.3 then gives `below-threshold`. |
| U6 | **real hard negatives, label-free** (public history answers only) | For each pair, the env is shipped history minus record B, and the query is B with its answer fields removed and `tid="T-test", seq=0` added. Expected: AGENT, and the answer is never A's. Pairs: tickets `H-a3db45`/`H-34d4de` (J 0.528, R-01 vs R-20), `H-449df6`/`H-f34f2b` (J 0.531), `H-3d382d`/`H-769322` (J 0.495, cue `[]` vs `[clock]`). Docs `CHG-7137`: `H-09657a` (request) vs `H-c4e1e0` (approved) gives `no-candidates` (different key). |
| U7 | **leave-one-out over all history** (generic hard-negative sweep, label-free) | For every shipped dataset and every history record r: build the policy on history minus r, look up r as a task. If the action is reuse, then `label(answer) == label(answer_of(r))`, or for docs the category is equal. The count of violations must be 0 on all 10 datasets. Log the reuse count for information. |
| U8 | positives | An exact copy of a history record as a task gives REUSE with `reuse:tau` (J = 1.0) in tickets and `reuse:key` in hosts, with the answer equal to `answer_of(record)`. In a tickets paraphrase fixture, the body is rewritten (names, order, wording) but keeps the cue phrase and key, with J in [0.2, 0.7); it gives `reuse:cue`. The same fixture with the cue phrase replaced by a different lexicon phrase gives `below-threshold`. |
| U9 | docs answer adaptation | A history match returns `{"category": ..., "duplicate_of": <hid>}`. A match on an earlier recorded task returns that task's verified answer verbatim (including `duplicate_of: null`). Two history records with the same key and different hids give `conflicting-answers`. A title with no identifier gives `key-unparseable`. A body with two status classes, or a class outside its family, gives `key-unparseable`. |
| U10 | consensus and near-tie | Synthetic tickets bucket: a passes via cue at J 0.30 and b (different answer, different cue) has J 0.25, giving `near-tie-conflict`. With `near_tie_window=None` the result is REUSE a. Two passing candidates with different answers give `conflicting-answers`. |
| U11 | index-after-verify | Task B is a copy of task A, both new. `lookup(B)` before `record(A)` gives AGENT. `record(A, ans, verified=False)` and `verified="yes"` return False. `record(A, ans)` without the keyword raises TypeError. After `record(A, ans, verified=True)`, `lookup(B)` gives REUSE with `matched_source == "task"`. Recording A twice returns False the second time. A verified reused answer is indexed. |
| U12 | empty and short | A body and subject of only punctuation gives `empty-text`. `lookup` on a malformed dict (missing field) gives `key-unparseable`. A monkeypatched `jaccard` that raises gives `error:RuntimeError` and does not raise. |
| U13 | **no hidden access (runtime)** | Patch `builtins.open`, `io.open`, `os.listdir`, `os.scandir`, and `os.walk` to record paths. Build policies for all 10 shipped envs and run `lookup` and `record` over all their incoming tasks. No recorded path contains `hidden`, `os.listdir`, `os.scandir`, and `os.walk` are never called, and the opened basenames ⊆ `ENV_FILES` ∪ the task files passed. |
| U14 | **no hidden access (static)** | `policy.py` source contains none of `hidden`, `MANIFEST`, `labels.json`, `verify`, `subprocess`, or any dataset name used as a path. |
| U15 | determinism | Two subprocesses with `PYTHONHASHSEED=1` and `=2` print the decision `(tid, action, reason, matched_id)` list for the tickets stream, and the two lists are equal. |
| U16 | `decide()` purity | Feeding `Decision.candidates` back into `decide` with the same params reproduces `(action, reason, matched_id)` for every shipped tickets task. |
| U17 | Validation-section cross-check | For each kind, the field words of the key appear in that kind's Validation section: tickets `product, error_code, platform`; bugs `exception, top_frame, version`; docs `identifier, status class`; citations `DOI, title, author, venue, year`; corpus `scenario, kind, target`. |

### 9.2 Acceptance runs (eval, offline, real `verify.py`; stand-in agent as in r2_evaluation D4)
| id | run | pass criterion |
|---|---|---|
| A1 | Shipped data, all 10 datasets, default params, seq-ordered stream with index-after-verify | **0 false reuses** (a reused answer fails verify). Recall vs oracle-reusable ≥ tickets 0.72, bugs 0.90, docs 0.95, citations 0.93, each corpus 0.90 |
| A2 | Validation seeds 2001–2010 (main 8 + citations, threads), generated into `submission/.cache/variants/` | 0 false reuses, **including the cue path**. If any false reuse comes from `reuse:cue`, set the default `use_cue=False`, rerun, and record it in the report (P4) |
| A3 | Test seeds 9001–9005 after freezing the code hash | 0 false reuses. Report recall and the max wrong J vs `tau_eff` |
| A4 | Ablations (via §7 replay): window off, cue off, ids off, `decide_on="estimate"` over seeds 0–4, retrieval `union`/`key`, `gate=False` τ sweep | Numbers reported. Defaults changed only by the §11 rule (0 false on every build, higher recall) |
| A5 | Overhead | Index build for 400 history records < 0.5 s. Median `policy_ms` < 5 ms. Both reported in the MinHash-overhead column |

---

## 10. Definition of done
- `policy.py` ≤ 400 code lines (test_rules), with a module docstring that states the pipeline in 6 lines and cites the
  MMDS candidate-then-verify step. Every public name has a one-line docstring.
- U1–U17 pass. A1 passes. `python3 -m unittest discover -s tests` is green from `submission/`.
- No edits outside `submission/`. No upstream imports in `policy.py`.

---

## 11. Default changes and readability refactor (policy-polish)

### 11.1 Adoption rule and evidence
A candidate default was adopted only if it gave **0 false reuses on every build** and higher recall.
Each build ran the real offline-task C1 stream (SIMULATED oracle stand-in, `standin_p=1.0`, MinHash seed
580, index-after-verify with real `verify.py` verdicts through `experiments.grading.VerdictCache`) under
four cells: the old default (`retrieval="lsh"`, `near_tie_window=0.10`), each change alone, and both.
Builds: 10 shipped + 201 dev (`--variants dev`: every `.cache/variants/<name>-s<N>` outside the val/test
seeds plus the `big*/`, `crit*/`, `s*/` groups) + 100 val (seeds 2001–2010) = **311 builds, 1,244 streams,
0 false reuses in every stream**. Recall = correct reuses / MANIFEST `duplicates`.

Totals over all 311 builds (correct reuses, recall); false reuses are 0 in every cell:

| dataset | builds | old default | `union` | `near_tie_window=None` | both (new default) |
|---|---|---|---|---|---|
| tickets | 52 | 1399, 0.829 | 1399, 0.829 | 1449, 0.858 | **1449, 0.858** |
| bugs | 52 | 1486, 0.967 | 1486, 0.967 | 1490, 0.970 | **1490, 0.970** |
| docs | 28 | 672, 1.000 | 672, 1.000 | 672, 1.000 | **672, 1.000** |
| citations | 28 | 768, 0.980 | 784, 1.000 | 768, 0.980 | **784, 1.000** |
| hosts | 26 | 405, 0.974 | 416, 1.000 | 405, 0.974 | **416, 1.000** |
| code | 25 | 391, 0.978 | 400, 1.000 | 391, 0.978 | **400, 1.000** |
| revisions | 25 | 385, 0.963 | 400, 1.000 | 385, 0.963 | **400, 1.000** |
| logs | 25 | 383, 0.958 | 400, 1.000 | 383, 0.958 | **400, 1.000** |
| configs | 25 | 390, 0.975 | 400, 1.000 | 390, 0.975 | **400, 1.000** |
| threads | 25 | 388, 0.970 | 400, 1.000 | 388, 0.970 | **400, 1.000** |

Per split, old default → new default (reuses / false / recall):

| split | tickets | bugs | citations | each corpus dataset (6) | docs |
|---|---|---|---|---|---|
| shipped (10 builds) | 24/0/0.857 → 26/0/0.929 | 22/0/0.917 → 22/0/0.917 | 28/0/1.000 → 28/0/1.000 | 15–16 → 16/0/1.000 | 24/0/1.000 (same) |
| dev (201 builds) | 1148/0/0.832 → 1189/0/0.862 | 1234/0/0.970 → 1235/0/0.971 | 468/0/0.983 → 476/0/1.000 | 0.960–0.987 → 1.000, 0 false | 408/0/1.000 (same) |
| val (100 builds) | 227/0/0.811 → 234/0/0.836 | 230/0/0.958 → 233/0/0.971 | 272/0/0.971 → 280/0/1.000 | 0.944–0.981 → 1.000, 0 false | 240/0/1.000 (same) |

No build has fewer correct reuses under the new default than under the old one. Both changes are adopted.
- `retrieval="union"`: the exact-key bucket is added to the LSH shortlist, so a key-mate that LSH 64×2 misses
  (the "price of LSH", `n_bucket_missed_by_lsh`) can still be accepted. It only changes the sufficient-mode
  datasets (tickets and bugs are unaffected) and moves them to recall 1.000 on every split. MinHash/LSH still
  supplies every similarity-based candidate; the bucket is an exact-key index lookup, the same structure
  that already supplied the vetoes.
- `near_tie_window=None`: only affects tickets and bugs. The P3 guard is replaced by the remaining necessary-mode
  checks (cue equality, id-token equality, `tau_eff` with the history-twin margin, passing consensus), which
  held 0 false reuses on all 104 tickets/bugs builds without it. The window stays available as an ablation
  (`PolicyParams(near_tie_window=0.10)`).
- Note for the eval owners: `experiments/sweep.py` `cells()` still lists `("window", None)` and
  `("retrieval", "union")` as ablations; with the new defaults those duplicate the default cell, and the old
  settings (`near_tie_window=0.10`, `retrieval="lsh"`) are the meaningful ablations.

### 11.2 Behaviour-preserving refactor
`policy.py` was reorganised top-down: defaults, public API (`PolicyParams`, `Decision`,
`TaskReusePolicy.lookup/record`, `decide`, `params_id`), then `DATASET_RULES` (one table, each entry
transcribing that dataset's INSTRUCTIONS Validation section, replacing `_KINDS`, `_KEY_FNS`,
`_ANSWER_FIELDS`, `_WHOLE_ANSWER`, `_KEY_FIELDS`, `_LABEL_IGNORE`), then INSTRUCTIONS parsing and text
helpers. The decision log keeps only consumed fields (§6.1), `stats` and the internal timers were removed
(§6.3), and `_Entry`/candidate rows dropped the unused `seq`. Size: 547 → about 495 physical lines;
399 → 336 code lines by `tests/test_rules.py`'s counter.

Proof, run before the defaults changed: the C1 stream (same verdict cache, index-after-verify) was replayed
with the old and the refactored module on the 10 shipped builds and all 100 val builds, under 12 parameter
cells (default, `retrieval` union/key, window None, `gate=False`, `decide_on="estimate"`, `use_cue=False`,
`use_ids=False`, `force_mode` sufficient/necessary, LSH 16×8). Recorded per task:
`(tid, reused, reason, matched_id, passed)`. Result: 1,320 streams, 66,000 decisions, **0 differences**
(old default on these 110 builds: 2,084 reuses, 0 false). After the change of defaults, the shipped builds
give 196 reuses and 0 false (was 190), the same as the `both` cell above.
