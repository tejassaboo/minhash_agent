# Spec: `minhash.py` (MinHash + LSH core)

Owner: spec writer "minhash". Inputs: council R1/R2 (`docs/council/r{1,2}_*.md`), `minhash_project.md`,
the handout README, and the generator helper `datasets/common.py` (read only).
Target file: `submission/minhash.py`. Tests: `submission/tests/test_minhash.py`.
Budget: **≤ 120 LOC** of code (docstrings and comments not counted), stdlib only, no dataset knowledge.

---

## 0. Resolutions of the remaining council disagreements

| # | Question | Resolution | One-line rationale |
|---|---|---|---|
| R1 | Decide reuse on Ĵ or on exact J? | `minhash.py` gives both `estimate()` and exact `jaccard()`. Callers **decide on exact J** over the shortlist and **log Ĵ**. | Every member agreed in R2. Exact J on 1 to 6 candidates costs microseconds and removes binomial false-reuse risk (P(Ĵ≥0.65 \| J=0.566) ≈ 2.7 %). |
| R2 | Task-index banding: 32×4, 64×2 or 128×1? | **Task: 128 bands × 1 row (was 64×2). Content: 32 × 4.** `(bands, rows)` are constructor args and are logged. | Once the per-tier τ drops toward 0, 32×4 loses ~20 % of safe reuses before the gate. 64×2 loses ~3 % (algorithms E1, evaluation D1). 128×1 finds a pair with probability 1 − (1 − J)^128, ≈ 1 at the J ≈ 0.07–0.1 of paraphrased duplicates, so LSH alone retrieves every key-mate the exact-key bucket would. Content files on the same path have J ≥ 0.7 and a missed candidate is safe. |
| R3 | Task retrieval: LSH only, or LSH ∪ exact-key bucket? | Policy owns this; it is **out of scope for minhash.py**, which stays key-agnostic. Shipped: **LSH (128×1) only**; the key bucket is used only for vetoes. The key bucket becomes an eval-only "upper bound" arm, and every row logs `via`. | The handout requires retrieval "using your MinHash-based search method" (README l.78). The union adds ≤ 3 recall points, and safety comes from the gate and exact J, not from retrieval. |
| R4 | Content shingles: masked or raw numbers? | `shingles(..., mask_numbers=False)` is the default. Content passes **`mask_numbers=True`** (the content owner's final R2 position). The task layer always uses raw. | Measured savings are the same either way (content R2 table), because the exact diff decides. Masked matches the generator's definition of content J (`common.content_shingles`). Raw digits matter for task identity (E-1042 ≠ E-1043). |
| R5 | Separate τ_content? | **None.** Ĵ only ranks content candidates (top-3). | The exact diff + round-trip + savings floor already decide. A threshold of 0.50 would have rejected 259 of 894 profitable pairs (algorithms E2). |
| R6 | Text with fewer than 3 tokens | **The whole token sequence is one shingle** (`" ".join(toks)`). Empty token list → empty set. | Short texts (codes, titles) stay comparable instead of all collapsing to ∅. `common.shingles` returns ∅ here, so the agreement test only uses texts with ≥ 3 tokens. |
| R7 | Empty sets | `jaccard(∅, ·) = 0.0`, `estimate(empty_sig, ·) = 0.0`, and `LSHIndex.add` **refuses** empty signatures (returns `False`). `query(empty)` returns `[]`. | Two empty records must never "match". `common.jaccard(∅,∅) = 1.0` is a known trap (critic §1.7). |
| R8 | Seed | `SEED = 580` everywhere. It is overridable only through the `MinHasher(seed=...)` argument, which the eval uses for its seed sweep 0–4. | One constant. Deterministic across processes. |
| R9 | df / stop-shingle filtering | **Not in minhash.py.** An optional `drop: set[str]` filter can be applied by the caller (`S - drop`) in an ablation. | Demoted to an ablation in R2. It keeps the core minimal and generic. |
| R10 | Serialization / persistence | **None.** Indexes are rebuilt in memory each run (≈ 0.3 s for 140 records). Signatures are `tuple[int]`, so they are JSON-safe if a caller ever logs them. No pickle. | Simplicity. Nothing in the pipeline needs a saved index, and a rebuild guarantees the index matches the code. |
| R11 | Signature cache for repeated content | This belongs to **content.py** (dict keyed by blake2b of the output text), not minhash.py. | It keeps the core stateless apart from its hash coefficients. |
| R12 | "candidates" API | `LSHIndex.query(sig)` **is** the candidate retrieval. There is no separate all-pairs `candidates()` method. Eval computes S-curve rates with `query`. | Smallest surface that serves both callers. |
| R13 | Duplicate key in `add` | Raises `ValueError`. | Task ids and output ordinals are unique, so a repeated key signals a caller bug. Failing loudly beats a silently duplicated bucket entry. |

---

## 1. Constants (module level, exact values)

```python
SHINGLE_K  = 3
NUM_PERM   = 128
SEED       = 580
MERSENNE_P = (1 << 61) - 1          # 2305843009213693951
TASK_BANDS, TASK_ROWS       = 128, 1 # threshold 1/128 ≈ 0.008
CONTENT_BANDS, CONTENT_ROWS = 32, 4  # threshold (1/32)^(1/4) ≈ 0.42
_TOKEN_RE  = re.compile(r"[a-z0-9]+")
_DIGITS_RE = re.compile(r"\d+")
_HEXISH_RE = re.compile(r"^[0-9a-f]+$")
```
Imports allowed: `re`, `random`, `hashlib`. Nothing else.

---

## 2. Public interface (exact signatures)

```python
def tokens(text: str, mask_numbers: bool = False) -> list[str]
def shingles(text: str, k: int = SHINGLE_K, mask_numbers: bool = False) -> set[str]
def jaccard(a: set, b: set) -> float
def estimate(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float
def s_curve(j: float, bands: int, rows: int) -> float

class MinHasher:
    def __init__(self, num_perm: int = NUM_PERM, seed: int = SEED) -> None
    num_perm: int                      # read-only by convention
    def signature(self, shingle_set: set[str]) -> tuple[int, ...]
    def text_signature(self, text: str, mask_numbers: bool = False) -> tuple[int, ...]
        # == self.signature(shingles(text, mask_numbers=mask_numbers))

class LSHIndex:
    def __init__(self, bands: int, rows: int) -> None
    def add(self, key, sig: tuple[int, ...]) -> bool   # False if sig is empty-sentinel (not stored)
    def query(self, sig: tuple[int, ...]) -> list      # sorted list of keys sharing ≥1 band bucket
    def get(self, key) -> tuple[int, ...]               # stored signature; KeyError if absent
    def __len__(self) -> int                            # number of stored keys
    def __contains__(self, key) -> bool
```
`bands` and `rows` have **no defaults** on `LSHIndex`. Callers pass `TASK_BANDS, TASK_ROWS` or `CONTENT_BANDS, CONTENT_ROWS`, so the choice is visible where it is made.

Keys: any hashable value. Inside one index they must be mutually orderable (all `str` or all `int`), because `query` sorts them. In practice policy uses task id strings and content uses int output ordinals.

---

## 3. Algorithms

### 3.1 Normalization and tokens
```
tokens(text, mask_numbers):
    toks = _TOKEN_RE.findall(str(text).lower())        # identical to common.tokens
    if mask_numbers:
        toks = ["0" if _HEXISH_RE.match(t) and any(c.isdigit() for c in t)
                else _DIGITS_RE.sub("0", t) for t in toks]   # identical to common.content_tokens
    return toks
```
`None` raises (`str(None)` gives "none", which is acceptable but callers should not pass it). Non-ASCII letters are dropped, the same as the generator.

### 3.2 Shingles
```
shingles(text, k=3, mask_numbers=False):
    toks = tokens(text, mask_numbers)
    if not toks: return set()
    if len(toks) < k: return {" ".join(toks)}
    return {" ".join(toks[i:i+k]) for i in range(len(toks) - k + 1)}
```
`k < 1` raises `ValueError`.

### 3.3 Exact Jaccard
```
jaccard(a, b): return 0.0 if not a or not b else len(a & b) / len(a | b)
```

### 3.4 Hash family
Base hash (deterministic and process-independent; **never** the builtin `hash()`):
```
_base(s) = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
```
Coefficients: `rng = random.Random(seed)`, then for `i in range(num_perm)`: `a_i = rng.randrange(1, P)`, `b_i = rng.randrange(0, P)` (draw a, then b, in that order). They are stored as `self._ab: tuple[tuple[int,int], ...]`.
Permutation i: `h_i(x) = (a_i * x + b_i) % P`, where `P = MERSENNE_P`. This is the universal family from MMDS §3.3.5. Every output is in `[0, P)`.

`num_perm < 1` raises `ValueError`.

### 3.5 Signature
```
signature(S):
    if not S: return (P,) * num_perm               # EMPTY sentinel: P is never a real hash value
    xs = [_base(s) for s in S]                       # S is a set, so shingles are already unique
    return tuple(min((a * x + b) % P for x in xs) for a, b in self._ab)
```
Cost is O(|S|·k) multiplications. About 2 to 4 ms for 70 to 150 shingles and about 10 ms for 600 (measured in R1 and R2).

### 3.6 Estimate
```
estimate(sa, sb):
    if len(sa) != len(sb): raise ValueError
    if sa[0] == P or sb[0] == P: return 0.0         # either side empty
    return sum(x == y for x, y in zip(sa, sb)) / len(sa)
```
(`sig[0] == P` exactly means "empty", because a real minimum is always < P.)
Theory: E[Ĵ] = J and sd = sqrt(J(1−J)/k), which is at most 0.044 at k = 128.

### 3.7 LSH banding
```
__init__(bands, rows):
    if bands < 1 or rows < 1: raise ValueError
    self.bands, self.rows = bands, rows
    self._tables = [dict() for _ in range(bands)]    # band i: tuple(sig slice) -> list[key]
    self._sigs = {}                                  # key -> sig

add(key, sig):
    _check_len(sig)                                  # len(sig) != bands*rows -> ValueError
    if key in self._sigs: raise ValueError("duplicate key")
    if sig[0] == P: return False                     # empty text: never indexed
    self._sigs[key] = sig
    for i in range(bands):
        self._tables[i].setdefault(tuple(sig[i*rows:(i+1)*rows]), []).append(key)
    return True

query(sig):
    _check_len(sig)
    if sig[0] == P: return []
    hits = set()
    for i in range(bands):
        hits.update(self._tables[i].get(tuple(sig[i*rows:(i+1)*rows]), ()))
    return sorted(hits)
```
The band index is implicit in the table position, so band slices from different bands never collide. `query` does not exclude the querying item. Callers query **before** they add.

Candidate probability: `s_curve(j, b, r) = 1 - (1 - j**r)**b`. `j` is clamped to [0, 1].

| b×r | threshold | P(J=.1) | P(.2) | P(.3) | P(.5) | P(.7) |
|---|---|---|---|---|---|---|
| 128×1 (task) | 0.008 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 64×2 (old task) | 0.125 | 0.47 | 0.93 | 0.998 | 1.000 | 1.000 |
| 32×4 (content) | 0.42 | 0.003 | 0.05 | 0.23 | 0.87 | 0.9998 |

### 3.8 Complexity
- `shingles`: O(n) in the number of tokens.
- `signature`: O(|S|·k), with k = 128.
- `add` / `query`: O(b·r) hashing, plus the number of hits. `query` also sorts its hits, O(h log h).
- Memory: one signature per key (128 ints) plus b bucket entries per key.
- Brute-force comparison: a pairwise `estimate` costs O(N·k) per query, while LSH costs O(b·r + hits). The eval reports both at N = 140, 400 and 960.

### 3.9 Errors and fallbacks (summary)
| Condition | Behavior |
|---|---|
| empty or punctuation-only text | `shingles → set()`, `signature → sentinel`, `estimate → 0.0`, `add → False`, `query → []` |
| 1 or 2 tokens | one shingle: the joined tokens |
| signature length ≠ b·r, or two signatures of unequal length | `ValueError` |
| duplicate key in `add` | `ValueError` |
| invalid k / num_perm / bands / rows (< 1) | `ValueError` |
| `get` on an unknown key | `KeyError` |
No function prints, logs, reads files, or touches the network. Timing is measured by the callers.

---

## 4. Usage contract for callers (informative)
- **policy.py**: `mh = MinHasher()` and `idx = LSHIndex(TASK_BANDS, TASK_ROWS)`. For each task:
  `S = shingles(text)`, `sig = mh.signature(S)`, `cands = idx.query(sig)`. Score each candidate by exact `jaccard(S, S_c)` (policy keeps the shingle sets) and log `estimate(sig, idx.get(c))`. After the verifier passes, `idx.add(task_id, sig)`.
- **content.py**: one `MinHasher()` and one `LSHIndex(CONTENT_BANDS, CONTENT_ROWS)` per trajectory. `sig = mh.text_signature(out, mask_numbers=True)`, top-3 of `query` ranked by `estimate`, and the exact diff decides.
- **eval**: `MinHasher(seed=s)` for s in 0..4, `s_curve` for the plots, `jaccard` vs `estimate` for the scatter plot.

---

## 5. Acceptance tests (`tests/test_minhash.py`, stdlib `unittest`)

Synthetic sets are built directly as sets of strings, so no shingling is involved. A planted pair with J = m/n is
`A = {f"u{t}-{i}" for i in range(m + d)}` and `B = shared ∪ B-only`, with `|A∩B| = m` and `|A∪B| = n`.
Each trial uses a fresh trial tag `t`, so the hash inputs are new. All tests are deterministic, because the seeds are fixed.
**Do not tune SEED to make a test pass.** If a statistical test fails at SEED = 580, report it.

| ID | Test | Pass condition |
|---|---|---|
| T1 | tokens parity | `tokens("E-1042: DB locked!") == ["e","1042","db","locked"]`. With mask: `tokens("req 7f3a9 at 12:30 deadbeef", True) == ["req","0","at","0","0","deadbeef"]` (`deadbeef` has no digit, so it is kept) |
| T2 | shingles basics | `"a b c d"` gives `{"a b c","b c d"}`. A repeated phrase gives a set without duplicates. Punctuation and case are ignored |
| T3 | short and empty text | `""` and `"!!!"` give `set()`. `"hi"` gives `{"hi"}`. `"hi there"` gives `{"hi there"}`. Exactly 3 tokens gives 1 shingle |
| T4 | exact jaccard | `jaccard({1,2},{2,3}) == 1/3`. `jaccard(set(),set()) == 0.0`. `jaccard(s,s) == 1.0` |
| T5 | determinism (in process) | Two `MinHasher()` instances give equal signatures for the same set. `MinHasher(seed=1)` gives a different signature |
| T6 | determinism (cross process) | A subprocess run (`sys.executable -c ...`) with `PYTHONHASHSEED=1` and with `=2` prints the signature of a fixed text, and both outputs equal the in-process signature |
| T7 | signature shape | Length 128, all values in `[0, P)` for a non-empty set. The empty set gives `(P,)*128` |
| T8 | identity and disjoint | `estimate(s,s) == 1.0`. For disjoint 500-element sets, `estimate ≤ 0.05` |
| T9 | empty never matches | `estimate(empty, empty) == 0.0` and `estimate(empty, x) == 0.0` |
| T10 | per-pair accuracy | For J ∈ {0.1, 0.2, 0.5, 0.8, 0.9}, 50 pairs each with `n = 200`: every pair satisfies `|Ĵ − J| ≤ 4·sqrt(J(1−J)/128) + 1/128` |
| T11 | unbiased, right variance | For J ∈ {0.2, 0.5, 0.8}, 200 pairs each: `|mean(Ĵ) − J| < 0.015`, and the sample sd is within ±25 % of `sqrt(J(1−J)/128)` |
| T12 | agreement with generator | Skipped if the upstream path is missing. Set `sys.dont_write_bytecode = True` **before** importing `common` from `../Assignment2_COMP_580/assignment2/datasets` (env var `A2_DATASETS` overrides the path). Over the first 25 `subject+" "+body` texts from `tickets/env/history.jsonl` (all with ≥ 3 tokens), every adjacent pair satisfies `jaccard(shingles(a),shingles(b)) == common.jaccard_3shingles(a,b)` and `shingles(x) == common.shingles(x)`. Masked: `shingles(x, mask_numbers=True) == common.content_shingles(x)`. The test reads **env/ only, never hidden/**, and must leave no `__pycache__` upstream |
| T13 | LSH S-curve | For `(b,r)` ∈ {(64,2), (32,4)} and J ∈ {0.2, 0.4, 0.6, 0.8}, use 500 planted pairs per cell (n = 100). For each pair, a fresh index adds A under key 0 and then queries B. The empirical hit rate is within ±0.07 of `s_curve(J,b,r)` (≈ 3σ of a binomial rate over 500 pairs) |
| T14 | LSH basics | A pair with J = 1 is always returned. `query` returns a sorted list. `len()` and `in` work. `get` returns the stored signature |
| T15 | LSH errors | Wrong signature length raises `ValueError`. A duplicate key raises `ValueError`. `add(k, empty_sig)` returns `False`, `k not in idx`, and `query(empty_sig) == []` |
| T16 | constructor errors | `MinHasher(num_perm=0)`, `LSHIndex(0,2)` and `shingles("a b", k=0)` raise `ValueError` |
| T17 | s_curve values | `s_curve(0,·,·) == 0` and `s_curve(1,·,·) == 1`. `abs(s_curve(0.7,32,4) - 0.99985) < 1e-4` and `abs(s_curve(0.2,64,2) - 0.92666) < 1e-4` |
| T18 | speed smoke test | A 150-shingle signature takes < 20 ms, as the median of 5 runs. This is a loose bound that guards against accidental O(n²) code |

The tests must run in under 10 s in total (`python3 -m unittest discover -s tests`).

## 6. Definition of done
- All of T1–T18 pass, with T12 run when upstream is present.
- `minhash.py` ≤ 120 LOC. It imports only `re`, `random` and `hashlib`, and contains no dataset names and no file I/O.
- `grep -n "hash(" minhash.py` shows no builtin `hash` call.
- Every public function and class has a one-line docstring. The module docstring states the shingle, hash and banding choices and cites Broder 1997 and MMDS ch. 3.
