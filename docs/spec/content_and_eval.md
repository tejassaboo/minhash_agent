# Spec: `content.py` (content-level reuse) and `experiments/` (evaluation runner)

Spec writer: `content_and_eval`. Inputs: council rounds 1–2 (`docs/council/r{1,2}_*.md`),
`minhash_project.md`, the handout README, and the Spartacus source (`harness.py`, `loop.py`,
`context.py`, `tools.py`, `provider.py`, `security.py`). This document is normative. Where it
disagrees with a council doc, this document wins. Where it names a `minhash.py` or `policy.py`
symbol, the minhash/policy spec owns that name, and call sites here adapt to it (see §0.3).

All paths are relative to `submission/` unless absolute.
`UPSTREAM = ../Assignment2_COMP_580/assignment2/datasets`
`SPARTACUS = ../Spartacus`

---

## 0. Decisions

### 0.1 How the remaining disagreements were resolved

| # | Question | Resolution | Rationale (one line) |
|---|---|---|---|
| R1 | Content retrieval shingles: masked (content R2, critic) or raw (evaluation D7, algorithms R2) | **Raw** (`mask_numbers=False`). Masked is a replay ablation flag. | The exact diff decides either way. Raw gives the same savings (≤0.2 pt) but skips doomed diff attempts on logs, which keeps overhead down. |
| R2 | Savings floor: 25 % (critic R2) or 30 % (content R2) | **saved ≥ max(200 chars, 0.30 · len(original)), and original ≥ 400 chars** | It is the safer of the two. It costs about 1.4 pt, on threads only. |
| R3 | Removed lines on every change (critic R1) or only on net deletions (content) | **Net deletions only** (equal-length runs are written as 1:1 `N<TAB>text` replacements; only surplus reference lines appear as `-N`). The `show_removed="all"` ablation was removed. | Reconstruction is exact in both modes. The old text of a 1:1 replacement is the matching line of the reference. `"all"` costs 12–20 pt on hosts and revisions. |
| R4 | Liveness: "last K=20 results" (critic R1), `bind(messages)` (critic R2), or `attach` with post-compaction re-expansion (content R2) | **`attach(harness)`**: bind `harness.messages` and wrap the instance's `_before_turn`. Without it, the layer runs **unbound** and logs `unbound=True`. | This is the only exact rule, and it covers compaction that runs after the tool returns, without editing Spartacus. |
| R5 | References to a file that was written after it was read | **Excluded** for paths written through `write_file`/`edit_file`. Writes made through bash are not tracked (documented). | A model could otherwise read "earlier output of read_file Y" as Y's current contents. The diff would be exact in either case. |
| R6 | Separate content threshold τ_content | **None.** LSH (32×4) shortlists, Ĵ ranks the top 3, and the exact diff plus the floor decide. | It adds a knob that changes nothing measured (≤0.1 pt). |
| R7 | Rule-based offline solver (content R1, evaluation A10) | **Dropped.** The stub instead rebuilds every `[reuse]` result from the transcript and compares it byte for byte with the uncompressed tool output. | Byte-identical reconstruction implies that any solver gives identical answers, so the solver would only add lines of code. |
| R8 | Offline stand-in for non-reused tasks: verifier-search (eval R1), oracle labels (eval R2), or none (critic R2) | **`OracleStandIn`**, labelled SIMULATED, in one eval function (`experiments/offline.py: simulated_answer`). It reads `hidden/labels.json` and corrupts answers with probability 1−p. Also a `--standin none` arm that reads no hidden data at all. | Using the verifier as a search oracle is the worse practice. A clearly marked simulation of "a correct agent" is transparent. The policy, content layer and live path never touch it, and tests enforce that. |
| R9 | Main 8 datasets: evaluation R2 (with configs, without citations) or evaluation R1 + critic R2 + content R2 (with citations, without configs) | **tickets, bugs, docs, citations, hosts, code, revisions, logs.** Configs and threads are the held-out pair. They run in every offline mode as an "all 10" appendix. | Three of four positions agree. The split stays 4 record + 4 corpus. Configs still appears in the appendix tables. |
| R10 | Answer-line retention metric from `hidden/content.json` | **Dropped.** It is replaced by the critical-token audit on the original output (§1.9). | It needs no hidden file. Exact reconstruction already guarantees retention. |
| R11 | Number and name of eval modules | **One package, `experiments/`, with 5 modules**: `__main__`, `run`, `offline`, `sweep`, `report`. Budget ≤ 1,100 LOC. | The name `eval` shadows a builtin. Eleven modules would read as bloat. |
| R12 | Entry point | `python3 -B -m experiments <cmd>`, run from `submission/`. There is no second top-level script. | One documented command surface. |
| R13 | Plots | **Stdlib SVG** inside `experiments/report.py`. | numpy and matplotlib are not installed (checked). |
| R14 | Parallelism | `--workers N` maps **streams** (config × dataset × variant) to a `ProcessPoolExecutor`. Order inside a stream is strict. Live default is `--workers 1`. | Monkeypatching `spartacus.provider.complete` is per process, so processes isolate the meters. |
| R15 | Chain depth | `MAX_DEPTH = 1`: every diff/contain fold references an output the model received in full; `EXACT_SLACK = 1` lets an exact repeat name an earlier fold ("identical to #k"). | Was 3. Diff-of-diff chains need two hops to read; an exact pointer to a message the model holds does not, and without it re-reads of folded files lost their exact folds (live revisions run). |
| R16 | Quote-aware reference (threads) | Not shipped: the `quote_aware` option was removed (no reported run used it). | — |
| R17 | Content verdicts in sweeps | Sweeps call the real `verify.py` subprocess through a **verdict cache** keyed by `(dataset_dir, tid, sha1(canonical answer))`. | It reuses the real policy code rather than re-implementing the decision rule, and costs seconds. |

### 0.2 Global constants

```python
# content.py
WRAPPED = ("read_file", "grep", "bash", "list_files")   # outputs may be folded
OBSERVED = ("write_file", "edit_file")                   # pass-through; record written paths
MIN_CHARS = 400            # outputs shorter than this always pass through
MIN_SAVED_CHARS = 200      # absolute part of the savings floor
MIN_SAVING_FRAC = 0.30     # relative part: sent <= 0.70 * original
MAX_DEPTH = 1              # a diff/contain fold never references a fold
EXACT_SLACK = 1            # an exact repeat may also name an earlier fold (depth 2)
TOP_K = 3                  # LSH candidates diffed per output
BANDS, ROWS = 32, 4        # content LSH (S-curve threshold ~0.42)
LABEL_MAX = 120            # chars of a tool label shown in a header
KEY_BANDS, KEY_ROWS = 128, 1   # containment LSH over line-key sets (permissive)
KEY_MIN = 16               # line keys shorter than this are never folded or indexed
GREP_WIDTH = 200           # Spartacus grep prints line.strip()[:200]
```

```python
# experiments/run.py
MODEL = "gemini-3.5-flash-lite"
TASK_PROMPT = ("Follow INSTRUCTIONS.md to handle the request in task.json "
               "and write answer.json.")
MAX_TURNS = 40
BUDGET_TOKENS = 600_000
CHARS_PER_TOKEN = 4        # same as spartacus.context.CHARS_PER_TOKEN
MAIN8 = ("tickets", "bugs", "docs", "citations", "hosts", "code", "revisions", "logs")
HELDOUT2 = ("configs", "threads")
ALL10 = MAIN8 + HELDOUT2
CORPUS = ("hosts", "configs", "code", "threads", "revisions", "logs")
CONFIGS = {"C0": (False, False), "C1": (True, False),    # (task_reuse, content_reuse)
           "C2": (False, True),  "C3": (True, True)}
SIM_REQUEST_S = 2.0        # projected seconds per model request (offline projection only)
```

### 0.3 What `content.py` needs from `minhash.py`

These are the names algorithms R2 proposed. If the minhash spec freezes different names, use those.

```python
minhash.SEED: int                                       # 580
minhash.shingles(text: str, k: int = 3, mask_numbers: bool = False) -> set[str]
minhash.MinHasher(num_perm: int = 128, seed: int = SEED).signature(shingle_set) -> tuple[int, ...]
minhash.estimate(sig_a, sig_b) -> float                 # fraction of equal components
minhash.LSHIndex(bands: int, rows: int)                 # .add(key, sig); .query(sig) -> list[key]
```

`content.py` imports only `minhash` and the stdlib. It never imports `spartacus` at module level.
`ContentReuse.tools()` imports it lazily.

---

## 1. `content.py`

### 1.1 Purpose and hook

The layer wraps Spartacus core tools and passes the wrappers back to `Harness(extra_tools=...)`. A tool
with the same name replaces the core one (`harness._build_tools` builds `{item.name: item}` with the
extras appended last). Name and `spec` stay identical, so the model sees the same tool schemas in
every configuration. Spartacus is not edited.

```python
cr = ContentReuse()
h = Harness(workdir, MODEL, extra_tools=cr.tools(workdir), persist=False,
            enable_subagents=False, ...)
cr.attach(h)      # recommended: exact liveness and compaction safety
h.run(TASK_PROMPT)
```

`enable_subagents=False` is required, because `Harness._child` drops `extra_tools`, so a sub-agent
would bypass the layer. The module docstring states this.

### 1.2 Public interface

```python
@dataclass
class Entry:                       # one stored tool output (internal, but tests read it)
    k: int                         # 1-based ordinal among content-observed calls
    tool: str
    label: str                     # sanitised "tool arg", <= LABEL_MAX chars
    path: str | None               # normalised read_file path, else None
    numbered: bool                 # True iff rendered as read_file "N\t" lines
    lines: list[str]               # RAW lines of the ORIGINAL output (full text, never the fold)
    output: str                    # original output, verbatim
    sent: str                      # exactly the text returned to the loop
    digest: str                    # blake2b(numbered flag + "\0" + "\n".join(lines)).hexdigest()
    sig: tuple | None              # MinHash signature (None if not computed)
    depth: int                     # 0 if sent in full; else ref.depth + 1
    stale: bool = False            # path written since this read

class ContentReuse:
    def __init__(self, min_chars=MIN_CHARS, min_saving=MIN_SAVING_FRAC,
                 min_saved_chars=MIN_SAVED_CHARS, bands=BANDS, rows=ROWS,
                 mask_numbers=False): ...    # MAX_DEPTH and TOP_K are module constants
    def wrap(self, tools: list) -> list          # same name/spec; run() routed via process()
    def tools(self, workdir: str) -> list        # wrap(spartacus.tools.core_tools(workdir))
    def attach(self, harness) -> None            # bind messages + compaction re-expansion
    def process(self, name: str, args: dict, output: str) -> str   # pure core
    def expand(self, text: str) -> str           # sent text -> original output (store lookup)
    events: list[dict]                           # one per observed call (§1.8)
    @property
    def stats(self) -> dict                      # aggregate (§1.8)

def encode(new_lines, ref_lines, header, numbered) -> str
def decode(text: str, ref_lines: list[str]) -> list[str]        # raises ValueError
def raw_lines(output: str) -> tuple[list[str], bool]            # (lines, numbered)
def render(lines: list[str], numbered: bool) -> str
```

C0/C1 pass no `extra_tools`, so they need no "disabled" switch.

### 1.3 `wrap` and `tools`

```
wrap(tools):
  out = []
  for t in tools:
    if t.name in WRAPPED or t.name in OBSERVED:
      orig = t.run
      def run(**args, _n=t.name, _orig=orig):
          result = _orig(**args)            # exceptions propagate unchanged (loop turns them into ERROR text)
          return self.process(_n, args, str(result))
      out.append(dataclasses.replace(t, run=run))
    # tools with other names are NOT returned (the caller's originals stay in place)
  return out
tools(workdir): from spartacus import tools as sp; return self.wrap(sp.core_tools(workdir))
```

For a non-dataclass tool object, fall back to `type(t)(t.name, t.spec, run)`.

### 1.4 `process`: the algorithm

```
process(name, args, output):
  t0 = perf_counter()
  try:
    self._k += 1; k = self._k
    if name in OBSERVED:                                  # write_file / edit_file
        p = norm(args.get("path")); mark stale every entry with entry.path == p
        return log(k, name, "pass", "observer", output)
    if name not in WRAPPED:              return log(..., "pass", "not_wrapped", output)
    if len(output) < self.min_chars:     return log(..., "pass", "short", output)
    if output.startswith(("ERROR", "BLOCKED")):  return log(..., "pass", "error_output", output)
    if TRUNC_RE.search(output):          return log(..., "pass", "truncated", output)

    lines, numbered = raw_lines(output)
    label = make_label(name, args)
    digest = blake2b(...)
    live = live_texts()                                   # None when unbound

    # (A) exact repeat
    same = [e for e in by_digest[digest] if usable(e, numbered, live)]
    if same:
        ref = min(same, key=lambda e: (e.depth, -e.k))
        sent = exact_header(ref)
        if saved_ok(output, sent):
            return store(k, ..., sent, depth=ref.depth + 1, kind="exact", ref=ref.k)

    # (B) near repeat
    sig = sig_cache.get(digest) or MinHasher.signature(shingles("\n".join(lines), mask_numbers=self.mask_numbers))
    cands = [e for e in (entries[key] for key in lsh.query(sig)) if usable(e, numbered, live)]
    cands.sort(key=lambda e: (-estimate(sig, e.sig), -e.k)); cands = cands[:TOP_K]
    best = None
    for e in cands:
        enc = encode(lines, e.lines, diff_header(e, label), numbered)
        if best is None or len(enc) < len(best.enc) or (len(enc) == len(best.enc) and e.k > best.e.k):
            best = (enc, e)
    if best is None:                       reason = "no_candidate"
    elif not saved_ok(output, best.enc):   reason = "below_floor"
    elif render(decode(best.enc, best.e.lines), numbered) != output:
                                           reason = "roundtrip_fail"     # must never happen
    else:
        return store(k, ..., best.enc, depth=best.e.depth + 1, kind="diff", ref=best.e.k, est_j=...)
    return store(k, ..., output, depth=0, kind="full", reason=reason)
  except Exception as err:                 # the layer must never break a tool call
    return log(k, name, "pass", "internal_error:" + type(err).__name__, output)
  finally:
    add perf_counter() - t0 to the event's ms and to stats["content_ms"]

usable(e, numbered, live, slack=0) = numbered in (None, e.numbered) and not e.stale and e.depth < MAX_DEPTH + slack
                            and (live is None or e.sent in live)
saved_ok(output, sent) = len(output) - len(sent) >= max(min_saved_chars, min_saving * len(output))
live_texts() = None if unbound else {m["text"] for m in self._messages if m.get("role") == "tool"}
```

Notes:
- `store` appends the `Entry`. It adds it to `by_digest` and to the per-trajectory `LSHIndex(bands,
  rows)` (key = `k`), and maps `self._sent[sent] = output`. **Every eligible output is stored**
  (full, exact or diff), so a later output can chain off a fold. `lines` always holds the full raw
  lines, never the folded text.
- The signature is computed only for eligible outputs (≥ `min_chars`). It is cached by digest, so a
  repeated output never hashes twice.
- References never cross render classes (`numbered` must match). This prevents an ambiguous
  "identical to a numbered read" result for a `bash cat`.
- `roundtrip_fail` is a defect counter. Tests assert it is 0, and the runner exits non-zero if it is
  not.
- `TRUNC_RE = re.compile(r"(^|\n)\.\.\. truncated at \d+ lines; the file has \d+$|\n\.\.\. \d+ characters cut \.\.\.\n")`.

### 1.5 `raw_lines`, `render` and labels

```
raw_lines(output):
  parts = output.split("\n")
  if every parts[i] matches ^(\d+)\t with int(group) == i+1:
      lines = [p.split("\t", 1)[1] for p in parts]
      if render(lines, True) == output: return lines, True
  return parts, False                                 # generic: exact for any string

render(lines, numbered):
  return "\n".join("%d\t%s" % (i, l) for i, l in enumerate(lines, 1)) if numbered else "\n".join(lines)

make_label(name, args):
  arg = {"read_file": args.get("path"), "grep": args.get("regex"), "bash": args.get("command"),
         "list_files": args.get("pattern")}.get(name)
  if name == "grep" and args.get("pattern") not in (None, "*"): arg = "%s in %s" % (arg, args["pattern"])
  s = " ".join(("%s %s" % (name, arg if arg is not None else "")).split())   # one line, collapsed spaces
  return s if len(s) <= LABEL_MAX else s[:LABEL_MAX - 1] + "…"

norm(path) = os.path.normpath(str(path or ""))
```

### 1.6 Wire format (the `[reuse]` contract)

Every corpus INSTRUCTIONS.md promises: *"the tool shows the repeated part as a reference to the earlier
file plus the lines that differ, marked `[reuse]`. Treat such a result as the full file with those
differences."* The format makes good on that promise. Every fold starts with `[reuse] `. The reference
number `#k` appears before any free-form label, so parsing never depends on label content.

**Exact repeat** (one line):
```
[reuse] identical to earlier tool result #3 (read_file inventory/web-01.txt); treat this result as that full output.
```

**Diff fold**: a header line, a legend line, then one line per change:
```
[reuse] earlier tool result #3 (read_file inventory/web-01.txt) with the changes below; every other line is identical. This result is read_file inventory/web-09.txt.
Only these lines differ (numbered as in this file): "N<TAB>text" replaces the matching line of #3; "-N<TAB>text" is line N of #3, deleted.
1	# host: web-09.us-west.example.net
2	# collected: 2026-02-14T02:15:08Z by inventory-agent 1.9.5
62	/  /dev/nvme0n1p2  ext4  size_gb=80  used_pct=71
-67	/var/log  /dev/mapper/vg0-log  ext4  size_gb=50  used_pct=8
```

Why this shape (readability for a small model). The common fold (hosts, configs, code, revisions)
changes a few lines in place; it is then just the changed lines exactly as `read_file` prints them
(`N<TAB>text`, N = line number in this result) under a one-sentence legend ("replaces line N of #3").
There is no hunk arithmetic (`@@ -a,b +c,d @@`) to interpret. Only an insertion or a deletion adds
a one-character marker: `+N` is a new line N of this result that replaces nothing, and `-N` is
line N **of #3** (reference numbering), shown with its text and deleted. The legend line is built
per fold and explains only the markers present. When the fold has no `+` or `-` line, every number
is the same in both files, and the legend says "replaces line N of #3". Otherwise it says "the
matching line". On the replay grid (10 datasets × 3 orders) this format folds 3,113 outputs and
saves 47.5 % of characters. The old hunk format folded 3,090 and saved 46.0 %. Both had 0
reconstruction failures.

Grammar (normative):
```
HEADER_EXACT  = r'^\[reuse\] identical to earlier tool result #(\d+) \('     # the whole fold is this one line
HEADER_DIFF   = r'^\[reuse\] earlier tool result #(\d+) \('
LEGEND_PREFIX = "Only these lines differ"                                 # line 2 of a diff fold
CHANGE        = r'([+-]?)(\d+)\t(.*)'                                     # every later line (fullmatch)
```
- Encoding: for every non-`equal` opcode of `difflib.SequenceMatcher(None, ref, new,
  autojunk=False)` (ref lines i1..i2, new lines j1..j2), with `p = min(i2-i1, j2-j1)`, in this order:
  `p` lines `"%d\t%s" % (j+1, new[j])` (1:1 replacements), then `"-%d\t%s" % (i+1, ref[i])` for the
  remaining ref lines, then `"+%d\t%s" % (j+1, new[j])` for the remaining new lines. The
  old text of a 1:1 replacement is not repeated (R3), because it is the matching line of #3.
- Decoding: Unchanged reference lines are copied implicitly up to each change
  line. For `N` and `+N`, that is up to new line N-1. For `-N`, it is up to reference line N-1.
  `-N` checks its text against the reference. Numbers that go backwards or run past the reference,
  unknown lines, and extra lines after an exact header all raise `ValueError`.

```
decode(text, ref_lines):
  L = text.split("\n")
  if HEADER_EXACT.match(L[0]): (len(L) == 1 or raise ValueError); return list(ref_lines)
  m = HEADER_DIFF.match(L[0]) or raise ValueError
  L[1].startswith(LEGEND_PREFIX) or raise ValueError
  ref = ref_lines
  out, pos = [], 0
  for line in L[2:]:
    sign, n, body = CHANGE.fullmatch(line).groups() or raise ValueError
    skip = n - 1 - (pos if sign == "-" else len(out))       # unchanged lines before this change
    (skip >= 0 and pos + skip + (sign != "+") <= len(ref)) or raise ValueError
    out += ref[pos:pos+skip]; pos += skip
    if sign == "-": (ref[pos] == body) or raise ValueError
    else: out.append(body)
    pos += (sign != "+")                                     # "N" and "-N" consume one ref line
  return out + ref[pos:]
```

`decode` works on raw lines. The runtime check compares `render(decode(...), numbered)` with the
original output, so numbering, trailing newlines (`split("\n")` leaves a trailing `""`), CRLF (`\r`
is kept inside lines), tabs and unicode all round-trip exactly.

### 1.6a Containment folds (`kind = "contain"`)

For outputs whose lines largely appear in an earlier full output of any tool or render class (a
grep of a file already read, a read of lines already grepped, a `cat` after a read). Each line is
split into a prefix (`N<TAB>`, grep `path:N: `, or none) and a body; its key is the body stripped
and clipped to 200. Every stored full output also keeps a MinHash signature of its key set (keys
≥ `KEY_MIN`), indexed at 128×1. For a new output, candidates from that index are ranked by
estimated containment Ĉ = Ĵ(|A|+|B|)/((1+Ĵ)|A|) and the top `TOP_K` usable ones (live, not
stale, depth 0) are tried. A line whose body equals a reference body (after a grep prefix: the
reference body stripped and clipped as grep prints it) becomes `prefix + "=m"`, m the reference
line number; other lines are verbatim, with a literal body matching `\\*=\d+` given one more
leading backslash. Example (grep after `read_file history.jsonl` was #3):

```
[reuse] lines "=m" repeat line m of earlier tool result #3 (read_file history.jsonl) without its "N<TAB>" or "path:N: " prefix; after a "path:N: " prefix, as grep prints it (stripped, first 200 characters). Other lines are verbatim. This result is grep R-0042 in *.
history.jsonl:17: =17
history.jsonl:93: =93
notes.md:4: R-0042 was reopened on 2026-03-02
```

`reconstruct(fold, ref_output)` inverts it (and dispatches exact/diff folds to `decode`/`render`).
The shorter of the best diff fold and the best containment fold is sent, under the same floors and
runtime round-trip check. One reference per fold: a union over the top-3 references would add at
most +0.4 pt on the live traces.

### 1.7 `attach` and compaction safety

```
attach(harness):
  self._messages = harness.messages            # loop mutates in place (messages[:] = ...)
  original = harness._before_turn              # instance attribute lookup at call time (harness.run)
  def before_turn(messages):
      out = original(messages)
      if out is not messages:                  # context.compact returns the same object on a no-op
          self._compactions += 1
          out = [dict(m, text=self._sent[m["text"]])
                 if m.get("role") == "tool" and m.get("text", "").startswith("[reuse]")
                    and m["text"] in self._sent else m
                 for m in out]
      return out
  harness._before_turn = before_turn
```

What this guarantees: after any compaction, no surviving tool message is a `[reuse]` reference. Each
one is replaced by its full original output. From then on, `usable` only accepts references whose
sent text is still a live tool message, so a new fold can never point at summarised text. An expanded
fold's own entry stops being live, because its sent text is no longer in the list. That is safe: the
entry just becomes unusable as a reference.

When unbound (no `attach`), `live_texts()` returns `None`, every entry counts as live, and
`stats["unbound"] = True`. This is exact as long as no compaction happens. With `BUDGET_TOKENS =
600_000`, our tasks (12–45K tokens) never compact. The README states the caveat.

`expand(text)` returns `self._sent[text]` if present, otherwise `text` unchanged (non-fold or unknown).

### 1.8 Events and stats

One event per observed call:
```
{"k": int, "tool": str, "label": str, "kind": "pass"|"full"|"exact"|"diff",
 "reason": str|None,            # pass: observer|not_wrapped|short|error_output|truncated|internal_error:*
                                # full: no_candidate|below_floor|roundtrip_fail
 "ref": int|None, "depth": int, "est_j": float|None, "cands": int,
 "orig_chars": int, "sent_chars": int, "ms": float}
```
`kind` may also be `"contain"` (§1.6a). `stats` keys: `outputs` (WRAPPED calls), `eligible`,
`folds_exact`, `folds_diff`, `folds_contain`, `fallbacks`
(dict reason→n, covering kinds full and pass), `chars_in`, `chars_out`, `chars_saved`, `content_ms`,
`roundtrip_fail`, `compactions`, `unbound`, `internal_errors`.

### 1.9 Critical tokens (audit only, never a decision input; `experiments/replay.py`)

```
CRITICAL_RE = re.compile(r"[A-Za-z_][\w.\-]*=\S+|[A-Za-z]+-\d[\w\-]*|\d+(?:[.:]\d+)*")
critical_tokens(text) = set(CRITICAL_RE.findall(text))
```
Audit for a contain fold: `critical_tokens(output) ⊆ critical_tokens(sent) ∪
critical_tokens(ref.output)` (a token grep's 200-character clip cut in half can only be checked
against the clipped reference line). Audit for a diff fold: let `changed` be the raw new lines inside non-equal opcodes. Then
`critical_tokens("\n".join(changed)) ⊆ critical_tokens(sent)` must hold, so every changed number, id,
version or key=value appears verbatim in the text the model sees. Unchanged tokens are covered by the
round trip. The replay mode reports `critical_coverage`, and it must be 1.0.

### 1.10 Error and fallback behaviour

| Situation | Behaviour |
|---|---|
| Wrapped tool raises | Re-raised unchanged. The loop turns it into `ERROR: …`. Nothing is stored. |
| Any exception inside `process` | The original output is returned, with event reason `internal_error:<Type>`. |
| `decode` mismatch or exception during the runtime check | The original output is sent with reason `roundtrip_fail`, and the counter increments. |
| Floor not met | Original sent (`below_floor`). |
| No usable candidate | Original sent (`no_candidate`). The output becomes a depth-0 anchor. |
| Non-string tool result | `str(result)`, the same as the loop does. |

### 1.11 Size budget

`content.py` ≤ 250 LOC, stdlib + `minhash` only, no dataset knowledge, and no per-dataset parameters.
It never opens files (it only sees tool outputs). The words `hidden`, `MANIFEST` and `labels` do not
appear in it.

---

## 2. `experiments/`: the evaluation runner

### 2.1 Layout

```
submission/
  minhash.py  policy.py  content.py
  experiments/
    __init__.py      # empty
    __main__.py      # argparse CLI (§2.11); dispatch only
    run.py           # paths, staging, LeakGuard, verify (+variant shim), Meter, live agent, stream loop, rows
    offline.py       # StubModel + scripted profiles, SIMULATED stand-in, replay, perturb, variants
    sweep.py         # verdict cache + threshold/LSH/seed/flag sweeps (task) and content grid
    report.py        # aggregation, Wilson/McNemar, tables.md, SVG plots, example mining
  tests/             # unittest (§3)
  results/<name>/    # outputs (§2.9)
  .cache/            # work/, variants/, perturbed/, verdicts/  (gitignored scratch)
```

`experiments` imports `minhash`, `policy` and `content`. Those three modules never import
`experiments` (a test enforces this). Spartacus is put on `sys.path` from `--spartacus` (default
`SPARTACUS`) inside `run.py`. No other module touches `sys.path`.

### 2.2 Paths and dataset discovery

```python
def dataset_dirs(names, root=UPSTREAM, variants="default") -> list[DatasetRef]
@dataclass
class DatasetRef:
    name: str              # MANIFEST["dataset"] (or dir name if no MANIFEST)
    variant: str           # "default" | "s9001" | "p3" ...
    dir: str               # contains env/, and hidden/ + verify.py (upstream) or hidden/ only (variant)
    verify: str            # path to verify.py to run, or None -> variant shim
```
- `--variants default` uses `<root>/<name>/`. `--variants dev|val|test` expands to `.cache/variants/<name>-s<seed>/`
  using the seed lists in §2.10. `--variants PATH,...` takes explicit dirs.
- Tasks: `sorted(glob(env/incoming/*.json), key=lambda p: (json["seq"], json["tid"]))`. No counts, ids
  or scenario names are assumed. `--limit N` keeps the first N by seq.

### 2.3 Staging

```
stage(ref: DatasetRef, task: dict, workdir: str) -> dict          # returns {"stage_warning": str|None}
  shutil.rmtree(workdir, ignore_errors=True); os.makedirs(workdir)
  for f in os.listdir(ref.dir + "/env"): copy if regular FILE (INSTRUCTIONS.md, history.jsonl, db.json, ...)
  if env/scenarios exists:
      want = alnum_lower(task.get("scenario", ""))
      match = [d for d in listdir(env/scenarios) if alnum_lower(d) == want]
      if len(match) == 1: copytree contents of env/scenarios/<d>/ into workdir root (e.g. inventory/)
      else: warning "scenario-unmatched"
  write workdir/task.json = json.dumps(task, indent=2)
  # never copies incoming/, scenarios/ of other scenarios, hidden/, verify.py, MANIFEST.json
```
`workdir = .cache/work/w{NN:02d}/task`, one per worker process. All workdir paths have the same
length, so the system prompt (which embeds the path) has an identical token count across configs.
Copies are real copies, never symlinks.

### 2.4 LeakGuard (defence in depth, passed as `Harness(policy=...)`)

```python
class LeakGuard(spartacus.security.Policy):          # mode "yolo", the Harness default
    def __init__(self, workdir): super().__init__("yolo"); self.root = realpath(workdir)
    def check(self, call):
        reason = super().check(call)                 # keeps the deny-pattern list
        if reason: return reason
        blob = json.dumps(call.get("args", {}))
        if re.search(r"hidden|verify\.py|MANIFEST|labels\.json|\.\.(/|\\|$)", blob):
            return "blocked by the evaluation guard: path outside the task"
        for p in re.findall(r'(?<![\w.])/[^\s"\']+', blob):
            if not realpath(p).startswith(self.root): return "blocked by the evaluation guard: absolute path"
        return None
```
LeakGuard is used in **every** configuration, so all four see the same restrictions. It is a
documented constructor argument, not a harness edit.

### 2.5 Verification

```python
def verify(ref: DatasetRef, tid: str, answer_path: str) -> tuple[bool, str]
```
- Upstream: `subprocess.run([sys.executable, "-B", ref.verify, "--tid", tid, "--answer", answer_path],
  env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=60)`.
  `passed = returncode == 0`, and `detail = (stdout+stderr)[-400:]`.
- Variant (no `verify.py` beside `hidden/`): the same subprocess, running `python3 -B -c SHIM <ds>
  <variant_hidden> --tid … --answer …`. The `SHIM` constant loads the **unchanged**
  `UPSTREAM/<ds>/verify.py` through `importlib.util.spec_from_file_location`, sets
  `mod.HIDDEN = sys.argv[2]`, and exits with `common.verifier_main(mod.grade, sys.argv[3:])`. It
  carries the docstring "grades generated variants without copying or editing upstream verify.py".
- Answers are always written to `<workdir>/answer.json` before grading. Reused, stand-in and agent
  answers go through the same path. A missing file means the verifier prints "could not read" and the
  task fails.
- The runner reports only `passed` back to the policy, and only after the answer is committed:
  `policy.record(task, answer, verified=passed)`. Nothing is retried, and there is no agent fallback
  after a reused answer fails (it counts as a false reuse).

### 2.6 Meter (token, request and time accounting)

```python
class Meter:
    def __init__(self): self.reset()
    def reset(self): self.requests = self.input_tokens = self.output_tokens = self.input_tokens_est = 0; self.model_s = 0.0
    def wrap(self, inner):                       # returns a provider.complete-compatible function
        def complete(model, system, messages, tools=None):
            self.requests += 1
            self.input_tokens_est += est_tokens(system, messages, tools)
            t = perf_counter(); reply = inner(model, system, messages, tools); self.model_s += perf_counter() - t
            u = reply.get("usage") or {}
            self.input_tokens += int(u.get("input", 0)); self.output_tokens += int(u.get("output", 0))
            return reply
        return complete
    def install(self, inner): spartacus.provider.complete = self.wrap(inner)   # loop and context resolve
                                                                               # provider.complete at call time
def est_tokens(system, messages, tools) -> int:
    spec = json.dumps([t["schema"] for t in tools]) if tools else ""
    return (len(system) + len(spec) + sum(len(str(m)) for m in messages)) // CHARS_PER_TOKEN
```
The patch is installed once per worker process. It also counts compaction summaries and the turn-limit
wrap-up, which `on_event` never sees. `tool_calls` is counted from `on_event("tool_start")`.

### 2.7 Running one task with the agent

```python
def run_agent(workdir, model, content_on: bool, max_turns=MAX_TURNS) -> dict
  cr = content.ContentReuse() if content_on else None
  counts = {"tool_calls": 0}
  h = Harness(workdir, model=model, policy=LeakGuard(workdir),
              extra_tools=cr.tools(workdir) if cr else None,
              on_event=lambda kind, p: counts.__setitem__("tool_calls", counts["tool_calls"] + (kind == "tool_start")),
              budget_tokens=BUDGET_TOKENS, max_turns=max_turns,
              persist=False, enable_subagents=False)
  if cr: cr.attach(h)
  try: h.run(TASK_PROMPT); err = None
  except Exception as e: err = "%s: %s" % (type(e).__name__, e)      # task fails, stream continues
  answer = json.load(workdir/answer.json) if present and valid else None
  return {"answer": answer, "agent_error": err, "tool_calls": counts["tool_calls"],
          "hit_turn_limit": <last user msg == "Turn limit reached; wrap up now.">,
          "content": cr.stats if cr else None, "content_events": cr.events if cr else []}
```

### 2.8 The stream loop (shared by all modes)

```
run_stream(ref, config, mode, args) -> list[row]
  task_on, content_on = CONFIGS[config]
  meter.reset() per task
  policy = None
  if task_on:
      t = perf_counter(); policy = TaskReusePolicy(ref.dir + "/env", **args.policy_knobs)
      index_build_s = perf_counter() - t
  for task in tasks(ref):
      stage(ref, task, workdir); meter.reset()
      t0 = perf_counter(); policy_s = 0.0
      if policy:
          t = perf_counter(); d = policy.lookup(task); policy_s += perf_counter() - t
      if policy and d.reuse:
          answer, agent = d.answer, None
      else:
          agent = AGENT[mode](workdir, task, content_on)   # live: run_agent; offline-task: stand-in;
                                                           # offline-content: stub loop (§2.10.2)
          answer = agent["answer"]
      write workdir/answer.json (if answer is not None; when it is None and the agent wrote nothing, leave absent)
      wall_s = perf_counter() - t0                         # verify NOT included
      passed, detail = verify(ref, task["tid"], workdir/answer.json)
      if policy:
          t = perf_counter(); policy.record(task, answer, verified=passed); r = perf_counter() - t
          policy_s += r; wall_s += r
      rows.append(make_row(...))
```
`policy.record` is always called with the explicit verdict. The policy indexes only when
`verified is True` (policy spec). The staged `history.jsonl` is always the original. Stream additions
live only in the policy's memory, so the agent's environment is identical in every config.

### 2.9 Outputs and schemas

`results/<name>/rows.jsonl`: one JSON object per task:

| field | type | meaning |
|---|---|---|
| `run_id` | str | `<name>` + ISO start time |
| `mode` | str | `live` \| `offline-task` \| `offline-content` |
| `config` | str | C0–C3 |
| `dataset`, `variant` | str | |
| `tid`, `seq` | str, int | |
| `reused` | bool | policy returned reuse |
| `reuse_src`, `reuse_j`, `reuse_jhat`, `reuse_reason` | str\|null, float\|null, float\|null, str | from `Decision` |
| `n_candidates` | int | LSH candidates before the gate |
| `passed` | bool | real verifier |
| `false_reuse` | bool | `reused and not passed` |
| `verify_detail` | str | ≤ 400 chars |
| `answer` | obj\|null | what was graded |
| `model_requests`, `tool_calls` | int | Meter / on_event (0 when reused) |
| `input_tokens`, `output_tokens` | int | provider usage (live). The stub reports the estimate. |
| `input_tokens_est` | int | `est_tokens` sum |
| `wall_s`, `policy_s`, `content_s`, `model_s` | float | `content_s = stats.content_ms/1000` |
| `overhead_s` | float | `policy_s + content_s` (MinHash overhead) |
| `content_outputs`, `content_folds_exact`, `content_folds_diff`, `content_folds_contain`, `content_chars_in`, `content_chars_out` | int | |
| `content_fallbacks` | obj | reason → n |
| `roundtrip_fail` | int | must be 0 |
| `reconstruct_fail` | int | stub transcript reconstruction mismatches (offline-content). Must be 0. |
| `agent_error`, `hit_turn_limit`, `stage_warning` | str\|null, bool, str\|null | |
| `simulated` | bool | the answer came from the SIMULATED stand-in |
| `projected` | bool | tokens, requests, tool calls and time are projections (§2.10.1) |

`results/<name>/summary.csv`: one row per `(mode, config, dataset, variant)` and one `ALL` row per
`(mode, config)`. Columns:
`mode,config,dataset,variant,n,accuracy,acc_lo,acc_hi,reuses,correct_reuses,false_reuses,reuse_precision,reuse_recall,dup_count,model_requests,tool_calls,input_tokens,input_tokens_est,output_tokens,wall_s,policy_s,content_s,overhead_s,index_build_s,content_outputs,content_folds,content_chars_saved,roundtrip_fail,reconstruct_fail,simulated,projected`.
- `accuracy = passed/n`, with a Wilson 95 % interval (`z = 1.96`). In offline-task mode, accuracy
  is written only for C1 reused rows (`reuse_precision`). The stand-in's accuracy is **never**
  reported, and the `accuracy` cell is left empty when `simulated`.
- `reuse_precision = correct_reuses/reuses`. `reuse_recall = correct_reuses/dup_count`, where
  `dup_count = MANIFEST["counts"]["duplicates"]` (public, and read only in `report.py`).
- Sums are totals over tasks, and the per-task means appear in `tables.md`.

`results/<name>/meta.json`: `{argv, mode, model, configs, datasets, variants, workers, python,
platform, started, finished, sha256: {minhash.py, policy.py, content.py}, minhash_seed,
content_constants, policy_knobs, standin: {kind, p, seed}, profile, flags: {simulated, projected},
frozen_match: bool|null}`.

### 2.10 Modes

#### 2.10.1 `offline-task`: real policy, real verifier, SIMULATED stand-in

- `AGENT["offline-task"] = standin(task)`, from `offline.simulated_answer(ref, tid, p, seed)`. It is
  **SIMULATED and eval only**. It reads `<ref.dir>/hidden/labels.json[tid]["answer"]`. With
  probability `1 − p` (`random.Random(hash((seed, tid)))`, using a stable `zlib.crc32` of tid rather
  than `hash()`), it returns a corrupted answer instead: every string value gets `"-x"` appended and
  every number gets 1 added. This function is the **only** place in the submission that opens a
  `hidden/` file. Its docstring says it stands in for the LLM agent so that index-after-verify can be
  exercised offline, and that nothing in `policy`, `content` or `minhash` can reach it.
- `--standin none`: the stand-in returns `None` (the task fails) and no hidden data is read. This
  arm shows reuse coming only from history duplicates.
- Default `p = 1.0`. The report also runs `p = 0.8`, to show that corrupted answers fail verify
  and therefore never enter the index.
- Real: decisions, false reuses, precision, recall, lookup/record overhead and `index_build_s`.
- Projected (`projected=true`): requests, tokens and tool calls of each non-reused task are the
  per-dataset C0 means from an `offline-content` run (`--project-from DIR`, default
  `results/offline_content`, profile `seq`). `wall_s` = real `policy_s` + `requests × SIM_REQUEST_S`.
  Reused tasks use real values (0 requests, 0 tokens). C3 in offline mode = C1 decisions + C2
  projected costs for non-reused tasks.

#### 2.10.2 `offline-content`: the real Spartacus loop with a scripted stub model

```python
class StubModel:                         # experiments/offline.py
    def __init__(self, workdir, profile, check_tools): ...
    def __call__(self, model, system, messages, tools=None) -> dict   # provider.complete signature
```
- It is installed as `Meter.install(StubModel(...))`. Spartacus is unchanged. The stub is
  **content-independent**: its call plan comes from `profile` and the staged workdir listing, never
  from tool outputs, so C0 and C2 issue identical calls.
- Plan (one list of turns; each turn is a list of calls):
  - `seq`:
    1. `read_file INSTRUCTIONS.md`.
    2. `read_file task.json`.
    3. `read_file history.jsonl`.
    4. `read_file db.json` if present.
    5. `list_files **/*`.
    6. Each non-top-level file in sorted order, one per turn.
    7. `grep <re.escape(first non-null of task target, kind, tid)>` over `*`.
    8. `write_file answer.json "{}"`.
    9. The final text reply "done", with no calls.
  - `batch`: the same, but step 6 puts every scenario file in one turn.
  - `reread`: `seq` plus a re-read of the first two scenario files and `history.jsonl` before step 8,
    which exercises exact repeats.
  - A `tools=None` call (compaction or wrap-up) returns `{"text": "[stub summary]", "tool_calls": [],
    "usage": ...}`.
- `usage = {"input": est_tokens(system, messages, tools), "output": len(json.dumps(calls)) // 4}`.
  Calls are `{"name", "args"}` with string args.
- **Reconstruction check, run on every stub call.** For each tool message appended since the previous
  call whose `name` is in `WRAPPED + OBSERVED`, keep a transcript ordinal `k`. If the text starts with
  `[reuse]`, parse `#j` with `HEADER_EXACT`/`HEADER_DIFF`. Rebuild message `j` recursively, using
  only the transcript and `content.decode`/`raw_lines`/`render`. Compare the result with `truth`,
  which is the output of the **unwrapped** `spartacus.tools.core_tools(workdir)` tool called again
  with the same args (the workdir is unchanged until step 8). Every mismatch increments
  `reconstruct_fail`. The stub never answers the task, and accuracy is not claimed.
- Claims: input tokens (estimator), requests, tool calls, folds and fallbacks by reason, round trip
  and reconstruction at 100 %, and `content_s`.

#### 2.10.3 `live`: the real agent

- Preflight: if neither `GEMINI_API_KEY` nor `SPARTACUS_API_KEY` is set, print `live mode needs
  GEMINI_API_KEY (or SPARTACUS_API_KEY); offline modes need no key` and exit 2 before any work.
  `--model` defaults to `MODEL`.
- `AGENT["live"] = run_agent`. `Meter.install(original provider.complete)`. Default `--workers 1`
  (timing fidelity). `--reps R` repeats each stream with run ids `rep{r}`. `--limit N` is a smoke test.
- Everything is real. `input_tokens` is the provider's `promptTokenCount`, and `input_tokens_est` is
  reported alongside it.
- `--replay-answers DIR` (offline-task option): when a live run exists, the stand-in returns the
  answer that the live C0 agent produced for that tid instead of reading labels (`simulated=false`,
  with the source recorded). This gives deterministic re-scoring of policy changes from real agent
  answers.

#### 2.10.4 `replay` and `perturb` (content held-out evidence)

```
replay(datasets, orders=10, seed=0, grid=None, perturbed=False) -> rows (content_replay.jsonl)
  for each dataset, for each unit:
      unit = each env/scenarios/<S> (corpus), or the env/ top-level files (record)
      for o in range(orders):
          files = sorted(all files of unit); random.Random(seed*1000 + o).shuffle(files)  # o == 0 keeps sorted order
          cr = ContentReuse(**grid_cell); ro = spartacus core_tools(unit_dir) read_file
          for f in files + mutations(files, rng):         # mutations appended once per order
              out = ro.run(path=f); sent = cr.process("read_file", {"path": f}, out)
              assert cr.expand(sent) == out; transcript reconstruction (as in the stub) == out
              audit critical tokens (§1.9)
          row: dataset, unit, order, outputs, eligible, attempts(=cands>0), folds_exact, folds_diff,
               chars_in, chars_out, saving, content_ms, fallbacks, roundtrip_fail, reconstruct_fail,
               critical_coverage, folds_contain, grid cell
mutations(files, rng): 3 synthetic outputs per order, built from a copy of one random file:
  (1) one digit changed, (2) one identifier token swapped with another from the same file,
  (3) one line moved. They are written to .cache/perturbed/tmp/ and read through the same tool.
```
`perturb --seeds 1-5`: writes `.cache/perturbed/<ds>-p<seed>/env/scenarios/...` for each corpus
dataset. Each file gets seeded random edits (each with probability 0.1): replace a line, insert a line,
delete a line, move a block of 2–5 lines, rename one host or identifier token throughout, CRLF line
endings, unicode insert. `replay --perturbed` runs on these copies. Scenario files do not depend on
`--seed` (verified by `diff -rq`), so this is the content layer's held-out test.

#### 2.10.5 `variants`

```
variants(datasets, seeds, dup_rate=None, history_size=None, tag="")
  for ds, s: out = .cache/variants/<ds>-s<seed><tag>
    subprocess [sys.executable, "-B", UPSTREAM/<ds>/generate.py, "--seed", s, "--out", out, (+ --dup-rate, --history-size)]
    env PYTHONDONTWRITEBYTECODE=1
```
`--out` is **always** passed and always resolves under `submission/.cache/`. The function asserts both
before spawning, because the generator's default `--out` is the upstream dataset directory. The
generator limits are tickets ≤ 400 history and bugs ≤ 160. An out-of-range request is a clear error.

### 2.11 Seed protocol (pre-registered)

| split | content | used for |
|---|---|---|
| dev | default builds; `.cache/variants/*-s101…s808`, `*-s1001…1003`, `s101…s108`, `big201…206`, `crit7001…7008` | free tuning |
| val | `variants --seeds 2001-2010` (all 10 datasets); `perturb --seeds 11-15` | adopt or reject flags once (cue path, df05, 64×2 vs 32×4, quote_aware in replay) |
| test | `variants --seeds 9001-9005` (all 10), plus 9001 at `--dup-rate 0.25` / `0.6` and at max `--history-size`; `perturb --seeds 901-905` | generated **only after** `freeze` |

`freeze` writes `results/FROZEN.json = {sha256 of minhash.py, policy.py, content.py, timestamp}`.
`run --variants test` and `replay --perturbed --seeds 901-905` refuse to run (exit 4) if the current
hashes differ, unless `--no-freeze-check` is given, which is recorded in meta.

### 2.12 Sweeps (`experiments/sweep.py`)

**Verdict cache.** `verdict(ref, tid, answer) -> bool`. The key is
`(ref.dir, tid, sha1(json.dumps(answer, sort_keys=True)))`, persisted at
`.cache/verdicts/<sha1(ref.dir)>.json`. It is filled only by calling `verify()`. This is analysis,
never a policy input.

**Task sweep.**
```
sweep_task(refs, grid, minhash_seeds, standin_p) -> sweep.csv
  for each grid cell (tau, bands x rows, gate on/off, cue on/off, decide_on exact|estimate, seed):
     run the §2.8 stream in memory with mode offline-task, verify replaced by the verdict cache
     (identical semantics; new answers verified once and cached)
  columns: dataset,variant,cell...,reuses,correct,false,precision,recall,lookup_us_mean,cands_mean
```
- Requires these policy constructor knobs (names owned by the policy spec): `tau`, `bands`, `rows`,
  `seed`, `use_gate`, `use_cue`, `decide_on`, `key_blocking`. A missing knob is an error.
- Default grid: τ 0.00–1.00 step 0.05; LSH {16×8, 32×4, 64×2, 128×1}; gate {on, off}; cue {on, off};
  decide_on {exact, estimate}; MinHash seeds 0–4.
- **Spot check.** At the frozen settings, the sweep's numbers must equal a real `run --mode
  offline-task` stream exactly. `report` asserts this.
- `oracle_reusable` per task: any gated LSH candidate (gate on, τ = 0) whose answer verifies. This
  is an upper bound used in the recall plot.

**Content sweep.** `replay --grid` over `min_saving ∈ {0, .10, .25, .30, .50}`,
`min_chars`, `min_saved_chars`, `mask_numbers ∈ {0, 1}` and `(bands, rows) ∈ {16×8, 32×4, 64×2}`,
varying one factor at a time
from the defaults.

### 2.13 Reports and plots (`experiments/report.py`)

`report <results-root>` reads every `rows.jsonl`, `sweep.csv` and `content_replay.jsonl`. It writes
`summary.csv` (if missing), `tables.md` and `figures/*.svg`. The SVG writer is about 120 LOC: line,
scatter, grouped bar, log-y, and small multiples. Every figure has a title, axis labels and a note
stating its source mode, with "SIMULATED" or "PROJECTED" printed on the figure when the flag applies.

| fig | file | content |
|---|---|---|
| F1 | `eff_vs_acc.svg` | x = input tokens as % of C0, y = accuracy. C0–C3 per dataset plus pooled (live; offline uses projected tokens and reuse precision) |
| F2 | `threshold_<ds>.svg` | correct and false reuses vs τ, gate on/off, min–max band over MinHash seeds, chosen τ marked |
| F3 | `savings_by_dataset.svg` | grouped bars: Δ input tokens / requests / tool calls / time for C1, C2, C3 vs C0 |
| F4 | `overhead_vs_saved.svg` | per task: MinHash overhead ms (log) vs agent time saved, plus the index-size scaling curve |
| F5 | `retrieval_recall.svg` | candidate recall for 16×8 / 32×4 / 64×2 / 128×1 / key-blocking upper bound |
| F6 | `content_cumulative.svg` | cumulative input tokens over turns, C0 vs C2, for one hosts and one logs trajectory |
| F7 | `content_ratio.svg` | per dataset: sent/orig chars (replay) with fold and attempt rates, raw vs masked |
| F8 | `generalization.svg` | false reuses and recall: dev vs val vs test seeds, and on configs/threads |
| F9 | `max_wrong_j.svg` | max J of a gated wrong-answer pair vs number of builds pooled, τ marked |

Tables in `tables.md`: the main dataset × config × metric table; reuse safety (reuses, false,
precision, recall, oracle_reusable); overhead (index_build_s, policy_s per lookup, content_ms per
output); content (outputs, folds, fallbacks by reason, ratio, roundtrip/reconstruct failures, critical
coverage); McNemar (exact binomial, two-sided) for C0 vs C1/C2/C3 on paired live tasks.

Mined examples:
- **Q2**: the highest-J gated candidate rejected by the policy whose answer fails the verifier
  (from the verdict cache).
- **Q4**: one revisions `[reuse]` diff (verbatim, from the replay events) and one logs `below_floor`
  or `no_candidate` fallback.

### 2.14 CLI (`python3 -B -m experiments …`, run from `submission/`)

```
run      --mode {offline-task,offline-content,live} [--datasets main8|heldout2|all10|a,b]
         [--configs C0,C1,C2,C3] [--variants default|dev|val|test|PATH,...] [--profile seq|batch|reread]
         [--standin oracle|none] [--standin-p 1.0] [--standin-seed 0] [--replay-answers DIR]
         [--project-from DIR] [--model gemini-3.5-flash-lite] [--max-turns 40] [--limit N] [--reps 1]
         [--workers N] [--minhash-seed 580] [--content-flag k=v ...] [--policy-flag k=v ...]
         [--datasets-root DIR] [--spartacus DIR] [--no-freeze-check] --out results/NAME
replay   [--datasets all10] [--orders 10] [--seed 0] [--perturbed --seeds 1-5] [--grid k=v1,v2 ...] --out
perturb  --seeds 1-5 [--datasets corpus6]
variants --seeds 9001-9005 [--datasets all10] [--dup-rate X] [--history-size N] [--tag T]
sweep    [--datasets main8] [--variants dev] [--tau 0:1:0.05] [--lsh 16x8,32x4,64x2,128x1]
         [--minhash-seeds 0-4] [--standin-p 1.0] --out results/sweep
freeze
report   results/
```
Exit codes: 0 = ok; 1 = any `roundtrip_fail` or `reconstruct_fail` > 0, or an upstream file changed;
2 = live preflight failed; 3 = `--strict` and any false reuse; 4 = freeze hash mismatch.
Defaults: `--workers 4` offline, `1` live.

Reproduction script (goes into the report verbatim):
```sh
cd minhash_agent/submission
python3 -B -m unittest discover -s tests
python3 -B -m experiments run --mode offline-content --datasets all10 --configs C0,C2 --profile seq    --out results/offline_content
python3 -B -m experiments run --mode offline-content --datasets all10 --configs C0,C2 --profile reread --out results/offline_content_reread
python3 -B -m experiments run --mode offline-task    --datasets all10 --configs C0,C1,C2,C3 --out results/offline_task
python3 -B -m experiments run --mode offline-task    --datasets all10 --configs C1 --standin none --out results/offline_task_nostandin
python3 -B -m experiments replay --datasets all10 --orders 10 --out results/replay
python3 -B -m experiments sweep  --datasets all10 --variants dev --out results/sweep
python3 -B -m experiments variants --seeds 2001-2010 && python3 -B -m experiments perturb --seeds 11-15
python3 -B -m experiments freeze
python3 -B -m experiments variants --seeds 9001-9005 && python3 -B -m experiments perturb --seeds 901-905
python3 -B -m experiments run --mode offline-task --variants test --configs C1 --out results/heldout
python3 -B -m experiments replay --perturbed --seeds 901-905 --out results/replay_heldout
python3 -B -m experiments report results/
# live, once a key exists:
GEMINI_API_KEY=... python3 -B -m experiments run --mode live --datasets main8 --configs C0,C1,C2,C3 --limit 3 --out results/live_smoke
GEMINI_API_KEY=... python3 -B -m experiments run --mode live --datasets main8 --configs C0,C1,C2,C3 --out results/live
```

---

## 3. Acceptance tests (stdlib `unittest`; `python3 -m unittest discover -s tests`)

### 3.1 `tests/test_content.py`

| id | test | pass condition |
|---|---|---|
| C-1 | `raw_lines`/`render` round trip on read_file-style, plain, empty, trailing `\n`, CRLF, unicode and tab-containing strings | `render(*raw_lines(s)) == s` for all |
| C-2 | encode/decode property test: `random.Random(580)`, 5,000 cases, random line lists (0–60 lines, alphabet including `@@ -1,1 +1,1 @@`, `-`, `-\t`, `+\t`, `-1\t`, `+2\t`, `[reuse]`, the legend prefix, tabs, digits) with random insert/delete/replace/move, both `numbered` | `decode(encode(new, ref, H, n), ref) == new` |
| C-3 | real data: every scenario file against every earlier file in its scenario, for all 6 corpus datasets (upstream env, read-only) | 0 mismatches |
| C-4 | exact repeat: the same ≥400-char output twice | 2nd result is a single line matching `HEADER_EXACT`, refers to `#1`, `expand` returns the original |
| C-5 | near repeat: a hosts file then a sibling | result starts `[reuse] earlier tool result #1`, saves ≥ 30 %, and the decoded text equals the original |
| C-6 | logs: two log files from one scenario | 2nd result is the original output (`reason` ∈ {no_candidate, below_floor}) |
| C-7 | floor: an output with one changed line in 410 chars | `below_floor` or folded only if saved ≥ 200 and ≥ 30 % (assert the arithmetic) |
| C-8 | passthrough: <400 chars, `ERROR: …`, `BLOCKED: …`, the read_file truncation marker, the bash cut marker, `write_file` | output identical and reason recorded |
| C-9 | depth cap: a chain of 5 near-identical outputs | no entry has depth > 1 (exact repeats of a fold: 2) |
| C-10 | stale: read X, `edit_file` X (through the wrapper), read X again | 2nd read is not folded against the 1st |
| C-11 | wrap: `wrap(core_tools(tmp))` | same names and `spec` objects equal to the originals; `write_file`/`edit_file` included; behaviour of unwrapped tools unchanged; a raising tool still raises |
| C-12 | critical tokens (`tests/test_replay.py`): one-digit change, swapped id, changed `key=value` | every changed token appears in the sent text |
| C-13 | internal error: monkeypatch `minhash.MinHasher.signature` to raise | original returned, `internal_error:*` logged, no exception |
| C-15 | no forbidden reads: grep content.py source | no `hidden`, `MANIFEST`, `labels`, `open(` |

### 3.2 `tests/test_loop.py` (real Spartacus loop, stub model, no network)

| id | test | pass condition |
|---|---|---|
| L-1 | `StubModel` profile `seq` on staged hosts and revisions tasks, C2 | `reconstruct_fail == 0`, `roundtrip_fail == 0`, at least 1 diff fold |
| L-2 | same plan C0 vs C2 | identical `tool_calls` and `model_requests`. `input_tokens_est(C2) < input_tokens_est(C0)` on hosts, code and revisions, and ≤ on logs |
| L-3 | forced compaction: `budget_tokens=2000`, profile `reread`, `attach` used | after every `before_turn`, no tool message in `harness.messages` starts with `[reuse]` and refers to an ordinal not live. Stub reconstruction passes. `compactions ≥ 1` |
| L-4 | unbound: no `attach` | `stats["unbound"] is True`, folds still exact |
| L-5 | Meter counts the compaction summary call | `requests == turns + summaries` |
| L-6 | identical tool specs across configs | `[t.spec for t in h.tools.values()]` equal for C0 and C2 harnesses |

### 3.3 `tests/test_experiments.py`

| id | test | pass condition |
|---|---|---|
| E-1 | `stage` on one record and one corpus task | contains `task.json`, `INSTRUCTIONS.md`, the scenario tree at root; contains no `incoming/`, `hidden/`, `verify.py`, `MANIFEST.json`; no symlinks |
| E-2 | `verify` on `offline.simulated_answer(ref, tid, p=1.0)` and on `{}`, for one record and one corpus task | True / False |
| E-3 | variant shim grades a `.cache/variants` dataset | same verdicts as the shim's direct `grade` |
| E-4 | `LeakGuard.check` | blocks `cat ../x`, `read_file /etc/passwd`, any arg containing `hidden` or `verify.py`; allows `read_file inventory/a.txt` |
| E-5 | stream index-after-verify with a fake policy recording calls | `record` called once per task with `verified=passed`; with `p=0` stand-in, nothing verified |
| E-6 | offline-task tiny run (tickets, `--limit 10`, C1) | rows schema matches §2.9 exactly; `false_reuse == reused and not passed` |
| E-7 | `variants` refuses an `--out` outside `.cache` | raises before spawning |
| E-8 | summary math | Wilson CI and McNemar on fixed vectors equal hand-computed values |
| E-9 | SVG writer | output parses with `xml.etree.ElementTree` |
| E-10 | live preflight without key | exit code 2, no work done |

### 3.4 `tests/test_rules.py` (rule enforcement)

| id | test | pass condition |
|---|---|---|
| G-1 | grep `minhash.py`, `policy.py`, `content.py` | no `hidden`, `MANIFEST`, `labels.json`, `verify` |
| G-2 | grep the whole submission (excluding tests, docs, results, .cache) for the string `hidden` | only `experiments/offline.py` (`simulated_answer`) and `experiments/run.py` (variant shim) |
| G-3 | import graph | `minhash`, `policy`, `content` do not import `experiments`; `policy` and `content` do not import `spartacus` at module level |
| G-4 | runtime leak test: patch `builtins.open` and `os.listdir`/`os.scandir`, then build a policy and run the content replay on one dataset | no path containing `/hidden` is touched |
| G-5 | pristine upstream: snapshot `(relpath, size, mtime_ns)` of `UPSTREAM` and `SPARTACUS` before and after running E-2/E-3/E-7 and one `variants` call | identical; no `__pycache__` created |

### 3.5 End-to-end acceptance (manual or CI command; not unittest)

1. `run --mode offline-content --datasets all10 --configs C0,C2 --profile seq` exits 0, with
   `roundtrip_fail = reconstruct_fail = 0`. C2/C0 `input_tokens_est` ≤ 0.80 on hosts, code and
   revisions and ≥ 0.98 on logs, in the range of council estimates.
2. `replay --datasets all10 --orders 10` exits 0, with `critical_coverage == 1.0` and output savings
   within ±5 pt of the council table (revisions ≈ 70 %, code ≈ 67 %, configs ≈ 60 %, hosts ≈ 55 %,
   logs 0 %).
3. `run --mode offline-task --datasets all10 --configs C1` has 0 false reuses on the default
   builds.
4. Content overhead median ≤ 15 ms per eligible output. The per-task `policy_s` median is reported.

---

## 4. Implementation order for the fleet

1. `content.py` (core: `raw_lines`, `render`, `encode`, `decode`), then C-1/C-2.
2. `ContentReuse.process/wrap/attach/expand`, then C-3…C-15.
3. `experiments/run.py` (stage, LeakGuard, verify, Meter, stream), then E-1…E-5 and G-*.
4. `experiments/offline.py` (StubModel, stand-in, replay, perturb, variants), then L-*, E-6/E-7.
5. `experiments/sweep.py`, then `experiments/report.py` (E-8/E-9), then the `__main__.py` CLI (E-10).
