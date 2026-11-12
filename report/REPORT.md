---
title: "MinHash for Efficient Agent Trajectories"
subtitle: "COMP 480/580, Assignment 2 — report"
author: "[Name, NetID]"
date: "November 2026"
---

**Status of the evidence.** No Gemini API key was available, so **no live LLM run was made**.
Every number below comes from an offline run and carries one of three labels.
**real**: produced by our unmodified code and graded by the real `verify.py` subprocess (policy
decisions, false reuses, content folds, lossless-reconstruction checks, MinHash overhead). Reuse
counts and recall are real for the history-only arm; in the other arms they also include reuses
of SIMULATED stand-in answers (Section 4.2). **SIMULATED**: the answer of a task the policy did *not* reuse, supplied by an
evaluation-only stand-in that returns the correct answer so that index-after-verify can be
exercised. **PROJECTED**: the agent cost (tokens, requests, tool calls, time) of a non-reused task,
taken from the mean of the real Spartacus loop driven by a scripted model (`offline-content`), with
time projected at 2.0 s per model request. Accuracy with content reuse cannot be measured offline.
Section 6 gives the exact command and an empty table for the live comparison.

# 1. Introduction

An agent pays for every model request, and each request re-sends the growing context. Two kinds of
redundancy are common: an incoming task may duplicate one that was already solved and verified, and
inside one run the agent may read files that are near-copies of files it has already seen. We
exploit both with MinHash: **task-level reuse** skips the whole agent run when a verified duplicate
exists, and **content-level reuse** sends a repeated tool output as a reference plus the exact line
differences. The handout's constraint drives the design: one wrong reuse is a failure, so both
layers default to abstaining, and the evaluation counts false reuses before savings.

# 2. Method

## 2.1 MinHash and LSH (`minhash.py`, 159 lines)

Text is lower-cased and split into alphanumeric tokens; shingles are 3 consecutive tokens. Each of
the 128 hash functions is $h_i(x) = (a_i x + b_i) \bmod (2^{61}-1)$ over a 64-bit blake2b base hash,
with $(a_i, b_i)$ drawn from `random.Random(580)`, so signatures are identical across processes. The
signature stores the per-function minimum, and $\hat J$ is the fraction of equal components
(standard error $\le 0.044$ at 128 functions). Banded LSH makes a pair with Jaccard $J$ a candidate
with probability $1-(1-J^r)^b$ (Figure 1, left). Only `hashlib` and `random` are used; the MinHash
logic itself is ours.

| use | b × r | threshold $(1/b)^{1/r}$ | P(cand) at J = 0.2 | 0.3 | 0.4 | 0.5 | 0.6 |
|---|---|---|---|---|---|---|---|
| tasks | 64 × 2 | 0.125 | 0.927 | 0.998 | 1.000 | 1.000 | 1.000 |
| tool outputs | 32 × 4 | 0.420 | 0.050 | 0.229 | 0.564 | 0.873 | 0.988 |

The two settings differ on purpose. Paraphrased duplicate *tasks* sit at $J \approx 0.2$–$0.4$
(Figure 1, right), so task retrieval must be permissive and the decision is left to later checks.
Tool outputs worth folding share most lines, so 32×4 keeps the shortlist short. On a synthetic
history, an LSH query takes 75 / 159 / 571 µs against 736 / 2,117 / 8,700 µs for brute force at
140 / 400 / 960 indexed records (`results/bench/bench.csv`).

![LSH S-curves for the two band settings (left). Right: CDF of exact $J$ between task pairs by kind,
from the datasets' public MANIFEST similarity bands (evaluation only; the core never reads it).
Paraphrase duplicates have $J < 0.4$; hard negatives spread over 0.5–1.0.](../results/figures/lsh_scurve.svg){width=90%}

## 2.2 Task-level reuse (`policy.py`, 495 lines)

**Why similarity is not sufficient.** Before fixing the policy we measured a similarity-only
baseline: reuse the top-1 history answer when $\hat J \ge \tau$ (`experiments/naive.py`, real
verifier, 110 builds). Its top-1 match is wrong at every $J$ level, including the top one: of the
1,164 tasks whose best match has $J \ge 0.9$, 157 would get a wrong answer (Figure 3). The datasets
are built so that a duplicate may be a paraphrase with low $J$, while a different item may differ
from a history record in one field or one sentence. Each dataset's `INSTRUCTIONS.md` has a
**Validation** section that says which fields identify the item. For 8 of the 10 datasets these
fields are *sufficient* ("Only when `scenario`, `kind` and `target` all match"); for tickets and
bugs they are "necessary, not sufficient: the same code on the same platform with a different story
is a different ticket". Our method therefore relies on similarity only where the instructions say
the key is not enough, and there only as one guard among several.

**Pipeline.** For each incoming task: (1) detect the dataset kind from field names; (2) build the
normalised *validation key* from the Validation fields (e.g. `E-1042` = `e1042`; `3.1.2` → series
`3.1`; `approved` ≡ `authorised`); (3) retrieve candidates from LSH 64×2 *and* the exact-key bucket
(`retrieval="union"`); (4) keep only candidates with an equal key; (5) apply the mode rule; (6)
require all passing candidates to agree on the answer (consensus); otherwise run the agent. Any
internal error also means "run the agent". The key functions (`DATASET_RULES` in `policy.py`, the
only dataset-specific code) are transcribed by hand from each dataset's INSTRUCTIONS Validation
section; a task of an unknown kind, or one whose key cannot be built, falls back to running the
agent. The mode is parsed at runtime from the staged
`INSTRUCTIONS.md`: *necessary* if the Validation section says "necessary, not sufficient" or two
same-key history records disagree, else *sufficient*. A new answer enters the index only through
`record(..., verified=True)`, i.e. after `verify.py` accepts it.

| guard (necessary mode unless noted) | what it stops |
|---|---|
| validation key equal (both modes) | flips of platform, error code, frame, series, scenario, target, DOI/title/author/venue/year |
| exact $J \ge \tau_{\text{eff}} = \max(0.70,\ \tau_{\text{hist}} + 0.10)$ | same-key tickets with a different story ($J$ 0.49–0.53 on shipped data, up to 0.56 on val) |
| cue signature equal (an empty cue matches only an empty cue) | a changed, added or removed cause phrase at any $J$ |
| or: equal non-empty *cue* signature and $J \ge 0.20$ | lets low-$J$ paraphrases through only when the cause words agree |
| identifier tokens equal | a different ticket or host id inside free text |
| consensus of all passing key-mates (both modes) | history twins with different verified answers |

$\tau_{\text{hist}}$ is the largest $J$ between two same-key history records with different answers
(0.531 on tickets, 0.233 on bugs, so $\tau_{\text{eff}} = 0.70$ on both). It raises the threshold
automatically, without labels, if a new environment has stronger twins. The cue lexicon (cause
phrases such as "network drive") is read from the INSTRUCTIONS resolution catalogue. Decisions use
the exact $J$ on the shortlist; $\hat J$ drives retrieval. On shipped data the 196 reuses split into
148 by key (sufficient mode), 31 by $\tau$ and 17 by cue.

**What MinHash does here, and what the key bucket does.** LSH 64×2 is the candidate generator: it
finds near-duplicates of any task without knowing the dataset, and on the two necessary-mode
datasets its shortlist is re-scored by exact $J$, which decides together with the cue. The exact-key
bucket is a recall safety net. On shipped data LSH alone finds 193 of the 196 reused matches (0
false); the bucket adds three sufficient-mode duplicates with $J \approx 0.1$, below where 64×2
banding is reliable (Section 4.4). Conversely, the bucket alone also gives 196, so on these
datasets the validation key, not the similarity score, carries the sufficient-mode decisions: their
$\tau_{\text{eff}}$ is 0, and the 148 `reuse:key` matches have exact $J$ from 0.07 to 1.0 (median
0.86; 26 below 0.3). We state this plainly because it is the main finding of Q2: similarity ranks
and retrieves, but on its own it does not decide.

## 2.3 Content-level reuse (`content.py`, 379 lines)

`content.py` wraps the Spartacus tools `read_file`, `grep`, `bash` and `list_files` under the same
names and specs, passed through `Harness(extra_tools=...)`; the harness is unchanged and C0 and C2
expose identical tool specs. Each output of the current trajectory is stored. A new output is
first checked for an exact repeat (by digest), then shingled and compared with the top-3 LSH (32×4)
candidates; for the best one we compute a line diff (`difflib`). The model receives either
`[reuse] identical to earlier tool result #3 (read_file a.md); treat this result as that full output.`
or a fold that lists only the changed lines, numbered as in the new file. A real example
(revisions, 2,186 → 414 chars):

```
[reuse] earlier tool result #1 (read_file policy/v01.md) with the changes below; every other
line is identical. This result is read_file policy/v02.md.
Only these lines differ (numbered as in this file): "N<TAB>text" replaces line N of #1.
3	Revision: v02. Effective: 2023-04-04. Owner: Chief Compliance Officer.
25	- **R2.** Requests under this policy are approved or declined within 2 working days of submission.
```

**Safety rules.** A fold is sent only if the output is $\ge$ 400 chars, it saves $\ge$ 200 chars
and $\ge$ 30 %, the reference chain has depth $\le$ 3, and the referenced output is still in the
context. Errors, blocked calls and truncated outputs pass through. On every call we check
`render(decode(fold)) == output`; on failure the original is sent. Because the diff is exact, every
changed number, identifier and `key=value` appears in the sent text (checked by a critical-token
audit). On context compaction, `attach` expands surviving folds back to full text.

# 3. Experimental setup

**Datasets evaluated (8).** tickets, bugs, docs, citations (record) and hosts, code, revisions,
logs (corpus). We take all four record datasets because they are where task reuse is decided,
including both necessary-mode datasets (tickets, bugs), which hold the hard negatives. Among the
corpus datasets, code, hosts and revisions are the cases where files are near-copies, and logs is
kept as the expected negative case for content reuse. configs and threads are reported in
Appendix A with the same code; they behave like hosts and logs respectively. All 10 datasets were
part of the validation split used to adopt policy flags, so configs and threads are not a clean
held-out check; the held-out evidence is the frozen test-seed split below.

**Configurations.** C0 baseline, C1 task reuse, C2 content reuse, C3 both, on the same tasks in the
same order. For live runs: model `gemini-3.5-flash-lite` through Spartacus, identical system and
task prompts, `MAX_TURNS = 40`, `BUDGET_TOKENS = 600000`.

**Offline protocol.** *offline-task*: the real policy processes the incoming tasks in `seq` order;
a reused answer is graded by `verify.py`; a non-reused task gets a SIMULATED answer and PROJECTED
costs; graded answers are then indexed. *offline-content*: the real Spartacus loop with a scripted
model whose call plan depends only on the workdir (`seq`: read every file once; `reread`: also
re-read two files and the history), so C0 and C2 make identical calls; input tokens are estimated
as chars/4. *replay*: every corpus file read through `content.py` in 10 shuffled orders, plus three
synthetic mutations per order (one digit, one identifier, one moved line).

**Splits and seeds.** MinHash seed 580 (sweep: 0–2). *shipped* = the provided data. *val* =
generated variants, seeds 2001–2010, and perturbed corpora 11–15, used once to adopt flags.
`make freeze` then recorded the SHA-256 of the three core files; *heldout* = variants 9001–9005 and
perturbations 901–905, generated only after the freeze and run once. Nothing was tuned afterwards,
with one exception made after review: the cue check was made symmetric (a task without a cue phrase
no longer matches a history record that has one; it closed an untested gap and changed no count on
shipped or val data). We re-froze and re-ran the heldout split once; its counts did not change.

**Metrics.** Accuracy (verifier pass rate); tool calls; model requests; input tokens; time per task
including index build, lookup/record and content processing. Reuse precision = correct/reuses;
recall = correct reuses / the MANIFEST duplicate count (public `counts.duplicates`), capped at 1:
a correct reuse beyond that count can only be a non-duplicate whose answer happens to be the same,
and the sweeps report it separately as `coincidental`. The sweep also reports an oracle-reusable
bound (tasks for which some same-key candidate's answer verifies: tickets 30 and bugs 25, against
28 and 24 duplicates). A false reuse is a reused answer that fails `verify.py`.

# 4. Results

## 4.1 Main comparison (shipped data, 8 datasets, 420 tasks)

| config | accuracy | false reuses | tool calls / task | requests / task | input tokens (total) | time / task (s) | MinHash overhead / task |
|----------|-------------|-----|----------|----------|-----------|-----|--------------|
| C0 baseline | SIM | – | 9.45 | 10.45 | 65.63M | 20.90 | – |
| C1 task reuse | SIM; 164/164 reused pass | **0** | 5.73 (−39.4 %) | 6.34 (−39.4 %) | 39.87M (−39.2 %) | 12.68 | 4.0 ms lookup + 3.3 ms index |
| C2 content reuse | live only | – | 9.45 | 10.45 | 62.29M (−5.1 %) | 21.25 | 340 ms content |
| C3 both | SIM; 164/164 reused pass | **0** | 5.73 | 6.34 | 37.87M (−42.3 %) | 12.89 | 4.1 ms + 206 ms |

Tool calls, requests and tokens of non-reused tasks are PROJECTED; time is PROJECTED (2.0 s per
request) plus the *measured* MinHash overhead. "SIM" means the offline accuracy is 1.0 by
construction and is not a result. What is real is that every one of the 164 reused answers passed
`verify.py`, so task reuse never lowered accuracy on these tasks. C2 cannot change tool calls or
requests offline, because the scripted model follows a fixed plan; it only shrinks what each call
returns. Over all 10 datasets (500 tasks) the totals are C0 91.34M, C1 55.30M (−39.5 %), C2 87.30M
(−4.4 %), C3 52.88M (−42.1 %) input tokens.

| dataset | n | C1 reuses (recall) | C0 tokens/task | C1 % | C2 % | C3 % | tool calls/task C0 / C1 | time/task (s) C0 / C1 / C2 / C3 |
|----------|----|--------------|----------|-----|-----|-----|--------------|--------------------|
| tickets | 70 | 26 (0.93) | 103k | 62.9 | 100.0 | 62.9 | 6.00 / 3.77 | 14.0 / 8.8 / 14.1 / 8.9 |
| bugs | 60 | 22 (0.92) | 145k | 63.3 | 100.0 | 63.3 | 6.00 / 3.80 | 14.0 / 8.9 / 14.2 / 9.0 |
| docs | 60 | 24 (1.00) | 108k | 60.0 | 100.0 | 60.0 | 6.00 / 3.60 | 14.0 / 8.4 / 14.2 / 8.5 |
| citations | 70 | 28 (1.00) | 181k | 60.0 | 100.0 | 60.0 | 7.00 / 4.20 | 16.0 / 9.6 / 16.4 / 9.9 |
| hosts | 40 | 16 (1.00) | 141k | 60.0 | 89.3 | 53.6 | 13.12 / 7.88 | 28.3 / 17.0 / 28.7 / 17.2 |
| code | 40 | 16 (1.00) | 248k | 60.0 | 79.1 | 47.4 | 17.82 / 10.69 | 37.7 / 22.6 / 38.1 / 22.9 |
| revisions | 40 | 16 (1.00) | 158k | 60.0 | 89.6 | 53.7 | 14.05 / 8.43 | 30.1 / 18.1 / 30.5 / 18.3 |
| logs | 40 | 16 (1.00) | 215k | 60.0 | 100.0 | 60.0 | 13.50 / 8.10 | 29.0 / 17.4 / 29.8 / 17.9 |

Token columns C1–C3 are % of C0; model requests fall in the same proportion as tool calls. Time for
C2/C3 adds the measured per-task content time of the stub run to the projected time.

![Input tokens per dataset as % of C0 (left; PROJECTED for non-reused tasks, real content folds).
The right panel is the offline accuracy, which is 1.0 by construction (SIMULATED stand-in) and is
shown only for completeness.](../results/figures/eff_vs_acc.svg){width=76%}

## 4.2 Reuse safety and generalisation (C1, real policy, real verifier)

| split (all 10 datasets) | builds | reuses | false | precision | recall |
|---|---|---|---|---|---|
| shipped | 1 | 196 | 0 | 1.000 | 0.980 |
| val (seeds 2001–2010) | 10 | 1,947 | 0 | 1.000 | 0.974 |
| heldout, after freeze (seeds 9001–9005) | 5 | 966 | 0 | 1.000 | 0.966 |
| shipped, no stand-in (history only) | 1 | 151 | 0 | 1.000 | 0.755 |

False reuses are real in every row: each reused answer is graded by `verify.py`. Reuse counts and
recall in the first three rows include reuses of SIMULATED stand-in answers (a task first answered
by the stand-in and then repeated); the last row has none. Recall is 1.0 on every sufficient-mode
dataset on every split. The misses are on tickets (0.93 /
0.84 / 0.82 on shipped / val / heldout) and bugs (0.92 / 0.97 / 0.93): duplicates whose $J$ is below
0.70 and whose cue words differ or are absent. The no-stand-in arm indexes only history and reused
answers (no agent answers), so it shows how much reuse comes from history alone.

**Comparison with similarity-only reuse** (`results/naive`, same builds, real verifier). At its
best $\tau$ per dataset, the naive baseline makes 154 reuses with **26 false** on shipped data and
1,106 reuses with **93 false** on val. At $\tau = 0.9$ on val it still makes 63 false reuses on docs,
27 on code, 21 on bugs, 18 on threads and 16 on citations. Its safe $\tau$ is 0.85–1.0, where recall
is only 0.40–0.57. Adding our key gate to the naive rule (naive+key) gives 1,893 reuses with 18
false on val, all on the necessary-mode datasets (bugs 14, tickets 4). The full policy makes
1,947 reuses with 0 false on the same builds.

![Similarity-only reuse over $\tau$, pooled over 110 builds: correct and false reuses (left),
precision and recall (right), with and without the validation-key gate. Real verifier; SIMULATED
stand-in only for the history growth of non-reused tasks.](../results/figures/naive_threshold.svg){width=90%}

## 4.3 Content reuse (C2 vs C0, real loop and real files)

| dataset | input tokens, `seq` | saved | saved, `reread` | replay: chars saved shipped / val / heldout |
|---|---|---|---|---|
| code | 9.90M → 7.83M | 20.9 % | 26.9 % | 69.5 / 68.2 / 68.1 % |
| hosts | 5.65M → 5.05M | 10.7 % | 20.4 % | 62.0 / 61.0 / 61.1 % |
| revisions | 6.32M → 5.66M | 10.4 % | 19.5 % | 66.7 / 63.7 / 63.9 % |
| logs | 8.62M → 8.62M | 0 % | 8.9 % | 27.1 / 27.1 / 27.1 % |
| tickets / bugs / docs / citations | unchanged | 0 % | 25.0 / 25.9 / 25.7 / 16.3 % | 59.1 / 59.1 / 62.8 / 52.7 % (shipped) |
| all 10 datasets | 91.34M → 87.30M | 4.4 % | 17.7 % | 46.2 % (10 datasets) / 42.8 / 42.8 % (6 corpus datasets) |

Round-trip failures and reconstruction failures are **0** in every run and split, and critical-token
coverage is 1.0 on every replay row (1,480 shipped, 7,200 val, 7,200 heldout rows). Replay saves
more than `seq` because it reads every file of a scenario, whereas the scripted plan reads only the
files one task needs.

![Cumulative input tokens per model request for one hosts task and one logs task, C0 vs C2
(offline-content, real loop). The gap opens with each folded read and compounds, because every later
request re-sends the shorter output.](../results/figures/content_cumulative.svg){width=46%}

## 4.4 Threshold analysis and ablations (policy sweep, shipped data)

The sweep (`results/sweep/<dataset>/sweep.csv`, 143 cells per dataset) varies $\tau$ with the
key gate on and off, banding, the cue path, the identifier check, a near-tie window, decision on
$J$ vs $\hat J$, retrieval, and the mode. The $\tau$ and $\hat J$ cells run MinHash seeds 0–2; the
other ablations use the shipped seed 580 only. All three seeds give identical results for every
gated cell; only the gate-off arm varies with the seed (citations at $\tau = 0$: 17 reuses / 14
false with seed 0, 6 / 5 with seed 1, 7 / 5 with seed 2), which is itself a hard-negative
illustration: without the key, the top LSH match of a citation is often a near-identical record
with a different verdict.

- **$\tau$ is flat on the 8 sufficient-mode datasets**, because the key decides there and
  $\tau_{\text{eff}} = 0$. This is the intended behaviour, not a lack of sensitivity.
- **tickets**: 27 reuses at $\tau \le 0.65$, 26 at 0.70, 22 at $\tau \ge 0.9$, all with 0 false
  (Figure 5). bugs stays at 22 for every $\tau$. We kept 0.70 rather than adopting 0.65, because the
  lower value was not validated on val and the gain is one task.
- **Mode ablation**: forcing sufficient mode gives tickets 33 reuses / **22 false** and bugs 30 /
  **6 false**; these are the only gated cells with any false reuse. Forcing necessary mode on code
  costs 6 of 16 reuses with no safety gain.
- **Cue path**: without it, tickets falls from 26 to 17 and bugs from 22 to 15 reuses (0 false either
  way). **Deciding on $\hat J$** instead of exact $J$: tickets 25 / 27 / 23 reuses for seeds 0 / 1 /
  2 instead of 26 (0 false), so exact re-scoring removes seed noise. The identifier check changes
  nothing on shipped data.
- **Retrieval** (Figure 6). With the shipped union (LSH 64×2 ∪ exact-key bucket) the 10 datasets
  make 196 reuses, 0 false. LSH 64×2 *alone* makes 193, 0 false: it misses three sufficient-mode
  duplicates whose shingle overlap is tiny (code `T-2a8e03` $J = 0.089$, hosts `T-c19bf7` 0.098,
  logs `T-139e21` 0.109; P(candidate) at $J = 0.1$ is 0.47). The key bucket alone also makes 196.
  With LSH alone the banding matters: 16×8 gives 136 reuses, 32×4 161, 64×2 193, 128×1 196, all
  0 false, which is the S-curve of Figure 1 at the low $J$ of paraphrases.

![tickets: correct and false reuses vs $\tau_{\text{necessary}}$, with the validation-key gate on
and off (shaded band = 3 MinHash seeds; dashed = chosen $\tau$).](../results/figures/threshold_tickets.svg){width=46%}

![Reuse recall per dataset by retrieval: LSH alone at four band shapes, the exact-key bucket alone,
and the shipped union (shipped data, seed 580, 0 false reuses in every bar).](../results/figures/retrieval_recall.svg){width=90%}

## 4.5 Overhead

Measured on the heldout run, which had the machine to itself: a lookup costs 3.9 ms on average
(2.3 ms citations to 6.8 ms bugs), and building the index from history takes 0.07–0.37 s per build.
A content fold costs 14.9 ms on average in replay (7.3 ms configs to 61 ms logs, where many attempts
abstain), and content processing adds 0.34 s per task in the C2 stub run on the 8 datasets. A reused
task saves a full projected agent run (14–38 s on these datasets), so the task-reuse overhead is
about three orders of magnitude below the time it saves. The shipped offline-task run, also re-run
alone, agrees: 4.0 ms per lookup and 3.3 ms of index build per task on the 8 datasets.

![MinHash overhead per task vs agent time saved (left; PROJECTED saving, measured overhead) and
lookup time vs index size, LSH vs brute force (right).](../results/figures/overhead_vs_saved.svg){width=90%}

# 5. Discussion

**Q1. When is task reuse beneficial?** When the incoming stream contains true duplicates of verified
tasks and the instructions identify the item by fields we can compare. A reused task costs 0 model
requests, 0 tool calls and 0 input tokens, so the duplicate removes the agent run entirely; on our
data about 40 % of tasks are reusable and C1 cuts every cost metric by 37–40 %. It pays off most on
sufficient-mode datasets (docs, citations, hosts, code, …), where the validation key is a complete
identity test and recall is 1.0 with 0 false reuses on all splits. On tickets and bugs the key is
only necessary, so reuse needs extra evidence and recall drops to 0.82–0.97. Reuse also needs a
verified answer to exist: with history alone recall is 0.755, because a second duplicate of a task
first seen in the stream can be reused only once the first copy has been answered and verified.

**Q2. Is high similarity sufficient for safe reuse?** No. A real hard negative from tickets:
`T-e08d15` and history `H-1b89e5` have the *same* product, error code (`E-1285`), platform and
subject, and identical greeting, versions and sign-off. Only one paragraph differs: *"The plan was
upgraded yesterday; the app still displays the old quota"* vs *"The team plan was bought for ten
seats; we have twenty people now"*. Exact $J = 0.528$ ($\hat J = 0.555$); the history answer
`R-17` fails `verify.py` for the new ticket. Our policy rejects it (`below-threshold`: $J <
\tau_{\text{eff}} = 0.70$ and no matching cue). Where the key is sufficient, hard negatives reach
much higher $J$: citations `T-25850c` vs `H-cf84aa` have $J = 0.933$ and differ only in the author
spelling *Petrv* / *Petrov*, which changes the verdict; hosts `T-45d76f` vs `H-219cd0` ($J = 0.931$)
are word-for-word identical requests about different snapshots (`FLT-1684` vs `FLT-1152`). Both
are stopped by the validation key; a threshold would have to exceed 0.93 to reject them, which would
also reject most true duplicates. Conversely, a real paraphrase duplicate, tickets `T-a1baca` /
`H-34d4de` ("the drive dropped out for a minute this forenoon" vs "briefly disconnected this
morning"), has $J = 0.205$ and is reused correctly through the equal-key, equal-cue path
("network drive").

**Q3. How does the threshold affect performance?** Lowering $\tau$ finds more duplicates and admits
more hard negatives (Figure 3): the similarity-only baseline goes from almost no false reuses at
$\tau \ge 0.95$ (recall about 0.44) to thousands at $\tau \approx 0$. One threshold is not right
for every dataset: the naive baseline's best $\tau$ on val is 0.60 for tickets, 0.75 for threads,
0.85 for revisions and 1.0 for bugs, and because duplicates ($J$ 0.1–0.4) and hard negatives ($J$
0.5–1.0) overlap, no single value is both safe and useful. In our method the *instructions*, not
per-dataset tuning, choose the regime: $\tau = 0$ behind an exact key where the key is sufficient,
and $\tau_{\text{eff}} = \max(0.70, \tau_{\text{hist}} + 0.10)$ with the cue path where it is not.
Within that regime tickets is not very sensitive: 27 → 26 → 22 reuses from $\tau = 0.65$ to 0.9,
always 0 false.

**Q4. When is content-level reuse effective?** When the agent reads several files that share most
of their lines. code saves 20.9 % of input tokens (`seq`) and 68–70 % of characters in replay;
revisions, hosts and configs save about 10.5 % and 61–67 %. Versioned documents and host
snapshots differ in a few lines, so a fold carries only those lines (2,186 → 414 chars in the
example above), and the saving compounds because every later request re-sends the shorter text
(Figure 4). It helps much less on logs (0 % `seq`, 27 % replay) and threads (0 %, 5 %): each log
file has unique timestamps and request ids on almost every line, so few 3-word shingles are shared.
In the `seq` run, 432 log outputs have no LSH candidate and 28 more give a diff below the savings
floor; e.g. `logs/search-06.log` is sent in full (7,342 chars, `below_floor`). Record datasets gain
only when the agent re-reads the same file (16–26 % in `reread`).

**Q5. Which optimisation is more valuable?** On these datasets, task reuse: it saves 39 % of
tokens, tool calls, requests and time, against 5 % of tokens and no change in calls for content
reuse, and its accuracy effect is verified offline (0 false in 3,109 reuses across splits). Content
reuse helps every corpus task a little, does not need duplicates in the stream, and is lossless by
construction, but its effect on accuracy depends on the model reading the diff format correctly,
which only live runs can measure. Its time cost (0.34 s per task) is not offset in our projection,
which charges a flat 2 s per request regardless of prompt length, so C2 projects as 1.7 % *slower*;
with a real provider, shorter prompts should lower latency and cost. The two combine well (C3:
−42 % tokens). We would prefer task reuse for repetitive ticket-style workloads with a clear
identity test, and content reuse for long multi-file sessions over versioned or templated files.

**Q6. What are the limitations of MinHash for agents?** (i) Lexical similarity is not task
equivalence: a one-letter change (Petrv/Petrov) or a different snapshot id makes a different task
at $J > 0.93$, and a paraphrase is the same task at $J = 0.2$. In our method the validation key
carries most of the safety, and it depends on the INSTRUCTIONS naming the right fields; MinHash
ranks candidates and decides only the necessary-mode cases. (ii) Recall on tickets (0.82–0.93) is
limited by paraphrases below $\tau$ without cue words. (iii) For content, shingle overlap fails on
log-like text where every line carries unique tokens, and there the overhead (about 61 ms of
content time per successful fold on logs, 49 ms per attempt, heldout replay) buys no saving in the `seq` plan. (iv) Where an exact identity key exists, it finds every duplicate that
LSH finds and three more (Section 4.4); LSH's contribution is dataset-independent candidate
generation at 10–15× the speed of brute force, and the similarity ranking that the necessary-mode
datasets need. Alone, LSH loses the lowest-$J$ duplicates unless the banding is very permissive. **One improvement:** a semantic check
on the gated shortlist, e.g. comparing the cause sentences of two same-key tickets with an embedding
model, only for pairs with $0.2 \le J < 0.7$. It would target the paraphrases tickets currently
misses, while the key gate and index-after-verify stay unchanged.

# 6. Live results (pending API key)

Not run: no API key was available. Besides replacing the SIMULATED/PROJECTED cells, a live run is
needed to check that the model reads `[reuse]` folds correctly, and to capture any effect of content
reuse on the number of calls, which the fixed stub plan cannot show. Commands, from `submission/`:

```sh
GEMINI_API_KEY=... python3 -B -m experiments run --mode live --datasets main8 \
    --configs C0,C1,C2,C3 --limit 3 --out results/live_smoke      # smoke test
GEMINI_API_KEY=... python3 -B -m experiments run --mode live --datasets main8 \
    --configs C0,C1,C2,C3 --out results/live                      # full comparison
python3 -B -m experiments report results/                         # tables, McNemar, figures
```

| config | accuracy [95 % CI] | McNemar p vs C0 | tool calls / task | requests / task | input tokens | time / task (s) | overhead (ms) |
|---|---|---|---|---|---|---|---|
| C0 | | – | | | | | |
| C1 | | | | | | | |
| C2 | | | | | | | |
| C3 | | | | | | | |

# 7. Reproduction

Python ≥ 3.10 (tested on 3.11 and 3.14), standard library only; Spartacus and the assignment repository cloned next to
`submission/` (or set `A2_SPARTACUS` and `A2_DATASETS`). From `submission/`, exactly as run for
this report:

```sh
python3 -B -m unittest discover -s tests                   # 244 tests, 1 skipped
python3 -B -m experiments run --mode offline-content --datasets all10 --configs C0,C2 \
    --profile seq --out results/offline_content
python3 -B -m experiments run --mode offline-content --datasets all10 --configs C0,C2 \
    --profile reread --out results/offline_content_reread
python3 -B -m experiments run --mode offline-task --datasets all10 --configs C0,C1,C2,C3 \
    --out results/offline_task
python3 -B -m experiments run --mode offline-task --datasets all10 --configs C1 \
    --standin none --out results/offline_task_nostandin
python3 -B -m experiments replay --datasets all10 --orders 10 --out results/replay
for d in tickets bugs docs citations hosts code revisions logs configs threads; do
  python3 -B -m experiments sweep --datasets $d --variants default --minhash-seeds 0-2 \
      --out results/sweep/$d
done
python3 -B -m experiments bench --out results/bench
python3 -B -m experiments variants --seeds 2001-2010
python3 -B -m experiments perturb --seeds 11-15
python3 -B -m experiments run --mode offline-task --datasets all10 --variants val --configs C1 \
    --out results/val
python3 -B -m experiments replay --perturbed --seeds 11-15 --out results/replay_val
python3 -B -m experiments naive --datasets all10 --splits default,val --out results/naive
python3 -B -m experiments freeze                           # results/FROZEN.json
python3 -B -m experiments variants --seeds 9001-9005
python3 -B -m experiments perturb --seeds 901-905
python3 -B -m experiments run --mode offline-task --datasets all10 --variants test --configs C1 \
    --out results/heldout
python3 -B -m experiments replay --perturbed --seeds 901-905 --out results/replay_heldout
python3 -B -m experiments report results/                  # tables.md, examples.md, figures/
report/build_pdf.sh                                        # this PDF
```

**Held-out tasks.** To run on other datasets, point `A2_DATASETS` at a directory laid out like
`assignment2/datasets/` (or pass build directories, each with an `env/`, through `--variants`):

```sh
A2_DATASETS=/path/to/datasets GEMINI_API_KEY=... python3 -B -m experiments run --mode live \
    --datasets main8 --configs C0,C1,C2,C3 --out results/ta
GEMINI_API_KEY=... python3 -B -m experiments run --mode live --datasets main8 \
    --variants /path/to/tickets-x,/path/to/hosts-y --configs C0,C1,C2,C3 --out results/ta
```

With your own runner, the two layers are three calls: `pol = policy.TaskReusePolicy(env_dir)`,
then per task `d = pol.lookup(task)` (use `d.answer` iff `d.action == "reuse"`, else run the agent)
and `pol.record(task, answer, verified=<verify.py passed>)`; for content reuse,
`cr = content.ContentReuse()`, `Harness(workdir, extra_tools=cr.tools(workdir),
enable_subagents=False, ...)`, then `cr.attach(harness)`.

Seeds: MinHash 580 (sweep 0–2), stand-in 0, replay 0, variants 2001–2010 and 9001–9005,
perturbations 11–15 and 901–905. Frozen core hashes (`results/FROZEN.json`, 2026-11-12T10:46:58Z, re-frozen after the cue fix):
`minhash.py` `25582d17…`, `policy.py` `e0f6eedc…`, `content.py` `f1b8dd72…`; test-split runs refuse
to start if a core file has changed. The core files never open `hidden/`, `MANIFEST.json` or
`verify.py` (checked by `tests/test_rules.py`).

\newpage

# Appendix A. All 10 datasets

| dataset | mode | C1 shipped: reuses / false / recall | val | heldout | C2 tokens saved `seq` / `reread` | replay chars saved (shipped) |
|---|---|---|---|---|---|---|
| tickets | necessary | 26 / 0 / 0.929 | 234 / 0 / 0.836 | 115 / 0 / 0.821 | 0 / 25.0 % | 59.1 % |
| bugs | necessary | 22 / 0 / 0.917 | 233 / 0 / 0.971 | 111 / 0 / 0.925 | 0 / 25.9 % | 59.1 % |
| docs | sufficient | 24 / 0 / 1.0 | 240 / 0 / 1.0 | 120 / 0 / 1.0 | 0 / 25.7 % | 62.8 % |
| citations | sufficient | 28 / 0 / 1.0 | 280 / 0 / 1.0 | 140 / 0 / 1.0 | 0 / 16.3 % | 52.7 % |
| hosts | sufficient | 16 / 0 / 1.0 | 160 / 0 / 1.0 | 80 / 0 / 1.0 | 10.7 / 20.4 % | 62.0 % |
| code | sufficient | 16 / 0 / 1.0 | 160 / 0 / 1.0 | 80 / 0 / 1.0 | 20.9 / 26.9 % | 69.5 % |
| revisions | sufficient | 16 / 0 / 1.0 | 160 / 0 / 1.0 | 80 / 0 / 1.0 | 10.4 / 19.5 % | 66.7 % |
| logs | sufficient | 16 / 0 / 1.0 | 160 / 0 / 1.0 | 80 / 0 / 1.0 | 0 / 8.9 % | 27.1 % |
| configs | sufficient | 16 / 0 / 1.0 | 160 / 0 / 1.0 | 80 / 0 / 1.0 | 10.4 / 19.0 % | 63.3 % |
| threads | sufficient | 16 / 0 / 1.0 | 160 / 0 / 1.0 | 80 / 0 / 1.0 | 0 / 2.9 % | 5.2 % |
| **all** | | **196 / 0 / 0.980** | **1,947 / 0 / 0.974** | **966 / 0 / 0.966** | **4.4 / 17.7 %** | **46.2 %** (10 datasets) |

Similarity-only baseline at its best $\tau$ (maximising correct − false), reuses / false. Shipped:
tickets 0.20, 63 / 22; bugs 0.85, 13 / 1; threads 0.70, 13 / 2; revisions 0.80, 10 / 1; the other
six datasets 0 false at $\tau$ 0.90–1.00. Val: tickets 0.60, 260 / 58; threads 0.75, 128 / 28;
revisions 0.85, 89 / 7; bugs 1.00, 100 / 0.

Per-fold content time (heldout replay, ms): configs 7.3, revisions 8.2, hosts 11.0, code 11.2,
threads 42, logs 61. Per-lookup time (heldout, ms): citations 2.3; hosts, code, configs, revisions,
threads and logs 2.8–3.2; tickets 4.1; docs 6.3; bugs 6.8.

# Appendix B. Decision-log examples (shipped, C1)

Reason codes: `reuse:key` 148 (sufficient mode), `reuse:tau` 31, `reuse:cue` 17. A `reuse:cue` row:
`{"tid": "T-a1baca", "matched_id": "H-34d4de", "mode": "necessary", "J": 0.205, "Jhat": 0.172,
"q_cue": ["network drive"], "n_lsh": 15, "reason": "reuse:cue"}`. A rejected hard negative:
`{"tid": "T-e08d15", "cand_id": "H-1b89e5", "key_match": true, "J": 0.528, "reason":
"below-threshold", "verdict": false}` (`results/examples.md`). Full logs are in each
`results/<run>/rows.jsonl`.
