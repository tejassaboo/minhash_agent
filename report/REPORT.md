---
title: "MinHash for Efficient Agent Trajectories"
subtitle: "COMP 480/580, Assignment 2 — report"
author: "Tejas Saboo (tss10)"
date: "December 2026"
---

**Code:** <https://github.com/tejassaboo/minhash_agent> (reproduction commands in Section 6)

# 1. Summary

We add two MinHash layers to the unmodified Spartacus agent. **Task-level reuse** returns the
verified answer of a duplicate task without running the agent. **Content-level reuse** replaces a
repeated tool output with a reference to the earlier output plus the exact lines that differ.

On 420 tasks from 8 datasets with `gemini-3.5-flash-lite`, task reuse answered 160 tasks without
running the agent, with 0 false reuses. The baseline spent 39.8 % of its input tokens on those
tasks and got 12 of them wrong, so reuse removes 39.8 % of input tokens and adds 2.9 points of
verified accuracy. Content reuse is lossless. On recorded live trajectories the shipped version
removes 18.4 % of the context the model re-reads, and we found no evidence that it harms accuracy;
its effect on a live token total is within run-to-run noise. Both layers fall back to the normal
agent or the original output whenever a check fails.

# 2. Methodology

**MinHash and LSH (`minhash.py`).** Text is lower-cased and split into alphanumeric tokens; a
shingle is 3 consecutive tokens. Each of the 128 hash functions is
$h_i(x) = (a_i x + b_i) \bmod (2^{61}-1)$ over a 64-bit blake2b hash of the shingle, with
$(a_i, b_i)$ drawn from `random.Random(580)`. The signature keeps the minimum per function, and
$\hat J$ is the fraction of equal components. Banded LSH uses 128 bands × 1 row for tasks and
32 × 4 for tool outputs. With 128 × 1 a record becomes a candidate with probability
$1 - (1 - J)^{128}$, above 0.999 even at $J = 0.07$, the lowest similarity of a true duplicate we
reused. No MinHash library is used: the file imports only `hashlib`, `random` and `re`.

**Task-reuse policy (`policy.py`): when is similarity sufficient?** Never on its own: on these
datasets hard negatives are more similar than many true duplicates (Q2). A verified answer is
reused only if a candidate retrieved by MinHash is the same item under the identity rule that the
dataset states in the Validation section of its `INSTRUCTIONS.md`, and, where that rule says it is
not enough, also tells the same story. Otherwise the agent runs. For each incoming task:

1. Build the *key*: the normalised Validation fields (for tickets: product, error code, platform). One
   extractor per schema (`DATASET_RULES`) is transcribed from the Validation section; the schema is
   detected from the record's field names.
2. Retrieve candidates from the MinHash/LSH index of verified records. This is the only retriever.
3. Discard candidates whose key differs (the *key gate*).
4. Apply the mode, which is parsed from `INSTRUCTIONS.md` at runtime.
   - *Sufficient* (docs, citations, hosts, code, revisions, logs): the instructions say a key match
     identifies the item, so a key-equal candidate passes.
   - *Necessary* (tickets, bugs): the instructions call the key "necessary, not sufficient". The
     story must then match too. Two exact checks come first: the candidate must contain the same
     identifier tokens (such as `E-1285`) and the same *cue set*. The cue set is the set of
     phrases the instructions emphasise as causes (for tickets, *captive portal* or *antivirus*)
     that occur in the text; an empty set matches only an empty set. The candidate then passes on
     exact $J \ge \tau$, or on $J \ge 0.20$ when the shared cue set is non-empty. Here
     $\tau = \max(0.70,\ J_{\text{twin}} + 0.10)$, where $J_{\text{twin}}$ is the highest $J$
     between two same-key history records with different answers. A dataset whose history holds
     such twins is put in necessary mode even if its instructions do not say so.
5. Reuse only if every passing candidate, and in sufficient mode every other same-key record, gives
   the same answer. Unknown schemas and internal errors run the agent.

**Index after verification:** a new answer is indexed only through `record(..., verified=True)`,
after `verify.py` passes. The policy opens only `INSTRUCTIONS.md`, `history.jsonl` and `db.json`. It never reads `hidden/`,
`MANIFEST.json` or `verify.py`, and the code contains no answers or task ids.

**Duplicates vs hard negatives.** In sufficient mode the key decides because it is the rule the
task itself provides, and because similarity cannot: hard negatives there reach $J = 0.93$ while true duplicates go down to
$J = 0.07$. In necessary mode the similarity and cue guards do the work: forcing sufficient mode on
tickets and bugs gives 22 and 6 false reuses in the offline sweep, against 0 with the guards. The
thresholds follow from the data, not from a per-dataset search. Same-key pairs with different
answers reached at most $J = 0.57$ across the provided and validation builds, so 0.70 leaves a
margin above them; on the provided data $J_{\text{twin}} = 0.53$ (tickets) and 0.23 (bugs), so
$\tau = 0.70$. The 0.20 floor admits paraphrased duplicates ($J$ about 0.2–0.35) that name the
same cause, and rejects pairs that share only boilerplate. Both values were fixed before the
held-out builds were generated.

**Content reuse (`content.py`).** The tools `read_file`, `grep`, `bash` and `list_files` are
wrapped under the same names and passed through `Harness(extra_tools=...)`. Every output of the
trajectory is stored. A *fold* is a tool output sent as a short note that points to an earlier
output of the same trajectory. There are three kinds:

- *Exact repeat:* a one-line note naming the earlier result.
- *Diff fold:* the top-3 candidates from the 32 × 4 LSH index over word shingles are line-diffed.
  The note names the earlier result and lists only the changed lines.
- *Containment fold:* for an output whose lines already appeared in a larger earlier output, such
  as a grep of a file that was read. Each output's set of lines gets a second MinHash signature in
  a 128 × 1 index, and candidates are ranked by estimated containment
  $\hat C = \hat J(|A|+|B|) / ((1+\hat J)|A|)$. A line equal to line $m$ of the reference is sent
  as the marker `=m`; every other line is sent verbatim.

MinHash only selects the reference. The exact line comparison decides what is sent, so every
changed number, identifier and `key=value` reaches the model. Diff and containment folds reference
only outputs the model received in full, so it never composes a chain of diffs. **Fallback:** the
original output is returned if it is under 400 characters, if the fold saves less than 200 characters or
30 %, if the referenced output has left the context, if the output is an error or truncated, or if
rebuilding the output from the fold does not reproduce it exactly.

**Files beyond the three.** The method is entirely in `minhash.py`, `policy.py` and `content.py`,
which import only the standard library and each other. The handout provides no runner, so
`experiments/` stages each task, runs the agent, grades it with the unmodified `verify.py` in a
subprocess and records the metrics; `tests/` holds the unit tests and `results/` the rows behind
every number here. Spartacus, the datasets and the verifiers are untouched; we use the harness's
own `extra_tools=` and `policy=` options. Two runtime hooks remain: `content.attach()` wraps the
harness's `_before_turn` so that folds are expanded again after context compaction, and the
runner wraps `provider.complete` only to count tokens and time.

# 3. Experimental setup

- **Datasets (8):** tickets, bugs, docs, citations (record) and hosts, code, revisions, logs
  (corpus); 420 incoming tasks, 168 of them duplicates. We left out configs and threads, which
  behave offline like hosts and logs (16 of 16 duplicates reused, 0 false; scripted content saving
  10.6 % and 0.1 %).
- **Configurations:** C0 baseline, C1 task reuse, C2 content reuse, C3 both. All use the same tasks
  in the same order, `gemini-3.5-flash-lite`, identical prompts, `MAX_TURNS = 40`,
  `BUDGET_TOKENS = 600000` and MinHash seed 580.
- **Metrics:** accuracy is the `verify.py` pass rate (Wilson 95 % interval, exact McNemar test
  against C0). Tool calls, model requests and input tokens are as reported by the harness and the
  provider. Time is wall-clock per task and includes the overhead. Overhead is policy lookup and
  record time plus content-processing time; the one-off index build is reported separately.
- **Offline experiments** (threshold sweep, validation and held-out builds) run the real policy and
  the real `verify.py` with no model. A task the policy does not reuse is then answered by a
  stand-in, `experiments/standin.py`, which copies the correct answer from the dataset's hidden
  labels so that later tasks can be indexed after verification. This is the only use of hidden
  labels in the repository: the three method files never import the stand-in or open `hidden/`,
  and no live number involves it. We report only reuse and false-reuse counts from these runs.

Three live runs are used, and they are not interchangeable:

| run | what | route | content version |
|---|---|---|---|
| main (`results/live`) | C0–C3, 420 tasks each, 1 repetition | Gemini API | v1 (no containment) |
| logged (`results/live_content_log`) | C0 and C2 interleaved, revisions + code, 80 tasks each | Gemini API | v1 |
| v2 (`results/live_content_v2`) | 68 recorded C2 trajectories replayed offline; live screen on revisions + tickets, 60 tasks per arm | OpenRouter | v1 vs v2 |

Three limits of this evidence follow.

1. *Drift in the main run.* Each configuration ran in its own time window (C2 and C3 were re-run
   with fewer workers after API credits ran out), and the agent's behaviour drifted between
   windows. Section 4 therefore gives the main run as observed and, separately, the effect of
   task reuse without drift. The runner now interleaves configurations.
2. *Content v2 has no full live run on the Gemini API.* The main run used content v1; the shipped
   `content.py` is v2. The v2 runs used OpenRouter because the direct credits were gone. The model
   id is the same, but accuracy on that route is lower (C2 on revisions: 11/20 against 35/40
   direct), so v2 numbers are compared only with each other.
3. *The task retriever changed after the main run.* The main run retrieved with LSH 64 × 2 plus
   all records with an equal key; the shipped policy retrieves with LSH 128 × 1 only. All 8,000
   offline task-reuse rows (provided, validation and held-out builds) are identical before and after.

# 4. Results

**Efficiency vs correctness: main run, as observed.** Differences from C0 in this table include
drift between time windows; input tokens are totals over the 420 tasks.

| config | accuracy [95 % CI] | $p$ vs C0 | reuses (false) | tool calls / task | requests / task | input tokens | time / task | overhead / task |
|---|---|---|---|---|---|---|---|---|
| C0 baseline | 0.862 [0.826, 0.892] | – | – | 12.51 | 13.51 | 64.99M | 13.51 s | – |
| C1 task | 0.933 [0.905, 0.953] | 0.0001 | 160 (0) | 8.05 | 8.67 | 29.73M | 8.81 s | 4.4 ms |
| C2 content | 0.869 [0.833, 0.898] | 0.79 | – | 13.14 | 14.14 | 69.66M | 12.73 s | 103 ms |
| C3 both | 0.898 [0.865, 0.923] | 0.053 | 160 (0) | 8.47 | 9.09 | 38.27M | 8.46 s | 63 ms |

![Input tokens per dataset as % of C0 (left) and verifier accuracy (right), main live run as
observed.](../results/figures/eff_vs_acc.svg){width=72%}

**Task reuse without drift.** C1 reused 160 of the 168 duplicates (113 by key, 30 by threshold, 17
by cue), and every reused answer passed `verify.py`. A reused task costs no model request, so the
effect of reuse is exactly what the baseline spent on those 160 tasks:

| | C0, all 420 tasks | C0, the 160 reused tasks | removed by reuse |
|---|---|---|---|
| input tokens | 64.99M | 25.86M | 39.8 % |
| model requests | 5,676 | 2,054 | 36.2 % |
| tool calls | 5,256 | 1,894 | 36.0 % |
| time | 5,675 s | 2,005 s | 35.3 % (the 160 lookups take 0.7 s) |
| correct answers | 362 | 148 | +12, or +2.9 points |

These are our headline figures. The observed C1 row is better than this (−54.3 % tokens, accuracy
0.933), and the excess is drift, not reuse. On the 260 tasks that C1 did not reuse, C1 runs the
same agent as C0, and C2 and C3 differ only by content reuse, yet 214 (C0), 232 (C1), 217 (C2)
and 218 (C3) passed: the agent behaved differently in the C1 window. As a proxy we count tasks
with a jump of 7k or more estimated tokens between two requests, the size of a whole
`history.jsonl` read. Such a jump occurs in 118 of these tasks in C0 and in 78 in C1, and C0 tasks
with a jump pass 69 % of the time against 94 % without. For the same reason we do not read C3's
lower accuracy than C1 as an effect of content reuse: on these 260 tasks C3 agrees with C0 and
C2, and C1 is the outlier.

**Performance across datasets** (observed token totals are in Figure 1):

| dataset | n | duplicates reused | C0 tokens removed by reuse | accuracy % C0 / C1 / C2 / C3 |
|---|---|---|---|---|
| tickets | 70 | 25 of 28 | 30.0 % | 84.3 / 92.9 / 90.0 / 85.7 |
| bugs | 60 | 22 of 24 | 45.6 % | 78.3 / 90.0 / 70.0 / 86.7 |
| docs | 60 | 24 of 24 | 44.1 % | 90.0 / 100 / 98.3 / 98.3 |
| citations | 70 | 28 of 28 | 38.3 % | 78.6 / 88.6 / 78.6 / 81.4 |
| hosts | 40 | 16 of 16 | 49.9 % | 97.5 / 100 / 100 / 100 |
| code | 40 | 14 of 16 | 34.7 % | 75.0 / 82.5 / 70.0 / 82.5 |
| revisions | 40 | 15 of 16 | 33.4 % | 95.0 / 95.0 / 95.0 / 90.0 |
| logs | 40 | 16 of 16 | 39.4 % | 100 / 100 / 100 / 100 |

**Content reuse.** Its effect on a live token total is small next to run-to-run noise. In the main
run C2 made 261 folds in 87 of 420 tasks with no reconstruction failure, yet C2 − C0 was +11.1k
tokens per task with a 95 % interval of [−17.7k, +39.9k]; the 333 tasks with no fold alone added
1.85M tokens. We therefore measure the saving inside each trajectory: for every fold, the
characters saved times the number of later requests that carried the folded output.

- *v1, logged run (Gemini API, interleaved).* C0 passed 66 of 80 and C2 passed 64 ($p = 0.62$).
  Input tokens were 10.87M and 10.63M. The in-trajectory saving is 529k tokens, 4.7 % of what C2
  would otherwise have sent (7.8 % on revisions, 2.9 % on code).
- *v2, replay of 68 recorded trajectories (OpenRouter).* The same tool outputs, in the same order,
  go through the old and the new `content.py`; the saving is a share of all context characters.
  There were 0 round-trip failures. The gain is 61 containment folds, 51 of them on tickets: greps
  and reads whose lines, mostly `history.jsonl` records, an earlier output had already shown.
  Revisions loses about one point, because v2 never diffs against a diff.

| replay | tickets (20) | bugs (8) | code (20) | revisions (20) | all 68 |
|---|---|---|---|---|---|
| v1 (exact + diff) | 18.9 % | 4.1 % | 3.9 % | 7.2 % | 13.3 % |
| v2 (+ containment) | 27.0 % | 5.7 % | 4.1 % | 6.1 % | 18.4 % |

- *v2, side-by-side screen (OpenRouter, 60 tasks per arm).* The old code passed 25 and the new code
  32 (discordant pairs 10 vs 17, $p = 0.25$): no evidence of harm, and not evidence of an
  improvement. In-trajectory savings were 20.2 % and 20.3 %. Live input tokens were 11.0M (old)
  and 12.3M (new); an earlier run of the new arm gave 9.5M and 25/60. The screened build did not yet let an exact repeat name an earlier fold (revisions:
  22 → 1 exact folds). The shipped build restores them (80 of 80 in the replay) but has not itself
  been run live, so its accuracy is untested on a live agent.

**Impact of the similarity threshold.** In the offline sweep, tickets makes 27 reuses at
$\tau = 0.65$, 26 at 0.70 and 22 at $\tau \ge 0.9$, all correct. With the key gate removed and
the rest of the policy unchanged, $\tau = 0.9$ still admits 4 false reuses on tickets and 11 on
bugs. A rule that uses similarity alone at $\tau = 0.9$ makes 13 false reuses on our 8 datasets
(`results/naive`). Over the provided build plus 10 validation and 5 held-out generated builds of
all 10 datasets, the policy made 3,109 reuses with 0 false.

![tickets: correct and false reuses vs $\tau$, key gate on and off (offline sweep; dashed = chosen
$\tau$).](../results/figures/threshold_tickets.svg){width=40%}

**Overhead vs savings.**

| layer | overhead | what it buys |
|---|---|---|
| task reuse (C1, main run) | 4.4 ms per task (1.9 s in all), plus 1.6 s of index build, once | 2,005 s and 25.86M tokens of agent runs |
| content v1 (C2, main run) | 103 ms per task (0.8 % of wall time) | 4.7 % in-trajectory (logged run) |
| content v2 (screen) | 183 ms per task (0.4 % of wall time) | 20.3 % in-trajectory (screen) |

# 5. Discussion

**Q1. When is task reuse beneficial?** When the stream contains true duplicates of verified tasks
and the instructions name fields that identify the item. Here 38 % of the tasks were reused.
*Most suitable* are the sufficient-mode datasets, where the key alone identifies the item: docs,
citations, hosts and logs reused every duplicate. Tickets and bugs need the story to match too
and miss 5 of 52 duplicates. *A duplicate eliminates the agent run entirely* when a verified
record with the same key passes the policy: the stored answer is returned with 0 requests, 0 tool
calls and 0 input tokens, in about 5 ms instead of 12.5 s. Accuracy also rises (+2.9 points),
because a reused answer is already verified and the baseline got 12 of these tasks wrong.

**Q2. Is high similarity sufficient for safe reuse?** No. In citations, task `T-25850c` and history
record `H-cf84aa` have $J = 0.933$ and differ only in an author spelling (*Petrv* / *Petrov*) that
changes the verdict. The author pairs are part of the validation key, so the keys differ and the
candidate is discarded before similarity is consulted. In tickets, `T-e08d15` and `H-1b89e5` share
product, error code (`E-1285`), platform, subject, greeting and sign-off; only the middle paragraph
differs ("the plan was upgraded yesterday" vs "bought for ten seats; we have twenty people now"). The key is
equal and $J = 0.528$, yet the history answer `R-17` fails the verifier. The policy rejects it
because the cue sets differ (the record names *team plan*, the task no cue) and $J < 0.70$. In the
other direction, tickets `T-a1baca` / `H-34d4de` are a true paraphrase at $J = 0.205$, reused
correctly because both name *network drive*.

**Q3. How does the threshold affect performance?** Lowering $\tau$ finds more duplicates and admits
more hard negatives. On tickets with the key gate off, $\tau = 0.5$ gives 39 reuses with 7 false
and $\tau = 0.9$ gives 32 with 4. A single threshold does not fit every dataset, because duplicates
($J$ from 0.07) and hard negatives ($J$ up to 0.93) overlap. The similarity-only rule is safe only
at $\tau$ = 0.85–1.0 depending on the dataset, where its recall is 0.42–0.57. In our method the
instructions select the regime: no threshold behind a sufficient key, and 0.70 plus the cue path
where the key is only necessary. Behind the key gate the threshold matters little: tickets goes
from 27 to 22 reuses over the whole range, always with 0 false.

**Q4. When is content-level reuse effective?** When later tool outputs repeat lines the model has
already seen, and many later requests carry them.

- *Helps: tickets.* Later greps and reads return `history.jsonl` records an earlier output already
  showed. The in-trajectory saving (Section 4) is 27.0 %, up from 18.9 % without containment folds.
- *Helps: versioned or templated files read whole.* Revisions and code fold through line diffs
  (6.1 % and 4.1 % on the recorded trajectories). With a scripted agent that reads every file once,
  code saves 21.0 % of input tokens, hosts 11.0 % and revisions 9.0 %.
- *Little benefit: logs.* The same scripted agent saves 0.8 %, because every log line carries its
  own timestamp and request id, so whole lines rarely repeat.
- *Little benefit: the first read of `history.jsonl`.* By the token-jump measure of Section 4, 53 %
  of C0's estimated input tokens come from one whole read of that file, which every later request
  carries again. A first read has nothing earlier to fold against: the four record datasets save
  0 % with the scripted single-read agent.

**Q5. Which optimization is more valuable?** Task reuse.

| | task reuse | content reuse |
|---|---|---|
| correctness | 0 false in 160 reuses; +2.9 points | no change found ($p = 0.62$ for v1, $p = 0.25$ for the screened v2 build) |
| input tokens | −39.8 % of all tokens | 18.4 % of the context inside recorded trajectories |
| tool calls, requests | −36 % | cannot remove any |
| time | −35 % | no measurable change |
| overhead | 4.4 ms per task | 103–183 ms per task |

The two token figures are not on the same scale: the first is a share of all tokens, the second a
share of one trajectory's context. We prefer task reuse whenever items repeat and an identity
rule exists, and content reuse when every task is new but a long session re-reads the same files.

**Q6. What are the limitations of MinHash for agents?** Lexical similarity is not task equivalence:
one changed letter makes a different task at $J = 0.93$, and a paraphrase is the same task at
$J = 0.2$. Our safety therefore rests mostly on the validation key, which needs the instructions to
name the right fields and an extractor written per schema. MinHash retrieves, and decides only in
necessary mode. Recall on tickets and bugs is limited by paraphrases below $\tau$ that share no
cue words. *Overhead:* a task lookup costs 4.4 ms against about 13 s for an agent run, so it pays
even when duplicates are rare. Content reuse costs 103–183 ms per task and returns nothing when
the dominant output is read once, as `history.jsonl` often is. *Improvement:* a semantic check, such as an embedding comparison
of the cause sentences, applied only to same-key pairs with $0.2 \le J < 0.7$, to recover the
paraphrases the necessary-mode datasets miss.

# 6. Reproduction

The runner needs Python ≥ 3.10 and the standard library only. Clone Spartacus and the assignment
repository next to `submission/` (or set `A2_SPARTACUS` and `A2_DATASETS`). From `submission/`:

```sh
make test                          # 256 unit tests (1 skipped), about 1 minute, no network
GEMINI_API_KEY=... make live       # C0-C3 on the 8 datasets, interleaved (results/live)
make sweep naive                   # threshold sweep, similarity-only baseline
make offline-content offline-task val freeze heldout   # offline numbers
make report pdf                    # results/tables.md, figures/, this PDF

# logged content run (v1)
python3 -B -m experiments run --mode live --datasets revisions,code --configs C0,C2 \
    --workers 4 --out results/live_content_log

# content v2: record traces, then replay them through old (a67fbef) and new content.py
M=openrouter/google/gemini-3.5-flash-lite
A2_TRACE_DIR=.cache/trace_live/traces python3 -B -m experiments run --mode live \
    --datasets revisions,code,tickets --configs C2 --limit 20 --model $M --out .cache/trace_live
A2_TRACE_DIR=.cache/trace_live/traces python3 -B -m experiments run --mode live \
    --datasets bugs --configs C2 --limit 8 --model $M --out .cache/trace_live_bugs
python3 -B results/live_content_v2/replay_traces.py

# content v2 screen: the same command at a67fbef (old) and at HEAD (new), run concurrently
git worktree add ../old a67fbef      # then run the line below in ../old and in submission/
python3 -B -m experiments run --mode live --datasets revisions,tickets --configs C2 --limit 30 \
    --workers 4 --model $M --no-freeze-check --out .cache/screen
```

`make report` regenerates every derived Section 4 number from the committed rows; in
`results/tables.md` they are under "Task reuse without drift", "History-read drift proxy" and
"In-trajectory content saving".
`make -n <target>` prints the underlying commands. `make live` runs the shipped, interleaved code, so it
will not reproduce the as-observed table exactly (`results/live/meta.json` records how that run was
merged). The raw v2 traces are not published: some contain the agent's `env` output.

**Seeds:** MinHash 580 (sweep 0–2); variant builds 2001–2010 and 9001–9005; perturbations 11–15
and 901–905. The live agent is not deterministic, so token and accuracy figures vary between runs.
