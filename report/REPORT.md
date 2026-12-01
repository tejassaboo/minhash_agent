---
title: "MinHash for Efficient Agent Trajectories"
subtitle: "COMP 480/580, Assignment 2 — report"
author: "Tejas Saboo (tss10)"
date: "November 2026"
---

# 1. Overview

We add two MinHash layers to the unmodified Spartacus agent: **task-level reuse** returns the
verified answer of a duplicate task without running the agent, and **content-level reuse** replaces
a repeated tool output with a reference plus its exact line differences. On 420 tasks from 8
datasets with `gemini-3.5-flash-lite`, task reuse answered 160 tasks without running the agent, with
0 false reuses. Skipping those runs removes 39.8 % of the baseline's input tokens and adds 2.9
points of verified accuracy. The observed differences are larger (−54.3 % tokens, accuracy 0.862 →
0.933), but part of that is run-to-run drift, which we separate out in Section 4. Content reuse is
lossless. Its first version removed 4.7 % of input tokens inside the trajectories of a logged run.
The shipped second version also folds outputs whose lines already appeared in an earlier output; on
68 recorded trajectories it raises the in-trajectory saving from 13.3 % to 18.4 %, with no accuracy
loss in a same-window screen. One wrong reuse is a failure, so both layers abstain by default.

# 2. Methodology

**MinHash and LSH (`minhash.py`).** Text is lower-cased and split into alphanumeric tokens; shingles
are 3 consecutive words. Each of the 128 hash functions is $h_i(x) = (a_i x + b_i) \bmod (2^{61}-1)$
over a 64-bit blake2b hash of the shingle, with $(a_i, b_i)$ drawn from `random.Random(580)`. The
signature keeps the minimum per function, and $\hat J$ is the fraction of equal components. Banded
LSH uses 128 bands × 1 row for tasks and 32 × 4 for tool outputs. With 128 × 1 a record becomes a
candidate with probability $1 - (1 - J)^{128}$, which is close to 1 even for the paraphrased
duplicates in these datasets ($J \approx 0.07$–$0.1$). Only `hashlib` and `random` are imported.

**Task-reuse policy (`policy.py`).** Similarity alone is not a safe decision rule on these datasets
(Q2), so the policy combines it with the identity rule each dataset states in the Validation section
of its `INSTRUCTIONS.md`. For each incoming task:

1. Build the normalised *validation key* (e.g. product, error code and platform for tickets). The
   key is built by a per-schema extractor in `policy.py` (`DATASET_RULES`), transcribed from that
   dataset's Validation section. The schema is detected from the record's field names.
2. Retrieve candidates from the MinHash/LSH index. This is the only retriever.
3. Discard candidates whose key differs.
4. Apply the mode rule. The mode, the cue lexicon and the docs status words are parsed from
   `INSTRUCTIONS.md` at runtime.
   - *Sufficient* mode (docs, citations, hosts, code, revisions, logs): the instructions say a key
     match identifies the item, so a key-equal candidate passes. MinHash/LSH retrieves; the key
     decides.
   - *Necessary* mode (tickets, bugs): the instructions say the key is "necessary, not sufficient".
     A candidate also needs exact $J \ge 0.70$, or an equal non-empty cause-phrase ("cue") signature
     with $J \ge 0.20$, and equal identifier tokens. A dataset whose history holds same-key records
     with different answers is also treated this way.
5. Reuse only if the passing candidates agree on the answer. Records with the same key are consulted
   only for this agreement check; they never add candidates. Unknown schemas and internal errors
   run the agent.

A new answer is indexed only through `record(..., verified=True)`, after `verify.py` passes. The
policy opens only `INSTRUCTIONS.md`, `history.jsonl` and `db.json`; it never reads `hidden/`,
`MANIFEST.json` or `verify.py`, and the code contains no answers or task ids.

We let the key decide in sufficient mode because it is the validation rule the task itself provides,
and hard negatives there reach $J > 0.93$, above most true duplicates. The similarity and cue guards
are what reject hard negatives on tickets and bugs: forcing sufficient mode on them gives 22 and 6
false reuses (offline sweep), against 0 with the guards.

**Content reuse (`content.py`).** The tools `read_file`, `grep`, `bash` and `list_files` are wrapped
under the same names and passed through `Harness(extra_tools=...)`. Each output in the trajectory is
stored, and a new output can be folded in three ways:

- *Exact repeat:* a one-line note naming the earlier result.
- *Diff fold:* the top-3 candidates from the 32 × 4 LSH index over word shingles are line-diffed;
  the note names the earlier result and lists only the changed lines, numbered as in the new
  output.
- *Containment fold* (new in v2): for an output whose lines already appeared in an earlier output,
  such as a grep of a file that was read. Each output's set of *line keys* (the text after a grep
  `path:N:` prefix, otherwise the stripped line, first 200 characters; keys under 16 characters
  are ignored) gets a second MinHash signature in a 128 × 1 LSH index, which finds a small output
  inside a large one. Candidates are ranked by estimated containment
  $\hat C = \hat J(|A|+|B|) / ((1+\hat J)|A|)$ and the top 3 are checked exactly. Each line equal
  to line $m$ of the reference is sent as the marker `=m` (grep lines keep their `path:N:`
  prefix); all other lines are sent verbatim under a one-line header naming the reference.

The shorter of the diff and containment fold is sent. MinHash only selects the reference; the exact
line comparison decides, so every changed number, identifier and `key=value` is sent. Diff and
containment folds reference only outputs the model received in full, so it never has to compose a
chain of diffs; an exact repeat may name an earlier fold, since that message is already in context.
The original output is returned instead if it is under 400 characters, the fold saves under 200
characters or 30 %, the referenced output has left the context, the output is an error or truncated,
or reconstructing the output from the fold does not reproduce it exactly.

# 3. Experimental setup

- **Datasets (8):** tickets, bugs, docs, citations (record) and hosts, code, revisions, logs
  (corpus); 420 incoming tasks. The 8 include both necessary-mode datasets and the corpus
  datasets with near-copy files; configs and threads behave like hosts and logs, so we left them out.
- **Configurations:** C0 baseline, C1 task reuse, C2 content reuse, C3 both. All use the same tasks
  in the same order, `gemini-3.5-flash-lite`, identical prompts, `MAX_TURNS = 40`,
  `BUDGET_TOKENS = 600000`, MinHash seed 580.
- **Metrics:** accuracy is the `verify.py` pass rate (Wilson 95 % interval; exact paired McNemar
  test). Tool calls, model requests and input tokens are as reported by the harness and provider.
  Time is wall-clock per task.
- **Overhead:** measured per task as policy lookup and record time plus content-processing time;
  the one-off index build is reported separately.
- **Main run:** one repetition per configuration. The runner submitted each configuration as a
  block, so the four configurations ran in different time windows. C2 and C3 were re-run per dataset
  with `--workers 2` after API credits ran out (C0 and C1 used `--workers 6`). Section 4 shows that
  agent behaviour drifted between windows, so the per-task p-values understate the uncertainty
  between runs, and time is less comparable than tokens and requests.
- **Logged content run:** to measure content reuse without that drift, the runner now alternates
  configurations within each dataset and logs the request index of every content event. We ran C0
  and C2 this way on revisions and code (40 tasks each).
- **Content v2 runs (`results/live_content_v2`):** (a) 68 C2 trajectories (revisions, code and
  tickets 20 each, bugs 8) recorded with full message histories, then replayed offline through the
  old and the new `content.py`; (b) a screen with the old and the new `content.py` running
  concurrently on revisions and tickets (30 tasks each). Both went through OpenRouter because the
  direct Gemini credits ran out. The model id is the same, but the agent's accuracy on this route
  is lower (revisions 11/20 against 36/40 direct), so only within-route comparisons are valid.
- **Code version:** after the main run the core files were cleaned up and re-frozen (LSH as the only
  retriever at 128 × 1, unused options removed), with byte-identical decisions and folds on all
  10,000 offline rows. They were re-frozen again for content v2. The main run and the logged run
  used the first content design (v1); task reuse is unchanged.

# 4. Results

Main run, as observed (differences from C0 include drift between windows; see below):

| config | accuracy [95 % CI] | $p$ vs C0 | reuses (false) | tool calls / task | requests / task | input tokens | time / task | overhead / task |
|---|---|---|---|---|---|---|---|---|
| C0 baseline | 0.862 [0.826, 0.892] | – | – | 12.51 | 13.51 | 64.99M | 13.51 s | – |
| C1 task | 0.933 [0.905, 0.953] | 0.0001 | 160 (0) | 8.05 (−35.7 %) | 8.67 | 29.73M (−54.3 %) | 8.81 s (−34.8 %) | 4.4 ms |
| C2 content | 0.869 [0.833, 0.898] | 0.79 | – | 13.14 (+5.0 %) | 14.14 | 69.66M (+7.2 %) | 12.73 s | 103 ms |
| C3 both | 0.898 [0.865, 0.923] | 0.053 | 160 (0) | 8.47 (−32.3 %) | 9.09 | 38.27M (−41.1 %) | 8.46 s | 63 ms |

Index build adds 0.08–0.44 s once per dataset (3.9 ms per task amortised). Input tokens per correct
answer are 179.5k (C0), 75.8k (C1), 190.8k (C2) and 101.5k (C3).

| dataset | n | accuracy % C0 / C1 / C2 / C3 | C1 reuses | tokens, % of C0: C1 / C2 / C3 | tool calls per task C0 / C1 / C2 / C3 | time per task (s) C0 / C1 / C2 / C3 |
|---|---|---|---|---|---|---|
| tickets | 70 | 84.3 / 92.9 / 90.0 / 85.7 | 25 | 45 / 70 / 65 | 10.1 / 6.4 / 9.6 / 6.8 | 9.8 / 7.1 / 9.4 / 6.3 |
| bugs | 60 | 78.3 / 90.0 / 70.0 / 86.7 | 22 | 34 / 158 / 65 | 13.6 / 6.7 / 17.8 / 9.7 | 14.0 / 7.1 / 16.6 / 9.8 |
| docs | 60 | 90.0 / 100 / 98.3 / 98.3 | 24 | 40 / 78 / 39 | 12.5 / 8.2 / 10.6 / 7.7 | 13.8 / 8.3 / 9.7 / 7.8 |
| citations | 70 | 78.6 / 88.6 / 78.6 / 81.4 | 28 | 48 / 77 / 54 | 13.2 / 10.2 / 14.2 / 9.7 | 15.2 / 12.7 / 15.0 / 11.0 |
| hosts | 40 | 97.5 / 100 / 100 / 100 | 16 | 50 / 109 / 46 | 9.9 / 5.8 / 10.6 / 5.8 | 11.5 / 5.9 / 10.7 / 4.8 |
| code | 40 | 75.0 / 82.5 / 70.0 / 82.5 | 14 | 67 / 112 / 66 | 18.6 / 12.6 / 18.8 / 12.7 | 19.9 / 12.5 / 17.5 / 12.5 |
| revisions | 40 | 95.0 / 95.0 / 95.0 / 90.0 | 15 | 54 / 95 / 59 | 12.8 / 8.1 / 13.4 / 8.4 | 13.5 / 9.1 / 12.9 / 8.3 |
| logs | 40 | 100 / 100 / 100 / 100 | 16 | 64 / 89 / 66 | 10.2 / 6.9 / 11.0 / 7.2 | 11.4 / 7.2 / 10.4 / 6.4 |

![Input tokens per dataset as % of C0 (left) and verifier accuracy (right), main live run as
observed.](../results/figures/eff_vs_acc.svg){width=88%}

**Task reuse.** C1 reused 160 of the 168 duplicates (recall 0.952), and every reused answer passed
`verify.py`. The reuses split into 113 by key, 30 by threshold and 17 by cue. C0 spent 25.86M of its
64.99M input tokens on those 160 tasks and solved 148 of them. C1 spends no tokens on them and
answers all 160 correctly. Reuse therefore removes 39.8 % of input tokens and adds 12 correct
answers (+2.9 points) by construction. These are our headline figures.

**Drift between runs.** The observed C1 gain is larger than that, and the excess is not caused by
reuse. On the 260 tasks C1 did not reuse, every configuration runs the same agent, yet the pass
counts were 214 (C0), 232 (C1), 217 (C2) and 218 (C3). The agent behaved differently in the C0
window: it read the whole `history.jsonl` in 112 of these tasks, against 75 in the C1 window, and
tasks with that read pass 69 % of the time against 93 % without it. For the same reason we do not
read C3's lower accuracy than C1 as an effect of content reuse: on these 260 tasks C3 is in line
with C0 and C2, and C1 is the outlier.

**Content reuse v1 (main and logged runs).** In the main run C2 folded 261 outputs (116 exact
repeats, 145 line diffs) in 87 of 420 tasks, with no reconstruction failure. Net tokens did not
fall (C2 − C0 is +11.1k per task, 95 % interval [−17.7k, +39.9k]); the 333 tasks with no fold alone
added 1.85M tokens, so this comparison mostly measures drift. With C0 and C2 interleaved on
revisions and code (80 tasks each), C0 passed 66 and C2 passed 64 ($p = 0.62$), and input tokens
were 10.87M and 10.63M (−2.2 %, within noise). The log also gives the saving inside each
trajectory, which does not depend on agent noise: for every fold, the characters saved times the
number of later requests that carried the folded output. This is 529k tokens, 4.7 % of C2's input
tokens (7.8 % on revisions, 2.9 % on code).

**Content reuse v2.** We replayed the real tool outputs of the 68 recorded trajectories, in order,
through the old and the new `content.py`, taking liveness from the transcript. The in-trajectory
saving is the saved characters times the later requests that carried them, over all context
characters:

| | tickets | bugs | code | revisions | all 68 |
|---|---|---|---|---|---|
| v1 (diff folds, chains) | 18.9 % | 4.1 % | 3.9 % | 7.2 % | 13.3 % |
| v2 (diff + containment) | 27.0 % | 5.7 % | 4.1 % | 6.1 % | 18.4 % |

There were 0 round-trip failures. The tickets gain comes from 51 containment folds (61 over all 68): greps and reads
whose lines, mostly `history.jsonl` records, had already appeared in an earlier output. Revisions
gives up about one point, the price of never diffing against a diff. Folds that reference a fold
fall from 52 to 34, and all 34 are exact repeats.

In the same-window screen (60 tasks per arm), the old code passed 25 and the new code 32 (McNemar
10 vs 17, $p = 0.25$), with in-trajectory savings of 20.2 % and 20.3 %. A second run of the new arm
in another window gave 25/60 and 20.1 %. The screened version did not yet let exact repeats name a
fold; under that stricter rule revisions kept only 1–3 of its 22 exact-repeat folds and its saving
fell from 17.4 % to 6.3 %. The shipped rule restores them (80 of 80 exact folds in the replay).

**Threshold.** In the offline sweep (real policy and verifier), tickets makes 27 reuses at
$\tau = 0.65$, 26 at 0.70 and 22 at $\tau \ge 0.9$, all correct (Figure 2). With the key gate
removed, $\tau = 0.9$ still admits 4 false reuses on tickets and 11 on bugs. A similarity-only
baseline at its best $\tau$ per dataset makes 154 reuses with 26 false over the 10 provided datasets
(24 of them on our 8). Offline, over the shipped build plus 10 validation and 5 held-out generated
builds of all 10 datasets, the policy made 3,109 reuses with 0 false.

![tickets: correct and false reuses vs $\tau$, key gate on and off (offline sweep; dashed = chosen
$\tau$).](../results/figures/threshold_tickets.svg){width=48%}

**Overhead vs savings.** A reused task took 4.7 ms in C1, against 12.5 s for the same tasks in C0.
Content processing cost 103 ms per task in the main run. These timings are from the main run, made
with content v1 and before the re-freezes.

# 5. Discussion

**Q1. When is task reuse beneficial?** When the stream contains true duplicates of verified tasks
and the instructions name fields that identify the item. A reused task costs 0 model requests, 0
tool calls and 0 input tokens, so the agent run disappears entirely: 38 % of live tasks were reused,
which removed 39.8 % of the baseline's input tokens. Accuracy also rises, because a reused answer
has already been verified while the agent solved only 148 of those 160 tasks. It suits the
sufficient-mode datasets best: docs, citations, hosts and logs reused every duplicate. On tickets
and bugs it needs extra evidence and misses 5 of 52 duplicates.

**Q2. Is high similarity sufficient for safe reuse?** No. Tickets `T-e08d15` and history `H-1b89e5`
share product, error code (`E-1285`), platform, subject, greeting and sign-off; one sentence differs
("the plan was upgraded yesterday" vs "bought for ten seats; we have twenty people now"). Exact
$J = 0.528$, and the history answer `R-17` fails the verifier. The policy rejects it: $J < 0.70$ and
no matching cue. In citations, `T-25850c` and `H-cf84aa` have $J = 0.933$ and differ only in an
author spelling (*Petrv* / *Petrov*) that changes the verdict; the validation key stops it.
Conversely, tickets `T-a1baca` / `H-34d4de` are a true paraphrase at $J = 0.205$, reused correctly
through the equal-key, equal-cue path.

**Q3. How does the threshold affect performance?** Lowering $\tau$ finds more duplicates and admits
more hard negatives. On tickets with the key gate off, $\tau = 0.5$ gives 39 reuses with 7 false and
$\tau = 0.9$ gives 32 with 4. A single threshold does not fit every dataset: duplicates ($J$ from
0.07) and hard negatives ($J$ up to 0.93) overlap, and the similarity-only baseline's safe $\tau$ is
0.85–1.0 per dataset, where its recall is only 0.42–0.57. In our method the instructions select the
regime: no threshold behind a sufficient key, and 0.70 plus the cue path where the key is only
necessary. Within that regime tickets is insensitive (27 → 22 reuses, always 0 false). We also tried
a per-dataset threshold learned from history alone: the closest same-key pair with different answers
plus 0.10, without the 0.70 floor (0.63 on tickets, 0.33 on bugs). On tickets it adds 1, 7 and 6
correct reuses on the shipped, 10 validation and 5 held-out builds, with 0 false; bugs is unchanged
because its cue and identifier guards bind first. We keep the 0.70 floor, since the learned value
sits only 0.10 above a known hard negative.

**Q4. When is content-level reuse effective?** In two situations. The first is when the agent looks
at the same lines more than once: on tickets, later greps and reads return `history.jsonl` records
that an earlier output already showed, and containment folds lift the in-trajectory saving from
18.9 % to 27.0 %. The second is when it reads whole files that share most of their lines:
revisions and code fold through line diffs (6.1 % and 4.1 % on the recorded trajectories). With a
scripted agent that reads every file whole once, code saves 21.0 % of input tokens, hosts 11.0 %
and revisions 9.0 %; with re-reads most datasets save 16–27 %. Two things limit the benefit
elsewhere. First, about 52 % of C0 input tokens come from one whole read of `env/history.jsonl`
(217 of 420 tasks, 7–31k tokens), which then rides along in every later request. Its first read has
nothing earlier to fold against, and the record datasets save 0 % with the scripted single-read
agent. We also tried folding a record against a near-duplicate record earlier in the same output
(MinHash/LSH over the records, sending only the fields that differ). On the recorded trajectories
it added just 1.1 points (bugs +2.6), because record bodies are mostly unique, and it would make the
model merge records itself, so we did not ship it (`results/offline_selffold/`). Second, logs saves only 0.8 % there (10.2 % with re-reads), because every line carries
unique timestamps and request ids, so whole lines rarely repeat. The saving is also small next to
run-to-run variation in live token counts, which is why we measure it inside the trajectory.

**Q5. Which optimization is more valuable?** Task reuse. By construction it removed 39.8 % of all
input tokens and all model requests and tool calls on 160 tasks, cut their time from 12.5 s to
4.7 ms, and added 2.9 points of accuracy with 0 false reuses. Content reuse v2 removes 18.4 % of
the context inside the recorded trajectories (27.0 % on tickets), and we saw no accuracy harm (32
vs 25 of 60 in the screen, $p = 0.25$; 64 vs 66 of 80 for v1). But it cannot remove requests or
tool calls, its overhead is higher (103 ms against 4.4 ms per task for v1), and its figure is a
share of a trajectory's context, not of all tokens. We would prefer task reuse whenever items
repeat and an identity rule exists, and enable content reuse for long sessions that search and
re-read the same files or read versioned or templated files whole, where one fold is carried by
many later requests.

**Q6. What are the limitations of MinHash for agents?** Lexical similarity is not task equivalence:
one changed letter makes a different task at $J = 0.93$, and a paraphrase is the same task at
$J = 0.2$. Our safety therefore rests mostly on the validation key, which depends on the
instructions naming the right fields and on an extractor written for each schema; MinHash retrieves
candidates and decides only in necessary mode. Because true duplicates go as low as $J = 0.07$, the
LSH setting has to be permissive, so its role is recall, not selectivity. Recall on tickets is
limited by paraphrases below $\tau$ without cue words. Overhead outweighs savings for content reuse
when the dominant output is read only once per trajectory, as `history.jsonl` is here. A similarity
floor in sufficient mode would not add safety there (none of its 113 live key reuses was wrong) and
would only lose true duplicates: 9 of them have $J < 0.20$. **Improvement:** a semantic check, such
as an embedding comparison of the cause sentences, applied only to same-key pairs with
$0.2 \le J < 0.7$, to recover the paraphrases tickets misses.

# 6. Reproduction

The experiments runner needs Python ≥ 3.10, standard library only; the three core files also import
on Python 3.9. Clone Spartacus and the assignment repository next to `submission/` (or set
`A2_SPARTACUS` and `A2_DATASETS`). From `submission/`:

```sh
make test                          # 251 unit tests (1 skipped), about 1 minute, no network
GEMINI_API_KEY=... make live       # Section 4 tables (results/live); interleaves configs
make sweep naive                   # threshold sweep, similarity-only baseline
make offline-content offline-task val freeze heldout   # offline numbers
make report pdf                    # results/tables.md, figures/, this PDF

# logged content run, v1 (Section 4)
python3 -B -m experiments run --mode live --datasets revisions,code --configs C0,C2 \
    --workers 4 --out results/live_content_log

# content v2: record traces (bugs was recorded the same way, 8 tasks), then replay old vs new
A2_TRACE_DIR=… python3 -B -m experiments run --mode live --datasets revisions,code,tickets \
    --configs C2 --limit 20 --model openrouter/google/gemini-3.5-flash-lite --out …
python3 -B results/live_content_v2/replay_traces.py   # reads .cache/trace_live/traces/
```

`make -n <target>` prints the exact `python3 -B -m experiments ...` commands. The main run in
`results/live` was made before the runner interleaved configurations: C0 and C1 ran with
`--workers 6`, and C2 and C3 were re-run per dataset after the credit outage
(`--datasets <d> --configs C2,C3 --workers 2`); `results/live/meta.json` records how the rows were
merged. The core files were re-frozen after that run with byte-identical offline decisions and
folds, and again for content v2 (`results/FROZEN.json`). The screen rows and the replay script are in
`results/live_content_v2`; the raw traces are not published because some contain the agent's
`env` output (machine environment variables). The runner's guard now blocks environment dumps and
redacts secret values from every tool output (`experiments/agent.py`); outputs without secrets are
unchanged, so earlier results still hold.

Seeds: MinHash 580 (sweep 0–2); variant builds 2001–2010 and 9001–9005; perturbations 11–15 and
901–905. The live agent is not deterministic, so token and accuracy figures vary between runs, and
so can the few reuses that depend on an agent answer verifying earlier in the stream.
