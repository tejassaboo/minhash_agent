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
datasets with `gemini-3.5-flash-lite`, task reuse raised verified accuracy from 86.2 % to 93.3 % and
cut input tokens by 54 %, tool calls by 36 % and time by 35 %, with 0 false reuses in 160. Content
reuse was lossless but gave no live saving beyond run-to-run noise. One wrong reuse is a failure, so
both layers abstain by default.

# 2. Methodology

**MinHash and LSH (`minhash.py`).** Text is lower-cased and split into alphanumeric tokens; shingles
are 3 consecutive words. Each of the 128 hash functions is $h_i(x) = (a_i x + b_i) \bmod (2^{61}-1)$
over a 64-bit blake2b hash of the shingle, with $(a_i, b_i)$ drawn from `random.Random(580)`. The
signature keeps the minimum per function, and $\hat J$ is the fraction of equal components. Banded
LSH uses 64 bands × 2 rows for tasks (paraphrased duplicates sit at $J \approx 0.2$–$0.4$, so
retrieval must be permissive) and 32 × 4 for tool outputs. Only `hashlib` and `random` are imported.

**Task-reuse policy (`policy.py`).** Similarity alone is not a safe decision rule on these datasets
(Q2), so the policy combines it with the identity rule each dataset states in the Validation section
of its `INSTRUCTIONS.md`. For each incoming task:

1. Build the normalised *validation key* from the fields that section names (e.g. product, error
   code and platform for tickets).
2. Retrieve candidates from the LSH index, plus the records with the same key.
3. Discard candidates whose key differs.
4. Apply the mode rule. The mode is read from `INSTRUCTIONS.md` at runtime.
   - *Sufficient* mode (docs, citations, hosts, code, revisions, logs): the instructions say a key
     match identifies the item, so a key-equal candidate passes. Here MinHash/LSH retrieves and
     ranks; the key decides.
   - *Necessary* mode (tickets, bugs): the instructions say the key is "necessary, not sufficient".
     A candidate also needs exact $J \ge 0.70$ on the shortlist, or an equal non-empty cause-phrase
     ("cue") signature with $J \ge 0.20$, and equal identifier tokens.
5. Reuse only if all passing candidates agree on the answer; otherwise run the agent. Unknown
   dataset kinds and internal errors also run the agent.

A new answer is indexed only through `record(..., verified=True)`, after `verify.py` passes. The
policy never reads `hidden/`, `MANIFEST.json` or `verify.py`.

We let the key decide in sufficient mode because it is the validation rule the task itself provides,
and hard negatives there reach $J > 0.93$, above most true duplicates. The similarity and cue guards
are what reject hard negatives on tickets and bugs: forcing sufficient mode on them gives 22 and 6
false reuses (offline sweep), against 0 with the guards.

**Content reuse (`content.py`).** The tools `read_file`, `grep`, `bash` and `list_files` are wrapped
under the same names and passed through `Harness(extra_tools=...)`. Each output in the trajectory is
stored. A new output is checked for an exact repeat, then compared with its top-3 LSH candidates,
and a line diff is computed against the best one. The model receives a `[reuse]` note that names the
earlier result and lists only the changed lines, numbered as in the new output. Because the diff is
exact, every changed number, identifier and `key=value` is sent. The original output is returned
instead if it is under 400 characters, the fold saves under 200 characters or 30 %, the reference
chain is deeper than 3, the referenced output has left the context, the output is an error or
truncated, or reconstructing the output from the fold does not reproduce it exactly.

# 3. Experimental setup

- **Datasets (8):** tickets, bugs, docs, citations (record) and hosts, code, revisions, logs
  (corpus); 420 incoming tasks.
- **Configurations:** C0 baseline, C1 task reuse, C2 content reuse, C3 both. All use the same tasks
  in the same order, `gemini-3.5-flash-lite`, identical prompts, `MAX_TURNS = 40`,
  `BUDGET_TOKENS = 600000`, MinHash seed 580.
- **Metrics:** accuracy is the `verify.py` pass rate (Wilson 95 % interval; exact paired McNemar
  test). Tool calls, model requests and input tokens are as reported by the harness and provider.
  Time is wall-clock per task.
- **Overhead:** measured per task as policy lookup and record time plus content-processing time;
  the one-off index build is reported separately.
- **Caveats:** one repetition per configuration. C2 and C3 were re-run later, with more concurrent
  workers, after API credits ran out, so time is less comparable across configurations than tokens
  and requests.

# 4. Results

| config | accuracy [95 % CI] | $p$ vs C0 | reuses (false) | tool calls / task | requests / task | input tokens | time / task | overhead / task |
|---|---|---|---|---|---|---|---|---|
| C0 baseline | 0.862 [0.826, 0.892] | – | – | 12.51 | 13.51 | 64.99M | 13.51 s | – |
| C1 task | **0.933** [0.905, 0.953] | 0.0001 | 160 (0) | 8.05 (−35.7 %) | 8.67 | 29.73M (−54.3 %) | 8.81 s (−34.8 %) | 4.4 ms |
| C2 content | 0.869 [0.833, 0.898] | 0.79 | – | 13.14 (+5.0 %) | 14.14 | 69.66M (+7.2 %) | 12.73 s | 103 ms |
| C3 both | 0.898 [0.865, 0.923] | 0.053 | 160 (0) | 8.47 (−32.3 %) | 9.09 | 38.27M (−41.1 %) | 8.46 s | 63 ms |

Index build adds 0.08–0.44 s once per dataset (3.9 ms per task amortised).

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

![Input tokens per dataset as % of C0 (left) and verifier accuracy (right), live run.](../results/figures/eff_vs_acc.svg){width=88%}

**Task reuse.** C1 reused 160 of the 168 duplicates (recall 0.952), and every reused answer passed
`verify.py`. Accuracy rises because a reused answer has already been verified, whereas C0 solved
only 148 of those 160 tasks. The live reuses split into 113 by key, 30 by threshold and 17 by cue.

**Content reuse.** C2 folded 261 outputs (116 exact repeats, 145 line diffs) in 87 of 420 tasks and
saved 0.92M characters, with no reconstruction failure. Net tokens did not fall: the C2 − C0
difference is +11.1k per task with a 95 % interval of [−17.7k, +39.9k], i.e. within run-to-run noise
(the 333 tasks with no fold, whose tool outputs were identical to C0, alone added 1.85M tokens). C3
is less accurate than C1 (paired $p = 0.02$). Q4 discusses why.

**Threshold.** In the offline sweep (real policy and verifier), tickets makes 27 reuses at
$\tau = 0.65$, 26 at 0.70 and 22 at $\tau \ge 0.9$, all correct (Figure 2). With the key gate
removed, $\tau = 0.9$ still admits 4 false reuses on tickets and 11 on bugs. A similarity-only
baseline at its best $\tau$ per dataset makes 154 reuses with 26 false over the 10 provided datasets
(24 of them on our 8). Offline, over shipped and generated variant builds, the policy made 3,109
reuses with 0 false.

![tickets: correct and false reuses vs $\tau$, key gate on and off (offline sweep; dashed = chosen
$\tau$).](../results/figures/threshold_tickets.svg){width=48%}

**Overhead vs savings.** A reused task took 4.7 ms in C1, against 12.5 s for the same tasks in C0.
Content processing cost 103 ms per task and saved nothing net. An LSH lookup takes 159 µs at 400
indexed records, against 2,117 µs for brute force.

![MinHash overhead per task vs agent time saved (left; live and offline-projected points) and lookup
time vs index size, LSH vs brute force (right).](../results/figures/overhead_vs_saved.svg){width=88%}

# 5. Discussion

**Q1. When is task reuse beneficial?** When the stream contains true duplicates of verified tasks
and the instructions name fields that identify the item. A reused task costs 0 model requests, 0
tool calls and 0 input tokens, so the agent run disappears entirely: 38 % of live tasks were reused,
and tokens fell 54 %. Tokens fall more than the reuse share because the agent's failures are its
longest runs (16 C0 runs hit the 40-turn limit, 6 in C1). It suits the sufficient-mode datasets
best: docs, citations, hosts and logs reused every duplicate. On tickets and bugs it needs extra
evidence and misses 5 of 52 duplicates.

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
necessary. Within that regime tickets is insensitive (27 → 22 reuses, always 0 false).

**Q4. When is content-level reuse effective?** When the agent reads whole files that share most of
their lines. Revisions is the clearest case: it produced 114 of the 261 live folds, and a second
policy version shrinks from 2,186 to 414 characters. With a scripted agent that reads every file
whole, code saves 20.9 % of input tokens and hosts and revisions about 10 %. Logs saves 0 % there,
because every line carries unique timestamps and request ids, so few 3-word shingles repeat. Live,
no dataset gained reliably, for a structural reason: about 52 % of C0 input tokens come from one
whole read of `env/history.jsonl` (217 of 420 tasks, 7–31k tokens), which then rides along in every
later request. That output is read once per trajectory, so it has no earlier near-duplicate to fold
against; the repeats that do occur are small, and the saving was under 0.4 % of input tokens, far
below the run-to-run noise (Section 4). Folds also change what a small model sees: bugs hit the turn
limit 9 times in C2 against 3 in C0.

**Q5. Which optimization is more valuable?** Task reuse. It cut tokens by 54 %, tool calls by 36 %
and time by 35 %, and raised accuracy ($p = 10^{-4}$) with 0 false reuses. Content reuse changed neither accuracy
($p = 0.79$) nor tokens beyond noise, and C3 fell below C1 ($p = 0.02$).
It is lossless, but it changes what the model sees, and a small model may spend turns on a `[reuse]`
note. We would prefer task reuse whenever items repeat and an identity rule exists. We would enable
content reuse only for long sessions that read versioned or templated files whole, after a live
check.

**Q6. What are the limitations of MinHash for agents?** Lexical similarity is not task equivalence:
one changed letter makes a different task at $J = 0.93$, and a paraphrase is the same task at
$J = 0.2$. Our safety therefore rests mostly on the validation key, which depends on the
instructions naming the right fields; MinHash retrieves candidates and decides only in necessary
mode. Recall on tickets is limited by paraphrases below $\tau$ without cue words. Overhead outweighs
savings for content reuse when the dominant output is read only once per trajectory, as
`history.jsonl` is here: 103 ms per task bought no measurable saving. A similarity floor in sufficient
mode would not add safety there (none of its 113 live key reuses was wrong) and would only lose true
duplicates: 9 of them have $J < 0.20$. **Improvement:** a semantic check, such as an embedding comparison of the cause
sentences, applied only to same-key pairs with $0.2 \le J < 0.7$, to recover the paraphrases tickets
misses.

# 6. Reproduction

Python ≥ 3.10, standard library only. Clone Spartacus and the assignment repository next to
`submission/` (or set `A2_SPARTACUS` and `A2_DATASETS`). From `submission/`:

```sh
make test                          # 244 unit tests, about 1 minute, no network
GEMINI_API_KEY=... make live       # Section 4 tables (results/live)
make sweep naive                   # threshold sweep, retrieval bench, similarity-only baseline
make offline-content offline-task val freeze heldout   # offline numbers
make report pdf                    # results/tables.md, figures/, this PDF
```

`make -n <target>` prints the exact `python3 -B -m experiments ...` commands. For the live run, C2
and C3 rows were re-run per dataset after the credit outage (`--datasets <d> --configs C2,C3`);
`results/live/meta.json` records how the rows were merged.

Seeds: MinHash 580 (sweep 0–2); variant builds 2001–2010 and 9001–9005; perturbations 11–15 and 901–905. The live agent is not
deterministic, so token and accuracy figures vary between runs, and so can the few reuses that
depend on an agent answer verifying earlier in the stream.
