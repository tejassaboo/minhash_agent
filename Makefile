# One-word targets for every experiment (docs/ARCHITECTURE.md §8, content_and_eval §2.14).
# Run from submission/. Every Python call uses -B so no bytecode lands in the upstream clones.

PY  ?= python3
RUN := $(PY) -B -m experiments

.DEFAULT_GOAL := help
.PHONY: help test offline-content offline-task replay sweep naive val freeze heldout report pdf \
        all-offline live-smoke live clean

help:
	@echo "Targets (run from submission/; PY=$(PY)):"
	@echo "  test             unit tests (stdlib unittest)"
	@echo "  offline-content  real Spartacus loop + scripted stub, C0 vs C2 (seq and reread)"
	@echo "  offline-task     real policy + real verify.py, SIMULATED stand-in, C0-C3 (+ no-stand-in arm)"
	@echo "  replay           content replay of real tool outputs, all10, 10 orders"
	@echo "  sweep            task-reuse threshold/LSH/seed sweep per dataset (MinHash seeds 0-2) + retrieval bench"
	@echo "  naive            similarity-only baseline sweep (needs val variants), results/naive"
	@echo "  val              generate val variants (2001-2010) and perturbations (11-15), run on them"
	@echo "  freeze           record core-file hashes in results/FROZEN.json"
	@echo "  heldout          generate test variants (9001-9005, 901-905) and run on them (freeze-checked)"
	@echo "  report           tables.md, examples.md and figures/*.svg from results/"
	@echo "  pdf              report/REPORT.pdf from report/REPORT.md (pandoc + xelatex)"
	@echo "  all-offline      test offline-content offline-task replay sweep report"
	@echo "  live-smoke       live agent, main8, C0-C3, 3 tasks each (needs GEMINI_API_KEY)"
	@echo "  live             live agent, main8, C0-C3, all tasks (needs GEMINI_API_KEY)"
	@echo "  clean            remove .cache/work and .cache/tmp (never results/ or variants/)"

test:
	$(PY) -B -m unittest discover -s tests

offline-content:
	$(RUN) run --mode offline-content --datasets all10 --configs C0,C2 --profile seq    --out results/offline_content
	$(RUN) run --mode offline-content --datasets all10 --configs C0,C2 --profile reread --out results/offline_content_reread

# Projects agent costs of non-reused tasks from results/offline_content (run offline-content first).
offline-task:
	$(RUN) run --mode offline-task --datasets all10 --configs C0,C1,C2,C3 --out results/offline_task
	$(RUN) run --mode offline-task --datasets all10 --configs C1 --standin none --out results/offline_task_nostandin

replay:
	$(RUN) replay --datasets all10 --orders 10 --out results/replay

SWEEP_DATASETS := tickets bugs docs citations hosts code revisions logs configs threads
sweep:
	for d in $(SWEEP_DATASETS); do \
	  $(RUN) sweep --datasets $$d --variants default --minhash-seeds 0-2 --out results/sweep/$$d || exit 1; \
	done
	$(RUN) bench --out results/bench

naive:
	$(RUN) variants --seeds 2001-2010
	$(RUN) naive --datasets all10 --splits default,val --out results/naive

val:
	$(RUN) variants --seeds 2001-2010
	$(RUN) perturb --seeds 11-15
	$(RUN) run --mode offline-task --datasets all10 --variants val --configs C1 --out results/val
	$(RUN) replay --perturbed --seeds 11-15 --out results/replay_val

freeze:
	$(RUN) freeze

heldout:
	$(RUN) variants --seeds 9001-9005
	$(RUN) perturb --seeds 901-905
	$(RUN) run --mode offline-task --datasets all10 --variants test --configs C1 --out results/heldout
	$(RUN) replay --perturbed --seeds 901-905 --out results/replay_heldout

report:
	$(RUN) report results

pdf:
	report/build_pdf.sh

all-offline: test offline-content offline-task replay sweep report

# Live targets exit 2 (CLI preflight) without a key in the environment or ~/.config/spartacus/env.
live-smoke:
	$(RUN) run --mode live --datasets main8 --configs C0,C1,C2,C3 --limit 3 --out results/live_smoke

live:
	$(RUN) run --mode live --datasets main8 --configs C0,C1,C2,C3 --workers 6 --out results/live

clean:
	rm -rf .cache/work .cache/tmp
