"""Shared paths and constants for the evaluation package (frozen by docs/ARCHITECTURE.md §2).

Every path is absolute and derived from this file's location, so commands work from any working
directory. ``A2_DATASETS`` and ``A2_SPARTACUS`` override the two upstream locations
(ARCHITECTURE A6).
Run constants match docs/spec/content_and_eval.md §0.2.
"""

import os

SUBMISSION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SUBMISSION)
UPSTREAM = os.environ.get(
    "A2_DATASETS", os.path.join(ROOT, "Assignment2_COMP_580", "assignment2", "datasets"))
SPARTACUS = os.environ.get("A2_SPARTACUS", os.path.join(ROOT, "Spartacus"))

CACHE = os.path.join(SUBMISSION, ".cache")
WORK_DIR = os.path.join(CACHE, "work")
VARIANTS_DIR = os.path.join(CACHE, "variants")
PERTURBED_DIR = os.path.join(CACHE, "perturbed")
VERDICT_DIR = os.path.join(CACHE, "verdicts")
TMP_DIR = os.path.join(CACHE, "tmp")
RESULTS = os.path.join(SUBMISSION, "results")
FROZEN_PATH = os.path.join(RESULTS, "FROZEN.json")

MODEL = "gemini-3.5-flash-lite"
TASK_PROMPT = ("Follow INSTRUCTIONS.md to handle the request in task.json "
               "and write answer.json.")
MAX_TURNS = 40
BUDGET_TOKENS = 600_000
CHARS_PER_TOKEN = 4          # same rule of thumb as spartacus.context.CHARS_PER_TOKEN
SIM_REQUEST_S = 2.0          # projected seconds per model request (offline projection only)

MAIN8 = ("tickets", "bugs", "docs", "citations", "hosts", "code", "revisions", "logs")
HELDOUT2 = ("configs", "threads")
ALL10 = MAIN8 + HELDOUT2
CORPUS = ("hosts", "configs", "code", "threads", "revisions", "logs")
RECORD = ("tickets", "bugs", "docs", "citations")
DATASET_GROUPS = {"main8": MAIN8, "heldout2": HELDOUT2, "all10": ALL10,
                  "corpus6": CORPUS, "record4": RECORD}

CONFIGS = {"C0": (False, False), "C1": (True, False),     # (task_reuse, content_reuse)
           "C2": (False, True), "C3": (True, True)}

SEED_SPLITS = {"val": tuple(range(2001, 2011)), "test": tuple(range(9001, 9006))}
PERTURB_SPLITS = {"dev": tuple(range(1, 6)), "val": tuple(range(11, 16)),
                  "test": tuple(range(901, 906))}

CORE_FILES = ("minhash.py", "policy.py", "content.py")

EXIT_OK = 0
EXIT_DEFECT = 1              # roundtrip/reconstruct failure or upstream file changed
EXIT_PREFLIGHT = 2           # live mode without an API key
EXIT_FALSE_REUSE = 3         # --strict and at least one false reuse
EXIT_FREEZE = 4              # test split requested but core hashes differ from FROZEN.json
