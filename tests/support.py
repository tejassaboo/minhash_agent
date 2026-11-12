"""Shared helpers for the unit tests (frozen by docs/ARCHITECTURE.md §2; not a test module).

Tests run from ``submission/`` with ``python3 -B -m unittest discover -s tests``, so both
``submission/`` (via -m) and ``tests/`` (via discover) are on sys.path: use ``import support``.
"""

import importlib
import json
import os
import sys
import tempfile

SUBMISSION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SUBMISSION)
UPSTREAM = os.environ.get(
    "A2_DATASETS", os.path.join(ROOT, "Assignment2_COMP_580", "assignment2", "datasets"))
SPARTACUS = os.environ.get("A2_SPARTACUS", os.path.join(ROOT, "Spartacus"))
HAS_UPSTREAM = os.path.isfile(os.path.join(UPSTREAM, "common.py"))
HAS_SPARTACUS = os.path.isdir(os.path.join(SPARTACUS, "spartacus"))
TMP_ROOT = os.path.join(SUBMISSION, ".cache", "tmp")


def shipped(name: str) -> str:
    """Absolute path of an upstream dataset directory, e.g. shipped("tickets")."""
    return os.path.join(UPSTREAM, name)


def temp_dir() -> tempfile.TemporaryDirectory:
    """A TemporaryDirectory under submission/.cache/tmp (tests never write elsewhere)."""
    os.makedirs(TMP_ROOT, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=TMP_ROOT)


def import_upstream_common():
    """Import upstream datasets/common.py read-only, without writing bytecode upstream."""
    sys.dont_write_bytecode = True
    if UPSTREAM not in sys.path:
        sys.path.insert(0, UPSTREAM)
    return importlib.import_module("common")


def tree_snapshot(root: str) -> dict[str, tuple[int, int]]:
    """{relpath: (size, mtime_ns)} for every file under root, to prove it was not modified."""
    snap = {}
    for base, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            full = os.path.join(base, name)
            st = os.stat(full)
            snap[os.path.relpath(full, root)] = (st.st_size, st.st_mtime_ns)
    return snap


def read_jsonl(path: str) -> list[dict]:
    """Parse a JSON-lines file, skipping blank lines."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
