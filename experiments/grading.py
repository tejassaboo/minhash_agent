"""Grading through the unchanged upstream verify.py, always in a subprocess.

Spec: docs/spec/content_and_eval.md §2.5 and §2.12 (verdict cache). Generated variants are graded by
a shim that loads the upstream verify.py and points it at the variant's hidden/ directory, without
copying or editing it. Hidden labels never enter this process: only the child process reads them.
"""

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable

from experiments.config import UPSTREAM, VERDICT_DIR
from experiments.schema import DatasetRef

SHIM = f'''
"""Shim: grades generated variants without copying or editing upstream verify.py.

argv: <dataset> <variant hidden dir> --tid T --answer PATH
"""
import importlib.util, os, sys
sys.dont_write_bytecode = True
path = os.path.join({UPSTREAM!r}, sys.argv[1], "verify.py")
spec = importlib.util.spec_from_file_location("_a2_variant_verify", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.HIDDEN = sys.argv[2]
sys.exit(mod.common.verifier_main(mod.grade, sys.argv[3:]))
'''


def verify(ref: DatasetRef, tid: str, answer_path: str) -> tuple[bool, str]:
    """Run verify.py (or the variant shim) on answer_path; (passed, last 400 chars of output)."""
    if ref.verify:
        cmd = [sys.executable, "-B", ref.verify]
    else:
        cmd = [sys.executable, "-B", "-c", SHIM, ref.name, os.path.join(ref.dir, "hidden")]
    cmd += ["--tid", tid, "--answer", answer_path]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return proc.returncode == 0, (proc.stdout + proc.stderr)[-400:]


def write_answer(answer: dict | None, answer_path: str) -> None:
    """Write answer as JSON; None removes any existing file so the verifier fails it."""
    if answer is None:
        if os.path.exists(answer_path):
            os.remove(answer_path)
        return
    with open(answer_path, "w", encoding="utf-8") as handle:
        json.dump(answer, handle, indent=2, sort_keys=True, ensure_ascii=False)


def _still_holds(answer: dict | None, answer_path: str) -> bool:
    """True when answer_path still holds exactly what write_answer wrote for answer."""
    try:
        with open(answer_path, encoding="utf-8") as handle:
            return json.load(handle) == answer
    except FileNotFoundError:
        return answer is None
    except (OSError, ValueError):
        return False


def answer_key(answer) -> str:
    """sha1 hex of the canonical JSON of an answer."""
    return hashlib.sha1(json.dumps(answer, sort_keys=True).encode("utf-8")).hexdigest()


def grade_now(ref: DatasetRef, tid: str, answer: dict | None, answer_path: str) -> tuple[bool, str]:
    """Uncached grader: write_answer then verify."""
    write_answer(answer, answer_path)
    return verify(ref, tid, answer_path)


Grader = Callable[[DatasetRef, str, dict | None, str], tuple[bool, str]]


class VerdictCache:
    """Persistent (ref.dir, tid, answer) -> verdict cache, filled only by verify().

    One JSON file per build, ``<root>/<sha1(ref.dir)[:16]>.json``, mapping
    ``"<tid>|<answer_key>"`` to ``[passed, detail]``. Analysis only, never a policy input.
    """

    def __init__(self, root: str = VERDICT_DIR) -> None:
        self.root = root
        self.hits = 0
        self.misses = 0
        self._tables: dict[str, dict] = {}     # cache file path -> verdict table
        self._dirty: set[str] = set()

    def _table(self, ref: DatasetRef) -> tuple[str, dict]:
        """Lazily load the verdict table of one build."""
        digest = hashlib.sha1(ref.dir.encode("utf-8")).hexdigest()[:16]
        path = os.path.join(self.root, digest + ".json")
        if path not in self._tables:
            try:
                with open(path, encoding="utf-8") as handle:
                    self._tables[path] = json.load(handle)
            except (OSError, ValueError):
                self._tables[path] = {}
        return path, self._tables[path]

    def grade(self, ref: DatasetRef, tid: str, answer: dict | None,
              answer_path: str) -> tuple[bool, str]:
        """A Grader that verifies each distinct answer once."""
        path, table = self._table(ref)
        key = f"{tid}|{answer_key(answer)}"
        if key in table:
            self.hits += 1
            passed, detail = table[key]
            return bool(passed), detail
        self.misses += 1
        passed, detail = grade_now(ref, tid, answer, answer_path)
        if passed or _still_holds(answer, answer_path):
            table[key] = [passed, detail]   # a FAIL is cached only if the file was ours
            self._dirty.add(path)
        return passed, detail

    def save(self) -> None:
        """Flush cached verdicts to disk (atomically: temp file + os.replace)."""
        os.makedirs(self.root, exist_ok=True)
        for path in sorted(self._dirty):
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(self._tables[path], handle, sort_keys=True)
            os.replace(tmp, path)
        self._dirty.clear()
