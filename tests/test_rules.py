"""G-1..G-5 and code-hygiene checks: the assignment's hard rules, enforced on the source tree.

Spec: docs/spec/content_and_eval.md §3.4, adapted by docs/ARCHITECTURE.md A8/A9 and §1.1/§6.
G-1/G-2 grep the source text, G-3 parses the import graph with ast, G-4 watches every file the
policy and content replay open at runtime, and G-5 proves the upstream clones are untouched.
Checks on modules that are still stubs (raise NotImplementedError) are skipped, not failed.
"""

import ast
import builtins
import importlib
import io
import json
import os
import re
import sys
import tokenize
import unittest
from unittest import mock

import support

CORE = ("minhash.py", "policy.py", "content.py")
EXPERIMENTS = os.path.join(support.SUBMISSION, "experiments")
SKIP_DIRS = {"tests", "docs", "results", ".cache", ".scratch", "__pycache__"}
NO_SCAN_DIRS = {".cache", "results", ".scratch", "__pycache__"}
HIDDEN_ALLOWED = {"experiments/standin.py", "experiments/grading.py", "experiments/agent.py"}
# G-1: "verify" is matched as a whole word, because policy.record(..., verified=...) is frozen.
CORE_FORBIDDEN = (re.compile("hidden"), re.compile("MANIFEST"), re.compile(r"labels\.json"),
                  re.compile(r"\bverify\b"))
UPSTREAM_MODULES = {"spartacus", "common", "corpus", "verify", "generate"}
# Built by concatenation so this file does not trip its own attribution check.
ATTRIBUTION = ("Co-" + "Authored-By", "Generated " + "with")
MAX_LINE = 100
LOC_BUDGET = {"minhash.py": 120, "policy.py": 400, "content.py": 330}
STUB_MARK = "NotImplementedError"

# ARCHITECTURE §1.1: the experiments/core modules each experiments module may import.
ALLOWED_EDGES = {
    "__init__": set(),
    "config": set(),
    "schema": {"config", "minhash"},
    "data": {"config", "schema"},
    "grading": {"config", "schema"},
    "agent": {"config", "schema", "content"},
    "stub": {"config", "schema", "agent", "content"},
    "standin": {"config", "schema"},
    "stream": {"config", "schema", "data", "grading", "agent", "stub", "standin", "variants",
               "stats", "policy", "content"},
    "variants": {"config", "schema"},
    "replay": {"config", "schema", "data", "agent", "stub", "content", "stats"},
    "sweep": {"config", "schema", "data", "grading", "stream", "stats", "policy", "minhash"},
    "naive": {"config", "schema", "data", "grading", "stream", "stats", "policy", "minhash"},
    "stats": {"config", "schema"},
    "svg": set(),
    "report": {"config", "schema", "stats", "svg"},
}
ALLOWED_EDGES["__main__"] = set(ALLOWED_EDGES) - {"__main__"} | {"minhash", "policy", "content"}
SPARTACUS_USERS = {"agent", "stub", "replay"}       # the Spartacus adapter and its two clients
CORE_NAMES = {"minhash", "policy", "content"}


def _read(path: str) -> str:
    """Source text of a file (UTF-8, undecodable bytes ignored)."""
    with open(path, encoding="utf-8", errors="ignore") as handle:
        return handle.read()


def _walk(skip: set[str], suffix: str = ".py") -> list[str]:
    """Relative paths under submission/ ending in suffix, pruning directories named in skip."""
    found = []
    for base, dirs, names in os.walk(support.SUBMISSION):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        found += [os.path.relpath(os.path.join(base, n), support.SUBMISSION)
                  for n in sorted(names) if n.endswith(suffix)]
    return found


def _is_stub(rel: str) -> bool:
    """True when a module still raises NotImplementedError somewhere (unfinished task)."""
    return STUB_MARK in _read(os.path.join(support.SUBMISSION, rel))


def _imports(tree: ast.Module, top_level_only: bool) -> set[str]:
    """Absolute module names imported by a module ('from experiments import x' -> experiments.x)."""
    nodes = ast.walk(tree) if not top_level_only else _top_level(tree.body)
    names = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:                       # relative import inside the package
                base = "experiments" + ("." + base if base else "")
            names.add(base)
            if base == "experiments":
                names |= {f"experiments.{a.name}" for a in node.names
                          if os.path.isfile(os.path.join(EXPERIMENTS, a.name + ".py"))}
    return names


def _top_level(body: list[ast.stmt]):
    """Statements executed at import time: module body plus nested if/try/with blocks."""
    for node in body:
        yield node
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            for field in ("body", "orelse", "finalbody", "handlers"):
                for child in getattr(node, field, []):
                    yield from _top_level(child.body if isinstance(child, ast.ExceptHandler)
                                          else [child])


def _parse(rel: str) -> ast.Module:
    """AST of a submission file."""
    return ast.parse(_read(os.path.join(support.SUBMISSION, rel)), filename=rel)


def _code_lines(source: str) -> int:
    """Lines holding code: not blank, not only a comment, and not part of a docstring."""
    doc_lines = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(
                    getattr(body[0], "value", None), ast.Constant) and isinstance(
                    body[0].value.value, str):
                doc_lines |= set(range(body[0].lineno, body[0].end_lineno + 1))
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING, tokenize.ENDMARKER}
    code = set()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type not in skip:
            code |= set(range(tok.start[0], tok.end[0] + 1))
    return len(code - doc_lines)


class ForbiddenStringTest(unittest.TestCase):
    """G-1, G-2: no core file names hidden data; only three eval files mention hidden/."""

    def test_core_files_never_name_hidden_data(self):
        """G-1: minhash/policy/content contain no hidden, MANIFEST, labels.json or verify."""
        for name in CORE:
            text = _read(os.path.join(support.SUBMISSION, name))
            for pattern in CORE_FORBIDDEN:
                with self.subTest(file=name, pattern=pattern.pattern):
                    self.assertIsNone(pattern.search(text))

    def test_hidden_mentioned_only_by_allowed_eval_files(self):
        """G-2 (A9): only standin.py, grading.py and agent.py may contain 'hidden'."""
        offenders = {rel.replace(os.sep, "/") for rel in _walk(SKIP_DIRS)
                     if "hidden" in _read(os.path.join(support.SUBMISSION, rel))}
        self.assertEqual(offenders - HIDDEN_ALLOWED, set())


class ImportGraphTest(unittest.TestCase):
    """G-3: the import rules of ARCHITECTURE §1.1."""

    def test_minhash_imports_only_re_random_hashlib(self):
        """G-3: minhash.py depends on nothing but re, random and hashlib."""
        self.assertLessEqual(_imports(_parse("minhash.py"), False), {"re", "random", "hashlib"})

    def test_core_never_imports_experiments_or_upstream(self):
        """G-3: core modules import no experiments code anywhere and no upstream at module level."""
        for name in CORE:
            tree = _parse(name)
            with self.subTest(file=name):
                anywhere = {m.split(".")[0] for m in _imports(tree, False)}
                self.assertNotIn("experiments", anywhere)
                self.assertEqual({"common", "corpus", "verify", "generate"} & anywhere, set())
                top = {m.split(".")[0] for m in _imports(tree, True)}
                self.assertEqual(top & UPSTREAM_MODULES, set())
                allowed = set(sys.stdlib_module_names) | CORE_NAMES | {"spartacus"}
                self.assertLessEqual(anywhere, allowed)

    def test_config_and_schema_import_only_stdlib(self):
        """G-3: experiments.config imports stdlib only; schema adds config and minhash.SEED."""
        stdlib = set(sys.stdlib_module_names)
        config = {m.split(".")[0] for m in _imports(_parse("experiments/config.py"), False)}
        self.assertLessEqual(config, stdlib)
        schema = _imports(_parse("experiments/schema.py"), False)
        self.assertLessEqual({m.split(".")[0] for m in schema} - {"experiments", "minhash"}, stdlib)
        self.assertLessEqual({m for m in schema if m.startswith("experiments")},
                             {"experiments", "experiments.config"})

    def test_experiments_modules_follow_allowed_edges(self):
        """G-3: each experiments module imports only the modules its §1.1 row allows."""
        stdlib = set(sys.stdlib_module_names)
        for rel in _walk(SKIP_DIRS):
            if not rel.startswith("experiments" + os.sep):
                continue
            module = os.path.splitext(os.path.basename(rel))[0]
            with self.subTest(module=module):
                self.assertIn(module, ALLOWED_EDGES, "module missing from the §1.1 table")
                edges = set()
                for name in _imports(_parse(rel), False):
                    top, _, rest = name.partition(".")
                    if top == "experiments" and rest:
                        edges.add(rest.split(".")[0])
                    elif top in CORE_NAMES:
                        edges.add(top)
                    elif top == "spartacus":
                        self.assertIn(module, SPARTACUS_USERS, "only agent/stub/replay")
                    elif top != "experiments":
                        self.assertIn(top, stdlib, f"non-stdlib import {name}")
                self.assertLessEqual(edges, ALLOWED_EDGES[module])

    def test_allowed_edges_table_is_acyclic(self):
        """G-3: the §1.1 table itself has no import cycle."""
        state = {}

        def visit(node: str) -> None:
            self.assertNotEqual(state.get(node), "active", f"cycle through {node}")
            if state.get(node) == "done":
                return
            state[node] = "active"
            for nxt in ALLOWED_EDGES.get(node, ()):
                visit(nxt)
            state[node] = "done"

        for node in ALLOWED_EDGES:
            visit(node)


class _PathRecorder:
    """Patches open/listdir/scandir and records every path argument they receive."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        self._patches = []

    def _spy(self, target, attr: str):
        """Replace target.attr with a wrapper that records its first argument."""
        real = getattr(target, attr)

        def wrapper(*args, **kwargs):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                self.paths.append(os.fsdecode(os.fspath(args[0])))
            return real(*args, **kwargs)
        self._patches.append(mock.patch.object(target, attr, wrapper))

    def __enter__(self) -> "_PathRecorder":
        for target, attr in ((builtins, "open"), (io, "open"), (os, "open"),
                             (os, "listdir"), (os, "scandir")):
            self._spy(target, attr)
        for patch in self._patches:
            patch.start()
        return self

    def __exit__(self, *exc) -> None:
        for patch in reversed(self._patches):
            patch.stop()


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class RuntimeLeakTest(unittest.TestCase):
    """G-4: building a policy, looking up tasks and replaying content touch no hidden/ path."""

    def _assert_clean(self, rec: _PathRecorder) -> None:
        leaked = [p for p in rec.paths if "/hidden" in p.replace(os.sep, "/")]
        self.assertEqual(leaked, [])

    def test_policy_lookup_touches_no_hidden_path(self):
        """G-4: TaskReusePolicy on tickets env plus 5 lookups opens nothing under hidden/."""
        if _is_stub("policy.py"):
            self.skipTest("policy.py is still a stub")
        import policy
        env = os.path.join(support.shipped("tickets"), "env")
        incoming = os.path.join(env, "incoming")
        tasks = []
        for name in sorted(os.listdir(incoming))[:5]:
            with open(os.path.join(incoming, name), encoding="utf-8") as handle:
                tasks.append(json.load(handle))
        with _PathRecorder() as rec:
            pol = policy.TaskReusePolicy(env)
            for task in tasks:
                pol.lookup(task)
        self.assertTrue(rec.paths, "the recorder saw no file access")
        self._assert_clean(rec)

    @unittest.skipUnless(support.HAS_SPARTACUS, "Spartacus not found")
    def test_content_replay_touches_no_hidden_path(self):
        """G-4: replay.replay_unit over one hosts scenario opens nothing under hidden/."""
        if _is_stub("content.py") or _is_stub("experiments/replay.py"):
            self.skipTest("content.py or replay.py is still a stub")
        from experiments import replay
        scenarios = os.path.join(support.shipped("hosts"), "env", "scenarios")
        unit = os.path.join(scenarios, sorted(os.listdir(scenarios))[0])
        files = sorted(os.path.relpath(os.path.join(base, n), unit)
                       for base, _, names in os.walk(unit) for n in names)
        with _PathRecorder() as rec:
            counters, _ = replay.replay_unit(unit, files, {})
        self.assertTrue(rec.paths, "the recorder saw no file access")
        self._assert_clean(rec)
        self.assertEqual(counters.get("roundtrip_fail", 0), 0)


@unittest.skipUnless(support.HAS_UPSTREAM and support.HAS_SPARTACUS, "upstream clones not found")
class PristineUpstreamTest(unittest.TestCase):
    """G-5: the upstream datasets and Spartacus are byte-for-byte untouched, with no bytecode."""

    def _no_pycache(self, root: str) -> list[str]:
        """Every __pycache__ directory under root."""
        return [base for base, dirs, _ in os.walk(root) if os.path.basename(base) == "__pycache__"]

    def test_upstream_unchanged_by_imports_grading_and_variants(self):
        """G-5: snapshots equal around agent import, grading.verify({}) and the cache guard."""
        roots = (support.UPSTREAM, support.SPARTACUS)
        before = [support.tree_snapshot(root) for root in roots]
        importlib.import_module("experiments.agent")
        if not _is_stub("experiments/grading.py"):
            from experiments import grading
            ref = self._tickets_ref()
            with support.temp_dir() as tmp:
                path = os.path.join(tmp, "answer.json")
                grading.write_answer({}, path)
                passed, _ = grading.verify(ref, self._first_tid(ref.dir), path)
            self.assertFalse(passed)
        if not _is_stub("experiments/variants.py"):
            from experiments import config, variants
            variants.assert_under_cache(os.path.join(config.VARIANTS_DIR, "tickets-s1"))
            with self.assertRaises(ValueError):
                variants.assert_under_cache(support.shipped("tickets"))
        after = [support.tree_snapshot(root) for root in roots]
        self.assertEqual(before, after)
        for root in roots:
            self.assertEqual(self._no_pycache(root), [], f"bytecode written under {root}")

    def _tickets_ref(self):
        """The shipped tickets build as a DatasetRef (built directly; data.py is not needed)."""
        from experiments.schema import DatasetRef
        directory = support.shipped("tickets")
        return DatasetRef("tickets", "default", directory, os.path.join(directory, "verify.py"))

    def _first_tid(self, directory: str) -> str:
        """Task id of the first incoming task file."""
        incoming = os.path.join(directory, "env", "incoming")
        return os.path.splitext(sorted(os.listdir(incoming))[0])[0]


class HygieneTest(unittest.TestCase):
    """ARCHITECTURE §6: attribution, docstrings, line length and core LOC budgets."""

    def test_no_tool_attribution_lines(self):
        """No submission file carries tool-attribution trailers (results/.cache/.scratch exempt)."""
        found = [f"{rel}: {marker}" for rel in _walk(NO_SCAN_DIRS, suffix="")
                 for marker in ATTRIBUTION
                 if marker in _read(os.path.join(support.SUBMISSION, rel))]
        self.assertEqual(found, [])

    def test_core_public_definitions_have_docstrings(self):
        """Every public function, class and method in the core files has a docstring."""
        for name in CORE:
            tree = _parse(name)
            self.assertTrue(ast.get_docstring(tree), f"{name} has no module docstring")
            for node in self._public_defs(tree):
                with self.subTest(file=name, definition=node.name):
                    self.assertTrue(ast.get_docstring(node))

    def _public_defs(self, tree: ast.Module):
        """Public top-level functions/classes and the public methods of public classes."""
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        for node in tree.body:
            if isinstance(node, kinds) and not node.name.startswith("_"):
                yield node
                if isinstance(node, ast.ClassDef):
                    yield from (m for m in node.body if isinstance(m, kinds[:2])
                                and not m.name.startswith("_"))

    def test_lines_at_most_100_chars(self):
        """No line over 100 characters in the core files or experiments/."""
        files = list(CORE) + [r for r in _walk(SKIP_DIRS) if r.startswith("experiments" + os.sep)]
        long_lines = [f"{rel}:{number} ({len(line)})" for rel in files
                      for number, line in enumerate(
                          _read(os.path.join(support.SUBMISSION, rel)).splitlines(), 1)
                      if len(line) > MAX_LINE]
        self.assertEqual(long_lines, [])

    def test_core_loc_budgets(self):
        """Core code lines (no docstrings, comments, blanks): minhash 120, policy 400, content 330."""
        for name, budget in LOC_BUDGET.items():
            with self.subTest(file=name):
                if _is_stub(name):
                    self.skipTest(f"{name} is still a stub")
                loc = _code_lines(_read(os.path.join(support.SUBMISSION, name)))
                self.assertLessEqual(loc, budget, f"{name}: {loc} code lines")


if __name__ == "__main__":
    unittest.main()
