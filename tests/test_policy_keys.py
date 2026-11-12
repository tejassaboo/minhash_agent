"""Policy keys, kinds, modes and lexicon (policy.md §3, §9.1 U1-U5, U17, docs stems).

Upstream generators are imported read-only (bytecode off) only to cross-check our validation keys
against ``SPEC.validation_tuple``; the policy itself never imports upstream code. Only ``env/``
files, ``generate.py`` and ``common.py`` are read, never a ``hidden/`` directory. Synthetic
environments are written under ``submission/.cache/tmp`` via ``support.temp_dir()``.
"""

import importlib.util
import itertools
import json
import os
import re
import sys
import types
import unittest

import support
import minhash
import policy

CORPUS = ("hosts", "configs", "code", "threads", "revisions", "logs")
KINDS = {"tickets": "tickets", "bugs": "bugs", "docs": "docs", "citations": "citations",
         **{name: "corpus" for name in CORPUS}}
NECESSARY = ("tickets", "bugs")
VARIANT_SEED = "s101"   # dev split (not val/test); one variant per dataset when present
VALIDATION_WORDS = {
    "tickets": ("product", "error_code", "platform"),
    "bugs": ("exception", "top_frame", "version"),
    "docs": ("identifier", "status class"),
    "citations": ("DOI", "title", "author", "venue", "year"),
    "corpus": ("scenario", "kind", "target"),
}
_STATUS_LINE = re.compile(r"^- `[a-z]+-([a-z]+)`: .*Status words: (.+)\.$")
_GENERATORS: dict[str, types.ModuleType] = {}


def _env(name: str) -> str:
    """The shipped env/ directory of an upstream dataset."""
    return os.path.join(support.shipped(name), "env")


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _history(env_dir: str) -> list[dict]:
    return support.read_jsonl(os.path.join(env_dir, "history.jsonl"))


def _tasks(env_dir: str) -> list[dict]:
    incoming = os.path.join(env_dir, "incoming")
    return [json.loads(_read(os.path.join(incoming, f)))
            for f in sorted(os.listdir(incoming)) if f.endswith(".json")]


DOC_RULES_TEXT = """**Change memo** (`CHG-nnnn`)

- `change-request`: waiting. Status words: request, pending.
- `change-approved`: accepted. Status words: approved, authorised.

**Release notes** (`REL-n.n`)

- `release-notes`: release notes. Status words: (none).

Identifier pattern (it appears in the title): `\\bCHG-\\d{2,4}\\b|\\bREL-\\d+\\.\\d+\\b`
"""


def _ctx(env_dir: str) -> dict:
    """Policy ctx built as policy.md §3.2-3.3 describe: db.json venue aliases, docs rules."""
    rules = policy.doc_rules(_read(os.path.join(env_dir, "INSTRUCTIONS.md")))
    path = os.path.join(env_dir, "db.json")
    if not os.path.isfile(path):
        return {"doc_rules": rules}
    aliases = {}
    for venue in json.loads(_read(path))["venues"]:
        aliases[policy.norm_text(venue["name"])] = venue["abbrev"][0]
        for abbrev in venue["abbrev"]:
            aliases[policy.norm_text(abbrev)] = venue["abbrev"][0]
    return {"venue_aliases": aliases, "doc_rules": rules}


def _generator(name: str) -> types.ModuleType:
    """Import upstream <name>/generate.py read-only (no bytecode, sys.path restored)."""
    if name not in _GENERATORS:
        sys.dont_write_bytecode = True
        saved = list(sys.path)
        if support.UPSTREAM not in sys.path:
            sys.path.insert(0, support.UPSTREAM)
        try:
            path = os.path.join(support.shipped(name), "generate.py")
            spec = importlib.util.spec_from_file_location("_upstream_gen_" + name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            sys.path[:] = saved
        _GENERATORS[name] = module
    return _GENERATORS[name]


def _upstream_key(name: str, record: dict, env_dir: str) -> tuple:
    """Upstream SPEC.validation_tuple; citations use the aliases of this env's own db.json."""
    gen = _generator(name)
    if name == "citations":
        db = json.loads(_read(os.path.join(env_dir, "db.json")))
        proxy = types.SimpleNamespace(aliases=gen.venue_aliases(db))
        return type(gen.SPEC).validation_tuple(proxy, record)
    return gen.SPEC.validation_tuple(record)


def _variant_envs() -> list[tuple[str, str]]:
    """(dataset, env_dir) for each dev variant <name>-s101 present under .cache/variants."""
    root = os.path.join(support.SUBMISSION, ".cache", "variants")
    found = []
    for name in KINDS:
        env_dir = os.path.join(root, "%s-%s" % (name, VARIANT_SEED), "env")
        if os.path.isfile(os.path.join(env_dir, "history.jsonl")):
            found.append((name, env_dir))
    return found


def _write_env(root: str, instructions: str, history: list[dict]) -> str:
    """Write a synthetic env (INSTRUCTIONS.md + history.jsonl) and return its path."""
    with open(os.path.join(root, "INSTRUCTIONS.md"), "w", encoding="utf-8") as handle:
        handle.write(instructions)
    with open(os.path.join(root, "history.jsonl"), "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in history)
    return root


def _without_validation(text: str) -> str:
    """INSTRUCTIONS text with the '## Validation' section removed."""
    return re.sub(r"(?ms)^## Validation.*?(?=^## )", "", text)


class NormaliserTests(unittest.TestCase):
    """U1: the normalisers on the INSTRUCTIONS examples."""

    def test_norm_code_examples_equal(self):
        """U1: E-1042, e1042 and FLT-1234 forms normalise to one code."""
        self.assertEqual(policy.norm_code("E-1042"), "e1042")
        self.assertEqual(policy.norm_code("e1042"), "e1042")
        self.assertEqual(policy.norm_code("FLT1234"), policy.norm_code("FLT-1234"))

    def test_norm_frame_examples_equal(self):
        """U1: path::func and dotted frames are one frame; line numbers are dropped."""
        dotted = "lattice.net.http.fetch"
        self.assertEqual(policy.norm_frame("lattice/net/http.py::fetch"), dotted)
        self.assertEqual(policy.norm_frame("lattice.net.http.fetch"), dotted)
        self.assertEqual(policy.norm_frame("lattice/net/http.py::fetch:42"), dotted)

    def test_norm_version_series(self):
        """U1: versions collapse to their major.minor series."""
        for version in ("v3.1.4", "3.1.2", "3.1.0", "3.1.2 (build 77)"):
            self.assertEqual(policy.norm_version(version), "3.1")

    def test_norm_author_and_doi_examples(self):
        """U1: author forms give (surname, initial); DOI resolver prefixes are stripped."""
        self.assertEqual(policy.norm_author("Nair, P."), ("nair", "p"))
        self.assertEqual(policy.norm_author("Priya Nair"), ("nair", "p"))
        self.assertEqual(policy.norm_doi("https://doi.org/10.5555/X."), "10.5555/x")
        self.assertEqual(policy.norm_doi("doi: 10.5555/X"), "10.5555/x")

    def test_docs_identifier_upper_cased(self):
        """U1: docs chg-4412 and CHG-4412 give one key (identifier, status class)."""
        body = "The board approved the change."
        ctx = {"doc_rules": policy.doc_rules(DOC_RULES_TEXT)}
        low = policy.validation_key("docs", {"title": "Change chg-4412", "body": body}, ctx)
        up = policy.validation_key("docs", {"title": "Change CHG-4412", "body": body}, ctx)
        self.assertEqual(low, ("CHG-4412", "approved"))
        self.assertEqual(low, up)
        self.assertIsNone(policy.validation_key("docs", {"title": "CHG-4412", "body": body}, {}),
                          "without parsed INSTRUCTIONS rules the docs key abstains")

    def test_docs_rules_parsed_from_instructions_text(self):
        """policy.md §3.3: family, status words and identifier pattern come from INSTRUCTIONS."""
        rules = policy.doc_rules(DOC_RULES_TEXT)
        self.assertEqual(rules["classes"], {
            "change-request": ("CHG", ("request", "pending")),
            "change-approved": ("CHG", ("approv", "authoris")),
            "release-notes": ("REL", ())})
        key = lambda title, body: policy.validation_key(  # noqa: E731
            "docs", {"title": title, "body": body}, {"doc_rules": rules})
        self.assertEqual(key("REL-2.1 notes", "Fixes."), ("REL-2.1", "none"))
        self.assertEqual(key("CHG-12 x", "Authorisation granted."), ("CHG-12", "approved"))
        self.assertIsNone(key("CHG-12 x", "Pending, then approved."))   # two classes
        self.assertIsNone(key("CHG-12 x", "No status."))                 # CHG has no stemless class
        self.assertIsNone(policy.doc_rules("# no categories here"))

    @unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
    def test_venue_alias_nips_equals_neurips(self):
        """U1: venue NIPS == NeurIPS via the shipped citations db.json aliases."""
        ctx = _ctx(_env("citations"))
        citation = {"authors": ["Priya Nair"], "title": "A Title", "year": 2020, "doi": ""}
        keys = [policy.validation_key("citations", {"citation": {**citation, "venue": v}}, ctx)
                for v in ("NIPS", "NeurIPS", "Conference on Neural Information Processing Systems")]
        self.assertIsNotNone(keys[0])
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(keys[0], keys[2])
        bare = [policy.validation_key("citations", {"citation": {**citation, "venue": v}}, {})
                for v in ("NIPS", "NeurIPS")]
        self.assertNotEqual(bare[0], bare[1], "without db.json aliases keys must stay stricter")


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class KeyParityTests(unittest.TestCase):
    """U2: our validation_key equals the generators' SPEC.validation_tuple."""

    def _check_env(self, name: str, env_dir: str, *, shipped: bool) -> None:
        kind, ctx = KINDS[name], _ctx(env_dir)
        mismatches = []
        for record in _history(env_dir) + _tasks(env_dir):
            ours = policy.validation_key(kind, record, ctx)
            theirs = _upstream_key(name, record, env_dir)
            if ours is None and kind == "docs" and not shipped:
                continue    # docs keys may only be stricter (policy.md P11)
            if ours != theirs:
                mismatches.append((record.get("hid") or record.get("tid"), ours, theirs))
        self.assertEqual(mismatches[:5], [], "%s: %d mismatches" % (env_dir, len(mismatches)))

    def test_key_parity_shipped_datasets(self):
        """U2: every shipped history record and task key equals the upstream tuple."""
        for name in KINDS:
            with self.subTest(dataset=name):
                self._check_env(name, _env(name), shipped=True)

    def test_key_parity_dev_variants(self):
        """U2: dev variants (<name>-s101) keys equal upstream; docs may only be stricter."""
        variants = _variant_envs()
        if len(variants) < 2:
            self.skipTest("fewer than 2 dev variants under .cache/variants")
        for name, env_dir in variants:
            with self.subTest(variant=name):
                self._check_env(name, env_dir, shipped=False)


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class KindAndModeTests(unittest.TestCase):
    """U3 and U4: kind detection and mode detection."""

    @classmethod
    def setUpClass(cls):
        cls.policies = {name: policy.TaskReusePolicy(_env(name)) for name in KINDS}

    def test_detect_kind_shipped_history_and_tasks(self):
        """U3: history and task field names map the 10 envs to their kinds."""
        for name, kind in KINDS.items():
            with self.subTest(dataset=name):
                self.assertEqual(policy.detect_kind(_history(_env(name))[:1]), kind)
                self.assertEqual(policy.detect_kind(_tasks(_env(name))[:1]), kind)
                self.assertEqual(self.policies[name].kind, kind)

    def test_unknown_fields_never_reuse(self):
        """U3: unknown field names give kind None, unknown-kind lookups, record False."""
        record = {"hid": "H-000001", "foo": "x", "answerX": "y"}
        self.assertIsNone(policy.detect_kind([record]))
        with support.temp_dir() as root:
            _write_env(root, _read(os.path.join(_env("tickets"), "INSTRUCTIONS.md")), [record])
            pol = policy.TaskReusePolicy(root)
            task = {"tid": "T-000001", "seq": 0, "foo": "x"}
            self.assertIsNone(pol.kind)
            decision = pol.lookup(task)
            self.assertEqual((decision.action, decision.reason), ("agent", "unknown-kind"))
            self.assertFalse(pol.record(task, {"answerX": "y"}, verified=True))

    def test_shipped_modes(self):
        """U4: tickets and bugs are necessary/instructions; the other 8 are sufficient."""
        for name, pol in self.policies.items():
            with self.subTest(dataset=name):
                if name in NECESSARY:
                    self.assertEqual((pol.mode, pol.mode_reason), ("necessary", "instructions"))
                    self.assertGreaterEqual(pol.tau_eff, policy.TAU_NECESSARY)
                else:
                    self.assertEqual(pol.mode, "sufficient")
                    self.assertEqual(pol.tau_eff, 0.0)

    def test_mode_without_validation_section_is_necessary(self):
        """U4: an INSTRUCTIONS.md with no Validation section gives necessary/no-validation-section."""
        text = _without_validation(_read(os.path.join(_env("hosts"), "INSTRUCTIONS.md")))
        self.assertIsNone(policy.validation_section(text))
        with support.temp_dir() as root:
            pol = policy.TaskReusePolicy(_write_env(root, text, _history(_env("hosts"))))
            self.assertEqual((pol.mode, pol.mode_reason), ("necessary", "no-validation-section"))

    def test_mode_history_conflict_is_necessary(self):
        """U4: two same-key corpus history records with different answers give history-conflict."""
        first = _history(_env("hosts"))[0]
        twin = dict(first, hid="H-ffff01", answer={k: (v + "-alt" if isinstance(v, str) else v)
                                                   for k, v in first["answer"].items()})
        self.assertNotEqual(policy.canon(first["answer"]), policy.canon(twin["answer"]))
        text = _read(os.path.join(_env("hosts"), "INSTRUCTIONS.md"))
        with support.temp_dir() as root:
            pol = policy.TaskReusePolicy(_write_env(root, text, [first, twin]))
            self.assertEqual(pol.kind, "corpus")
            self.assertEqual((pol.mode, pol.mode_reason), ("necessary", "history-conflict"))
            self.assertEqual(pol.tau_hist, 1.0)
            self.assertGreaterEqual(pol.tau_eff, 1.0 + policy.TAU_HIST_MARGIN - 1e-9)


class LexiconParserTests(unittest.TestCase):
    """U5: the cue-lexicon parser on small synthetic INSTRUCTIONS."""

    def test_lexicon_bullets_only_without_code_or_bold(self):
        """U5: only *x* on bullet lines counts; code spans, bold and prose are ignored."""
        text = ("The story (the *cue*) decides.\n"
                "- story mentions *Office Network* -> `R-01`\n"
                "* story mentions *right after* updating\n"
                "- `lattice.core.config.*` and `lattice.core.settings.*` -> `config`\n"
                "- **Bold** is not a cue\n")
        self.assertEqual(policy.cue_lexicon(text), frozenset({"office network", "right after"}))

    def test_cue_signature_whole_words(self):
        """U5: cue_signature matches lexicon phrases as whole normalised words only."""
        lex = frozenset({"office network", "clock"})
        self.assertEqual(policy.cue_signature("On the OFFICE network, again.", lex),
                         frozenset({"office network"}))
        self.assertEqual(policy.cue_signature("clockwork offices", lex), frozenset())


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class ShippedLexiconTests(unittest.TestCase):
    """U5: lexicon sizes and phrases on the shipped INSTRUCTIONS."""

    def _lexicon(self, name: str) -> frozenset:
        return policy.cue_lexicon(_read(os.path.join(_env(name), "INSTRUCTIONS.md")))

    def test_lexicon_sizes_per_dataset(self):
        """U5: tickets 39 phrases, bugs 29, every other dataset 0."""
        expected = {"tickets": 39, "bugs": 29}
        for name in KINDS:
            with self.subTest(dataset=name):
                self.assertEqual(len(self._lexicon(name)), expected.get(name, 0))

    def test_lexicon_specific_phrases_and_no_junk(self):
        """U5: known phrases present; no 'cue' and no phrase containing 'lattice'."""
        tickets, bugs = self._lexicon("tickets"), self._lexicon("bugs")
        self.assertIn("office network", tickets)
        self.assertIn("right after updating", tickets)
        self.assertIn("latin 1", bugs)
        for phrase in tickets | bugs:
            self.assertNotEqual(phrase, "cue")
            self.assertNotIn("lattice", phrase)
            self.assertTrue(phrase)

    def test_policy_lexicon_matches_parser(self):
        """U5: TaskReusePolicy.lexicon is the parsed lexicon of the staged INSTRUCTIONS."""
        pol = policy.TaskReusePolicy(_env("tickets"))
        self.assertEqual(pol.lexicon, self._lexicon("tickets"))

    def test_no_emphasis_paraphrase_below_threshold(self):
        """U5: INSTRUCTIONS without *x* give an empty lexicon; a J~0.3-0.5 paraphrase is refused."""
        words = ["".join(p) for p in itertools.product("bcdfg", "aeiou", "klmnp")]
        record = dict(_history(_env("tickets"))[0], subject="Problem report",
                      body=" ".join(words[:40]))
        task = {k: record[k] for k in ("product", "error_code", "platform", "subject")}
        task.update(tid="T-test", seq=0, body=" ".join(words[:24] + words[60:76]))
        sim = minhash.jaccard(*(minhash.shingles(r["subject"] + "\n" + r["body"])
                                for r in (record, task)))
        self.assertTrue(0.3 <= sim < 0.5, sim)
        text = _read(os.path.join(_env("tickets"), "INSTRUCTIONS.md")).replace("*", "")
        self.assertEqual(policy.cue_lexicon(text), frozenset())
        with support.temp_dir() as root:
            pol = policy.TaskReusePolicy(_write_env(root, text, [record]))
            self.assertEqual(pol.lexicon, frozenset())
            self.assertEqual(pol.mode, "necessary")
            decision = pol.lookup(task)
            self.assertEqual((decision.action, decision.reason), ("agent", "below-threshold"))


@unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not found")
class ValidationSectionTests(unittest.TestCase):
    """U17 and docs stems: the key tables are transcriptions of the public INSTRUCTIONS."""

    def test_validation_section_names_key_fields(self):
        """U17: each key's field words appear in that kind's Validation section."""
        for name, kind in KINDS.items():
            with self.subTest(dataset=name):
                text = _read(os.path.join(_env(name), "INSTRUCTIONS.md"))
                section = policy.validation_section(text)
                self.assertIsNotNone(section)
                self.assertTrue(section.startswith("## Validation"))
                self.assertNotIn("\n## ", section.rstrip("\n").split("\n", 1)[-1])
                padded = " %s " % policy.norm_text(section)
                for word in VALIDATION_WORDS[kind]:
                    self.assertIn(" %s " % policy.norm_text(word), padded, word)
                necessary = policy.NECESSARY_PHRASE in policy.norm_text(section)
                self.assertEqual(necessary, name in NECESSARY)

    def test_docs_status_words_contain_class_stem(self):
        """policy.md §3.3: every listed status word contains a parsed stem of its category."""
        text = _read(os.path.join(_env("docs"), "INSTRUCTIONS.md"))
        classes = policy.doc_rules(text)["classes"]
        seen = set()
        for line in text.splitlines():
            match = _STATUS_LINE.match(line)
            if not match or match.group(2) == "(none)":
                continue
            category = next(c for c in classes if c.endswith("-" + match.group(1)))
            seen.add(category)
            for word in match.group(2).split(", "):
                normed = policy.norm_text(word)
                self.assertTrue(any(s in normed for s in classes[category][1]), (category, word))
        self.assertEqual(seen, {c for c, (_, stems) in classes.items() if stems})
        self.assertEqual(len(classes), 8)

if __name__ == "__main__":
    unittest.main()
