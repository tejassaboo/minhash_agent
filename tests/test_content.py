"""Acceptance tests C-1..C-15 for content.py (docs/spec/content_and_eval.md §1 and §3.1).

The wire format must reconstruct every folded tool output byte for byte, so most tests check
``render(decode(sent, ref.lines), numbered) == original``. Real-data tests read the upstream
corpus scenario files read-only (never ``hidden/``) and skip when the upstream clone is absent.
"""

import os
import random
import sys
import unittest
from unittest import mock

import content
import minhash
import support

CORPUS = ("hosts", "configs", "code", "threads", "revisions", "logs")
DIFF_HEADER = ("[reuse] earlier tool result #1 (read_file a.txt) with the changes below; "
               "every other line is identical. This result is read_file b.txt.")
# Pieces that look like wire-format syntax, so the decoder must rely on counts, not content.
ALPHABET = ("@@ -1,1 +1,1 @@", "-", "-\t", "+\t", "-1\t", "+2\t", "[reuse]", "\t", "1\t", "12", "7",
            "a", "b c", "", " ", "> ", ">", "\r", "é", "[reuse] identical to earlier tool result #1 (",
            "Only these lines differ")
PROPERTY_CASES = 5000
PROPERTY_SEED = 580


def numbered_read(text: str) -> str:
    """Render text exactly as Spartacus read_file does (splitlines, then 'N<TAB>line')."""
    return "\n".join("%d\t%s" % (n, line) for n, line in enumerate(text.splitlines(), 1))


def config_text(host: str, seed: int, lines: int = 40) -> str:
    """A deterministic host-inventory-like plain text with key=value lines (>= 400 chars)."""
    rng = random.Random(seed)
    body = ["# host: %s.example.net" % host, "[system]", "hostname = %s" % host]
    body += ["setting_%02d = value-%d size_gb=%d" % (i, rng.randrange(1000), rng.randrange(500))
             for i in range(lines)]
    return "\n".join(body)


def entry(cr: content.ContentReuse, k: int) -> content.Entry:
    """Stored entry with ordinal k."""
    return next(e for e in cr.entries if e.k == k)


def last_reason(cr: content.ContentReuse) -> str | None:
    """Reason field of the most recent event."""
    return cr.events[-1]["reason"]


def scenario_files(dataset: str) -> list[list[str]]:
    """Sorted file paths of every scenario of an upstream corpus dataset (read-only env/)."""
    root = os.path.join(support.shipped(dataset), "env", "scenarios")
    out = []
    for scenario in sorted(os.listdir(root)):
        files = []
        for base, dirs, names in os.walk(os.path.join(root, scenario)):
            dirs.sort()
            files += [os.path.join(base, name) for name in sorted(names)]
        out.append(files)
    return out


def read_numbered(path: str) -> str:
    """Upstream file as read_file would show it."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return numbered_read(handle.read())


def mutate(rng: random.Random, lines: list[str]) -> list[str]:
    """Apply 1-4 random insert/delete/replace/move edits to a copy of lines."""
    new = list(lines)
    for _ in range(rng.randint(1, 4)):
        op = rng.choice(("insert", "delete", "replace", "move"))
        if op == "insert" or not new:
            new.insert(rng.randint(0, len(new)), random_line(rng))
        elif op == "delete":
            start = rng.randrange(len(new))
            del new[start:start + rng.randint(1, 3)]
        elif op == "replace":
            new[rng.randrange(len(new))] = random_line(rng)
        else:
            line = new.pop(rng.randrange(len(new)))
            new.insert(rng.randint(0, len(new)), line)
    return new


def random_line(rng: random.Random) -> str:
    """Concatenation of 0-3 adversarial alphabet pieces."""
    return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 3)))


class RenderTests(unittest.TestCase):
    def test_raw_lines_render_round_trip(self):
        """C-1: render(*raw_lines(s)) == s for numbered, plain and edge-case strings."""
        cases = [numbered_read("alpha\nbeta\tgamma\n\ndelta"), "plain\ntext", "", "a\n",
                 "a\r\nb\r\n", "1\tx\r\n2\ty", "ünïcødé ✓\n日本", "tab\tseparated\tline",
                 "1\tonly", "1\ta\n3\tb", "1\ta\n2\tb\n", "\n\n", "2\ta\n1\tb", "1\t\n2\t"]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(content.render(*content.raw_lines(text)), text)

    def test_raw_lines_strips_read_file_numbering(self):
        """C-1: an exact read_file rendering is recognised and its numbering stripped."""
        self.assertEqual(content.raw_lines("1\ta\tb\n2\t\n3\tc"), (["a\tb", "", "c"], True))
        self.assertFalse(content.raw_lines("1\ta\n3\tb")[1])
        self.assertEqual(content.raw_lines("x\ny\n"), (["x", "y", ""], False))


class WireFormatTests(unittest.TestCase):
    def test_encode_decode_property_random_edits(self):
        """C-2: decode(encode(new, ref)) == new over 5,000 adversarial random edit cases."""
        rng = random.Random(PROPERTY_SEED)
        failures = []
        for case in range(PROPERTY_CASES):
            ref = [random_line(rng) for _ in range(rng.randint(0, 60))]
            new = mutate(rng, ref)
            for numbered in (False, True):
                sent = content.encode(new, ref, DIFF_HEADER, numbered)
                lines = sent.split("\n")
                ok = (lines[0] == DIFF_HEADER and lines[1].startswith(content.LEGEND_PREFIX)
                      and content.decode(sent, ref) == new)
                if not ok:
                    failures.append((case, numbered))
        self.assertEqual(failures, [])

    def test_decode_rejects_tampered_removed_line(self):
        """C-2: a deleted line that disagrees with the reference raises ValueError."""
        ref, new = ["a", "b", "c"], ["a"]
        sent = content.encode(new, ref, DIFF_HEADER, False)
        self.assertIn("-2\tb", sent)
        with self.assertRaises(ValueError):
            content.decode(sent.replace("-2\tb", "-2\tX"), ref)

    def test_common_fold_reads_like_the_file(self):
        """C-2: same-position replacements are plain read_file lines under a one-line legend."""
        ref = ["host = a", "x", "y", "port = 1", "z"]
        new = ["host = b", "x", "y", "port = 2", "z"]
        sent = content.encode(new, ref, DIFF_HEADER, True)
        self.assertEqual(sent.split("\n")[1:], [
            'Only these lines differ (numbered as in this file): "N<TAB>text" replaces line N '
            "of #1.", "1\thost = b", "4\tport = 2"])
        self.assertEqual(content.decode(sent, ref), new)

    def test_inserts_and_deletes_are_marked_and_explained(self):
        """C-2: '+N' (new numbering) and '-N' (reference numbering) appear only when needed."""
        ref, new = ["a", "b", "c", "d"], ["a", "B", "new", "c"]
        sent = content.encode(new, ref, DIFF_HEADER, False)
        self.assertEqual(sent.split("\n")[2:], ["2\tB", "+3\tnew", "-4\td"])
        self.assertIn('"+N<TAB>text" is an inserted line N', sent)
        self.assertIn('"-N<TAB>text" is line N of #1, deleted', sent)
        self.assertIn("the matching line of #1", sent)
        self.assertEqual(content.decode(sent, ref), new)

    def test_decode_rejects_malformed_folds(self):
        """C-2: extra, out-of-order or out-of-range change lines raise ValueError."""
        ref = ["a", "b", "c"]
        sent = content.encode(["a", "B", "c"], ref, DIFF_HEADER, True)
        exact = "[reuse] identical to earlier tool result #1 (read_file a.txt); treat it."
        for bad in (sent + "\n@@ -9999,0 +1,0 @@", sent + "\n1\tz", sent + "\n9\tz",
                    sent + "\n-9\tz", sent.split("\n", 1)[0] + "\n2\tB", exact + "\n2\tB"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                content.decode(bad, ref)
        self.assertEqual(content.decode(exact, ref), ref)

    def test_decode_rejects_non_reuse_text(self):
        """C-2: text without a [reuse] header is not decodable."""
        with self.assertRaises(ValueError):
            content.decode("plain output\nline 2", ["a"])

    @unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not available")
    def test_real_corpus_pairs_round_trip(self):
        """C-3: every corpus scenario file folds exactly against every earlier file in it."""
        mismatches = []
        for dataset in CORPUS:
            for files in scenario_files(dataset):
                parsed = [content.raw_lines(read_numbered(path)) for path in files]
                for j, (new, numbered) in enumerate(parsed):
                    original = content.render(new, numbered)
                    for ref, _ in parsed[:j]:
                        sent = content.encode(new, ref, DIFF_HEADER, numbered)
                        if content.render(content.decode(sent, ref), numbered) != original:
                            mismatches.append((files[j], j))
        self.assertEqual(mismatches, [])

    @unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not available")
    def test_real_corpus_process_sequence_is_lossless(self):
        """C-3: reading scenarios through process() is lossless and never fails a round trip."""
        for dataset in CORPUS:
            for files in scenario_files(dataset)[:4]:
                cr = content.ContentReuse()
                for path in files:
                    original = read_numbered(path)
                    sent = cr.process("read_file", {"path": os.path.basename(path)}, original)
                    self.assertEqual(cr.expand(sent), original)
                self.assertEqual(cr.stats["roundtrip_fail"], 0, dataset)
                self.assertEqual(cr.stats["internal_errors"], 0, dataset)


class ProcessTests(unittest.TestCase):
    def test_exact_repeat_folds_to_single_header_line(self):
        """C-4: the same >=400-char output twice gives a one-line exact reference to #1."""
        cr = content.ContentReuse()
        original = numbered_read(config_text("web-01", 1))
        self.assertGreaterEqual(len(original), content.MIN_CHARS)
        self.assertEqual(cr.process("read_file", {"path": "a.txt"}, original), original)
        sent = cr.process("read_file", {"path": "a.txt"}, original)
        self.assertNotIn("\n", sent)
        match = content.HEADER_EXACT.match(sent)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "1")
        self.assertEqual(cr.expand(sent), original)
        self.assertEqual(cr.events[-1]["kind"], "exact")
        self.assertEqual(cr.stats["folds_exact"], 1)

    @unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not available")
    def test_hosts_sibling_folds_with_large_saving(self):
        """C-5: a hosts sibling folds to #1, saves >=30 % and decodes exactly."""
        first, second = scenario_files("hosts")[0][:2]
        cr = content.ContentReuse()
        cr.process("read_file", {"path": first}, read_numbered(first))
        original = read_numbered(second)
        sent = cr.process("read_file", {"path": second}, original)
        self.assertTrue(sent.startswith("[reuse] earlier tool result #1"), sent[:120])
        self.assertLessEqual(len(sent), 0.70 * len(original))
        ref = entry(cr, 1)
        self.assertEqual(content.render(content.decode(sent, ref.lines), ref.numbered), original)
        self.assertEqual(cr.expand(sent), original)

    @unittest.skipUnless(support.HAS_UPSTREAM, "upstream datasets not available")
    def test_logs_sibling_falls_back_to_original(self):
        """C-6: a second log file of a scenario is sent unchanged."""
        first, second = scenario_files("logs")[0][:2]
        cr = content.ContentReuse()
        cr.process("read_file", {"path": first}, read_numbered(first))
        original = read_numbered(second)
        self.assertEqual(cr.process("read_file", {"path": second}, original), original)
        self.assertIn(last_reason(cr), {"no_candidate", "below_floor"})

    def test_floor_arithmetic_on_small_output(self):
        """C-7: a one-line change in a ~410-char output folds only if the floor is met."""
        lines = ["line %02d of the small file xx" % i for i in range(14)]
        original = "\n".join(lines)
        changed = "\n".join(lines[:7] + ["line 07 of the small file yy"] + lines[8:])
        self.assertTrue(400 <= len(changed) <= 430, len(changed))
        cr = content.ContentReuse()
        cr.process("bash", {"command": "cat a"}, original)
        sent = cr.process("bash", {"command": "cat b"}, changed)
        saved = len(changed) - len(sent)
        if sent == changed:
            self.assertEqual(last_reason(cr), "below_floor")
        else:
            self.assertGreaterEqual(saved, content.MIN_SAVED_CHARS)
            self.assertGreaterEqual(saved, content.MIN_SAVING_FRAC * len(changed))

    def test_floor_relaxed_allows_fold(self):
        """C-7: with the floor removed the same pair folds, so the floor alone decided C-7."""
        lines = ["line %02d of the small file xx" % i for i in range(14)]
        changed = lines[:7] + ["line 07 of the small file yy"] + lines[8:]
        cr = content.ContentReuse(min_saving=0.0, min_saved_chars=0)
        cr.process("bash", {"command": "cat a"}, "\n".join(lines))
        sent = cr.process("bash", {"command": "cat b"}, "\n".join(changed))
        self.assertTrue(sent.startswith("[reuse] earlier tool result #1"), sent[:120])
        self.assertEqual(content.decode(sent, lines), changed)

    def test_passthrough_cases_are_unchanged(self):
        """C-8: short, ERROR, BLOCKED, truncated, cut and write_file outputs pass through."""
        long_body = config_text("db-01", 2)
        cases = [
            ("read_file", {"path": "s"}, "short output", "short"),
            ("bash", {"command": "x"}, "ERROR: " + long_body, "error_output"),
            ("bash", {"command": "x"}, "BLOCKED: " + long_body, "error_output"),
            ("read_file", {"path": "big"}, numbered_read(long_body)
             + "\n... truncated at 4000 lines; the file has 4100", "truncated"),
            ("bash", {"command": "cat big"}, long_body[:300] + "\n... 999 characters cut ...\n"
             + long_body[300:], "truncated"),
            ("write_file", {"path": "w", "content": long_body}, "Wrote %d chars to w"
             % len(long_body), "observer"),
        ]
        for name, args, output, reason in cases:
            with self.subTest(reason=reason, name=name):
                cr = content.ContentReuse()
                for _ in range(2):          # the repeat could have folded if it were eligible
                    self.assertEqual(cr.process(name, args, output), output)
                    self.assertEqual(cr.events[-1]["kind"], "pass")
                    self.assertEqual(last_reason(cr), reason)

    def test_depth_cap_on_chain_of_near_repeats(self):
        """C-9: a chain of 5 near-identical outputs never stores an entry deeper than MAX_DEPTH."""
        cr = content.ContentReuse()
        lines = config_text("chain", 3, lines=60).split("\n")
        for step in range(5):
            lines = lines[:10 + step] + ["changed line at step %d" % step] + lines[11 + step:]
            original = "\n".join(lines)
            self.assertEqual(cr.expand(cr.process("bash", {"command": "c%d" % step}, original)),
                             original)
        self.assertGreater(cr.stats["folds_diff"] + cr.stats["folds_exact"], 0)
        self.assertLessEqual(max(e.depth for e in cr.entries), content.MAX_DEPTH)
        self.assertLessEqual(max(ev["depth"] for ev in cr.events), content.MAX_DEPTH)

    def test_edit_marks_earlier_read_stale(self):
        """C-10: after edit_file on X, a re-read of X does not fold against the earlier read."""
        cr = content.ContentReuse()
        first = numbered_read(config_text("x", 4))
        cr.process("read_file", {"path": "dir/x.txt"}, first)
        cr.process("edit_file", {"path": "./dir/x.txt", "old": "a", "new": "b"}, "Edited dir/x.txt")
        self.assertTrue(entry(cr, 1).stale)
        cr.process("read_file", {"path": "dir/x.txt"}, first)
        self.assertNotEqual(cr.events[-1]["ref"], 1)

    @unittest.skipUnless(support.HAS_SPARTACUS, "Spartacus not available")
    def test_edit_through_wrapper_marks_stale(self):
        """C-10: the same rule holds through the real wrapped core tools in a temp workdir."""
        with support.temp_dir() as work:
            cr = content.ContentReuse()
            tools = {t.name: t for t in cr.wrap(_core_tools(work))}
            text = config_text("x", 5) + "\n"
            tools["write_file"].run(path="x.txt", content=text)
            first = tools["read_file"].run(path="x.txt")
            self.assertEqual(first, numbered_read(text))
            tools["edit_file"].run(path="x.txt", old="hostname = x", new="hostname = y")
            second = tools["read_file"].run(path="x.txt")
            self.assertFalse(second.startswith("[reuse]"), second[:120])
            self.assertNotEqual(cr.events[-1]["ref"], 2)

    def test_internal_error_returns_original(self):
        """C-13: an exception inside the MinHash call is swallowed and the original is sent."""
        original = numbered_read(config_text("err", 6))
        cr = content.ContentReuse()
        boom = mock.Mock(side_effect=RuntimeError("boom"))
        with mock.patch.object(minhash.MinHasher, "signature", boom), \
                mock.patch.object(minhash.MinHasher, "text_signature", boom):
            sent = cr.process("read_file", {"path": "e"}, original)
        self.assertEqual(sent, original)
        self.assertTrue(last_reason(cr).startswith("internal_error:"), last_reason(cr))
        self.assertEqual(cr.stats["internal_errors"], 1)


def jsonl_text(n: int, seed: int = 7, indent: str = "") -> str:
    """n distinct history-like JSON lines (some over 200 chars, some indented)."""
    rng = random.Random(seed)
    return "\n".join('%s{"id": "R-%04d", "version": "%d.%d.%d", "note": "%s"}'
                     % (indent * (i % 2), i, rng.randrange(9), i, rng.randrange(99),
                        "x" * rng.choice((20, 60, 240))) for i in range(n)) + "\n"


class ContainmentTests(unittest.TestCase):
    """Line-containment folds ("=m" markers against one earlier full output)."""

    def _tools(self, work: str, files: dict) -> dict:
        for name, text in files.items():
            with open(os.path.join(work, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        cr = content.ContentReuse()
        return cr, {t.name: t for t in cr.wrap(_core_tools(work))}

    def _assert_contain(self, cr, sent: str, original: str, ref_k: int) -> None:
        match = content.HEADER_CONTAIN.match(sent)
        self.assertIsNotNone(match, sent[:120])
        self.assertEqual(int(match.group(1)), ref_k)
        self.assertEqual(content.reconstruct(sent, entry(cr, ref_k).output), original)
        self.assertEqual(cr.expand(sent), original)
        self.assertEqual(cr.events[-1]["kind"], "contain")
        self.assertEqual(cr.events[-1]["depth"], 1)

    @unittest.skipUnless(support.HAS_SPARTACUS, "Spartacus not available")
    def test_grep_in_read_with_clipped_and_stripped_lines(self):
        """A grep of a file already read folds its hits, honouring grep's strip and 200 clip."""
        with support.temp_dir() as work:
            cr, tools = self._tools(work, {"h.jsonl": jsonl_text(60, indent="   ")})
            tools["read_file"].run(path="h.jsonl")
            original = _core_tools(work)[-1].run(regex="version")
            sent = tools["grep"].run(regex="version")
            self._assert_contain(cr, sent, original, 1)
            self.assertIn("h.jsonl:2: =2", sent.split("\n"))
            self.assertLess(len(sent), len(original) * 0.3)

    @unittest.skipUnless(support.HAS_SPARTACUS, "Spartacus not available")
    def test_read_in_grep_and_bash_in_read(self):
        """A read whose lines were grepped earlier, and a cat after a read, both fold."""
        with support.temp_dir() as work:
            text = jsonl_text(20).replace("x" * 240, "x" * 30)   # grep clips lines at 200
            cr, tools = self._tools(work, {"a.jsonl": text, "b.jsonl": text.replace("R-", "Q-")})
            tools["grep"].run(regex="R-00")
            original = _core_tools(work)[0].run(path="a.jsonl")
            sent = tools["read_file"].run(path="a.jsonl")
            self._assert_contain(cr, sent, original, 1)
            self.assertIn("1\t=1", sent.split("\n"))
            cr, tools = self._tools(work, {})
            tools["read_file"].run(path="a.jsonl")
            original = _core_tools(work)[3].run(command="cat b.jsonl a.jsonl")
            sent = tools["bash"].run(command="cat b.jsonl a.jsonl")
            self._assert_contain(cr, sent, original, 1)

    def test_mixed_file_grep_keeps_other_files_verbatim(self):
        """Hits from an unread file stay verbatim; hits from the read file become markers."""
        cr = content.ContentReuse()
        lines = jsonl_text(30).splitlines()
        cr.process("read_file", {"path": "a"}, numbered_read("\n".join(lines)))
        grep = "\n".join("a:%d: %s" % (i + 1, lines[i].strip()[:200]) for i in range(0, 30, 2))
        grep += "\n" + "\n".join("b:%d: other line %d with id X-%d" % (i, i, i) for i in range(5))
        sent = cr.process("grep", {"regex": "id"}, grep)
        self._assert_contain(cr, sent, grep, 1)
        self.assertIn("b:3: other line 3 with id X-3", sent)

    def test_literal_marker_lines_are_escaped(self):
        """Output lines that look like markers survive the round trip."""
        cr = content.ContentReuse()
        body = jsonl_text(30)
        cr.process("read_file", {"path": "a"}, numbered_read(body))   # no diff fold across classes
        original = body + "=3\n\\=4\na:1: =5\n12\t\\\\=6"
        sent = cr.process("bash", {"command": "cat a b"}, original)
        self._assert_contain(cr, sent, original, 1)
        self.assertIn("\\=3", sent.split("\n"))
        self.assertIn("a:1: \\=5", sent.split("\n"))

    def test_reconstruct_rejects_marker_past_reference(self):
        header = content._CONTAIN_FMT % (1, "x", "y")
        with self.assertRaises(ValueError):
            content.reconstruct(header + "\n=99", "only one line")

    def test_no_fold_against_stale_dead_or_folded_reference(self):
        """References must be live, not stale and sent in full (depth never exceeds 1)."""
        body = jsonl_text(40)
        grep = "\n".join("a:%d: %s" % (i, line) for i, line in enumerate(body.splitlines(), 1))
        cr = content.ContentReuse()
        cr.process("read_file", {"path": "a"}, numbered_read(body))
        cr.process("edit_file", {"path": "a"}, "ok")
        self.assertEqual(cr.process("grep", {"regex": "id"}, grep), grep)
        cr, messages = content.ContentReuse(), []
        cr._messages = messages            # bound, but the read is not in the context
        cr.process("read_file", {"path": "a"}, numbered_read(body))
        self.assertEqual(cr.process("grep", {"regex": "id"}, grep), grep)
        cr = content.ContentReuse()
        cr.process("read_file", {"path": "a"}, numbered_read(body))
        cr.process("bash", {"command": "cat a"}, body)          # a contain fold of #1
        cr.process("grep", {"regex": "id"}, grep)
        for step in range(4):
            cr.process("bash", {"command": "c%d" % step}, body + "\nextra %d" % step)
        self.assertEqual({ev["ref"] for ev in cr.events if ev["ref"]}, {1})
        self.assertEqual(max(ev["depth"] for ev in cr.events), 1)

    def test_below_floor_falls_back(self):
        """Few shared lines save too little, so the original is sent."""
        cr = content.ContentReuse()
        body = jsonl_text(40)
        cr.process("bash", {"command": "cat a"}, body)
        fresh = "\n".join("new line %d with value %d and more text" % (i, i * 7) for i in range(30))
        original = "\n".join(body.splitlines()[:3]) + "\n" + fresh
        self.assertEqual(cr.process("bash", {"command": "x"}, original), original)
        self.assertEqual(last_reason(cr), "below_floor")

    def test_lsh_recalls_five_shared_lines_out_of_sixty(self):
        """A 5-line output contained in a 60-line one is a 128x1 candidate and folds."""
        cr = content.ContentReuse()
        lines = jsonl_text(60).splitlines()
        cr.process("bash", {"command": "cat big"}, "\n".join(lines))
        cr.process("bash", {"command": "cat other"}, config_text("gamma", 3))
        small = "\n".join(lines[10:15])
        sent = cr.process("bash", {"command": "sed -n 11,15p big"}, small)
        self._assert_contain(cr, sent, small, 1)
        self.assertEqual(cr.stats["folds_contain"], 1)

    def test_exact_repeat_of_a_fold_names_the_fold(self):
        """An exact repeat may name an earlier fold (EXACT_SLACK); other folds need a full one."""
        cr = content.ContentReuse()
        base = config_text("alpha", 1, lines=60).split("\n")
        first = "\n".join(base)
        second = "\n".join(base[:20] + ["changed line"] + base[21:])
        third = "\n".join(base[:30] + ["other change"] + base[31:])
        for step, out in enumerate((first, second, second, third)):
            self.assertEqual(cr.expand(cr.process("bash", {"command": "c%d" % step}, out)), out)
        self.assertEqual([(ev["kind"], ev["ref"], ev["depth"]) for ev in cr.events],
                         [("full", None, 0), ("diff", 1, 1), ("exact", 2, 2), ("diff", 1, 1)])

    def test_compaction_re_expands_contain_folds(self):
        """After a compaction, a contain fold left in the context is replaced by its original."""
        body = jsonl_text(40)
        cr, messages = content.ContentReuse(), []

        class FakeHarness:
            pass
        harness = FakeHarness()
        harness.messages = messages
        harness._before_turn = lambda msgs: [{"role": "user", "text": "summary"}] + msgs[1:]
        cr.attach(harness)
        for call, out in ((("read_file", {"path": "a"}), numbered_read(body)),
                          (("bash", {"command": "cat a"}), body)):
            messages.append({"role": "tool", "text": cr.process(*call, out)})
        self.assertTrue(content.HEADER_CONTAIN.match(messages[1]["text"]))
        after = harness._before_turn(messages)
        self.assertEqual(after[1]["text"], body)


class WrapTests(unittest.TestCase):
    @unittest.skipUnless(support.HAS_SPARTACUS, "Spartacus not available")
    def test_wrap_preserves_names_and_specs(self):
        """C-11: wrap(core_tools) keeps names and specs and includes write_file/edit_file."""
        with support.temp_dir() as work:
            originals = _core_tools(work)
            wrapped = content.ContentReuse().wrap(originals)
            expected = {t.name: t.spec for t in originals
                        if t.name in content.WRAPPED + content.OBSERVED}
            self.assertEqual({t.name: t.spec for t in wrapped}, expected)
            self.assertTrue({"write_file", "edit_file"} <= set(expected))

    @unittest.skipUnless(support.HAS_SPARTACUS, "Spartacus not available")
    def test_wrapped_tools_behave_like_originals(self):
        """C-11: short outputs are unchanged and a raising tool still raises."""
        with support.temp_dir() as work:
            originals = {t.name: t for t in _core_tools(work)}
            wrapped = {t.name: t for t in content.ContentReuse().wrap(list(originals.values()))}
            self.assertEqual(wrapped["write_file"].run(path="a.txt", content="hi\n"),
                             originals["write_file"].run(path="a.txt", content="hi\n"))
            self.assertEqual(wrapped["read_file"].run(path="a.txt"), "1\thi")
            self.assertEqual(wrapped["list_files"].run(), originals["list_files"].run())
            with self.assertRaises(FileNotFoundError):
                wrapped["read_file"].run(path="missing.txt")
            with self.assertRaises(PermissionError):
                wrapped["read_file"].run(path="../../escape.txt")

    def test_wrap_drops_unknown_and_supports_plain_tool_objects(self):
        """C-11: tools outside WRAPPED/OBSERVED are not returned; non-dataclass tools still wrap."""
        class PlainTool:
            def __init__(self, name, spec, run):
                self.name, self.spec, self.run = name, spec, run

        def failing(**_):
            raise OSError("disk gone")

        spec = {"schema": {"name": "bash"}}
        tools = [PlainTool("bash", spec, lambda command: "ok " + command),
                 PlainTool("other", {}, lambda: "x"), PlainTool("grep", {}, failing)]
        wrapped = {t.name: t for t in content.ContentReuse().wrap(tools)}
        self.assertEqual(set(wrapped), {"bash", "grep"})
        self.assertIs(wrapped["bash"].spec, spec)
        self.assertEqual(wrapped["bash"].run(command="ls"), "ok ls")
        with self.assertRaises(OSError):
            wrapped["grep"].run(regex="x")


class OrdinalTests(unittest.TestCase):
    """#k in a [reuse] header is the k-th tool result the model sees."""

    @unittest.skipUnless(support.HAS_SPARTACUS, "Spartacus not available")
    def test_failing_and_blocked_calls_keep_ordinals_aligned(self):
        """A raising read, a BLOCKED call and a non-wrapped tool each take an ordinal."""
        with support.temp_dir() as work:
            _core_tools(work)   # puts Spartacus on sys.path
            from spartacus import loop
            with open(os.path.join(work, "a.py"), "w", encoding="utf-8") as handle:
                handle.write(config_text("alpha", 1))
            cr = content.ContentReuse()
            tools = {t.name: t for t in cr.tools(work)}
            tools["remember"] = type(tools["bash"])("remember", {}, lambda **_: "noted")
            messages = []

            class FakeHarness:
                pass
            harness = FakeHarness()
            harness.messages, harness._before_turn = messages, lambda msgs: msgs
            cr.attach(harness)
            calls = [({"name": "read_file", "args": {"path": "missing.py"}}, None),
                     ({"name": "read_file", "args": {"path": "a.py"}}, None),
                     ({"name": "bash", "args": {"command": "ls"}}, "denied"),
                     ({"name": "remember", "args": {}}, None),
                     ({"name": "read_file", "args": {"path": "a.py"}}, None)]
            for call, block in calls:
                result = loop._execute(call, tools, lambda c, block=block: block)
                messages.append({"role": "tool", "name": call["name"], "text": str(result)})
            texts = [m["text"] for m in messages]
            self.assertTrue(texts[0].startswith("ERROR"))
            self.assertTrue(texts[2].startswith("BLOCKED"))
            match = content.HEADER_EXACT.match(texts[4])
            self.assertIsNotNone(match, texts[4][:80])
            self.assertEqual(int(match.group(1)), 2)

    def test_unattached_raising_call_uses_an_ordinal(self):
        """Without attach, a wrapped call that raises still consumes its number."""
        def failing(**_):
            raise OSError("gone")

        class PlainTool:
            def __init__(self, name, spec, run):
                self.name, self.spec, self.run = name, spec, run
        cr = content.ContentReuse()
        text = config_text("beta", 2)
        tools = {t.name: t for t in cr.wrap([PlainTool("grep", {}, failing),
                                             PlainTool("bash", {}, lambda command: text)])}
        with self.assertRaises(OSError):
            tools["grep"].run(regex="x")
        tools["bash"].run(command="cat a")
        sent = tools["bash"].run(command="cat a")
        self.assertEqual(int(content.HEADER_EXACT.match(sent).group(1)), 2)


class RuleTests(unittest.TestCase):
    def test_content_source_has_no_forbidden_reads(self):
        """C-15: content.py never mentions hidden data, MANIFEST, labels, or opens files."""
        with open(content.__file__, encoding="utf-8") as handle:
            source = handle.read()
        for needle in ("hidden", "MANIFEST", "labels", "open("):
            with self.subTest(needle=needle):
                self.assertNotIn(needle, source)


def _core_tools(workdir: str) -> list:
    """spartacus.tools.core_tools(workdir), imported without writing bytecode upstream."""
    sys.dont_write_bytecode = True
    if support.SPARTACUS not in sys.path:
        sys.path.insert(0, support.SPARTACUS)
    from spartacus import tools as sp_tools
    return sp_tools.core_tools(workdir)


if __name__ == "__main__":
    unittest.main()
