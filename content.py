"""Content-level reuse for tool outputs (spec: docs/spec/content_and_eval.md §1).

Wraps the Spartacus core tools under the same names and specs, passed back as
``Harness(extra_tools=...)``. A tool output that repeats, exactly or nearly, an earlier output
of the same trajectory is sent as a ``[reuse]`` reference to it plus the lines that differ.
MinHash/LSH (minhash.py, 32x4 bands) only shortlists candidates; the exact line diff, a savings
floor and a runtime round-trip check (``render(decode(fold)) == output``) decide, so folds are
lossless. The Harness must be built with ``enable_subagents=False``: ``Harness._child`` drops
``extra_tools``, so a sub-agent would bypass this layer. Call ``attach(harness)`` for exact
liveness and compaction safety (§1.7). References: Broder 1997 (MinHash); difflib line diffs.
"""

import dataclasses
import difflib
import hashlib
import os
import re
import time
from collections import Counter
from dataclasses import dataclass

from minhash import LSHIndex, MinHasher, estimate, shingles

WRAPPED = ("read_file", "grep", "bash", "list_files")
OBSERVED = ("write_file", "edit_file")
MIN_CHARS = 400
MIN_SAVED_CHARS = 200
MIN_SAVING_FRAC = 0.30
MAX_DEPTH = 3
TOP_K = 3
BANDS, ROWS = 32, 4
LABEL_MAX = 120
HEADER_EXACT = re.compile(r'^\[reuse\] identical to earlier tool result #(\d+) \(')
HEADER_DIFF = re.compile(r'^\[reuse\] earlier tool result #(\d+)'
                         r'( with every line prefixed "> ")? \(')
LEGEND_PREFIX = "Only these lines differ"
CHANGE = re.compile(r"([+-]?)(\d+)\t(.*)")   # one change line: "N\t", "+N\t" or "-N\t" + text
TRUNC_RE = re.compile(r"(^|\n)\.\.\. truncated at \d+ lines; the file has \d+$"
                      r"|\n\.\.\. \d+ characters cut \.\.\.\n")
CRITICAL_RE = re.compile(r"[A-Za-z_][\w.\-]*=\S+|[A-Za-z]+-\d[\w\-]*|\d+(?:[.:]\d+)*")

_EXACT_FMT = ("[reuse] identical to earlier tool result #%d (%s); treat this result as that "
              "full output.")
_DIFF_FMT = ("[reuse] earlier tool result #%d%s (%s) with the changes below; every other line is "
             "identical. This result is %s.")
_QUOTED = ' with every line prefixed "> "'
_LABEL_ARG = {"read_file": "path", "grep": "regex", "bash": "command", "list_files": "pattern"}


@dataclass
class Entry:
    """One stored tool output of the current trajectory."""

    k: int
    tool: str
    label: str
    path: str | None
    numbered: bool
    lines: list[str]
    output: str
    sent: str
    digest: str
    sig: tuple | None
    depth: int
    stale: bool = False


def raw_lines(output: str) -> tuple[list[str], bool]:
    """Split an output into raw lines, stripping read_file 'N<TAB>' numbering when exact."""
    parts = output.split("\n")
    if all(p.startswith("%d\t" % i) for i, p in enumerate(parts, 1)):
        lines = [p.split("\t", 1)[1] for p in parts]
        if render(lines, True) == output:
            return lines, True
    return parts, False


def render(lines: list[str], numbered: bool) -> str:
    """Inverse of raw_lines."""
    if numbered:
        return "\n".join("%d\t%s" % (i, line) for i, line in enumerate(lines, 1))
    return "\n".join(lines)


def quote(lines: list[str]) -> list[str]:
    """Email-style quoting: '> ' + line, or '>' for an empty line."""
    return ["> " + line if line else ">" for line in lines]


def make_label(name: str, args: dict) -> str:
    """One-line 'tool arg' label, at most LABEL_MAX characters."""
    arg = args.get(_LABEL_ARG.get(name, ""))
    if name == "grep" and args.get("pattern") not in (None, "*"):
        arg = "%s in %s" % (arg, args["pattern"])
    label = " ".join(("%s %s" % (name, arg if arg is not None else "")).split())
    return label if len(label) <= LABEL_MAX else label[:LABEL_MAX - 1] + "…"


def encode(new_lines: list[str], ref_lines: list[str], header: str, numbered: bool,
           show_removed: str = "net") -> str:
    """Diff fold: header, legend, then one line per change (content_and_eval §1.6).

    "N\\ttext" replaces one reference line (line N of the new output), "+N\\ttext" inserts new
    line N, "-N\\ttext" deletes reference line N. Under "net" an equal-length run of changes is
    written as replacements; under "all" every removed line is shown as a deletion.
    """
    match = HEADER_DIFF.match(header)
    if match is None or "\n" in header:
        raise ValueError("header must be one line matching HEADER_DIFF")
    changes = []
    matcher = difflib.SequenceMatcher(None, ref_lines, new_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            pairs = min(i2 - i1, j2 - j1) if show_removed == "net" else 0
            changes += ["%d\t%s" % (j + 1, new_lines[j]) for j in range(j1, j1 + pairs)]
            changes += ["-%d\t%s" % (i + 1, ref_lines[i]) for i in range(i1 + pairs, i2)]
            changes += ["+%d\t%s" % (j + 1, new_lines[j]) for j in range(j1 + pairs, j2)]
    return "\n".join([header, _legend(changes, "#" + match.group(1), numbered)] + changes)


def _legend(changes: list[str], ref: str, numbered: bool) -> str:
    """Line 2 of a diff fold: what each kind of change line present in the fold means."""
    signs = {line[0] for line in changes}
    same = "line N of %s" % ref if signs <= set("0123456789") else "the matching line of %s" % ref
    parts = ['"N<TAB>text" replaces %s' % same] if signs - set("+-") else []
    parts += ['"+N<TAB>text" is an inserted line N'] if "+" in signs else []
    parts += ['"-N<TAB>text" is line N of %s, deleted' % ref] if "-" in signs else []
    return "%s (numbered as in this %s): %s." % (LEGEND_PREFIX, "file" if numbered else "output",
                                                "; ".join(parts) or "none")


def decode(text: str, ref_lines: list[str]) -> list[str]:
    """Rebuild the new raw lines from a fold and the reference lines; ValueError on mismatch."""
    lines = text.split("\n")
    if HEADER_EXACT.match(lines[0]):
        if len(lines) > 1:
            raise ValueError("an exact fold is one line")
        return list(ref_lines)
    match = HEADER_DIFF.match(lines[0])
    if match is None:
        raise ValueError("not a [reuse] fold")
    if len(lines) < 2 or not lines[1].startswith(LEGEND_PREFIX):
        raise ValueError("missing legend line")
    ref = quote(ref_lines) if match.group(2) else list(ref_lines)
    out, pos = [], 0
    for line in lines[2:]:
        change = CHANGE.fullmatch(line)
        if change is None:
            raise ValueError("bad change line %r" % line[:40])
        sign, number, body = change.group(1), int(change.group(2)), change.group(3)
        skip = number - 1 - (pos if sign == "-" else len(out))   # unchanged lines before it
        if skip < 0 or pos + skip + (sign != "+") > len(ref):
            raise ValueError("line %s%d out of order or past the reference" % (sign, number))
        out += ref[pos:pos + skip]
        pos += skip
        if sign == "-" and ref[pos] != body:
            raise ValueError("deleted line differs from the reference")
        out += [body] if sign != "-" else []
        pos += sign != "+"
    return out + ref[pos:]


def critical_tokens(text: str) -> set[str]:
    """Numbers, ids, versions and key=value tokens (audit only, never a decision input)."""
    return set(CRITICAL_RE.findall(text))


class ContentReuse:
    """Per-trajectory store of tool outputs that folds repeats into [reuse] references."""

    def __init__(self, min_chars: int = MIN_CHARS, min_saving: float = MIN_SAVING_FRAC,
                 min_saved_chars: int = MIN_SAVED_CHARS, max_depth: int = MAX_DEPTH,
                 top_k: int = TOP_K, bands: int = BANDS, rows: int = ROWS,
                 show_removed: str = "net", mask_numbers: bool = False,
                 quote_aware: bool = False, enabled: bool = True) -> None:
        if show_removed not in ("net", "all"):
            raise ValueError("show_removed must be 'net' or 'all'")
        self.min_chars, self.min_saving = min_chars, min_saving
        self.min_saved_chars, self.max_depth = min_saved_chars, max_depth
        self.top_k, self.show_removed = top_k, show_removed
        self.mask_numbers, self.quote_aware, self.enabled = mask_numbers, quote_aware, enabled
        self.entries: list[Entry] = []
        self.events: list[dict] = []
        self._k = self._compactions = self._dropped = 0  # _dropped: tool messages compacted away
        self._by_k: dict[int, Entry] = {}
        self._by_digest: dict[str, list[Entry]] = {}
        self._sigs: dict[str, tuple] = {}
        self._sent: dict[str, str] = {}
        self._hasher, self._lsh = MinHasher(), LSHIndex(bands, rows)
        self._messages: list | None = None

    def wrap(self, tools: list) -> list:
        """Same-name, same-spec wrappers for WRAPPED and OBSERVED tools; others are dropped."""
        out = []
        for tool in tools:
            if tool.name in WRAPPED + OBSERVED:
                run = self._routed(tool.name, tool.run)
                out.append(dataclasses.replace(tool, run=run) if dataclasses.is_dataclass(tool)
                           else type(tool)(tool.name, tool.spec, run))
        return out

    def _routed(self, name: str, original):
        """A run() that calls the original tool (exceptions propagate) and routes via process.
        The ordinal is taken before the call, so a call that raises still uses up its number."""
        def run(**args):
            k = self._next_ordinal()
            return self.process(name, args, str(original(**args)), k)
        return run

    def _next_ordinal(self) -> int:
        """Ordinal of the next tool result: its 1-based position among all tool messages of
        the trajectory when attached, else one more than the last ordinal used."""
        if self._messages is not None:
            self._k = self._dropped + 1 + sum(m.get("role") == "tool" for m in self._messages)
        else:
            self._k += 1
        return self._k

    def tools(self, workdir: str) -> list:
        """wrap(spartacus.tools.core_tools(workdir)); imports spartacus lazily."""
        from spartacus import tools as sp_tools  # lazy: the core layer never needs spartacus
        return self.wrap(sp_tools.core_tools(workdir))

    def attach(self, harness) -> None:
        """Bind harness.messages for liveness and re-expand folds after compaction."""
        self._messages = harness.messages  # the loop mutates it in place (messages[:] = ...)
        original = harness._before_turn

        def before_turn(messages):
            before = sum(m.get("role") == "tool" for m in messages)
            out = original(messages)
            if out is messages:  # context.compact returns the same object on a no-op
                return out
            self._compactions += 1
            self._dropped += before - sum(m.get("role") == "tool" for m in out)
            return [dict(msg, text=self._sent[msg["text"]])
                    if msg.get("role") == "tool" and str(msg.get("text")).startswith("[reuse]")
                    and msg["text"] in self._sent else msg for msg in out]

        harness._before_turn = before_turn

    def expand(self, text: str) -> str:
        """Original output for a sent fold; other text unchanged."""
        return self._sent.get(text, text)

    def process(self, name: str, args: dict, output: str, k: int | None = None) -> str:
        """Return the text to send for one tool output (a fold or the original); never raises.
        k is the output's ordinal (see _next_ordinal); None takes the next one."""
        start = time.perf_counter()
        k = self._next_ordinal() if k is None else k
        try:
            sent = self._process(k, name, args, output)
        except Exception as err:  # §1.10: the layer must never break a tool call
            sent = self._log(k, name, name, "pass", "internal_error:" + type(err).__name__,
                             output, output)
        self.events[-1]["ms"] = (time.perf_counter() - start) * 1000.0
        return sent

    def _process(self, k: int, name: str, args: dict, output: str) -> str:
        """The §1.4 algorithm: pass-through checks, exact repeat, then near repeat."""
        label = make_label(name, args)
        reason = self._pass_reason(name, args, output)
        if reason:
            return self._log(k, name, label, "pass", reason, output, output)
        lines, numbered = raw_lines(output)
        data = ("1" if numbered else "0") + "\0" + "\n".join(lines)   # render class + raw lines
        digest = hashlib.blake2b(data.encode("utf-8", "surrogatepass")).hexdigest()
        if digest not in self._sigs:
            self._sigs[digest] = self._hasher.signature(
                shingles("\n".join(lines), mask_numbers=self.mask_numbers))
        path = os.path.normpath(str(args.get("path") or "")) if name == "read_file" else None
        entry = Entry(k, name, label, path, numbered, lines, output, output, digest,
                      self._sigs[digest], 0)
        live = None if self._messages is None else {  # unbound: every entry counts as live
            m.get("text") for m in self._messages if m.get("role") == "tool"}
        same = [e for e in self._by_digest.get(digest, []) if self._usable(e, numbered, live)]
        if same:
            ref = min(same, key=lambda e: (e.depth, -e.k))
            sent = _EXACT_FMT % (ref.k, ref.label)
            if self._saved_ok(output, sent):
                return self._store(entry, sent, ref, "exact", None, 1.0, len(same))
        return self._near(entry, live)

    def _near(self, entry: Entry, live: set | None) -> str:
        """Fold against the best of the top-k LSH candidates, or store the output in full."""
        cands = [e for e in map(self._by_k.get, self._lsh.query(entry.sig))
                 if self._usable(e, entry.numbered, live)]
        cands.sort(key=lambda e: (-estimate(entry.sig, e.sig), -e.k))
        best = None
        for ref in cands[:self.top_k]:
            for quoted in (False, True) if self.quote_aware else (False,):
                header = _DIFF_FMT % (ref.k, _QUOTED if quoted else "", ref.label, entry.label)
                fold = encode(entry.lines, quote(ref.lines) if quoted else ref.lines, header,
                              entry.numbered, self.show_removed)
                if best is None or (len(fold), -ref.k) < (len(best[0]), -best[1].k):
                    best = (fold, ref)
        if best is None:
            reason = "no_candidate"
        elif not self._saved_ok(entry.output, best[0]):
            reason = "below_floor"
        elif not self._round_trips(best[0], best[1], entry):
            reason = "roundtrip_fail"
        else:
            return self._store(entry, best[0], best[1], "diff", None,
                               estimate(entry.sig, best[1].sig), len(cands))
        est_j = estimate(entry.sig, cands[0].sig) if cands else None
        return self._store(entry, entry.output, None, "full", reason, est_j, len(cands))

    @staticmethod
    def _round_trips(fold: str, ref: Entry, entry: Entry) -> bool:
        """True when the fold decodes against ref back to exactly entry.output."""
        try:
            return render(decode(fold, ref.lines), entry.numbered) == entry.output
        except Exception:  # §1.10: any decode failure is a round-trip failure, never a crash
            return False

    def _pass_reason(self, name: str, args: dict, output: str) -> str | None:
        """Why an output is sent unchanged without being stored, or None if it is eligible."""
        if name in OBSERVED:
            path = os.path.normpath(str(args.get("path") or ""))
            for entry in self.entries:
                if entry.path == path:
                    entry.stale = True  # §0.1 R5: never reference a read of a since-written file
            return "observer"
        checks = (("not_wrapped", name not in WRAPPED), ("disabled", not self.enabled),
                  ("short", len(output) < self.min_chars),
                  ("error_output", output.startswith(("ERROR", "BLOCKED"))),
                  ("truncated", TRUNC_RE.search(output) is not None))
        return next((reason for reason, hit in checks if hit), None)

    def _usable(self, entry: Entry, numbered: bool, live: set | None) -> bool:
        """Entry may be referenced: same render class, not stale, shallow, still live."""
        return (entry.numbered == numbered and not entry.stale and entry.depth < self.max_depth
                and (live is None or entry.sent in live))

    def _saved_ok(self, output: str, sent: str) -> bool:
        """The fold clears both the absolute and the fractional savings floor."""
        saved = len(output) - len(sent)
        return saved >= max(self.min_saved_chars, self.min_saving * len(output))

    def _store(self, entry: Entry, sent: str, ref: Entry | None, kind: str, reason: str | None,
               est_j: float | None, cands: int) -> str:
        """Record an eligible output (full, exact or diff) so later outputs can reference it."""
        entry.sent = sent
        entry.depth = ref.depth + 1 if ref else 0
        self._lsh.add(entry.k, entry.sig)
        self.entries.append(entry)
        self._by_k[entry.k] = entry
        self._by_digest.setdefault(entry.digest, []).append(entry)
        self._sent[sent] = entry.output
        return self._log(entry.k, entry.tool, entry.label, kind, reason, entry.output, sent,
                         ref.k if ref else None, entry.depth, est_j, cands)

    def _log(self, k: int, tool: str, label: str, kind: str, reason: str | None, output: str,
             sent: str, ref: int | None = None, depth: int = 0, est_j: float | None = None,
             cands: int = 0) -> str:
        """Append one §1.8 event and return the text to send."""
        self.events.append({"k": k, "tool": tool, "label": label, "kind": kind, "reason": reason,
                            "ref": ref, "depth": depth, "est_j": est_j, "cands": cands,
                            "orig_chars": len(output), "sent_chars": len(sent), "ms": 0.0})
        return sent

    @property
    def stats(self) -> dict:
        """Aggregate counters (content_and_eval §1.8)."""
        events = self.events
        kinds = Counter(ev["kind"] for ev in events)
        fallbacks = dict(Counter(ev["reason"] for ev in events if ev["kind"] in ("full", "pass")))
        chars_in = sum(ev["orig_chars"] for ev in events)
        chars_out = sum(ev["sent_chars"] for ev in events)
        return {"outputs": sum(ev["tool"] in WRAPPED for ev in events),
                "eligible": kinds["full"] + kinds["exact"] + kinds["diff"],
                "folds_exact": kinds["exact"], "folds_diff": kinds["diff"], "fallbacks": fallbacks,
                "chars_in": chars_in, "chars_out": chars_out, "chars_saved": chars_in - chars_out,
                "content_ms": sum(ev["ms"] for ev in events),
                "roundtrip_fail": fallbacks.get("roundtrip_fail", 0),
                "compactions": self._compactions, "unbound": self._messages is None,
                "internal_errors": sum(n for reason, n in fallbacks.items()
                                       if reason.startswith("internal_error"))}
