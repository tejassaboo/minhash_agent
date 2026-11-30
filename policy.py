"""Task-level reuse: answer a task from an earlier graded answer only when it is the same item.

Spec: docs/spec/policy.md. Pipeline per task:
  1. MinHash/LSH (128 bands x 1 row) retrieves the candidates: a pair with Jaccard J is found with
     probability 1 - (1 - J)^128, about 1 at the J ~ 0.07-0.1 of paraphrased duplicates.
  2. The normalised validation key (the INSTRUCTIONS "Validation" fields) must match exactly;
     the exact-key bucket is used only as the veto/consensus set.
  3. Necessary mode: the cue sets must be equal (empty only matches empty); then exact
     Jaccard >= tau_eff, or an equal non-empty cue signature above a low floor.
  4. Every passing key-mate must agree (consensus); optionally a close disagreeing one vetoes.
  5. Otherwise run the agent. Abstention is the default; lookup never raises.
  6. The index grows only through record(..., verified=True), never from a lookup.
Exact Jaccard re-scoring of the LSH shortlist is the candidate-then-check step of MMDS ch. 3.
Layout: defaults, public API, DATASET_RULES (the only dataset-specific code), text helpers.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
from collections import namedtuple
from dataclasses import asdict, dataclass, field

from minhash import (NUM_PERM, SEED, TASK_BANDS, TASK_ROWS, LSHIndex, MinHasher, estimate,
                     jaccard, shingles)

TAU_NECESSARY = 0.70        # exact-J threshold in necessary mode
TAU_CUE = 0.20              # J floor for the equal-cue path
TAU_HIST_MARGIN = 0.10      # tau_eff = max(TAU_NECESSARY, worst history-twin J + margin)
NEAR_TIE_WINDOW = None      # off; e.g. 0.10 vetoes a disagreeing key-mate within 0.10 J of the best
RETRIEVAL = "lsh"           # LSH is the sole retriever; the key bucket only vetoes
NECESSARY_PHRASE = "necessary not sufficient"   # in the Validation section -> necessary mode
ENV_FILES = ("INSTRUCTIONS.md", "history.jsonl", "db.json")   # the only files the policy opens


# ================================================================================ public API
@dataclass(frozen=True)
class PolicyParams:
    """Every policy knob; module constants are the shipped defaults (policy.md §2)."""

    tau_necessary: float = TAU_NECESSARY
    tau_cue: float = TAU_CUE
    tau_hist_margin: float = TAU_HIST_MARGIN
    near_tie_window: float | None = NEAR_TIE_WINDOW
    bands: int = TASK_BANDS
    rows: int = TASK_ROWS
    seed: int = SEED
    # Experiment-only ablation switches; the defaults are the shipped policy.
    use_cue: bool = True
    use_ids: bool = True
    retrieval: str = RETRIEVAL      # "lsh" | "union" (LSH + exact-key bucket) | "key"
    decide_on: str = "exact"        # "exact" J | "estimate" (MinHash J-hat)
    force_mode: str | None = None   # None | "necessary" | "sufficient"
    gate: bool = True               # False: key equality not required (similarity-only ablation)


@dataclass
class Decision:
    """Outcome of one lookup: reuse (with a deep-copied answer) or run the agent."""

    action: str                     # "reuse" | "agent"
    answer: dict | None
    reason: str                     # policy.md §6.2 reason code
    log: dict                       # policy.md §6.1 decision-log row
    candidates: list[dict] = field(default_factory=list)   # §7 candidate rows (sweep replay)


# One indexed, graded item: a history record or a task recorded after grading. source is
# "history" | "task" | "reuse"; label = canon(answer minus label_ignore); consensus = canon(answer).
_Entry = namedtuple("_Entry", "id source key shingles sig cue ids answer label consensus")


class TaskReusePolicy:
    """Index of graded answers for one dataset environment, queried before running the agent."""

    def __init__(self, env_dir: str, params: PolicyParams = PolicyParams()) -> None:
        """Index env_dir's history; read mode and cue lexicon from its INSTRUCTIONS."""
        if (params.retrieval not in ("lsh", "union", "key")
                or params.decide_on not in ("exact", "estimate")
                or params.force_mode not in (None, "necessary", "sufficient")):
            raise ValueError(f"unknown policy params: {params}")
        self.params, self._env_dir = params, env_dir
        self._entries, self._by_key, self._reused_tids = {}, {}, set()
        self._lsh, self._mh = LSHIndex(params.bands, params.rows), MinHasher(NUM_PERM, params.seed)
        instructions = self._read("INSTRUCTIONS.md") or ""
        self.lexicon = cue_lexicon(instructions)
        self._ctx = {"venue_aliases": venue_aliases(self._read("db.json")),
                     "doc_rules": doc_rules(instructions)}
        records = []
        for line in filter(str.strip, (self._read("history.jsonl") or "").splitlines()):
            with contextlib.suppress(ValueError):      # a malformed line is skipped
                records.append(json.loads(line))
        self.kind = detect_kind(records)
        self._kind_from_task = not records             # empty history: the first task decides
        for record in records:
            with contextlib.suppress(KeyError, TypeError, AttributeError):   # unusable: skipped
                if record["hid"] not in self._entries:
                    answer = DATASET_RULES[self.kind].answer(record)
                    self._insert(self._entry(record["hid"], "history", record, answer))
        conflict, self.tau_hist = self._history_twins()
        self.mode, self.mode_reason = self._mode(instructions, conflict)
        self.tau_eff = (max(params.tau_necessary, self.tau_hist + params.tau_hist_margin)
                        if self.mode == "necessary" else 0.0)

    def lookup(self, task: dict | str | os.PathLike) -> Decision:
        """Decide reuse or agent for one incoming task; never raises."""
        log = dict.fromkeys(("tid", "seq", "kind", "mode", "action", "reason", "matched_id",
                             "matched_source", "J", "Jhat"))
        log.update(n_lsh=0, n_bucket_missed_by_lsh=0, q_cue=[])
        try:
            task = _load(task)
            log.update(tid=task.get("tid"), seq=task.get("seq"))
            action, reason, best, rows = self._evaluate(task, log)
        except Exception as e:  # policy.md §5: abstain on any internal failure
            action, reason, best, rows = "agent", "error:" + type(e).__name__, None, []
        answer = None
        if action == "reuse":
            answer = copy.deepcopy(self._entries[best["id"]].answer)
            self._reused_tids.add(log["tid"])
            log.update(matched_id=best["id"], matched_source=best["source"], J=best["J"],
                       Jhat=best["Jhat"])
        log.update(kind=self.kind, mode=self.mode, action=action, reason=reason)
        return Decision(action, answer, reason, log, rows)

    def record(self, task: dict | str | os.PathLike, answer: dict, *, verified: bool) -> bool:
        """Index a graded answer iff verified is True; returns whether it was indexed."""
        if verified is not True:
            return False
        try:  # policy.md §4: a bad record never breaks the stream
            task = _load(task)
            tid = task.get("tid")
            reused = tid in self._reused_tids
            if (self.kind is None or not isinstance(answer, dict) or not isinstance(tid, str)
                    or tid in self._entries):
                return False
            return self._insert(self._entry(tid, "reuse" if reused else "task", task, answer))
        except Exception:
            return False

    def _evaluate(self, task: dict, log: dict) -> tuple[str, str, dict | None, list[dict]]:
        """(action, reason, chosen row, all candidate rows) for one loaded task (policy.md §5).

        Acceptance candidates come from params.retrieval and must share the key (gate); the
        veto rows are the whole exact-key bucket, which can only make a reuse less likely.
        """
        if self.kind is None and self._kind_from_task:
            self.kind = detect_kind([task])
        if self.kind is None:
            return "agent", "unknown-kind", None, []
        key = validation_key(self.kind, task, self._ctx)
        if key is None:
            return "agent", "key-unparseable", None, []
        text = text_for_similarity(self.kind, task)
        shingle_set = frozenset(shingles(text))
        if not shingle_set:
            return "agent", "empty-text", None, []
        query = {"key": key, "shingles": shingle_set, "sig": self._mh.signature(shingle_set),
                 "cue": cue_signature(text, self.lexicon), "ids": id_tokens(text)}
        p, lsh_ids = self.params, self._lsh.query(query["sig"])
        in_lsh, bucket = set(lsh_ids), set(self._by_key.get(key, []))
        retrieved = {"lsh": lsh_ids, "union": sorted(in_lsh | bucket), "key": sorted(bucket)}
        cand_ids = [i for i in retrieved[p.retrieval] if not p.gate or self._entries[i].key == key]
        veto_ids = sorted(bucket) if p.gate else cand_ids
        rows = {i: self._row(i, query, i in in_lsh, i in bucket)
                for i in sorted(set(cand_ids) | set(veto_ids))}
        log.update(n_lsh=len(lsh_ids), n_bucket_missed_by_lsh=len(bucket - in_lsh),
                   q_cue=sorted(query["cue"]))
        action, reason, best = decide(query, [rows[i] for i in cand_ids],
                                      [rows[i] for i in veto_ids], self.mode, self.tau_eff, p)
        return action, reason, best, list(rows.values())

    def _row(self, eid: str, query: dict, in_lsh: bool, in_bucket: bool) -> dict:
        """Candidate feature row (policy.md §7), JSON-serialisable."""
        e = self._entries[eid]
        return {"id": e.id, "source": e.source, "J": jaccard(query["shingles"], e.shingles),
                "Jhat": estimate(query["sig"], e.sig), "key_match": e.key == query["key"],
                "in_lsh": in_lsh, "in_bucket": in_bucket, "cue_eq": e.cue == query["cue"],
                "ids_eq": e.ids == query["ids"], "consensus": json.loads(json.dumps(e.consensus)),
                "answer": copy.deepcopy(e.answer)}

    def _entry(self, eid: str, source: str, record: dict, answer: dict) -> _Entry | None:
        """An index entry for a graded record, or None when its key or text is unusable."""
        key = validation_key(self.kind, record, self._ctx)
        text = text_for_similarity(self.kind, record)
        shingle_set = frozenset(shingles(text))
        if key is None or not shingle_set:
            return None
        ignore = DATASET_RULES[self.kind].label_ignore
        label = {k: v for k, v in answer.items() if k not in ignore}
        return _Entry(eid, source, key, shingle_set, self._mh.signature(shingle_set),
                      cue_signature(text, self.lexicon), id_tokens(text), copy.deepcopy(answer),
                      canon(label), canon(answer))

    def _insert(self, entry: _Entry | None) -> bool:
        """Add an entry to the LSH index, the entry table and the key bucket; False for None."""
        if entry is None:
            return False
        self._lsh.add(entry.id, entry.sig)
        self._entries[entry.id] = entry
        self._by_key.setdefault(entry.key, []).append(entry.id)
        return True

    def _history_twins(self) -> tuple[bool, float]:
        """(any same-key history pair with different labels, max Jaccard over such pairs)."""
        e = self._entries
        pairs = [(a, b) for ids in self._by_key.values() for i, a in enumerate(ids)
                 for b in ids[i + 1:] if e[a].label != e[b].label]
        worst = max((jaccard(e[a].shingles, e[b].shingles) for a, b in pairs), default=0.0)
        return bool(pairs), worst

    def _mode(self, instructions: str, conflict: bool) -> tuple[str, str]:
        """(mode, mode_reason) by P7: any sign that the key is not sufficient wins."""
        section = validation_section(instructions)
        if self.params.force_mode is not None:
            return self.params.force_mode, "forced"
        if section is None:
            return "necessary", "no-validation-section"
        if f" {NECESSARY_PHRASE} " in f" {norm_text(section)} ":
            return "necessary", "instructions"
        return ("necessary", "history-conflict") if conflict else ("sufficient", "instructions")

    def _read(self, name: str) -> str | None:
        """Text of one ENV_FILES file, or None when it is absent or unreadable."""
        try:
            with open(os.path.join(self._env_dir, name), encoding="utf-8") as handle:
                return handle.read()
        except (OSError, UnicodeDecodeError):
            return None


def decide(query: dict, cands: list[dict], veto: list[dict], mode: str, tau_eff: float,
           params: PolicyParams) -> tuple[str, str, dict | None]:
    """Pure decision rule over candidate rows: (action, reason, chosen row or None) (§5).

    query needs only "cue". Sufficient mode: every candidate passes ("key") and every key-mate
    must agree. Necessary mode: a candidate must have the query's identifiers and exactly the
    query's cue set (an empty cue matches only an empty cue); it then passes on J >= tau_eff
    ("tau") or, with a non-empty cue, on J >= tau_cue ("cue"); passing candidates must agree,
    and a disagreeing key-mate within near_tie_window of the best vetoes.
    """
    if not cands:
        return ("agent", "no-candidates", None)
    score = (lambda row: row["Jhat"]) if params.decide_on == "estimate" else (lambda row: row["J"])
    consensus, cue = (lambda row: json.dumps(row["consensus"])), query["cue"]
    if mode == "sufficient":
        passing = [(c, "key") for c in cands]
    else:
        passing = []
        for c in cands:
            if (params.use_ids and not c["ids_eq"]) or (params.use_cue and not c["cue_eq"]):
                continue   # a different identifier or cue set (incl. none vs some): other story
            if score(c) >= tau_eff:
                passing.append((c, "tau"))
            elif params.use_cue and cue and score(c) >= params.tau_cue:
                passing.append((c, "cue"))
    if not passing:
        return ("agent", "below-threshold", None)
    best, path = min(passing, key=lambda cp: (-score(cp[0]), cp[0]["id"]))
    agreed = consensus(best)
    if len({consensus(c) for c, _ in passing}) > 1 or (
            mode == "sufficient" and any(consensus(v) != agreed for v in veto)):
        return ("agent", "conflicting-answers", None)
    window = params.near_tie_window
    if mode == "necessary" and window is not None and any(
            consensus(v) != agreed and score(v) >= score(best) - window for v in veto):
        return ("agent", "near-tie-conflict", None)
    return ("reuse", "reuse:" + path, best)


def params_id(params: PolicyParams) -> str:
    """First 8 hex digits of blake2b over the sorted JSON of the params."""
    return hashlib.blake2b(json.dumps(asdict(params), sort_keys=True).encode()).hexdigest()[:8]


# ============================================================================= DATASET_RULES
# Each entry transcribes the "## Validation" section of that dataset's INSTRUCTIONS.md, the public
# rule for "same item": which fields must match and how they are normalised (quoted per entry).
#   fields        task field names that identify the kind; detection takes the first entry whose
#                 fields the first history record (or task) has, so docs' loose title/body is last
#   text          fields shingled for similarity
#   key           (record, ctx) -> normalised validation key
#   answer        history record -> its graded answer (KeyError when absent)
#   required      fields that must be non-None before a key is built (default: fields)
#   label_ignore  answer fields that do not change which item it is
# "corpus" covers the six scenario datasets, which share one Validation rule. No answers, ids or
# labels appear here; the docs status vocabulary is parsed from INSTRUCTIONS at runtime.
_Rule = namedtuple("_Rule", "fields text key answer required label_ignore", defaults=((), ()))


def _doc_key(record: dict, ctx: dict) -> tuple | None:
    """(IDENT, status class); None unless exactly one class, inside the identifier's family."""
    rules = ctx.get("doc_rules")
    match = rules and rules["id_re"].search(str(record["title"]))
    if not match:
        return None
    ident, text = match.group(0).upper(), norm_text(f"{record['title']} {record['body']}")
    family, classes = re.match(r"[A-Z]*", ident).group(0), rules["classes"]
    found = [c for c, (_, stems) in classes.items() if stems and any(s in text for s in stems)]
    if not found:   # no status word: only a family's stem-less class ("(none)") fits
        found = [c for c, (fam, stems) in classes.items() if fam == family and not stems]
    if len(found) != 1 or classes[found[0]][0] != family:
        return None
    # The status class: the category's suffix ("change-approved" -> "approved"), "none" if stemless.
    return (ident, found[0].split("-", 1)[-1] if classes[found[0]][1] else "none")


def _citation_key(record: dict, ctx: dict) -> tuple | None:
    """(DOI, title, author pairs, venue abbreviation, year), all normalised."""
    cite, aliases = record["citation"], ctx.get("venue_aliases", {})
    if any(cite.get(name) is None for name in ("title", "authors", "venue", "year")):
        return None
    venue = norm_text(cite["venue"])
    return (norm_doi(cite.get("doi") or ""), norm_text(cite["title"]),
            tuple(norm_author(a) for a in cite["authors"]), aliases.get(venue, venue),
            str(cite["year"]))


DATASET_RULES = {
    # "product, error_code and platform match after normalisation ... necessary, not sufficient"
    "tickets": _Rule({"error_code", "platform", "product"}, ("subject", "body"),
                     lambda r, ctx: (norm_text(r["product"]), norm_code(r["error_code"]),
                                     norm_text(r["platform"])),
                     lambda r: {"resolution_id": r["resolution_id"]}),
    # "exception, top_frame and the version series match ... necessary, not sufficient"
    "bugs": _Rule({"exception", "top_frame", "version"}, ("title", "body", "stacktrace"),
                  lambda r, ctx: (str(r["exception"]).split(".")[-1].lower(),
                                  norm_frame(r["top_frame"]), norm_version(r["version"])),
                  lambda r: {"component": r["component"], "root_cause": r["root_cause"]}),
    # "all five normalised graded values are equal: DOI, title, author pairs, venue, year"
    "citations": _Rule({"citation", "raw"}, ("raw",), _citation_key, lambda r: r["verdict"],
                       required=("citation",)),
    # "scenario, kind and target all match after normalisation"
    "corpus": _Rule({"scenario", "kind"}, ("subject", "body"),
                    lambda r, ctx: (norm_code(r["scenario"]), norm_text(r["kind"]),
                                    norm_code(r.get("target") or "")),
                    lambda r: r["answer"]),
    # "both its identifier and its status class match"; duplicate_of names the matched record
    "docs": _Rule({"title", "body"}, ("title", "body"), _doc_key,
                  lambda r: {"category": r["category"], "duplicate_of": r["hid"]},
                  label_ignore=("duplicate_of",)),
}


def detect_kind(records: list[dict]) -> str | None:
    """Dataset kind from the first record's field names (policy.md §3.1); None if unknown."""
    if not records or not isinstance(records[0], dict):
        return None
    return next((k for k, rule in DATASET_RULES.items() if rule.fields <= set(records[0])), None)


def validation_key(kind: str, record: dict, ctx: dict) -> tuple | None:
    """Normalised validation tuple of a record or task; None if any field is missing."""
    rule = DATASET_RULES.get(kind)
    if rule is None or any(record.get(name) is None for name in rule.required or rule.fields):
        return None
    try:
        return rule.key(record, ctx)
    except (KeyError, TypeError, AttributeError):
        return None


def text_for_similarity(kind: str, record: dict) -> str:
    """The free text that is shingled for similarity."""
    return "\n".join(str(record[name]) for name in DATASET_RULES[kind].text)


# ============================================================================= text helpers
_BULLET = re.compile(r"^\s*[-*+]\s")
_INLINE_CODE = re.compile(r"`[^`]*`")
_EMPHASIS = re.compile(r"(?<![*\w])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![*\w])")   # *x*, not **x**
_IDENTIFIER = re.compile(r"\b[A-Za-z]{2,}-?\d{2,}\b")
# INSTRUCTIONS "Categories" lines (policy.md §3.3): '**Family** (`CHG-nnnn`)',
# '- `category`: ... Status words: a, b.' and 'Identifier pattern ...: `regex`'.
_FAMILY_LINE = re.compile(r"^\*\*[^*]+\*\*\s*\(`([A-Za-z]+)-[^`]*`\)")
_STATUS_LINE = re.compile(r"^\s*[-*+]\s+`([\w-]+)`:.*\bStatus words:\s*(.+?)\.?\s*$")
_ID_PATTERN_LINE = re.compile(r"^Identifier pattern\b.*?`([^`]+)`")


def validation_section(instructions_text: str) -> str | None:
    """Text of the '## Validation' section of INSTRUCTIONS.md, or None."""
    lines = instructions_text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("## Validation")), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


def cue_lexicon(instructions_text: str) -> frozenset[str]:
    """Emphasised *phrases* on bullet lines of INSTRUCTIONS.md (inline code removed first)."""
    return frozenset(norm_text(m.group(1)) for line in instructions_text.splitlines()
                     if _BULLET.match(line)
                     for m in _EMPHASIS.finditer(_INLINE_CODE.sub("", line))) - {""}


def doc_rules(instructions_text: str) -> dict | None:
    """{"id_re", "classes": {category: (FAMILY, status stems)}} from INSTRUCTIONS; None if absent.

    A status word becomes a stem by dropping a final "ed" ("approved" -> "approv"), so any
    inflection matches; phrases are kept whole. "(none)" gives a category with no stems.
    """
    family, id_re, classes = None, None, {}
    for line in instructions_text.splitlines():
        if match := _FAMILY_LINE.match(line):
            family = match.group(1).upper()
        elif match := _ID_PATTERN_LINE.match(line):
            try:
                id_re = re.compile(match.group(1), re.I)
            except re.error:
                return None
        elif (match := _STATUS_LINE.match(line)) and family:
            words = [norm_text(w) for w in match.group(2).split(",")]
            classes[match.group(1)] = (family, tuple(
                w[:-2] if w.endswith("ed") and " " not in w else w
                for w in words if w and w != "none"))
    return {"id_re": id_re, "classes": classes} if id_re and classes else None


def venue_aliases(db_text: str | None) -> dict:
    """norm_text(venue name or abbreviation) -> canonical abbreviation; {} without db.json."""
    try:
        return {norm_text(name): venue["abbrev"][0] for venue in json.loads(db_text)["venues"]
                for name in [venue["name"], *venue["abbrev"]]}
    except (ValueError, KeyError, TypeError, IndexError):
        return {}


def cue_signature(text: str, lexicon: frozenset[str]) -> frozenset[str]:
    """Lexicon phrases that occur as whole words in text."""
    padded = " " + norm_text(text) + " "
    return frozenset(p for p in lexicon if " " + p + " " in padded)


def id_tokens(text: str) -> frozenset[str]:
    """Normalised identifier tokens (letters, optional dash, digits) found in text."""
    return frozenset(norm_code(m) for m in _IDENTIFIER.findall(text))


def canon(v):
    """Order- and format-insensitive canonical form of an answer value (policy.md §3.4)."""
    if isinstance(v, dict):
        return tuple(sorted(((str(k).lower(), canon(x)) for k, x in v.items()), key=repr))
    if isinstance(v, (list, tuple)):
        return tuple(sorted(map(canon, v), key=repr))
    if v is None or isinstance(v, bool):
        return v
    return float(v) if isinstance(v, (int, float)) else norm_code(v)


def _load(task) -> dict:
    """A task dict, read from a JSON file when given a path."""
    if isinstance(task, dict):
        return task
    with open(task, encoding="utf-8") as handle:
        return json.load(handle)


def norm_text(s) -> str:
    """Lowercase alphanumeric words joined by single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def norm_code(s) -> str:
    """Lowercase with every non-alphanumeric character removed."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def norm_frame(s) -> str:
    """Canonical dotted stack frame: '.py::', '/' and '::' become '.', no ':line' suffix."""
    frame = re.sub(r"\.py::", ".", str(s).strip().lower())
    return re.sub(r":\d+$", "", frame.replace("/", ".").replace("::", "."))


def norm_version(s) -> str:
    """'major.minor' from the first a.b in s, else norm_text(s)."""
    match = re.search(r"(\d+)\.(\d+)", str(s))
    return f"{match.group(1)}.{match.group(2)}" if match else norm_text(s)


def norm_doi(s) -> str:
    """Lowercase DOI without resolver prefixes or trailing punctuation."""
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(s or "").strip().lower())
    return re.sub(r"^doi:\s*", "", doi).rstrip(". ")


def norm_author(s) -> tuple[str, str]:
    """(surname, first initial), both normalised."""
    name = str(s).strip()
    if "," in name:
        surname, given = [part.strip() for part in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return (norm_text(surname), norm_text(given)[:1])
