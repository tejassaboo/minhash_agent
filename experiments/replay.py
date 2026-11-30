"""Content-reuse replay over real scenario files and synthetic mutations (task T15).

Spec: docs/spec/content_and_eval.md §2.10.4 and §2.12 (content grid); ARCHITECTURE §3.12, §4.
Each unit (a corpus scenario, or a record dataset's env/ top level) is read file by file through the
real Spartacus read_file tool in several seeded orders, plus three mutated near-copies per order,
and every output goes through one ContentReuse. Every sent text must expand and rebuild (from the
transcript alone, via stub.rebuild) to the exact original, and every changed critical token of a
diff fold must appear verbatim in what the model would see (§1.9). Only env/ files are opened.
"""

import difflib
import inspect
import os
import random
import re
import sys
import zlib

import content
from experiments import agent  # noqa: F401  (imported first: puts Spartacus on sys.path)
from experiments import stats, stub
from experiments.config import CACHE, EXIT_DEFECT, EXIT_OK, PERTURBED_DIR
from experiments.schema import REPLAY_EXAMPLE_FIELDS, REPLAY_FIELDS, DatasetRef
from spartacus import tools as sp_tools

RECORD_UNIT = "env"                     # record datasets: the env/ top level is one unit
MUTATION_DIR = os.path.join(PERTURBED_DIR, "tmp")
LSH_FACTOR = "lsh"                      # grid key "lsh=16x8,32x4": bands x rows vary together
SENT_MAX = 4000                         # example records keep at most this many sent chars
IDENT_RE = re.compile(r"[A-Za-z_][\w\-]*")
# §1.9 audit: numbers, ids, versions and key=value tokens (never a decision input).
CRITICAL_RE = re.compile(r"[A-Za-z_][\w.\-]*=\S+|[A-Za-z]+-\d[\w\-]*|\d+(?:[.:]\d+)*")
MOVE_TRIES = 20                         # random (from, to) picks before giving up on a move


def units(ref: DatasetRef) -> list[tuple[str, str]]:
    """(unit name, directory) pairs: each scenario, or the env top level for record datasets."""
    env = os.path.join(ref.dir, "env")
    scenarios = os.path.join(env, "scenarios")
    if not os.path.isdir(scenarios):
        return [(RECORD_UNIT, env)]
    return [(name, os.path.join(scenarios, name)) for name in sorted(os.listdir(scenarios))
            if os.path.isdir(os.path.join(scenarios, name))]


def _unit_files(unit_dir: str, recursive: bool) -> list[str]:
    """Sorted file paths relative to unit_dir (top-level regular files only unless recursive)."""
    if not recursive:
        return sorted(e.name for e in os.scandir(unit_dir) if e.is_file())
    found = []
    for base, dirs, names in os.walk(unit_dir):
        dirs.sort()
        found += [os.path.relpath(os.path.join(base, name), unit_dir) for name in names]
    return sorted(found)


def mutations(unit_dir: str, files: list[str], rng: random.Random, out_dir: str) -> list[str]:
    """Three synthetic near-copies (digit change, id swap, moved line) written under out_dir."""
    if not os.path.realpath(out_dir).startswith(os.path.realpath(CACHE) + os.sep):
        raise ValueError(f"mutation output {out_dir} is not under {CACHE}")
    source = files[rng.randrange(len(files))]
    with open(os.path.join(unit_dir, source), encoding="utf-8", newline="") as handle:
        text = handle.read()
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for tag, edit in (("digit", _change_digit), ("swap", _swap_ident), ("move", _move_line)):
        changed = edit(text, rng)
        if changed is not None and changed != text:
            path = os.path.join(out_dir, f"{tag}-{os.path.basename(source)}")
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(changed)
            written.append(path)
    return written


def _change_digit(text: str, rng: random.Random) -> str | None:
    """Replace one random digit with a different digit."""
    spots = [i for i, char in enumerate(text) if char.isdigit()]
    if not spots:
        return None
    i = spots[rng.randrange(len(spots))]
    digit = str((int(text[i]) + 1 + rng.randrange(9)) % 10)
    return text[:i] + digit + text[i + 1:]


def _swap_ident(text: str, rng: random.Random) -> str | None:
    """Replace one identifier occurrence with a different identifier from the same text."""
    found = list(IDENT_RE.finditer(text))
    names = sorted({m.group() for m in found})
    if len(names) < 2:
        return None
    spot = found[rng.randrange(len(found))]
    other = rng.choice([name for name in names if name != spot.group()])
    return text[:spot.start()] + other + text[spot.end():]


def _move_line(text: str, rng: random.Random) -> str | None:
    """Move one line (with its line ending) to another position."""
    lines = text.splitlines(keepends=True)
    if len(lines) < 2:
        return None
    if not lines[-1].endswith(("\n", "\r")):
        lines[-1] += "\n"       # a moved last line must not glue onto its new neighbour
    for _ in range(MOVE_TRIES):
        moved = list(lines)
        line = moved.pop(rng.randrange(len(moved)))
        moved.insert(rng.randrange(len(moved) + 1), line)
        if text.splitlines() != "".join(moved).splitlines():
            return "".join(moved)
    return None


def replay_unit(unit_dir: str, files: list[str], cr_kwargs: dict) -> tuple[dict, list[dict]]:
    """Counters for one ordered pass over files, plus example records."""
    cr = content.ContentReuse(**cr_kwargs)
    readers: dict[str, object] = {}
    originals, sents, expand_fail = [], [], 0
    for name in files:
        path = os.path.join(unit_dir, name)    # mutation paths are absolute and stay as they are
        root = unit_dir if _inside(path, unit_dir) else os.path.dirname(path)
        if root not in readers:
            readers[root] = next(t for t in sp_tools.core_tools(root) if t.name == "read_file")
        rel = os.path.relpath(path, root)
        output = str(readers[root].run(path=rel))
        sent = cr.process("read_file", {"path": rel}, output)
        expand_fail += cr.expand(sent) != output
        originals.append(output)
        sents.append(sent)
    return _counters(cr, originals, sents, expand_fail), _examples(cr, sents)


def _inside(path: str, root: str) -> bool:
    """True when path resolves to a location under root."""
    return os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


def _counters(cr: content.ContentReuse, originals: list[str], sents: list[str],
              expand_fail: int) -> dict:
    """The REPLAY_FIELDS counters of one pass (content_and_eval §2.10.4)."""
    try:
        rebuilt = stub.rebuild(sents)
    except ValueError:
        rebuilt = [None] * len(sents)
    reconstruct_fail = sum(a != b for a, b in zip(rebuilt, originals)) + expand_fail
    reconstruct_fail += abs(len(rebuilt) - len(originals))
    st = cr.stats
    folds = [(ev, out, sent) for ev, out, sent in zip(cr.events, originals, sents)
             if ev["kind"] in ("diff", "contain")]
    by_k = {entry.k: entry for entry in cr.entries}
    covered = sum(_critical_ok(by_k[ev["ref"]], out, sent, ev["kind"]) for ev, out, sent in folds)
    return {"outputs": st["outputs"], "eligible": st["eligible"],
            "attempts": sum(ev["cands"] > 0 for ev in cr.events),
            "folds_exact": st["folds_exact"], "folds_diff": st["folds_diff"],
            "folds_contain": st["folds_contain"],
            "chars_in": st["chars_in"], "chars_out": st["chars_out"],
            "saving": 1 - st["chars_out"] / st["chars_in"] if st["chars_in"] else 0.0,
            "content_ms": st["content_ms"], "fallbacks": st["fallbacks"],
            "roundtrip_fail": st["roundtrip_fail"], "reconstruct_fail": reconstruct_fail,
            "critical_coverage": covered / len(folds) if folds else 1.0}


def _critical_ok(ref: content.Entry, output: str, sent: str, kind: str) -> bool:
    """§1.9 audit: every critical token of the changed new lines (diff) or of the whole output
    (contain) appears in the sent fold (contain: or in the referenced output)."""
    if kind == "contain":
        return critical_tokens(output) <= critical_tokens(sent) | critical_tokens(ref.output)
    new = content.raw_lines(output)[0]
    opcodes = difflib.SequenceMatcher(None, ref.lines, new, autojunk=False).get_opcodes()
    changed = [new[j] for tag, _, _, j1, j2 in opcodes if tag != "equal" for j in range(j1, j2)]
    return critical_tokens("\n".join(changed)) <= critical_tokens(sent)


def critical_tokens(text: str) -> set[str]:
    """Numbers, ids, versions and key=value tokens of text (CRITICAL_RE)."""
    return set(CRITICAL_RE.findall(text))


def _examples(cr: content.ContentReuse, sents: list[str]) -> list[dict]:
    """The first diff, exact and contain fold and first below-floor fallback of a pass."""
    wanted = {"diff": None, "exact": None, "contain": None, "full": "below_floor"}
    found = []
    for ev, sent in zip(cr.events, sents):
        if ev["kind"] in wanted and wanted[ev["kind"]] in (None, ev["reason"]):
            del wanted[ev["kind"]]
            found.append({"kind": ev["kind"], "reason": ev["reason"], "label": ev["label"],
                          "orig_chars": ev["orig_chars"], "sent_chars": ev["sent_chars"],
                          "sent": sent[:SENT_MAX]})
    return found


def parse_grid(items: list[str]) -> list[tuple[str, dict]]:
    """['k=v1,v2', ...] -> one-factor-at-a-time (cell name, ContentReuse kwargs) list."""
    defaults = {name: p.default for name, p in
                inspect.signature(content.ContentReuse.__init__).parameters.items()
                if p.default is not inspect.Parameter.empty}
    cells = [("default", {})]
    for item in items:
        key, sep, values = item.partition("=")
        key = key.strip()
        if not sep or (key not in defaults and key != LSH_FACTOR):
            raise ValueError(f"bad grid item {item!r}; use k=v1,v2 with k in "
                             f"{sorted(defaults) + [LSH_FACTOR]}")
        for raw in (v.strip() for v in values.split(",") if v.strip()):
            cells.append((f"{key}={raw}", _typed(key, raw, defaults)))
    return cells


def _typed(key: str, raw: str, defaults: dict) -> dict:
    """ContentReuse kwargs for one grid value, typed like the parameter's default."""
    if key == LSH_FACTOR:
        bands, _, rows = raw.lower().partition("x")
        return {"bands": int(bands), "rows": int(rows)}
    default = defaults[key]
    if isinstance(default, bool):
        if raw.lower() not in ("0", "1", "false", "true"):
            raise ValueError(f"{key} takes 0/1, got {raw!r}")
        return {key: raw.lower() in ("1", "true")}
    return {key: type(default)(raw)}


def replay(refs: list[DatasetRef], out_dir: str, orders: int = 10, seed: int = 0,
           grid: list[tuple[str, dict]] | None = None) -> int:
    """Write content_replay.jsonl and replay_examples.jsonl; exit 1 on any failure."""
    grid = grid or [("default", {})]
    rows, examples, seen = [], [], set()
    for ref in refs:
        unit_list = units(ref)
        print(f"replay {ref.name} ({ref.variant}): {len(unit_list)} unit(s) x {orders} order(s) "
              f"x {len(grid)} cell(s)", file=sys.stderr)
        for unit, unit_dir in unit_list:
            unit_rows, found = _replay_orders(ref, unit, unit_dir, orders, seed, grid)
            rows += unit_rows
            for ex in found:                  # first of each kind per dataset build (§4)
                if (ref.name, ref.variant, ex["kind"]) not in seen:
                    seen.add((ref.name, ref.variant, ex["kind"]))
                    examples.append(ex)
    stats.write_jsonl(os.path.join(out_dir, "content_replay.jsonl"), rows)
    stats.write_jsonl(os.path.join(out_dir, "replay_examples.jsonl"), examples)
    bad = [row for row in rows if row["roundtrip_fail"] or row["reconstruct_fail"]
           or row["critical_coverage"] < 1.0]
    print(f"replay: {len(rows)} row(s), {len(bad)} with a defect", file=sys.stderr)
    return EXIT_DEFECT if bad else EXIT_OK


def _replay_orders(ref: DatasetRef, unit: str, unit_dir: str, orders: int, seed: int,
                   grid: list[tuple[str, dict]]) -> tuple[list[dict], list[dict]]:
    """REPLAY_FIELDS rows for every order x grid cell of one unit, plus first-cell examples."""
    base = _unit_files(unit_dir, recursive=unit != RECORD_UNIT)
    head = {"dataset": ref.name, "variant": ref.variant, "unit": unit}
    rows, examples = [], []
    for order in range(orders):
        tag = f"{ref.variant}/{ref.name}/{unit}/{seed}/{order}"
        mut_dir = os.path.join(MUTATION_DIR, ref.variant, ref.name, unit, f"o{order}")
        files = _ordered(base, seed, order)
        files += mutations(unit_dir, base, random.Random(zlib.crc32(tag.encode())), mut_dir)
        for cell, kwargs in grid:
            counters, found = replay_unit(unit_dir, files, kwargs)
            row = {**head, **counters, "order": order, "cell": cell}
            rows.append({field: row[field] for field in REPLAY_FIELDS})
            if cell == grid[0][0]:            # examples come from the first (default) cell
                examples += [{field: {**head, **ex}[field] for field in REPLAY_EXAMPLE_FIELDS}
                             for ex in found]
    return rows, examples


def _ordered(files: list[str], seed: int, order: int) -> list[str]:
    """Order 0 keeps sorted order; order o > 0 is a Random(seed * 1000 + o) shuffle (§2.10.4)."""
    files = sorted(files)
    if order > 0:
        random.Random(seed * 1000 + order).shuffle(files)
    return files
