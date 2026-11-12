"""Held-out data: generated variants, perturbed corpora, and the code freeze (task T14).

Spec: docs/spec/content_and_eval.md §2.10.4, §2.10.5, §2.11. The upstream generators run unchanged
in a subprocess, always with an explicit --out under submission/.cache/ (their default --out is the
upstream dataset directory, which must never be written). Perturbed corpora are copies of the
upstream env/ files with seeded edits; nothing upstream is modified.
"""

import datetime
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import zlib

from experiments.config import (CACHE, CORE_FILES, CORPUS, FROZEN_PATH, PERTURBED_DIR, SUBMISSION,
                                UPSTREAM, VARIANTS_DIR)

# Largest --history-size each generator accepts (MAX_HISTORY in the upstream specs).
MAX_HISTORY = {"tickets": 400, "bugs": 160, "docs": 160, "citations": 160,
               **{name: 70 for name in CORPUS}}
EDIT_P = 0.1                                   # probability of each edit kind, per file
UNICODE = ("é", "—", " ", "→", "ü")
TOKEN_RE = re.compile(r"\b[A-Za-z][\w-]*[-_\d][\w-]*\b")   # host / identifier-like tokens


def assert_under_cache(path: str) -> str:
    """Real path of path, or ValueError if it is not strictly inside submission/.cache."""
    real, cache = os.path.realpath(path), os.path.realpath(CACHE)
    if real == cache or os.path.commonpath([real, cache]) != cache:
        raise ValueError(f"refusing to write outside {cache}: {path!r} -> {real}")
    return real


def generate(names: tuple[str, ...], seeds: list[int], dup_rate: float | None = None,
             history_size: int | None = None, tag: str = "") -> list[str]:
    """Generate VARIANTS_DIR/<name>-s<seed><tag> for every name x seed; return the dirs."""
    outs = []
    for name in names:
        script = os.path.join(UPSTREAM, name, "generate.py")
        if not os.path.isfile(script):
            raise ValueError(f"no upstream generator for dataset {name!r}: {script}")
        limit = MAX_HISTORY.get(name)
        if history_size is not None and limit is not None and not 1 <= history_size <= limit:
            raise ValueError(f"{name}: --history-size must be in 1..{limit}, got {history_size}")
        for seed in seeds:
            out = assert_under_cache(os.path.join(VARIANTS_DIR, f"{name}-s{seed}{tag}"))
            outs.append(out)
            if os.path.isfile(os.path.join(out, "MANIFEST.json")):
                continue                       # already generated (generators are deterministic)
            cmd = [sys.executable, "-B", script, "--seed", str(seed), "--out", out]
            if dup_rate is not None:
                cmd += ["--dup-rate", str(dup_rate)]
            if history_size is not None:
                cmd += ["--history-size", str(history_size)]
            os.makedirs(out, exist_ok=True)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    return outs


def perturb_text(text: str, rng: random.Random, tokens: list[str]) -> str:
    """Apply the seeded line/block/token/CRLF/unicode edits to one file's text.

    Each edit kind fires independently with probability EDIT_P, in a fixed order, so the result is
    a pure function of (text, rng state, tokens).
    """
    def jitter(line: str) -> str:              # same shape, different digits
        return re.sub(r"\d", lambda _: str(rng.randrange(10)), line)

    trailing = text.endswith("\n")
    lines = text.split("\n")
    if trailing:
        lines.pop()
    if lines and rng.random() < EDIT_P:        # replace a line
        i = rng.randrange(len(lines))
        lines[i] = jitter(lines[rng.randrange(len(lines))])
    if lines and rng.random() < EDIT_P:        # insert a line
        lines.insert(rng.randrange(len(lines) + 1), jitter(rng.choice(lines)))
    if len(lines) > 1 and rng.random() < EDIT_P:   # delete a line
        del lines[rng.randrange(len(lines))]
    if len(lines) > 2 and rng.random() < EDIT_P:   # move a block of 2-5 lines
        size = rng.randint(2, min(5, len(lines) - 1))
        start = rng.randrange(len(lines) - size + 1)
        block, lines[start:start + size] = lines[start:start + size], []
        at = rng.randrange(len(lines) + 1)
        lines[at:at] = block
    out = "\n".join(lines) + ("\n" if trailing else "")
    if tokens and rng.random() < EDIT_P:       # rename one identifier everywhere
        old = rng.choice(tokens)
        out = re.sub(rf"(?<![\w-]){re.escape(old)}(?![\w-])", f"{old}x{rng.randrange(100)}", out)
    if out and rng.random() < EDIT_P:          # insert one non-ASCII character
        at = rng.randrange(len(out) + 1)
        out = out[:at] + rng.choice(UNICODE) + out[at:]
    if rng.random() < EDIT_P:                  # CRLF line endings
        out = out.replace("\r\n", "\n").replace("\n", "\r\n")
    return out


def perturb(names: tuple[str, ...], seeds: list[int]) -> list[str]:
    """Write seeded perturbed copies of each corpus dataset's scenarios; return the dirs."""
    outs = []
    for name in (n for n in names if n in CORPUS):
        src = os.path.join(UPSTREAM, name, "env")
        for seed in seeds:
            out = assert_under_cache(os.path.join(PERTURBED_DIR, f"{name}-p{seed}"))
            if os.path.isdir(out):
                shutil.rmtree(out)
            dst = os.path.join(out, "env")
            os.makedirs(dst)
            for entry in sorted(os.listdir(src)):          # top-level files; not incoming/
                if os.path.isfile(os.path.join(src, entry)):
                    shutil.copyfile(os.path.join(src, entry), os.path.join(dst, entry))
            shutil.copytree(os.path.join(src, "scenarios"), os.path.join(dst, "scenarios"))
            rng = random.Random(zlib.crc32(f"{name}|{seed}".encode()))
            for path in _files(os.path.join(dst, "scenarios")):
                with open(path, encoding="utf-8", newline="") as handle:
                    text = handle.read()
                edited = perturb_text(text, rng, sorted(set(TOKEN_RE.findall(text))))
                with open(path, "w", encoding="utf-8", newline="") as handle:
                    handle.write(edited)
            with open(os.path.join(out, "MANIFEST.json"), "w", encoding="utf-8") as handle:
                json.dump({"dataset": name, "perturb_seed": seed}, handle, indent=2)
            outs.append(out)
    return outs


def _files(root: str) -> list[str]:
    """Every file under root, in sorted (deterministic) order."""
    found = []
    for base, dirs, names in os.walk(root):
        dirs.sort()
        found += [os.path.join(base, n) for n in sorted(names)]
    return found


def code_hashes() -> dict[str, str]:
    """sha256 hex of each core file."""
    hashes = {}
    for name in CORE_FILES:
        with open(os.path.join(SUBMISSION, name), "rb") as handle:
            hashes[name] = hashlib.sha256(handle.read()).hexdigest()
    return hashes


def freeze() -> dict:
    """Write results/FROZEN.json with the core hashes and a timestamp; return its content."""
    record = {"sha256": code_hashes(),
              "timestamp": datetime.datetime.now(datetime.timezone.utc)
              .isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(FROZEN_PATH), exist_ok=True)
    with open(FROZEN_PATH, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def check_freeze() -> bool | None:
    """True if the core hashes match FROZEN.json, False if not, None if it is missing."""
    if not os.path.isfile(FROZEN_PATH):
        return None
    with open(FROZEN_PATH, encoding="utf-8") as handle:
        return json.load(handle).get("sha256") == code_hashes()


def parse_seeds(spec: str) -> list[int]:
    """'9001-9005' | '1,3,5' | '7' -> list of ints."""
    seeds = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        lo, sep, hi = part.partition("-")
        seeds += list(range(int(lo), int(hi) + 1)) if sep else [int(part)]
    return seeds
