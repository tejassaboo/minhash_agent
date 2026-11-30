"""Dataset discovery, task loading and per-task staging.

Spec: docs/spec/content_and_eval.md §2.2-2.3; ARCHITECTURE §3.4, §5.2 and A10. Discovery maps a
variant selector to DatasetRefs; staging builds a fresh workdir from the public env/ files plus the
task's own scenario tree. Only env/ and the public MANIFEST.json are ever opened here, so graded
labels stay out of reach of everything that consumes a staged workdir.
"""

import glob
import json
import os
import re
import shutil

from experiments.config import (ALL10, DATASET_GROUPS, SEED_SPLITS, UPSTREAM, VARIANTS_DIR,
                                WORK_DIR)
from experiments.schema import DatasetRef

SEEDED_DIR = re.compile(r"^([a-z0-9]+)-s(\d+)$")      # VARIANTS_DIR/<name>-s<seed>
NEVER_STAGED = frozenset({"verify.py", "MANIFEST.json"})


def resolve_names(spec: str) -> tuple[str, ...]:
    """Dataset group name or comma list -> validated dataset names."""
    if spec in DATASET_GROUPS:
        return DATASET_GROUPS[spec]
    names = tuple(part.strip() for part in spec.split(",") if part.strip())
    unknown = [name for name in names if name not in ALL10]
    if not names or unknown:
        raise ValueError(f"unknown dataset(s) {unknown or spec!r}; use a group "
                         f"{sorted(DATASET_GROUPS)} or names from {list(ALL10)}")
    return names


def dataset_dirs(names: tuple[str, ...], variants: str = "default") -> list[DatasetRef]:
    """Resolve names x variant selector to DatasetRefs (ARCHITECTURE §5.2)."""
    if variants == "default":
        return [_ref(os.path.join(UPSTREAM, name), "default") for name in names]
    if variants == "dev":
        return [ref for ref in _discover_dev() if ref.name in names]
    if variants in SEED_SPLITS:
        return _seeded_split(names, SEED_SPLITS[variants], variants)
    paths = [os.path.abspath(path.strip()) for path in variants.split(",") if path.strip()]
    return [_ref(path, os.path.basename(path)) for path in paths]


def _ref(path: str, variant: str) -> DatasetRef:
    """DatasetRef for a build directory. A build that ships its own verify.py (an upstream dataset
    or a held-out copy of one) is graded with it; a generated variant without one is graded by the
    upstream verify.py of its dataset through the shim. No verifier at all is an error, never a
    silent fail."""
    if not os.path.isdir(os.path.join(path, "env")):
        raise FileNotFoundError(f"no env/ directory in {path}")
    name = _read_manifest(path).get("dataset") or os.path.basename(path).split("-")[0]
    own = os.path.join(path, "verify.py")
    verify = own if os.path.isfile(own) else None
    if verify is None and not os.path.isfile(os.path.join(UPSTREAM, name, "verify.py")):
        raise FileNotFoundError(f"{path}: no verify.py in the build and no upstream dataset "
                                f"named {name!r} (set MANIFEST.json 'dataset' or name the folder)")
    return DatasetRef(name=name, variant=variant, dir=path, verify=verify)


def _discover_dev() -> list[DatasetRef]:
    """Every <name>-s<N> outside the val/test seeds, plus every <group>/<name> build."""
    held = {seed for seeds in SEED_SPLITS.values() for seed in seeds}
    refs = []
    for entry in sorted(os.listdir(VARIANTS_DIR)) if os.path.isdir(VARIANTS_DIR) else []:
        path = os.path.join(VARIANTS_DIR, entry)
        if os.path.isdir(os.path.join(path, "env")):
            match = SEEDED_DIR.match(entry)
            if match and int(match.group(2)) not in held:
                refs.append(_ref(path, entry))
        elif os.path.isdir(path):
            for child in sorted(os.listdir(path)):
                if os.path.isdir(os.path.join(path, child, "env")):
                    refs.append(_ref(os.path.join(path, child), f"{entry}/{child}"))
    return refs


def _seeded_split(names: tuple[str, ...], seeds: tuple[int, ...], split: str) -> list[DatasetRef]:
    """VARIANTS_DIR/<name>-s<seed> for every name and split seed; all of them must exist."""
    wanted = [f"{name}-s{seed}" for name in names for seed in seeds]
    missing = [d for d in wanted if not os.path.isdir(os.path.join(VARIANTS_DIR, d, "env"))]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} {split} variant(s) missing (e.g. {missing[0]}); run "
            f"`python3 -B -m experiments variants --seeds {seeds[0]}-{seeds[-1]}` first")
    return [_ref(os.path.join(VARIANTS_DIR, d), d) for d in wanted]


def load_tasks(ref: DatasetRef, limit: int | None = None) -> list[dict]:
    """Incoming tasks sorted by (seq, tid), truncated to limit."""
    tasks = []
    for path in glob.glob(os.path.join(ref.dir, "env", "incoming", "*.json")):
        with open(path, encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    tasks.sort(key=lambda task: (task["seq"], task["tid"]))
    return tasks if limit is None else tasks[:limit]


def stage(ref: DatasetRef, task: dict, workdir: str) -> dict:
    """Build a fresh workdir for one task; returns {"stage_warning": str | None}."""
    env = os.path.join(ref.dir, "env")
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    for entry in sorted(os.scandir(env), key=lambda item: item.name):
        # Top-level regular files only: incoming/ and scenarios/ are directories (§2.3).
        if entry.is_file(follow_symlinks=False) and entry.name not in NEVER_STAGED:
            shutil.copyfile(entry.path, os.path.join(workdir, entry.name))
    warning = None
    scenarios = os.path.join(env, "scenarios")
    if os.path.isdir(scenarios):
        want = alnum_lower(str(task.get("scenario", "")))
        match = [d for d in sorted(os.listdir(scenarios))
                 if alnum_lower(d) == want and os.path.isdir(os.path.join(scenarios, d))]
        if len(match) == 1:
            # symlinks=False copies link targets, so the workdir holds real files only.
            shutil.copytree(os.path.join(scenarios, match[0]), workdir, dirs_exist_ok=True)
        else:
            warning = "scenario-unmatched"
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(task, indent=2))
    return {"stage_warning": warning}


def workdir_for(index: int) -> str:
    """WORK_DIR/p{pid:07d}/s{index:04d}/task: one fixed-length workdir per stream and process.

    The pid level keeps concurrent runs (two `run` commands, `make -j`, tests beside a run) from
    staging, grading or deleting each other's workdirs; the fixed length keeps prompt sizes equal.
    """
    return os.path.join(WORK_DIR, f"p{os.getpid():07d}", f"s{index:04d}", "task")


def alnum_lower(text: str) -> str:
    """Lowercase text with every non-alphanumeric character removed."""
    return "".join(char for char in text.lower() if char.isalnum())


def manifest(ref: DatasetRef) -> dict:
    """The public MANIFEST.json of the build, or {} if absent."""
    return _read_manifest(ref.dir)


def _read_manifest(path: str) -> dict:
    """Parse <path>/MANIFEST.json, or {} when the build has none."""
    file = os.path.join(path, "MANIFEST.json")
    if not os.path.isfile(file):
        return {}
    with open(file, encoding="utf-8") as handle:
        return json.load(handle)
