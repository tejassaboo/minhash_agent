"""MinHash signatures and banded LSH for near-duplicate search (spec: docs/spec/minhash.md).

Shingles: k = 3 consecutive lowercase alphanumeric tokens; a text with fewer than k tokens is one
shingle, an empty text has none. Hashing: 128 universal hashes h(x) = (a*x + b) mod (2^61 - 1) over
a 64-bit blake2b base hash, with (a, b) drawn from random.Random(seed), so signatures are identical
across processes. Banding: b bands of r rows; a pair with Jaccard J becomes a candidate with
probability 1 - (1 - J^r)^b. The empty set maps to the sentinel (P,)*n, which never matches.
References: A. Broder, "On the resemblance and containment of documents", 1997;
J. Leskovec, A. Rajaraman, J. Ullman, Mining of Massive Datasets, ch. 3.
"""

from __future__ import annotations

import hashlib
import random
import re

SHINGLE_K = 3
NUM_PERM = 128
SEED = 580
MERSENNE_P = (1 << 61) - 1
TASK_BANDS, TASK_ROWS = 128, 1
CONTENT_BANDS, CONTENT_ROWS = 32, 4
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DIGITS_RE = re.compile(r"\d+")
_HEXISH_RE = re.compile(r"^[0-9a-f]+$")


def tokens(text: str, mask_numbers: bool = False) -> list[str]:
    """Lowercase alphanumeric tokens; optionally mask digit runs and hex ids to "0"."""
    toks = _TOKEN_RE.findall(str(text).lower())
    if mask_numbers:
        # Same rule as the generator's common.content_tokens (minhash.md §3.1).
        toks = ["0" if _HEXISH_RE.match(t) and any(c.isdigit() for c in t)
                else _DIGITS_RE.sub("0", t) for t in toks]
    return toks


def shingles(text: str, k: int = SHINGLE_K, mask_numbers: bool = False) -> set[str]:
    """Set of k-token shingles; fewer than k tokens gives one shingle, no tokens gives set()."""
    if k < 1:
        raise ValueError(f"shingle size k must be >= 1, got {k}")
    toks = tokens(text, mask_numbers)
    if not toks:
        return set()
    if len(toks) < k:
        # Short texts stay comparable instead of all collapsing to the empty set (§0 R6).
        return {" ".join(toks)}
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a: set, b: set) -> float:
    """Exact Jaccard similarity; 0.0 when either set is empty."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def estimate(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    """MinHash Jaccard estimate: fraction of equal signature components (0.0 if either is empty)."""
    if len(sig_a) != len(sig_b):
        raise ValueError(f"signature lengths differ: {len(sig_a)} != {len(sig_b)}")
    if _is_empty(sig_a) or _is_empty(sig_b):
        return 0.0
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def s_curve(j: float, bands: int, rows: int) -> float:
    """Probability that a pair with Jaccard j shares at least one LSH band: 1 - (1 - j^r)^b."""
    j = min(1.0, max(0.0, j))
    return 1.0 - (1.0 - j ** rows) ** bands


def _is_empty(sig: tuple[int, ...]) -> bool:
    """True for the empty-set sentinel: a real minimum is always < MERSENNE_P."""
    return bool(sig) and sig[0] == MERSENNE_P


def _base_hash(shingle: str) -> int:
    """Process-independent 64-bit hash of a shingle (blake2b, never the builtin hash function)."""
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")


class MinHasher:
    """A fixed family of num_perm universal hash functions drawn from random.Random(seed)."""

    def __init__(self, num_perm: int = NUM_PERM, seed: int = SEED) -> None:
        if num_perm < 1:
            raise ValueError(f"num_perm must be >= 1, got {num_perm}")
        self.num_perm = num_perm
        rng = random.Random(seed)
        coeffs = []
        for _ in range(num_perm):
            a = rng.randrange(1, MERSENNE_P)
            b = rng.randrange(0, MERSENNE_P)
            coeffs.append((a, b))
        self._ab = tuple(coeffs)

    def signature(self, shingle_set: set[str]) -> tuple[int, ...]:
        """Per-function minimum hash over the set; the empty set gives the (P,)*n sentinel."""
        if not shingle_set:
            return (MERSENNE_P,) * self.num_perm
        xs = [_base_hash(s) for s in shingle_set]
        return tuple(min((a * x + b) % MERSENNE_P for x in xs) for a, b in self._ab)

    def text_signature(self, text: str, mask_numbers: bool = False) -> tuple[int, ...]:
        """Signature of shingles(text, mask_numbers=mask_numbers)."""
        return self.signature(shingles(text, mask_numbers=mask_numbers))


class LSHIndex:
    """Banded LSH index: keys whose signatures agree on any band of `rows` values are candidates."""

    def __init__(self, bands: int, rows: int) -> None:
        if bands < 1 or rows < 1:
            raise ValueError(f"bands and rows must be >= 1, got {bands}x{rows}")
        self.bands, self.rows = bands, rows
        # Table position encodes the band index, so equal slices of different bands never collide.
        self._tables: list[dict[tuple[int, ...], list]] = [{} for _ in range(bands)]
        self._sigs: dict = {}

    def _band_keys(self, sig: tuple[int, ...]) -> list[tuple[int, ...]]:
        """Split sig into its band slices after checking its length is bands * rows."""
        if len(sig) != self.bands * self.rows:
            raise ValueError(f"signature length {len(sig)} != {self.bands}*{self.rows}")
        r = self.rows
        return [tuple(sig[i * r:(i + 1) * r]) for i in range(self.bands)]

    def add(self, key, sig: tuple[int, ...]) -> bool:
        """Index key under its band buckets; False (not stored) for the empty sentinel."""
        band_keys = self._band_keys(sig)
        if key in self._sigs:
            raise ValueError(f"duplicate key {key!r}")
        if _is_empty(sig):
            return False
        self._sigs[key] = sig
        for table, band in zip(self._tables, band_keys):
            table.setdefault(band, []).append(key)
        return True

    def query(self, sig: tuple[int, ...]) -> list:
        """Sorted keys sharing at least one band bucket with sig."""
        band_keys = self._band_keys(sig)
        if _is_empty(sig):
            return []
        hits = set()
        for table, band in zip(self._tables, band_keys):
            hits.update(table.get(band, ()))
        return sorted(hits)

    def get(self, key) -> tuple[int, ...]:
        """Stored signature of key; KeyError if absent."""
        return self._sigs[key]

    def __len__(self) -> int:
        """Number of stored keys."""
        return len(self._sigs)

    def __contains__(self, key) -> bool:
        """True if key has been added (empty signatures are never stored)."""
        return key in self._sigs
