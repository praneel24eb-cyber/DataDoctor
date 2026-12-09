"""Synthetic text near-duplicate generator for threshold calibration."""

from __future__ import annotations

from typing import List, Sequence, Set, Tuple
import numpy as np

from datadoctor.extractors.cache import compute_sha1_hash

_SUFFIXES = [
    "(updated)",
    "[wire]",
    "-- report",
    "(brief)",
    "via press",
]


def _perturb_text(text: str, rng: np.random.Generator) -> str:
    words = text.split()
    out = list(words)
    op = int(rng.integers(0, 4))

    if op == 0 and len(out) >= 4:
        # Drop 1 or 2 interior words
        n_drop = 1 if len(out) < 7 else int(rng.integers(1, 3))
        for _ in range(n_drop):
            if len(out) > 2:
                idx = int(rng.integers(1, len(out)))
                out.pop(idx)
    elif op == 1 and len(out) >= 4:
        # Swap two adjacent words
        idx = int(rng.integers(0, len(out) - 1))
        out[idx], out[idx + 1] = out[idx + 1], out[idx]
    elif op == 2:
        # Punctuation + case edit + suffix so normalized SHA-1 always differs
        joined = " ".join(out).replace(",", "").replace(".", "")
        suffix = _SUFFIXES[int(rng.integers(0, len(_SUFFIXES)))]
        return f"{joined} {suffix}".strip()
    else:
        suffix = _SUFFIXES[int(rng.integers(0, len(_SUFFIXES)))]
        out.append(suffix)

    candidate = " ".join(out).strip()
    if compute_sha1_hash(candidate) == compute_sha1_hash(text):
        suffix = _SUFFIXES[int(rng.integers(0, len(_SUFFIXES)))]
        candidate = f"{candidate} {suffix}".strip()
    return candidate


def make_text_near_duplicates(
    texts: Sequence[str],
    n_pairs: int,
    seed: int = 42,
) -> Tuple[List[str], Set[Tuple[int, int]]]:
    """Append ``n_pairs`` perturbed copies and return ``(augmented_texts, gt_pairs)``."""
    base_texts = [str(t) for t in texts]
    if n_pairs < 0:
        raise ValueError("n_pairs must be non-negative.")
    if n_pairs == 0 or not base_texts:
        return base_texts, set()

    rng = np.random.default_rng(seed)
    n_base = len(base_texts)
    chosen = rng.choice(n_base, size=min(n_pairs, n_base), replace=False)
    if n_pairs > n_base:
        extra = rng.choice(n_base, size=n_pairs - n_base, replace=True)
        chosen = np.concatenate([chosen, extra])

    seen_hashes = {compute_sha1_hash(t) for t in base_texts}
    augmented = list(base_texts)
    gt_pairs: Set[Tuple[int, int]] = set()

    for orig_idx in chosen:
        src_idx = int(orig_idx)
        candidate = _perturb_text(base_texts[src_idx], rng)
        attempt = 0
        while compute_sha1_hash(candidate) in seen_hashes and attempt < 8:
            candidate = f"{candidate} ({attempt + 1})"
            attempt += 1
        new_idx = len(augmented)
        augmented.append(candidate)
        seen_hashes.add(compute_sha1_hash(candidate))
        gt_pairs.add((src_idx, new_idx))

    return augmented, gt_pairs


def split_duplicate_pairs(
    gt_pairs: Set[Tuple[int, int]],
    val_fraction: float = 0.5,
    seed: int = 42,
) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
    """Split ground-truth duplicate pairs into disjoint calibration and held-out sets."""
    ordered = sorted(gt_pairs)
    if not ordered:
        return set(), set()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ordered))
    n_cal = max(1, min(len(ordered) - 1, int(round(len(ordered) * (1.0 - val_fraction))))) if len(ordered) > 1 else 1
    cal_pairs = {ordered[int(i)] for i in perm[:n_cal]}
    held_pairs = {ordered[int(i)] for i in perm[n_cal:]}
    return cal_pairs, held_pairs


__all__ = ["make_text_near_duplicates", "split_duplicate_pairs"]
