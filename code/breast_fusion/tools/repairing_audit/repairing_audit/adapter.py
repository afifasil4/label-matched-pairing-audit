"""
Optional adapter: build pairing maps and obtain a model's scores under them through a user-supplied function.

The core audit (core.repairing_audit) needs only saved scores. If scores under label-independent re-pairing are not
yet available, these helpers construct the maps used in the paper and call your model:

    score_pairs(case_keys, partner_keys) -> scores        (one score per (case, partner) pair, same order)

Evaluate with the batch size and inference settings of the original evaluation. In the paper, a prespecified screen
at the recorded batch size of 8 found score changes of about 3e-8 at most, and no changed order, when the other pairs
in the batch changed, in 10 representative models (this was a screen of those models, not a general property).
Changing the batch size itself changed individual scores by up to 0.0134 (bfloat16 models; late averaging ran in
float32). Keep the batch size fixed and check batch dependence for your own model.
"""

from __future__ import annotations

import numpy as np

__all__ = ["label_matched_map", "label_independent_maps", "score_maps"]


def _binary(x, name):
    """Labels checked to be exactly 0 or 1 before conversion (never rounded)."""
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype.kind not in "biuf" or not np.all((x == 0) | (x == 1)):
        raise ValueError(f"{name} must be a one-dimensional array of exactly 0 or 1")
    return x.astype(int)


def label_matched_map(case_labels, partner_labels, seed):
    """For each case, a partner drawn uniformly from the partners with the same label (the construction under audit).
    Uses numpy.random.RandomState(seed) and draws in case order, as the paper's PseudoPairDataset does."""
    case_labels = _binary(case_labels, "case_labels")
    partner_labels = _binary(partner_labels, "partner_labels")
    rng = np.random.RandomState(seed)
    pools = {c: np.flatnonzero(partner_labels == c) for c in (0, 1)}
    if any(len(v) == 0 for v in pools.values()):
        raise ValueError("the partner bank needs both classes")
    return np.array([rng.choice(pools[c]) for c in case_labels])


def label_independent_maps(n_cases, n_partners, K=50, base_seed=1000):
    """K maps; map k draws every case's partner uniformly with replacement from the whole bank using
    numpy.random.RandomState(base_seed + k), k = 1..K (as in the paper). Returns an array of shape (K, n_cases)."""
    return np.stack([np.random.RandomState(base_seed + k).choice(n_partners, n_cases) for k in range(1, K + 1)])


def score_maps(score_pairs, case_keys, partner_keys, matched_map, random_maps):
    """Call score_pairs once per map. Returns (s_matched (n,), s_random (n, K)) for core.repairing_audit."""
    case_keys = list(case_keys)
    partner_keys = np.asarray(partner_keys, dtype=object)

    def run(m):
        s = np.asarray(score_pairs(case_keys, list(partner_keys[np.asarray(m)])), dtype=float)
        if s.shape != (len(case_keys),):
            raise ValueError("score_pairs must return one score per case")
        if not np.all(np.isfinite(s)):
            raise ValueError("score_pairs returned NaN or infinite scores")
        return s

    s_matched = run(matched_map)
    s_random = np.stack([run(m) for m in random_maps], axis=1)
    return s_matched, s_random
