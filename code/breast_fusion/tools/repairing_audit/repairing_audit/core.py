"""
Fixed-model re-pairing audit for multimodal models evaluated on cross-patient inputs.

Given a trained model's scores for the same test cases under
  - the evaluation's own (as-reported) partner assignment, typically label-matched ("matched"), and
  - K label-independent re-pairings (partners drawn without reference to the label),
the audit estimates
  A_L  = AUROC under the matched assignment,
  A_R  = mean over the K re-pairings of the AUROC (AUROCs are averaged, not scores),
  D    = A_L - A_R,
with patient-cluster bootstrap intervals and the Monte Carlo error of A_R, and applies the decision rules of the
paper (audit margin, default 0.02):
  material inflation       lower 95% bound of D above the margin
  no material inflation    90% interval of D inside (-margin, +margin)
  otherwise                inconclusive (a 95% interval above zero is reported separately).

Interpretation limits (see README): a positive D shows that the model's measured performance depends on which
partner each test case receives. It indicates label leakage only when the partner assignment used information about
the test case's label that would not be available at inference, as in label-matched cross-patient pairing. When the
pairs are genuine (same patient), re-pairing also destroys real information and a positive D is expected.

Only numpy is required. The bootstrap reproduces the resampling recipe of the paper: patients sorted by np.unique,
one generator rng = np.random.default_rng(seed), each draw rng.choice(n_patients, n_patients) with replacement, all
images of each drawn patient included, draws with a single class skipped, until n_boot draws are accepted. Each
draw's AUROC is computed exactly as a Mann-Whitney statistic weighted by patient multiplicity.

Inputs are validated before any estimate is computed: labels must be exactly 0 or 1 in a one-dimensional array;
scores must be finite numbers aligned with the labels; patient identifiers must be all strings or all integers (they
are sorted by np.unique in their own type: strings lexicographically, integers numerically; mixed types in
an array of dtype object are rejected because converting them could merge distinct patients, e.g. 1 and "1"). NumPy
turns a plain Python list of mixed types into strings before this check, so such a list is not detected.
"""

from __future__ import annotations

import hashlib
import numbers

import numpy as np

__all__ = ["auroc", "weighted_auroc", "repairing_audit", "partial_matching"]


def _check_binary(y):
    """One-dimensional labels that are exactly 0 or 1 (no rounding), both classes present."""
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if y.dtype.kind not in "biuf":
        raise ValueError(f"labels must be numeric 0/1, got dtype {y.dtype}")
    if not np.all((y == 0) | (y == 1)):  # NaN, 0.9, 2 and -1 all fail here
        bad = [v for v in np.unique(y[~((y == 0) | (y == 1))]).tolist()][:5]
        raise ValueError(f"labels must be exactly 0 or 1, got {bad}")
    y = y.astype(int)
    if y.min() == y.max():
        raise ValueError("both classes are required")
    return y


def _check_scores(s, shape, name):
    """Finite numeric scores of the given shape."""
    try:
        s = np.asarray(s, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be numeric: {e}") from None
    if s.shape != shape:
        raise ValueError(f"{name} has shape {s.shape}, expected {shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return s


def _check_ids(patient_id, n):
    """Patient identifiers aligned with the cases: all strings or all integers, none missing."""
    pid = np.asarray(patient_id)
    if pid.ndim != 1 or len(pid) != n:
        raise ValueError(f"patient_id must be one-dimensional with {n} entries")
    if pid.dtype.kind == "O":
        if all(isinstance(v, str) for v in pid):
            pid = pid.astype(str)
        elif all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in pid):
            pid = pid.astype(np.int64)
        else:
            raise ValueError("patient identifiers must be all strings or all integers (mixed or missing values "
                             "could merge or split patients)")
    if pid.dtype.kind == "U":
        if np.any(np.char.str_len(pid) == 0):
            raise ValueError("patient identifiers must not be empty")
    elif pid.dtype.kind not in "iu":
        raise ValueError(f"patient identifiers must be strings or integers, got dtype {pid.dtype}")
    return pid


def _check_int(v, name, minimum):
    if isinstance(v, bool) or not isinstance(v, numbers.Integral) or v < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {v!r}")
    return int(v)


def _average_ranks(x):
    """1-based ranks with ties replaced by their average rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    start = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    end = np.r_[start[1:], len(x)]
    avg = (start + end - 1) / 2.0 + 1.0
    ranks = np.empty(len(x))
    ranks[order] = np.repeat(avg, end - start)
    return ranks


def auroc(y, s):
    """AUROC as the Mann-Whitney statistic (ties count one half)."""
    y = _check_binary(y)
    s = _check_scores(s, y.shape, "scores")
    r = _average_ranks(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def weighted_auroc(y, s, W, chunk=500):
    """AUROC of one score vector under each row of non-negative case weights W (B x n). With integer weights this
    equals the AUROC computed on the cases repeated W[b, i] times."""
    y = _check_binary(y)
    s = _check_scores(s, y.shape, "scores")
    W = np.atleast_2d(np.asarray(W, dtype=float))
    if W.ndim != 2 or W.shape[1] != len(y):
        raise ValueError(f"weights must have shape (B, {len(y)})")
    if not np.all(np.isfinite(W)) or np.any(W < 0):
        raise ValueError("weights must be finite and non-negative")
    pos = y == 1
    if np.any(W[:, pos].sum(axis=1) == 0) or np.any(W[:, ~pos].sum(axis=1) == 0):
        raise ValueError("every weight row needs positive weight on both classes")
    sp, sn = s[pos], s[~pos]
    M = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
    out = np.empty(W.shape[0])
    for a in range(0, W.shape[0], chunk):
        Wp, Wn = W[a:a + chunk][:, pos], W[a:a + chunk][:, ~pos]
        out[a:a + chunk] = ((Wp @ M) * Wn).sum(axis=1) / (Wp.sum(axis=1) * Wn.sum(axis=1))
    return out


def _bootstrap_weights(y, patient_id, n_boot, seed):
    """Accepted patient-cluster draws as case-multiplicity weights (n_boot x n), the number of skipped draws, and a
    SHA-256 of the drawn patient indices (to verify that two analyses used identical resamples). patient_id has been
    validated by _check_ids; patients are sorted by np.unique in their own type."""
    patients, case_patient = np.unique(patient_id, return_inverse=True)
    pos_per_patient = np.bincount(case_patient, weights=(y == 1), minlength=len(patients))
    neg_per_patient = np.bincount(case_patient, weights=(y == 0), minlength=len(patients))
    rng = np.random.default_rng(seed)
    rows, skipped, h = [], 0, hashlib.sha256()
    while len(rows) < n_boot:
        draw = rng.choice(len(patients), len(patients))
        counts = np.bincount(draw, minlength=len(patients))
        if (counts * pos_per_patient).sum() == 0 or (counts * neg_per_patient).sum() == 0:
            skipped += 1
            continue
        h.update(draw.astype(np.int64).tobytes())
        rows.append(counts[case_patient])
    return np.asarray(rows, dtype=float), skipped, h.hexdigest(), len(patients)


def _ci(x, level):
    a = (1.0 - level) / 2.0
    return [float(np.quantile(x, a)), float(np.quantile(x, 1.0 - a))]


def _check_inputs(y, patient_id, s_matched, s_random):
    """Labels (n,), patient identifiers (n,), matched scores (n,) and re-pairing scores (n, K >= 2), all aligned."""
    y = _check_binary(y)
    n = len(y)
    s_random = np.asarray(s_random)
    if s_random.ndim != 2 or s_random.shape[0] != n:
        raise ValueError(f"s_random must have shape (n, K) with n = {n}")
    if s_random.shape[1] < 2:
        raise ValueError("at least two label-independent re-pairings are needed")
    s_random = _check_scores(s_random, s_random.shape, "s_random")
    s_matched = _check_scores(s_matched, (n,), "s_matched")
    return y, s_matched, s_random, _check_ids(patient_id, n)


def repairing_audit(y, patient_id, s_matched, s_random, margin=0.02, n_boot=5000, seed=20261007):
    """Fixed-model re-pairing audit.

    y           (n,)    binary labels of the test cases (1 = positive class)
    patient_id  (n,)    patient identifier of each case (cases of one patient are resampled together)
    s_matched   (n,)    model scores with each case's partner under the evaluation's own assignment
    s_random    (n, K)  model scores under K label-independent re-pairings, same case order
    margin      audit margin, a finite number > 0;  n_boot  accepted draws, integer >= 1;  seed  integer >= 0
    Returns a dict with A_L, A_R, D, intervals, the Monte Carlo error of A_R, the verdict and provenance fields."""
    y, s_matched, s_random, patient_id = _check_inputs(y, patient_id, s_matched, s_random)
    if isinstance(margin, bool) or not isinstance(margin, numbers.Real) or not np.isfinite(margin) or margin <= 0:
        raise ValueError(f"margin must be a finite number > 0, got {margin!r}")
    n_boot, seed = _check_int(n_boot, "n_boot", 1), _check_int(seed, "seed", 0)
    K = s_random.shape[1]
    a_L = auroc(y, s_matched)
    a_R_k = np.array([auroc(y, s_random[:, k]) for k in range(K)])
    a_R = float(a_R_k.mean())
    mcse = float(a_R_k.std(ddof=1) / np.sqrt(K))

    W, skipped, draws_sha, n_pat = _bootstrap_weights(y, patient_id, n_boot, seed)
    bL = weighted_auroc(y, s_matched, W)
    bR = np.mean([weighted_auroc(y, s_random[:, k], W) for k in range(K)], axis=0)
    bD = bL - bR
    d95, d90 = _ci(bD, 0.95), _ci(bD, 0.90)
    material = d95[0] > margin
    negligible = (-margin < d90[0]) and (d90[1] < margin)
    verdict = ("material inflation" if material else
               "no material inflation" if negligible else "inconclusive")
    return {
        "n_cases": int(len(y)), "n_patients": int(n_pat), "n_positive": int(y.sum()), "K": int(K),
        "A_L": a_L, "A_R": a_R, "A_R_per_map": a_R_k.tolist(), "A_R_mcse": mcse, "D": a_L - a_R,
        "A_L_CI95": _ci(bL, 0.95), "A_R_CI95": _ci(bR, 0.95), "D_CI95": d95, "D_CI90": d90,
        "margin": margin, "verdict": verdict, "D_CI95_above_zero": bool(d95[0] > 0),
        "bootstrap": {"accepted": int(n_boot), "single_class_skipped": int(skipped), "seed": int(seed),
                      "draws_sha256": draws_sha},
        "note": ("Intervals are conditional on the fitted model, the donor bank and the realised re-pairings; the "
                 "Monte Carlo error of A_R is reported separately. A positive D indicates label leakage only if the "
                 "evaluated partner assignment used the test case's label."),
    }


def partial_matching(y, patient_id, s_matched, s_random, grid=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
                     mask_seed=20261009, task_index=0, n_boot=5000, seed=20261007):
    """Secondary analysis: each case takes its matched-assignment score with probability p and its score under
    re-pairing r otherwise (replicate r uses re-pairing r and its own uniform mask). Returns A(p) and
    Delta(p) = A(p) - A(0) with pointwise patient-cluster intervals and Monte Carlo errors over replicates.
    grid must be finite, strictly increasing, within [0, 1] and start at 0, so that Delta is relative to A(0) = A_R.
    Assumption: mixing saved scores case by case presumes that a case's score does not depend on the other cases
    scored in the same batch (the paper screened this at its recorded batch size; check it for your model)."""
    y, s_matched, s_random, patient_id = _check_inputs(y, patient_id, s_matched, s_random)
    try:
        g = np.asarray(grid, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("grid must contain numbers") from None
    if (g.ndim != 1 or len(g) < 2 or not np.all(np.isfinite(g)) or g[0] != 0.0 or g[-1] > 1.0
            or np.any(np.diff(g) <= 0)):
        raise ValueError(f"grid must be finite, strictly increasing, within [0, 1] and start at 0; got {list(grid)}")
    grid = tuple(float(p) for p in g)
    mask_seed, task_index = _check_int(mask_seed, "mask_seed", 0), _check_int(task_index, "task_index", 0)
    n_boot, seed = _check_int(n_boot, "n_boot", 1), _check_int(seed, "seed", 0)
    n, K = s_random.shape
    u = np.stack([np.random.default_rng([mask_seed, task_index, r]).random(n) for r in range(1, K + 1)])
    W, skipped, draws_sha, n_pat = _bootstrap_weights(y, patient_id, n_boot, seed)
    point, boot = {}, {}
    for p in grid:
        mixed = np.where(u.T < p, s_matched[:, None], s_random)
        point[p] = np.array([auroc(y, mixed[:, k]) for k in range(K)])
        boot[p] = np.mean([weighted_auroc(y, mixed[:, k], W) for k in range(K)], axis=0)
    rows = []
    for p in grid:
        d = point[p] - point[grid[0]]
        rows.append({"p": p, "A": float(point[p].mean()), "Delta": float(d.mean()),
                     "A_CI95": _ci(boot[p], 0.95), "Delta_CI95": _ci(boot[p] - boot[grid[0]], 0.95),
                     "MCSE_A": float(point[p].std(ddof=1) / np.sqrt(K)), "MCSE_Delta": float(d.std(ddof=1) / np.sqrt(K))})
    return {"grid": list(grid), "curve": rows, "K": int(K), "n_patients": int(n_pat),
            "bootstrap": {"accepted": int(n_boot), "single_class_skipped": int(skipped), "seed": int(seed),
                          "draws_sha256": draws_sha},
            "note": "Descriptive; intervals are per p and pointwise; Delta is relative to A(0) = A_R."}
