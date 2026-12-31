"""The estimators of the stored-score analyses (Supplementary Tables S24 to S28; score-cache protocol, section 9).

Needs labels, patient identifiers and scores as arrays, and one map per column of a score matrix. Writes nothing;
imported by s7_first.py and s30_tables_r1.py. s7_second.py computes the same numbers without this file.

- Per-map AUROC: Mann-Whitney with ties counted one half (average ranks), vectorized over maps.
- Policy values: the mean over maps of per-map AUROCs (never the AUROC of an averaged score vector). A_L is the AUROC
  under the label-matched map, A_R the mean over the 500 label-independent re-pairings and A_S the mean over the 500
  permutations of the label-matched partners. D = A_L - A_R (E4) and D_S = A_L - A_S (E3); the same on the reduced
  BUSI banks (E5); partial label matching A(p) and Delta(p) = A(p) - A(0).
- Monte Carlo error: SD over the K per-map values (ddof = 1) / sqrt(K); paired contrasts from the paired per-map
  differences; unpaired map sets (E5b, one of the 44 BUSI test groups left out in turn) combine as the square root of
  the sum of squares. An MCSE above 0.002 is reported as an exceedance, never used as a gate.
- Patient-cluster bootstrap: patients = numpy.unique of the patient IDs; each draw rng.choice(patients, P) from one
  default_rng(20261007) stream; a single-class draw is skipped and counted; 5,000 accepted; the accepted-draw digest is
  SHA-256 over the draws' index arrays (numpy.searchsorted positions, little-endian int64, C order, acceptance order,
  no header or separator); percentile intervals by numpy.quantile at 0.025 and 0.975 (linear method).
  A drawn patient contributes all its rows, so each accepted draw is the row list with patient multiplicities. AUROC
  does not depend on row order, so it is computed exactly from the multiplicities (weighted_auroc); check_weighted
  compares it with the AUROC of the explicitly concatenated rows, as the historical partial-matching code did.
"""
import hashlib

import numpy as np
from scipy.stats import rankdata

N_BOOT = 5000
BOOT_SEED = 20261007
QUANTILES = (0.025, 0.975)
MCSE_REPORT = 0.002
GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
IDENTITY_TOL = 1e-12


class StatsError(Exception):
    pass


def _y(y):
    y = np.asarray(y)
    if y.ndim != 1 or not set(np.unique(y).tolist()) <= {0, 1}:
        raise StatsError("labels must be a 1-D 0/1 vector")
    if np.unique(y).size != 2:
        raise StatsError("both classes are needed for an AUROC")
    return y.astype(np.int64)


def auroc_cols(y, S):
    """AUROC of every column of S (n x m; a 1-D S is one column) against y: Mann-Whitney, ties one half."""
    y = _y(y)
    S = np.asarray(S, dtype=np.float64)
    if S.ndim == 1:
        S = S[:, None]
    if S.shape[0] != y.size or not np.isfinite(S).all():
        raise StatsError("scores must be finite, one row per label")
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    r = rankdata(S, axis=0)
    return (r[pos].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auroc(y, s):
    return float(auroc_cols(y, s)[0])


class Draws:
    """The accepted bootstrap draws of one task's rows: shared by every compared condition of that task."""

    def __init__(self, patients, index, skipped, digest, case_patient):
        self.patients, self.index, self.skipped, self.digest = patients, index, skipped, digest
        self.case_patient = case_patient
        P = len(patients)
        # W[b, i]: how often row i's patient was drawn in accepted draw b (each drawn patient brings all its rows)
        self.W = np.stack([np.bincount(d, minlength=P)[case_patient] for d in index]).astype(np.float64)

    def record(self):
        return {"P": int(len(self.patients)), "accepted": int(len(self.index)), "skipped_single_class": int(self.skipped),
                "dtype": "<i8", "seed": BOOT_SEED, "sha256": self.digest,
                "patients": [str(p) for p in self.patients]}

    def rows(self, b):
        """Row indices of accepted draw b: each drawn patient's rows in ascending row order, in draw order."""
        return np.concatenate([np.flatnonzero(self.case_patient == j) for j in self.index[b]])


def bootstrap_draws(pid, y, n_boot=N_BOOT, seed=BOOT_SEED):
    if seed != BOOT_SEED:                                # Draws.record always names BOOT_SEED as the seed of the draws
        raise StatsError(f"the bootstrap seed is fixed at {BOOT_SEED} (protocol v0.3 section 9); got {seed!r}")
    y = _y(y)
    pid = np.asarray(pid).astype(str)
    if pid.shape != y.shape:
        raise StatsError("one patient ID per row")
    patients = np.unique(pid)
    case_patient = np.searchsorted(patients, pid)
    rows_of = [np.flatnonzero(case_patient == j) for j in range(len(patients))]
    rng = np.random.default_rng(seed)
    accepted, skipped, h = [], 0, hashlib.sha256()
    while len(accepted) < n_boot:
        drawn = rng.choice(patients, len(patients))
        di = np.searchsorted(patients, drawn)
        if not np.array_equal(patients[di], drawn):
            raise StatsError("a drawn patient is not in the sorted patient list")
        idx = np.concatenate([rows_of[j] for j in di])
        if np.unique(y[idx]).size < 2:
            skipped += 1
            continue
        h.update(np.ascontiguousarray(di, dtype=np.dtype("<i8")).tobytes(order="C"))
        accepted.append(di)
    return Draws(patients, np.stack(accepted), skipped, h.hexdigest().upper(), case_patient)


def weighted_auroc(y, s, W):
    """AUROC of the score vector s (n,) under every row of multiplicity weights W (B x n): exactly the Mann-Whitney
    AUROC (ties one half) of the rows repeated W[b, i] times. One sort of s; O(B x n) per call. With integer weights,
    every sum before the final division is an exact float64 value."""
    y = _y(y)
    s = np.asarray(s, dtype=np.float64)
    if s.shape != y.shape or not np.isfinite(s).all():
        raise StatsError("scores must be finite, one per row")
    order = np.argsort(s, kind="stable")
    ss = s[order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])        # first position of each distinct score
    Wo = W[:, order]
    pos = (y[order] == 1)
    n_pos = np.add.reduceat(Wo * pos, starts, axis=1)               # weighted positives per distinct score
    n_neg = np.add.reduceat(Wo * ~pos, starts, axis=1)              # weighted negatives per distinct score
    below = np.cumsum(n_neg, axis=1) - n_neg                        # weighted negatives strictly below
    num = (n_pos * (below + 0.5 * n_neg)).sum(axis=1)
    den = n_pos.sum(axis=1) * n_neg.sum(axis=1)
    if (den == 0).any():
        raise StatsError("a single-class draw reached the estimator")
    return num / den


def check_weighted(y, s, draws, n_check=20, tol=IDENTITY_TOL):
    """The weighted form against the AUROC of the explicitly concatenated rows, for the first n_check draws."""
    w = weighted_auroc(y, s, draws.W[:n_check])
    for b in range(min(n_check, len(draws.index))):
        idx = draws.rows(b)
        direct = auroc(np.asarray(y)[idx], np.asarray(s)[idx])
        if abs(direct - w[b]) > tol:
            raise StatsError(f"weighted AUROC differs from the concatenated rows at draw {b}: {direct} vs {w[b]}")
    return True


def interval(x):
    return [float(v) for v in np.quantile(np.asarray(x, dtype=np.float64), QUANTILES)]


def mcse(values):
    v = np.asarray(values, dtype=np.float64)
    return float(v.std(ddof=1) / np.sqrt(v.size))


def policy(y, L, X, draws=None):
    """One output under the matched map and K comparison maps (R_k for E4 and E5, S_k for E3).
    L: (n,) scores under L; X: (n, K) scores, column k under map k. Returns the point values, MCSEs and, with draws,
    the percentile intervals of A_L, A_X and D = A_L - A_X, from the same accepted draws."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] < 2:
        raise StatsError("comparison scores must be n x K with K >= 2")
    a = auroc_cols(y, X)
    A_L = auroc(y, L)
    d = A_L - a
    out = {"K": int(a.size), "A_L": A_L, "A_X": float(a.mean()), "MCSE_X": mcse(a),
           "D": float(A_L - a.mean()), "MCSE_D": mcse(d), "per_map": [float(v) for v in a]}
    out["MCSE_above_0.002"] = [name for name in ("MCSE_X", "MCSE_D") if out[name] > MCSE_REPORT]
    if draws is not None:
        bL = weighted_auroc(y, L, draws.W)
        bX = np.mean(np.stack([weighted_auroc(y, X[:, k], draws.W) for k in range(X.shape[1])]), axis=0)
        out["CI95"] = {"A_L": interval(bL), "A_X": interval(bX), "D": interval(bL - bX)}
        out["draws_sha256"] = draws.digest
    return out


def partial_curve(y, L, R, U, A_R=None, A_L=None, grid=GRID):
    """Partial matching over the grid (descriptive: point values and MCSE only). L: (n,) scores under L; R: (n, K)
    scores under R_k; U: (K, n) masks u_k. Cell i of curve map k at p is L's cell where u_k[i] < p, else R_k's cell.
    With A_R and A_L (the E4 values of the same output), A(0) = A_R and A(1) = A_L are checked to 1e-12."""
    R, U = np.asarray(R), np.asarray(U)
    if U.shape != (R.shape[1], R.shape[0]):
        raise StatsError("masks must be K x n")
    L = np.asarray(L)
    a = {p: auroc_cols(y, np.where(U.T < p, L[:, None], R)) for p in grid}
    rows = []
    for p in grid:
        d = a[p] - a[grid[0]]
        rows.append({"p": p, "A": float(a[p].mean()), "MCSE_A": mcse(a[p]),
                     "Delta": float(d.mean()), "MCSE_Delta": mcse(d)})
    if A_R is not None and abs(rows[0]["A"] - A_R) > IDENTITY_TOL:
        raise StatsError(f"A(0) {rows[0]['A']} differs from A_R {A_R}")
    if A_L is not None and abs(rows[-1]["A"] - A_L) > IDENTITY_TOL:
        raise StatsError(f"A(1) {rows[-1]['A']} differs from A_L {A_L}")
    return rows


def e5b_changes(full, folds):
    """E5b: per fold f the change D_full - D_fold(f) with MC uncertainty sqrt(MCSE_full^2 + MCSE_fold(f)^2); the range
    over folds and the largest signed change (largest absolute change, its sign kept; the first fold in fold order on a
    tie). Descriptive influence summaries: no interval, not a confidence bound."""
    rows = []
    for f, fd in folds:
        rows.append({"fold": f, "change": float(full["D"] - fd["D"]),
                     "MC": float(np.sqrt(full["MCSE_D"] ** 2 + fd["MCSE_D"] ** 2))})
    ch = np.array([r["change"] for r in rows])
    j = int(np.argmax(np.abs(ch)))
    return {"folds": rows, "range": [float(ch.min()), float(ch.max())],
            "largest_signed_change": {"fold": rows[j]["fold"], "change": rows[j]["change"]}}
