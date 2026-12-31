"""The partner lists ("maps") of the stored-score analyses (Supplementary Tables S24 to S29).

A map gives each mammography test row one ultrasound test image, its donor. The rules are those of section 6 of the
score-cache protocol (protocols/E3_E5_SCORE_CACHE_PROTOCOL_v0.3_DRAFT_2026-12-01.md, "the protocol" below):
- L_s ("aligned"): label-matched pairing with seed s;
- rand_s ("random"): the label-independent test pairs of a model trained with the random rule and seed s;
- R_k, k = 1..500: label-independent re-pairings (E4);
- S_k, k = 1..500: L_s with its donors permuted among the rows (the permutation control, E3);
- partial label matching: each row keeps its L_s partner with probability p, otherwise it takes its R_k partner;
- L and R_k on reduced BUSI banks (E5): without three complete duplicate groups (E5a), without three images only, and
  without each of the 44 test groups in turn (E5b).

Needs the four split files under data/splits of the study folder (setting P1_BREAST_FUSION) and stops if a SHA-256
differs from SPLITS. The two CBIS-DDSM values there are those of the tables before the label correction; s6_build.py and
s7_first.py replace them in memory with those of the corrected tables. Writes nothing; imported by s6_build.py and
s7_first.py.

These rules of the study code are written again here, call for call, without importing it:
- PseudoPairDataset's pair construction (src/data/pseudo_pair_loader.py): one RandomState(seed); for each test row in
  order, "random" calls rng.choice(n_u) and "aligned" calls rng.choice(pool of the row's class);
- the 50 re-pairings of the main analyses (scripts/eval_crosspair.py): RandomState(1000 + k).choice(B, n);
- the masks of partial label matching (scripts/eval_partial_matching.py): default_rng([20261009, t, k]).random(n).

IDs (protocol section 5): row IDs are the positions of the task's test rows in split-file order; donor IDs are global
positions in the full test bank in split-file order. A reduced bank is a sorted array of allowed global IDs and is never
re-indexed. Maps are int64 arrays of global donor IDs, one per row.
"""
import csv
import hashlib
import io
import os
from pathlib import Path, PureWindowsPath

import numpy as np

BF = Path(os.environ.get("P1_BREAST_FUSION", Path(__file__).resolve().parents[1] / "breast_fusion"))
# name: (path under the root, SHA-256 of the bytes, split column)
SPLITS = {
    "busi_grouped": ("data/splits/busi_grouped_splits.csv",
                     "9AFDB9276E4DBEA53DA67393191384B415F95E8D27746D505B56F86F187719F1", "split"),
    "busbra": ("data/splits/busbra_splits.csv",
               "215149FD63DD6DF5DB84C75B0CBD9766A127920866C8AC71F0CD17CD7F65F61C", "split"),
    "cbis_calcs": ("data/splits/cbis_calcs_splits.csv",
                   "FA0B0C00AE1CD1B30D8302AB7CB3FA2C4DF726AC0A09588CF2798A24DC67E1AF", "final_split"),
    "cbis_masses": ("data/splits/cbis_masses_splits.csv",
                    "5FF9A407601488C0D4CD467E345C026E97FB09B4EA267F1A5CD0CF5025FE387C", "final_split"),
}
TASK_T = {"cbis_calcs": 0, "cbis_masses": 1}          # t of protocol section 6
N_ROWS = {"cbis_calcs": 326, "cbis_masses": 378}       # protocol section 5
N_BANK = {"busi_grouped": 63, "busbra": 193}           # protocol section 5
SEEDS = (2026, 2027, 2028)
K = 500
GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
E5A_GROUPS = ("<group 1>", "<group 2>", "<group 3>")  # RELEASE COPY: names of BUSI groups removed; 12 donors; 51 remain
E5A3_FILES = ("<image 1>", "<image 2>", "<image 3>")  # RELEASE COPY: names of BUSI images removed; 60 remain
BANK_ID = {"e5a": 1, "e5a3": 2}                                             # fold f: 100 + f
FOLD_EXAMPLES = {1: ("<group>", 2), 2: ("<group>", 3), 5: ("<group>", 9), 11: ("<group>", 2),  # RELEASE COPY: as above
                 12: ("<group>", 1), 34: ("<group>", 1)}   # protocol section 6


class MapError(Exception):
    pass


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest().upper()


def read_test_rows(name, root=BF):
    """The split file's test rows, in file order, after checking its pinned SHA-256 (refused before parsing)."""
    rel, want, col = SPLITS[name]
    b = (Path(root) / rel).read_bytes()
    got = sha256_hex(b)
    if got != want:
        raise MapError(f"{rel}: SHA-256 {got}, expected {want}")
    rows = list(csv.DictReader(io.StringIO(b.decode("utf-8"), newline="")))
    return [r for r in rows if r[col] == "test"]


def _labels(test, what):
    y = np.array([int(r["label"]) for r in test], dtype=np.int64)
    if not set(y.tolist()) <= {0, 1} or len(set(y.tolist())) != 2:
        raise MapError(f"{what}: labels must be 0 and 1, both present")
    return y


class Rows:
    """One task's mammography test rows; row ID i is position i."""

    def __init__(self, task, root=BF):
        test = read_test_rows(task, root)
        self.task, self.t, self.n = task, TASK_T[task], len(test)
        self.y = _labels(test, task)
        self.pid = np.array([r["patient_id"] for r in test], dtype=str)
        self.file = np.array([PureWindowsPath(r["output_path"]).name for r in test], dtype=str)
        if self.n != N_ROWS[task]:
            raise MapError(f"{task}: {self.n} test rows, expected {N_ROWS[task]}")
        if len(set(self.file.tolist())) != self.n:
            raise MapError(f"{task}: duplicate row file names")

    def keys(self):
        """Ordered row keys (protocol section 3): [row ID, file, label, patient ID]."""
        return [[i, str(self.file[i]), int(self.y[i]), str(self.pid[i])] for i in range(self.n)]


class Bank:
    """One ultrasound test bank; global donor ID d is position d."""

    def __init__(self, name, root=BF):
        test = read_test_rows(name, root)
        self.name, self.B = name, len(test)
        self.y = _labels(test, name)
        self.file = np.array([r["filename"] for r in test], dtype=str)
        self.group = np.array([r["group_id"] for r in test], dtype=str) if name == "busi_grouped" else None
        self.ids = np.arange(self.B, dtype=np.int64)
        if self.B != N_BANK[name]:
            raise MapError(f"{name}: {self.B} test images, expected {N_BANK[name]}")
        if len(set(self.file.tolist())) != self.B:
            raise MapError(f"{name}: duplicate file names")

    def keys(self):
        """Ordered donor keys (protocol section 3): [global donor ID, file, label]."""
        return [[d, str(self.file[d]), int(self.y[d])] for d in range(self.B)]


def check_allowed(bank, allowed):
    """A reduced bank: sorted, unique, int64 global IDs within the bank, both classes present."""
    a = np.asarray(allowed)
    if a.ndim != 1 or a.dtype != np.int64 or a.size == 0:
        raise MapError("allowed IDs must be a non-empty 1-D int64 array")
    if not np.array_equal(a, np.unique(a)) or a[0] < 0 or a[-1] >= bank.B:
        raise MapError("allowed IDs must be sorted, unique and within the bank")
    if set(bank.y[a].tolist()) != {0, 1}:
        raise MapError("a reduced bank must keep both classes")
    return a


def _call_sequence(rows, bank, seed, mode, allowed):
    """PseudoPairDataset._build_pairs, call for call (see the module text)."""
    rng = np.random.RandomState(seed)
    pools = {c: allowed[bank.y[allowed] == c] for c in (0, 1)}
    n_u = bank.B
    out = np.empty(rows.n, dtype=np.int64)
    for i in range(rows.n):
        label = int(rows.y[i])
        if mode == "random":
            u = rng.choice(n_u)
        elif label == 0:
            u = rng.choice(pools[0])
        else:
            u = rng.choice(pools[1])
        out[i] = int(u)
    return out


def L_map(rows, bank, seed, allowed=None):
    """L_s, or on a reduced bank the historical aligned call sequence applied to the allowed same-class pools."""
    allowed = bank.ids if allowed is None else check_allowed(bank, allowed)
    return _call_sequence(rows, bank, seed, "aligned", allowed)


def rand_map(rows, bank, seed):
    """rand_s: PseudoPairDataset(..., pair_mode="random"); full bank only (the protocol defines no reduced rand_s)."""
    return _call_sequence(rows, bank, seed, "random", bank.ids)


def R_map(rows, bank, k):
    """R_k, k = 1..500 (k = 1..50 are the historical maps)."""
    if not 1 <= k <= K:
        raise MapError(f"k = {k} outside 1..{K}")
    return np.asarray(np.random.RandomState(1000 + k).choice(bank.B, rows.n), dtype=np.int64)


def S_map(rows, seed, k, L):
    """S_k: default_rng([20261130, t, s, k]).permutation(n) applied to L_s's donor occurrences (L_s[perm])."""
    if not 1 <= k <= K or seed not in SEEDS:
        raise MapError(f"S map outside its definition: seed {seed}, k {k}")
    perm = np.random.default_rng([20261130, rows.t, seed, k]).permutation(rows.n)
    return np.asarray(L, dtype=np.int64)[perm]


def U_mask(rows, k):
    """u_k: default_rng([20261009, t, k]).random(n), k = 1..500 (k = 1..50 are the historical masks)."""
    if not 1 <= k <= K:
        raise MapError(f"k = {k} outside 1..{K}")
    return np.random.default_rng([20261009, rows.t, k]).random(rows.n)


def partial_map(p, L, R, u):
    """The partial-matching cell: the L partner where u_k < p, otherwise the R_k partner."""
    return np.where(u < p, L, R)


def reduced_R_map(rows, bank, bank_id, k, allowed):
    """Reduced-bank R_k: default_rng([20261130, t, bank_id, k]).choice(allowed global IDs, n)."""
    allowed = check_allowed(bank, allowed)
    if not 1 <= k <= K:
        raise MapError(f"k = {k} outside 1..{K}")
    return np.asarray(np.random.default_rng([20261130, rows.t, bank_id, k]).choice(allowed, rows.n), dtype=np.int64)


def e5a_allowed(bank):
    """E5a: the BUSI bank minus the three complete groups (12 donors; 51 remain, 41 benign and 10 malignant, 41 groups)."""
    if bank.name != "busi_grouped":
        raise MapError("E5 is defined on the BUSI bank only")
    for g in E5A_GROUPS:
        if not (bank.group == g).any():
            raise MapError(f"E5a group {g} absent")
    keep = ~np.isin(bank.group, E5A_GROUPS)
    a = bank.ids[keep]
    facts = (int((~keep).sum()), a.size, int((bank.y[a] == 0).sum()), int((bank.y[a] == 1).sum()),
             len(set(bank.group[a].tolist())))
    if facts != (12, 51, 41, 10, 41):
        raise MapError(f"E5a facts {facts}, expected (12, 51, 41, 10, 41)")
    return check_allowed(bank, a)


def e5a3_allowed(bank):
    """The E5a three-image variant: minus the three named images (60 remain)."""
    if bank.name != "busi_grouped":
        raise MapError("E5 is defined on the BUSI bank only")
    for f in E5A3_FILES:
        if int((bank.file == f).sum()) != 1:
            raise MapError(f"three-image variant: {f} not present exactly once")
    a = bank.ids[~np.isin(bank.file, E5A3_FILES)]
    if a.size != 60:
        raise MapError(f"three-image variant keeps {a.size}, expected 60")
    return check_allowed(bank, a)


def e5b_folds(bank):
    """E5b: the 44 test groups ordered by Python's sorted(); fold f (1..44) removes the f-th group.
    Returns [(f, group ID, allowed IDs)]."""
    if bank.name != "busi_grouped":
        raise MapError("E5 is defined on the BUSI bank only")
    groups = sorted(set(bank.group.tolist()))
    if len(groups) != 44:
        raise MapError(f"{len(groups)} BUSI test groups, expected 44")
    folds = []
    for f, g in enumerate(groups, 1):
        members = bank.group == g
        if len(set(bank.y[members].tolist())) != 1:
            raise MapError(f"group {g} is not single-class")
        folds.append((f, g, check_allowed(bank, bank.ids[~members])))
    for f, (g, size) in FOLD_EXAMPLES.items():
        if folds[f - 1][1] != g or int((bank.group == g).sum()) != size:
            raise MapError(f"fold {f}: {folds[f - 1][1]}, expected {g} of size {size}")
    return folds


def check_map(m, rows, allowed):
    """Structural check of one map: 1-D int64, one donor per row, every donor an allowed global ID."""
    m = np.asarray(m)
    if m.ndim != 1 or m.dtype != np.int64 or m.size != rows.n:
        raise MapError(f"map shape/dtype {m.shape}/{m.dtype}, expected ({rows.n},)/int64")
    if not np.isin(m, allowed).all():
        raise MapError("map uses a donor outside the allowed IDs")
    return m


def check_shuffle(S, L, bank):
    """E3: S_k has L_s's donor multiset, hence its multiplicities and class totals."""
    if not np.array_equal(np.sort(S), np.sort(L)):
        raise MapError("S map does not preserve L's donor multiset")
    if not np.array_equal(np.bincount(bank.y[S], minlength=2), np.bincount(bank.y[L], minlength=2)):
        raise MapError("S map changes the class totals")


def label_agreement(rows, bank, maps):
    """Realised label agreement of each map (result O5, descriptive): the share of rows whose donor has the row's label."""
    maps = np.atleast_2d(maps)
    return (bank.y[maps] == rows.y[None, :]).mean(axis=1)
