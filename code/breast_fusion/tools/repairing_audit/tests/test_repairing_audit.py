"""
Tests for repairing_audit (deterministic; numpy only for the synthetic tests).

Run:  python tools/repairing_audit/tests/test_repairing_audit.py   (from code/breast_fusion/; also works with pytest)

Synthetic tests check the arithmetic and the decision rules on simulated data. Input tests check that invalid inputs
are rejected before any estimate (non-finite scores, labels that are not exactly 0/1, misaligned arrays, mixed patient
identifier types, invalid grids and parameters), through the functions, the adapter and the command line.
Reproduction tests, run only when the study's result files are present (they are not in this package), check one run
(concatenation, calcifications, seed 2026, label-matched training): its cross-evaluation summary (A_L, A_R, its Monte
Carlo error, D and both intervals of D) and partial-matching curve to within 1e-12, and its bootstrap draws and pairing
maps exactly.

A failed check raises AssertionError, so pytest reports it; run directly, every test function is run and the
failures are counted.
"""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repairing_audit import (auroc, label_independent_maps, label_matched_map, partial_matching,  # noqa: E402
                             repairing_audit, weighted_auroc)
from repairing_audit.__main__ import main as cli_main  # noqa: E402

REPO = HERE.parents[2]  # breast_fusion/
RUN = REPO / "results/crosspair/concat_cbis_calcs_s2026_aligned_K50"
results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def rejects(fn, *exc):
    """True if fn raises one of exc (default ValueError)."""
    try:
        fn()
    except exc or (ValueError,):
        return True
    return False


def brute_auroc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def test_auroc_and_weights():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(size=200), 1)  # many ties
    check("auroc equals the pairwise definition (with ties)", abs(auroc(y, s) - brute_auroc(y, s)) < 1e-12)
    W = rng.integers(0, 4, size=(30, 200))
    W[:, 0], W[:, 1] = 1, 1
    y[0], y[1] = 0, 1
    w = weighted_auroc(y, s, W)
    rep = [brute_auroc(np.repeat(y, Wb), np.repeat(s, Wb)) for Wb in W]
    check("weighted AUROC equals AUROC on repeated cases", np.max(np.abs(w - rep)) < 1e-12)


def simulate(seed=7):
    """150 patients with 2 images each; mammogram signal plus a partner image signal; 60-image partner bank."""
    rng = np.random.default_rng(seed)
    y_pat = (rng.random(150) < 0.4).astype(int)
    y = np.repeat(y_pat, 2)
    pid = np.repeat([f"P{i:03d}" for i in range(150)], 2)
    x = rng.normal(1.0 * y, 1.0)
    bank_y = (rng.random(60) < 0.33).astype(int)
    bank_z = rng.normal(2.5 * bank_y, 1.0)
    return y, pid, x, bank_y, bank_z


def test_synthetic_decisions():
    y, pid, x, bank_y, bank_z = simulate()
    matched = label_matched_map(y, bank_y, seed=1)
    maps = label_independent_maps(len(y), len(bank_y), K=50)
    reads = repairing_audit(y, pid, x + bank_z[matched], np.stack([x + bank_z[m] for m in maps], 1), n_boot=1000)
    check("partner-reading model under label matching -> material inflation", reads["verdict"] == "material inflation"
          and reads["D"] > 0.1)
    ignores = repairing_audit(y, pid, x, np.stack([x for _ in maps], 1), n_boot=1000)
    check("partner-ignoring model -> no material inflation (D = 0 up to rounding)",
          ignores["verdict"] == "no material inflation" and abs(ignores["D"]) < 1e-12)
    rnd = label_independent_maps(len(y), len(bank_y), K=51, base_seed=5000)
    nolabel = repairing_audit(y, pid, x + bank_z[rnd[0]], np.stack([x + bank_z[m] for m in rnd[1:]], 1), n_boot=1000)
    check("partner-reading model under label-INDEPENDENT evaluated pairing -> not material",
          nolabel["verdict"] != "material inflation")
    pm = partial_matching(y, pid, x + bank_z[matched], np.stack([x + bank_z[m] for m in maps], 1), n_boot=300)
    d = [r["Delta"] for r in pm["curve"]]
    check("partial matching: Delta(0) = 0 and Delta(1) = D", d[0] == 0.0 and abs(d[-1] - reads["D"]) < 1e-12)


def small():
    y = np.array([0, 1] * 20)
    pid = np.array([f"P{i:02d}" for i in range(40)])
    s = np.linspace(0, 1, 40)
    return y, pid, s, np.stack([s[::-1], s], axis=1)


def test_invalid_inputs():
    y, pid, s, sr = small()
    check("auroc rejects a NaN score", rejects(lambda: auroc([0, 1], [0, np.nan])))
    bad = s.copy()
    bad[3] = np.nan
    check("audit rejects a NaN matched score", rejects(lambda: repairing_audit(y, pid, bad, sr, n_boot=10)))
    badr = sr.copy()
    badr[5, 1] = np.inf
    check("audit rejects an infinite re-pairing score", rejects(lambda: repairing_audit(y, pid, s, badr, n_boot=10)))
    yf = y.astype(float)
    yf[0] = 0.9
    check("fractional label 0.9 rejected (not rounded)", rejects(lambda: repairing_audit(yf, pid, s, sr, n_boot=10)))
    check("label 2 rejected", rejects(lambda: auroc(np.r_[y[:-1], 2], s)))
    check("2-D labels rejected", rejects(lambda: auroc(y.reshape(2, -1), s.reshape(2, -1))))
    check("misaligned patient IDs rejected", rejects(lambda: repairing_audit(y, pid[:-1], s, sr, n_boot=10)))
    check("misaligned scores rejected", rejects(lambda: repairing_audit(y, pid, s[:-1], sr, n_boot=10)))
    mixed = np.array([1, "1"] + [f"P{i}" for i in range(38)], dtype=object)
    check("mixed patient identifier types rejected (1 and '1' would merge)",
          rejects(lambda: repairing_audit(y, mixed, s, sr, n_boot=10)))
    check("missing patient identifier rejected",
          rejects(lambda: repairing_audit(y, np.array([None] + list(pid[1:]), dtype=object), s, sr, n_boot=10)))
    ints = np.arange(40) * 7
    out = repairing_audit(y, ints, s, sr, n_boot=20)
    check("integer patient identifiers accepted", out["n_patients"] == 40)
    check("K = 1 rejected", rejects(lambda: repairing_audit(y, pid, s, sr[:, :1], n_boot=10)))
    check("n_boot = 0 rejected", rejects(lambda: repairing_audit(y, pid, s, sr, n_boot=0)))
    check("non-integer n_boot rejected", rejects(lambda: repairing_audit(y, pid, s, sr, n_boot=10.5)))
    check("margin 0 or NaN rejected", rejects(lambda: repairing_audit(y, pid, s, sr, margin=0.0, n_boot=10))
          and rejects(lambda: repairing_audit(y, pid, s, sr, margin=float("nan"), n_boot=10)))
    check("grid not starting at 0 rejected (Delta would not be relative to A_R)",
          rejects(lambda: partial_matching(y, pid, s, sr, grid=(0.5, 1.0), n_boot=10)))
    check("non-increasing grid rejected", rejects(lambda: partial_matching(y, pid, s, sr, grid=(0, 0.5, 0.5, 1), n_boot=10)))
    check("grid above 1 rejected", rejects(lambda: partial_matching(y, pid, s, sr, grid=(0, 0.5, 1.2), n_boot=10)))
    check("negative bootstrap weights rejected", rejects(lambda: weighted_auroc(y, s, -np.ones((2, 40)))))
    check("weight row without one class rejected", rejects(lambda: weighted_auroc(y, s, (y == 1)[None, :] * 1.0)))
    check("adapter rejects fractional labels before conversion",
          rejects(lambda: label_matched_map(np.array([0.9, 1.0]), np.array([0, 1]), seed=1)))


def run_cli(rows, *args):
    d = Path(tempfile.mkdtemp())
    f = d / "scores.csv"
    f.write_text("\n".join(",".join(map(str, r)) for r in rows) + "\n", encoding="utf-8")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            cli_main([str(f), *args])
    except SystemExit as e:
        return None, str(e.code)
    return json.loads(buf.getvalue()), None


def test_cli():
    y, pid, s, sr = small()
    header = ["label", "patient_id", "L", "R1", "R2"]
    rows = [header] + [[y[i], pid[i], s[i], sr[i, 0], sr[i, 1]] for i in range(40)]
    out, err = run_cli(rows, "--n-boot", "20")
    check("command line runs on a valid file", err is None and out["K"] == 2 and out["random_columns"] == ["R1", "R2"])
    bad = [list(r) for r in rows]
    bad[3][0] = "0.9"
    out, err = run_cli(bad, "--n-boot", "20")
    check("command line rejects label 0.9 (not rounded)", out is None and "not 0 or 1" in err)
    bad = [list(r) for r in rows]
    bad[4][2] = "nan"
    out, err = run_cli(bad, "--n-boot", "20")
    check("command line rejects a NaN score", out is None and "not finite" in err)
    out, err = run_cli([[c if c != "L" else "X" for c in header]] + rows[1:], "--n-boot", "20")
    check("command line reports a missing column", out is None and "missing columns" in err)


def test_reproduces_paper():
    if not (RUN / "summary.json").exists():
        print("SKIP reproduction tests (result files of the study not present)")
        return
    import csv
    s = json.loads((RUN / "summary.json").read_text())
    with open(RUN / "predictions_wide.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["label"]) for r in rows])
    pid = np.array([r["patient_id"] for r in rows])
    sL = np.array([float(r["L"]) for r in rows])
    sR = np.array([[float(r[f"R{k}"]) for k in range(1, 51)] for r in rows])
    out = repairing_audit(y, pid, sL, sR)
    diffs = [abs(out["A_L"] - s["A_L"]), abs(out["A_R"] - s["A_R"]), abs(out["D"] - s["D"]),
             abs(out["A_R_mcse"] - s["A_R_mc_se"])] + \
            [abs(a - b) for k in ("D_CI95", "D_CI90") for a, b in zip(out[k], s[k])]
    check(f"reproduces the exemplar's published cross-evaluation to 1e-12 (max diff {max(diffs):.1e})",
          max(diffs) < 1e-12)
    check("same verdict as published", (out["verdict"] == "material inflation") ==
          s["verdict"]["material_inflation_lower95_above_margin"])
    pmf = REPO / "results/partial_matching" / RUN.name / "summary.json"
    if pmf.exists():
        ref = json.loads(pmf.read_text())
        pm = partial_matching(y, pid, sL, sR, task_index=0)
        check("partial matching reproduces the published draws", pm["bootstrap"]["draws_sha256"] ==
              ref["bootstrap"]["draws_sha256"])
        md = max(max(abs(a["A"] - b["A"]), abs(a["Delta"] - b["Delta"]), abs(a["MCSE_Delta"] - b["MCSE_Delta"]),
                     *(abs(u - v) for u, v in zip(a["Delta_CI95"], b["Delta_CI95"])))
                 for a, b in zip(pm["curve"], ref["curve"]))
        check(f"reproduces published partial-matching curve (max diff {md:.1e})", md < 1e-12)
    mapsf = RUN / ("pairing_maps.csv" if (RUN / "pairing_maps.csv").exists() else "pairing_maps_reconstructed.csv")
    split = REPO / "data/splits/busi_grouped_splits.csv"
    if mapsf.exists() and split.exists():
        with open(split, newline="") as f:
            bank = [r for r in csv.DictReader(f) if r["split"] == "test"]
        with open(mapsf, newline="") as f:
            mp = list(csv.DictReader(f))
        names = np.array([r["filename"] for r in bank])
        bank_y = np.array([int(r["label"]) for r in bank])
        L = names[label_matched_map(y, bank_y, seed=2026)]
        R = names[label_independent_maps(len(y), len(bank), K=50)]
        ok = all(L[i] == mp[i]["L"] for i in range(len(y))) and \
            all(R[k - 1][i] == mp[i][f"R{k}"] for k in range(1, 51) for i in range(len(y)))
        check("adapter maps reproduce the paper's pairing maps (L and R1..R50)", ok)


if __name__ == "__main__":
    for test in (test_auroc_and_weights, test_synthetic_decisions, test_invalid_inputs, test_cli,
                 test_reproduces_paper):
        try:
            test()
        except AssertionError:
            pass  # recorded by check(); the remaining checks of that function are skipped
    n_fail = sum(1 for _, ok in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    sys.exit(1 if n_fail else 0)
