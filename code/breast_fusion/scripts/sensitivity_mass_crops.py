"""
Post hoc sensitivity analysis of the submitted version (original crops and labels; not prespecified): mass results
with and without the 13 test images whose crops may be misplaced.

For 78 CBIS-DDSM mass image entries (44 lesion keys; 13 test, 57 training and 8 validation images) the ROI mask array
is about 0.870 times the mammogram's dimensions. src/data/preprocess_cbis.py took the crop box from the mask's
coordinates without compensating, a potential crop-alignment error. The 13 test entries are all benign in the original
labels. Only the D-based material / no-material classifications are recomputed here, not the return-to-standalone
(A_R - A_M) interval.

This script recomputes every mass-task fixed-model evaluation from its saved per-image scores, on all 378 test
images (to be compared with the submitted values; this script does not check that) and with the 13 affected test images
excluded. Estimands and inference follow the primary recipe: A_L, A_R (mean of 50 per-map AUROCs), D, A_M;
patient-cluster bootstrap, 5,000 accepted replicates, numpy default_rng(20261007), patients sorted by np.unique,
single-class replicates skipped.

Inputs: Paper1/generated/affected_mass_test_images.csv (file names), results/d4/cbis_masses_s*_K50/predictions.csv,
results/crosspair/*cbis_masses*_K50/predictions_wide.csv (primary BUSI runs), data/splits/cbis_masses_splits.csv.
Output: results/sensitivity_mass_crops/summary.json (refuses to overwrite).

--busbra: the same recomputation for the three mass evaluations of the BUS-BRA replication (O3;
results/crosspair/*cbis_masses*_busbra_K50), written to results/sensitivity_mass_crops/summary_busbra.json.

Usage (from breast_fusion/):  python scripts/sensitivity_mass_crops.py [--busbra]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT, SEED, K, MARGIN = 5000, 20261007, 50, 0.02
BUSBRA = "--busbra" in sys.argv[1:]
OUT = Path("results/sensitivity_mass_crops/summary_busbra.json" if BUSBRA else "results/sensitivity_mass_crops/summary.json")


def auroc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def boot_weights(y, pid):
    patients, inv = np.unique(pid, return_inverse=True)
    pos = np.bincount(inv, weights=(y == 1), minlength=len(patients))
    neg = np.bincount(inv, weights=(y == 0), minlength=len(patients))
    rng = np.random.default_rng(SEED)
    rows = []
    while len(rows) < N_BOOT:
        draw = rng.choice(len(patients), len(patients))
        c = np.bincount(draw, minlength=len(patients))
        if (c * pos).sum() == 0 or (c * neg).sum() == 0:
            continue
        rows.append(c[inv])
    return np.asarray(rows, dtype=float)


def weighted_auroc(y, s, W):
    p, n = y == 1, y == 0
    M = (s[p][:, None] > s[n][None, :]) + 0.5 * (s[p][:, None] == s[n][None, :])
    Wp, Wn = W[:, p], W[:, n]
    return ((Wp @ M) * Wn).sum(1) / (Wp.sum(1) * Wn.sum(1))


def ci(x, level):
    a = (1 - level) / 2
    return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def evaluate(y, pid, sL, sR, sM):
    W = boot_weights(y, pid)
    bL = weighted_auroc(y, sL, W)
    bR = np.mean([weighted_auroc(y, sR[:, k], W) for k in range(sR.shape[1])], axis=0)
    bD = bL - bR
    a_l, a_r = auroc(y, sL), float(np.mean([auroc(y, sR[:, k]) for k in range(sR.shape[1])]))
    d95, d90 = ci(bD, 0.95), ci(bD, 0.90)
    return {"n_images": int(len(y)), "n_patients": int(len(np.unique(pid))), "A_L": a_l, "A_R": a_r,
            "D": a_l - a_r, "D_CI95": d95, "D_CI90": d90, "A_M": auroc(y, sM),
            "material": bool(d95[0] > MARGIN), "no_material": bool(-MARGIN < d90[0] and d90[1] < MARGIN)}


def main():
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    affected = set(pd.read_csv("Paper1/generated/affected_mass_test_images.csv")["file"])
    test = pd.read_csv("data/splits/cbis_masses_splits.csv").query("final_split == 'test'").reset_index(drop=True)
    files = test["output_path"].map(lambda p: Path(p).name).to_numpy()
    assert len(affected) == 13 and affected <= set(files)
    keep = ~np.isin(files, list(affected))
    rcols = [f"R{k}" for k in range(1, K + 1)]
    runs = {}
    for s in () if BUSBRA else (2026, 2027, 2028):  # fixed-model re-pairing test (nominal mammography-only output)
        f = Path(f"results/d4/cbis_masses_s{s}_K50/predictions.csv")
        pr = pd.read_csv(f)
        wide = pr.pivot(index="case", columns="condition", values="p_malignant").sort_index()
        meta = pr[pr.condition == "L"].set_index("case").sort_index()
        assert list(meta["mammo_file"]) == list(files)
        runs[f"d4_s{s}"] = (f, meta["label"].to_numpy(), meta["patient_id"].to_numpy(), wide)
    for d in sorted(Path("results/crosspair").glob("*cbis_masses*_K50")):
        if ("busbra" in d.name) != BUSBRA:
            continue
        pw = pd.read_csv(d / "predictions_wide.csv").sort_values("case")
        runs[d.name] = (d / "predictions_wide.csv", pw["label"].to_numpy(), pw["patient_id"].to_numpy(),
                        pw.set_index("case"))
    out = {"note": "post hoc; 13 affected mass test images excluded in 'excluded'", "n_runs": len(runs), "runs": {}}
    for name, (f, y, pid, w) in runs.items():
        sL, sR, sM = w["L"].to_numpy(float), w[rcols].to_numpy(float), w["M"].to_numpy(float)
        full = evaluate(y, pid, sL, sR, sM)
        excl = evaluate(y[keep], pid[keep], sL[keep], sR[keep], sM[keep])
        out["runs"][name] = {"source": str(f).replace("\\", "/"), "full": full, "excluded": excl}
        print(f"{name:45s} D {full['D']:.3f} -> {excl['D']:.3f}  A_M {full['A_M']:.3f} -> {excl['A_M']:.3f}  "
              f"material {full['material']}->{excl['material']}  no-material {full['no_material']}->{excl['no_material']}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, OUT)


if __name__ == "__main__":
    main()
