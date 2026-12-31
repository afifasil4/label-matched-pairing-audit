"""
Check of the lesion order in every saved run on paired CC and MLO views (ccmlo). Matching labels alone do not
establish case identity. CPU only, uses saved files.

Reference: late averaging, computed from the saved single-view scores, which scripts/verify_ccmlo_ids.py
compares with a recomputation in list order. For each saved run, a correctly ordered prediction
vector should agree with the reference on which lesions are hard WITHIN each class. We compute the
within-class Spearman correlation (pooled over the two classes after ranking inside each class) and
compare it with a null in which the run's scores are shuffled within class (2,000 permutations).
Label-sequence agreement is checked under every y_true key (FusionModelV2 runs store per-regime keys).
Needs results/ccmlo_ids/<task>_test_lesions.csv; writes results/ccmlo_ids/order_report.json.

Usage (from breast_fusion/):
    python scripts/verify_ccmlo_order.py
"""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_PERM = 2000


def within_class_ranks(x, y):
    r = np.empty(len(x))
    for c in (0, 1):
        m = y == c
        r[m] = (rankdata(x[m]) - 0.5) / m.sum()
    return r


def wc_corr(a, b, y):
    ra, rb = within_class_ranks(a, y), within_class_ranks(b, y)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    rng = np.random.default_rng(20261008)
    report = {}
    for task in ("cbis_calcs", "cbis_masses"):
        y = pd.read_csv(f"results/ccmlo_ids/{task}_test_lesions.csv").label.values
        idx = {c: np.where(y == c)[0] for c in (0, 1)}
        rows = []
        for f in sorted(glob.glob(f"checkpoints/*/*{task}_ccmlo*/test_predictions.npz")):
            run = Path(f).parent
            z = np.load(f)
            y_keys = [k for k in z.files if k.endswith("y_true")]
            labels_ok = all(np.array_equal(z[k], y) for k in y_keys)
            score_key = next(k for k in ("probs_f", "both_probs") if k in z.files)
            seed = next(s for s in ("2026", "2027", "2028") if s in str(run)) if any(
                s in str(run) for s in ("2026", "2027", "2028")) else "2026"
            sv = np.load(f"checkpoints/unimodal_s{seed}/{task}/ccmlo_singleview_preds.npz")
            ref = (sv["probs_cc"] + sv["probs_mlo"]) / 2
            s = z[score_key].astype(float)
            obs = wc_corr(s, ref, y)
            null = []
            for _ in range(N_PERM):
                p = s.copy()
                for c in (0, 1):
                    p[idx[c]] = rng.permutation(p[idx[c]])
                null.append(wc_corr(p, ref, y))
            null = np.array(null)
            rows.append({"run": str(run), "y_keys": y_keys, "labels_match": labels_ok, "score_key": score_key,
                         "reference_seed": seed, "within_class_corr": obs,
                         "null_p99": float(np.quantile(null, 0.99)),
                         "perm_p": float((1 + (null >= obs).sum()) / (N_PERM + 1))})
        report[task] = rows
        n = len(rows)
        print(f"{task}: {n} runs; labels match under all keys: {sum(r['labels_match'] for r in rows)}/{n}; "
              f"within-class corr min {min(r['within_class_corr'] for r in rows):.3f}, "
              f"median {np.median([r['within_class_corr'] for r in rows]):.3f}; "
              f"null 99th pct max {max(r['null_p99'] for r in rows):.3f}; "
              f"perm p max {max(r['perm_p'] for r in rows):.4f}")
        for r in sorted(rows, key=lambda r: r["within_class_corr"])[:3]:
            print(f"   weakest: {r['run']}  corr {r['within_class_corr']:.3f}  p {r['perm_p']:.4f}")
    with open("results/ccmlo_ids/order_report.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
