"""
Standalone BUS-BRA ultrasound model: test AUROC with a bootstrap interval clustered by Case (the patient identifier of
BUS-BRA) and the declared operational benchmark (0.80; reported as met or not met, never used to exclude results).
Paper1/BUSBRA_PROTOCOL.md, "Competence".

Reads checkpoints/p1r_busbra_unimodal_s<seed>/busbra/test_predictions.npz (unshuffled test order) and the test rows
of data/splits/busbra_splits.csv; 2,000 bootstrap replicates over test Cases, default_rng(20261010); single-class
replicates are skipped and counted. Writes results/busbra_us_competence.json; refuses to overwrite.

Usage (from breast_fusion/):  python scripts/busbra_us_competence.py [--seed 2026]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.prediction_io import load_keyed_predictions  # noqa: E402

BENCHMARK = 0.80


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = Path("results/busbra_us_competence.json")
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    run = Path(f"checkpoints/p1r_busbra_unimodal_s{a.seed}/busbra")
    json.loads((run / "test_results.json").read_text())  # completed, readable run required
    test = pd.read_csv("data/splits/busbra_splits.csv").query("split == 'test'").reset_index(drop=True)
    # Keyed, one-to-one join on file name with label and Case checked per key (src/data/prediction_io.py).
    j = load_keyed_predictions(run / "test_predictions.npz", test)
    y, s, case = j["y"].values, j["score"].values, j["case"].values
    auc = roc_auc_score(y, s)
    cases = np.unique(case)
    rows = {c: np.where(case == c)[0] for c in cases}
    rng = np.random.default_rng(20261010)
    boots, skipped = [], 0
    while len(boots) < 2000:
        idx = np.concatenate([rows[c] for c in rng.choice(cases, len(cases))])
        if len(np.unique(y[idx])) < 2:
            skipped += 1
            continue
        boots.append(roc_auc_score(y[idx], s[idx]))
    res = {"seed": a.seed, "n_images": int(len(y)), "n_cases": int(len(cases)), "auroc": float(auc),
           "auroc_CI95_case_clustered": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
           "bootstrap": {"replicates": 2000, "single_class_skipped": skipped, "rng": 20261010},
           "operational_benchmark": BENCHMARK, "benchmark_met": bool(auc >= BENCHMARK),
           "note": "benchmark is declared, not a success/failure boundary; nothing is excluded for missing it"}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out)  # atomic completion marker
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
