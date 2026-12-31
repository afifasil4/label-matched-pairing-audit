"""
Comparison of the methods trained on paired CC and MLO views (ccmlo). CPU only, uses saved test scores.

Needs the test predictions of the 48 jointly trained runs, the single-view scores of eval_ccmlo_singleview.py and
the lesion lists of scripts/verify_ccmlo_ids.py (row i of a list = prediction i). For each task, seed and method it
reports the AUROC and its difference from three comparators: late averaging (both views, no joint training, no
selection on test data), the CC view alone and the MLO view alone. The best single view is not a comparator, because
it would be chosen on the test set. Intervals come from a patient-cluster bootstrap (5,000 replicates,
default_rng(20261007)) with the same resample for every method. The comparison began as an exploratory analysis of
existing runs; it is not pre-registered. Writes results/ccmlo_context/summary.json.

Usage (from breast_fusion/):
    python scripts/eval_ccmlo_context.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

N_BOOT = 5000
METHODS = {
    "concatenation": "checkpoints/baselines_ccmlo_s{s}/concat_{t}_ccmlo",
    "global cross-attention": "checkpoints/baselines_ccmlo_s{s}/global_xattn_{t}_ccmlo",
    "trusted multi-view": "checkpoints/baselines_ccmlo_s{s}/trusted_mv_{t}_ccmlo",
    "gated spatial cross-attention": "checkpoints/fusion_ccmlo_s{s}/{t}_ccmlo",
    "ablation: learned gate": "checkpoints/ablation_ccmlo_s{s}/ablation_learned_gate_{t}_ccmlo",
    "ablation: non-evidential": "checkpoints/ablation_ccmlo_s{s}/ablation_non_evidential_{t}_ccmlo",
    "ablation: unidirectional": "checkpoints/ablation_ccmlo_s{s}/ablation_unidir_{t}_ccmlo",
    "ablation: reduced": "checkpoints/ablation_ccmlo_s{s}/ablation_reduced_{t}_ccmlo",
}


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def main():
    out = {}
    for task in ("cbis_calcs", "cbis_masses"):
        man = pd.read_csv(f"results/ccmlo_ids/{task}_test_lesions.csv")
        y, pid = man.label.values, man.patient_id.values
        patients = np.unique(pid)
        rows_of = {q: np.where(pid == q)[0] for q in patients}
        for seed in (2026, 2027, 2028):
            sv = np.load(f"checkpoints/unimodal_s{seed}/{task}/ccmlo_singleview_preds.npz")
            assert np.array_equal(sv["y_true"], y)
            scores = {"CC view": sv["probs_cc"], "MLO view": sv["probs_mlo"],
                      "late averaging": (sv["probs_cc"] + sv["probs_mlo"]) / 2}
            for name, tmpl in METHODS.items():
                z = np.load(Path(tmpl.format(s=seed, t=task)) / "test_predictions.npz")
                assert np.array_equal(z["y_true"], y)
                scores[name] = z["probs_f"]
            rng = np.random.default_rng(20261007)
            boot = {k: [] for k in scores}
            while len(boot["CC view"]) < N_BOOT:
                idx = np.concatenate([rows_of[q] for q in rng.choice(patients, len(patients))])
                if len(np.unique(y[idx])) < 2:
                    continue
                for k, s in scores.items():
                    boot[k].append(roc_auc_score(y[idx], s[idx]))
            boot = {k: np.array(v) for k, v in boot.items()}
            for k, s in scores.items():
                rec = {"auroc": roc_auc_score(y, s), "auroc_CI95": ci(boot[k])}
                for ref in ("late averaging", "CC view", "MLO view"):
                    if k != ref:
                        rec[f"minus_{ref}"] = rec["auroc"] - roc_auc_score(y, scores[ref])
                        rec[f"minus_{ref}_CI95"] = ci(boot[k] - boot[ref])
                out.setdefault(task, {}).setdefault(k, {})[seed] = rec
    Path("results/ccmlo_context").mkdir(parents=True, exist_ok=True)
    with open("results/ccmlo_context/summary.json", "w") as f:
        json.dump(out, f, indent=2)

    for task, methods in out.items():
        print(f"\n{task}  (AUROC mean over seeds; difference from late averaging per seed [95% CI])")
        for k, seeds in methods.items():
            mean = np.mean([r["auroc"] for r in seeds.values()])
            diffs = "  ".join(
                f"{r['minus_late averaging']:+.3f} [{r['minus_late averaging_CI95'][0]:+.3f},"
                f"{r['minus_late averaging_CI95'][1]:+.3f}]" for r in seeds.values()) if k != "late averaging" else ""
            print(f"  {k:31s} {mean:.3f}   {diffs}")


if __name__ == "__main__":
    main()
