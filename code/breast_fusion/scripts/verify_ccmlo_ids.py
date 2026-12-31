"""
Lesion list and case identity for the saved predictions on paired CC and MLO views (ccmlo). Runs on the CPU.

Chain of evidence:
  1. CCMLOPairDataset orders the test lesions by groupby(patient_id, side, abnormality_num), which is
     sorted and deterministic for a given split CSV.
  2. The single-view scores (eval_ccmlo_singleview.py: fp32, batch 8, unshuffled) are computed again from
     the checkpoints/unimodal_s<seed> models, and their differences from the saved
     ccmlo_singleview_preds.npz are reported (no tolerance is applied here).
  3. The label sequence of every saved CC/MLO run is compared with the lesion list. Runs without a y_true
     array are listed among the mismatches; scripts/verify_ccmlo_order.py also checks those.
Writes results/ccmlo_ids/<task>_test_lesions.csv (row i = prediction i in every CC/MLO run) and report.json.

Usage (from breast_fusion/):
    python scripts/verify_ccmlo_ids.py
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.ccmlo_loader import CCMLOPairDataset  # noqa: E402
from src.models.unimodal_model import UnimodalModel  # noqa: E402


@torch.no_grad()
def score(model, loader):
    cc, mlo = [], []
    for x_cc, x_mlo, _ in loader:
        cc.append(model(x_cc)[0]["probs"][:, 1].numpy())
        mlo.append(model(x_mlo)[0]["probs"][:, 1].numpy())
    return np.concatenate(cc), np.concatenate(mlo)


def main():
    torch.set_num_threads(4)
    out_dir = Path("results/ccmlo_ids")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for task in ("cbis_calcs", "cbis_masses"):
        ds = CCMLOPairDataset(task, "test")
        y = ds.labels
        manifest = pd.DataFrame([{
            "row": i, "patient_id": Path(cc).stem.split("_")[0] + "_" + Path(cc).stem.split("_")[1],
            "cc_file": Path(cc).name, "mlo_file": Path(mlo).name, "label": lab}
            for i, (cc, mlo, lab) in enumerate(ds.pairs)])
        manifest.to_csv(out_dir / f"{task}_test_lesions.csv", index=False)
        loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)

        seeds = {}
        for seed in (2026, 2027, 2028):
            model = UnimodalModel(pretrained=False)
            model.load_state_dict(torch.load(f"checkpoints/unimodal_s{seed}/{task}/best_model.pt",
                                             map_location="cpu", weights_only=False)["model_state_dict"])
            model.eval()
            p_cc, p_mlo = score(model, loader)
            saved = np.load(f"checkpoints/unimodal_s{seed}/{task}/ccmlo_singleview_preds.npz")
            seeds[seed] = {
                "labels_match": bool(np.array_equal(saved["y_true"], y)),
                "max_abs_diff_cc": float(np.abs(saved["probs_cc"] - p_cc).max()),
                "max_abs_diff_mlo": float(np.abs(saved["probs_mlo"] - p_mlo).max()),
                "corr_cc": float(np.corrcoef(saved["probs_cc"], p_cc)[0, 1]),
                "corr_mlo": float(np.corrcoef(saved["probs_mlo"], p_mlo)[0, 1]),
                "auroc_cc_saved_vs_recomputed": [roc_auc_score(y, saved["probs_cc"]), roc_auc_score(y, p_cc)],
                "auroc_mlo_saved_vs_recomputed": [roc_auc_score(y, saved["probs_mlo"]), roc_auc_score(y, p_mlo)],
            }
            print(task, seed, seeds[seed])

        runs = {}
        for f in sorted(glob.glob(f"checkpoints/*/*{task}_ccmlo*/test_predictions.npz")):
            z = np.load(f)
            runs[str(Path(f).parent)] = bool(np.array_equal(z["y_true"], y)) if "y_true" in z.files else None
        report[task] = {"n_lesions": int(len(y)), "n_patients": int(manifest.patient_id.nunique()),
                        "single_view_recompute": seeds, "runs_label_sequence_matches": runs}
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    for task, r in report.items():
        bad = [k for k, v in r["runs_label_sequence_matches"].items() if v is not True]
        print(f"{task}: {r['n_lesions']} lesions, {r['n_patients']} patients; "
              f"{len(r['runs_label_sequence_matches'])} saved runs, label mismatches: {bad}")


if __name__ == "__main__":
    main()
