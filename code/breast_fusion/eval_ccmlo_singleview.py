"""
Single-view reference for the comparison with paired CC and MLO views (ccmlo).

The standalone mammography model of each seed scores the CC view and the MLO view of every test pair of the CC/MLO loader.
Needs checkpoints/unimodal_s<seed>/<dataset>/best_model.pt and the CBIS-DDSM images and split files. Writes
ccmlo_singleview.json (AUROC of each view and the higher of the two) and ccmlo_singleview_preds.npz beside the checkpoint.

The paper reports both views separately and compares each fusion method with late averaging. It makes no comparison with
the higher of the two (auroc_best_view), because that view would be chosen on the test set.

Usage:
    python eval_ccmlo_singleview.py --seeds 2026 2027 2028 --datasets cbis_calcs cbis_masses
"""
import sys, json, argparse
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.models.unimodal_model import UnimodalModel
from src.data.ccmlo_loader import CCMLOPairDataset
from src.evaluation.metrics import auroc_with_ci
from torch.utils.data import DataLoader


@torch.no_grad()
def score_view(model, loader, view, device):
    """view: 0 -> CC (first image), 1 -> MLO (second image)."""
    model.eval()
    ys, ps = [], []
    for cc, mlo, y in loader:
        x = (cc if view == 0 else mlo).to(device)
        evid, _ = model(x)
        ps.append(evid["probs"][:, 1].float().cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    ap.add_argument("--datasets", nargs="+", default=["cbis_calcs", "cbis_masses"])
    ap.add_argument("--data_root", default="data")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for ds in args.datasets:
        test_ds = CCMLOPairDataset(ds, "test", args.data_root)
        loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)
        print(f"\n=== {ds}  (test pairs: {len(test_ds)}) ===")
        for seed in args.seeds:
            ckpt_path = Path(f"checkpoints/unimodal_s{seed}/{ds}/best_model.pt")
            if not ckpt_path.exists():
                print(f"  seed {seed}: MISSING {ckpt_path}")
                continue
            model = UnimodalModel(pretrained=False).to(device)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state)

            y, p_cc = score_view(model, loader, 0, device)
            _, p_mlo = score_view(model, loader, 1, device)
            auc_cc = auroc_with_ci(y, p_cc)[0]
            auc_mlo = auroc_with_ci(y, p_mlo)[0]
            best = max(auc_cc, auc_mlo)
            print(f"  seed {seed}: CC={auc_cc:.4f}  MLO={auc_mlo:.4f}  best={best:.4f}")

            out = Path(f"checkpoints/unimodal_s{seed}/{ds}")
            with open(out / "ccmlo_singleview.json", "w") as f:
                json.dump({"dataset": ds, "seed": seed,
                           "auroc_cc": float(auc_cc), "auroc_mlo": float(auc_mlo),
                           "auroc_best_view": float(best)}, f, indent=2)
            np.savez(out / "ccmlo_singleview_preds.npz",
                     y_true=y, probs_cc=p_cc, probs_mlo=p_mlo)


if __name__ == "__main__":
    main()
