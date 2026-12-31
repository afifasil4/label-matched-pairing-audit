"""
Cross-evaluation (Paper1/CROSSEVAL_PROTOCOL.md): one fitted model is tested with ultrasound partners chosen by
different rules, while the model and the mammograms stay fixed.

Models: concat (concatenation), trusted_mv (trusted multi-view), mnv3_concat_ce (MobileNetV3 concatenation) and
late_fusion (late averaging, not trained). --rule is the training-time pairing rule: aligned (label-matched) or
random (label-independent).
Test conditions: own (the pairs of the training script), L (label-matched), R1..RK (label-independent re-pairings),
C (counter-class) and M (the standalone mammography model). A_own, A_L, A_R (mean over R1..RK), A_C and A_M are their
AUROCs; D = A_L - A_R.
Needs the trained models and their test_results.json, and a CUDA GPU. Writes predictions_wide.csv, pairing_maps.csv
and summary.json to results/crosspair/<model>_<mammo>_s<seed>_<rule>_K<K>/ (other ultrasound sources add their name
before _K<K>); refuses to overwrite a completed evaluation.

Usage (from breast_fusion/):
    python scripts/eval_crosspair.py --model concat --mammo cbis_calcs --seed 2026 --rule aligned
    python scripts/eval_crosspair.py --model late_fusion --mammo cbis_calcs --seed 2026 --rule aligned
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data.datasets import build_dataset  # noqa: E402
from src.data.pseudo_pair_loader import PseudoPairDataset  # noqa: E402
from src.models.baselines.ablations import build_model  # noqa: E402
from src.models.baselines.late_fusion import LateFusionBaseline  # noqa: E402
from src.models.unimodal_model import UnimodalModel  # noqa: E402
from src.training.resume import atomic_write_text  # noqa: E402
from train_baselines import collect_predictions  # noqa: E402
from eval_d4_repairing import _py, ci, unimodal_probs, MARGIN, MC_LIMIT, TOL  # noqa: E402


def _atomic_csv(df, path, **kw):
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, **kw)
    os.replace(tmp, path)


class PairList(Dataset):
    def __init__(self, ds_m, ds_u, u_idx):
        self.ds_m, self.ds_u, self.u_idx = ds_m, ds_u, u_idx

    def __len__(self):
        return len(self.ds_m)

    def __getitem__(self, i):
        img_m, label = self.ds_m[i]
        return img_m, self.ds_u[int(self.u_idx[i])][0], label


PRIMARY_US = "busi_grouped"


def run_dir_for(args):
    exp = f"{args.mammo}+{args.us}"
    if args.model == "mnv3_concat_ce":  # MobileNetV3 check (Paper1/CNN_CHECK_PROTOCOL.md)
        return Path(f"checkpoints/p1r_cnn_{args.rule}_s{args.seed}") / f"{args.model}_{exp}"
    if args.us != PRIMARY_US:  # second ultrasound source (Paper1/BUSBRA_PROTOCOL.md): separate save roots
        return Path(f"checkpoints/p1r_{args.us}_{args.rule}_s{args.seed}") / f"{args.model}_{exp}"
    return Path(f"checkpoints/p1r_{args.rule}_s{args.seed}") / f"{args.model}_{exp}"


def out_dir_for(args):
    """Runs with BUSI partners have no source suffix; any other ultrasound source gets its own."""
    suffix = "" if args.us == PRIMARY_US else f"_{args.us}"
    return Path("results/crosspair") / f"{args.model}_{args.mammo}_s{args.seed}_{args.rule}{suffix}_K{args.K}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["concat", "trusted_mv", "late_fusion", "mnv3_concat_ce"])
    ap.add_argument("--mammo", required=True, choices=["cbis_calcs", "cbis_masses"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rule", required=True, choices=["aligned", "random"], help="training-time pairing rule")
    ap.add_argument("--us", default="busi_grouped")
    ap.add_argument("--K", type=int, default=50)
    ap.add_argument("--n_boot", type=int, default=5000)
    args = ap.parse_args()

    device = torch.device("cuda")
    if args.model == "mnv3_concat_ce":
        # MobileNetV3 is scored with the cuDNN flags of its training (set_seed in train_baselines.py). All Swin runs are
        # scored with PyTorch's default flags.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    run_dir = run_dir_for(args)
    train_res = json.load(open(run_dir / "test_results.json"))
    bs = train_res["args"]["batch_size"]
    out_dir = out_dir_for(args)
    if (out_dir / "summary.json").exists():  # never overwrite a completed evaluation
        sys.exit(f"refusing to overwrite completed evaluation: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_m = build_dataset(args.mammo, "test")
    ds_u = build_dataset(args.us, "test")
    y = ds_m.labels.astype(int)
    labels_u = ds_u.labels.astype(int)

    if args.model == "late_fusion":
        lf = LateFusionBaseline(train_res["mammo_ckpt"], train_res["us_ckpt"], device)
        predict = lambda loader: lf.predict(loader)["probs_f"]  # noqa: E731
    elif args.model == "mnv3_concat_ce":
        from src.models.baselines.cnn_concat import MobileNetConcatCE
        from train_cnn_check import predict as cnn_predict
        model = MobileNetConcatCE(pretrained=False).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device,
                                         weights_only=False)["model_state_dict"])
        predict = lambda loader: cnn_predict(model, loader, device)[1]  # noqa: E731
    else:
        model = build_model(args.model, pretrained=False).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device,
                                         weights_only=False)["model_state_dict"])
        model.eval()
        predict = lambda loader: collect_predictions(model, loader, device)["probs_f"]  # noqa: E731

    def run(u_idx):
        return predict(DataLoader(PairList(ds_m, ds_u, u_idx), batch_size=bs, shuffle=False))

    own = PseudoPairDataset(args.mammo, args.us, "test", seed=args.seed, pair_mode=args.rule)
    aligned = PseudoPairDataset(args.mammo, args.us, "test", seed=args.seed, pair_mode="aligned")
    u_own = np.array([q[1] for q in own.pairs])
    u_L = np.array([q[1] for q in aligned.pairs])
    u_R = [np.random.RandomState(1000 + k).choice(len(ds_u), len(y)) for k in range(1, args.K + 1)]
    rs = np.random.RandomState(999)
    pools = {c: np.where(labels_u == c)[0] for c in (0, 1)}
    u_C = np.array([rs.choice(pools[1 - c]) for c in y])

    p = {"own": run(u_own), "L": run(u_L), "C": run(u_C)}
    for k, u in enumerate(u_R, 1):
        p[f"R{k}"] = run(u)

    uni = UnimodalModel(pretrained=False, dropout=0.2).to(device)
    uni.load_state_dict(torch.load(f"checkpoints/unimodal_s{args.seed}/{args.mammo}/best_model.pt",
                                   map_location=device, weights_only=False)["model_state_dict"])
    uni.eval()
    p["M"] = unimodal_probs(uni, ds_m, device)

    reported = train_res["auroc_fused"]
    auc = {c: roc_auc_score(y, s) for c, s in p.items()}
    r_aucs = np.array([auc[f"R{k}"] for k in range(1, args.K + 1)])
    A_L, A_R, A_M = auc["L"], r_aucs.mean(), auc["M"]

    pid = ds_m.df["patient_id"].values
    patients = np.unique(pid)
    rows_of = {q: np.where(pid == q)[0] for q in patients}
    rng = np.random.default_rng(20261007)
    D, G, skipped = [], [], 0
    while len(D) < args.n_boot:
        idx = np.concatenate([rows_of[q] for q in rng.choice(patients, len(patients))])
        if len(np.unique(y[idx])) < 2:
            skipped += 1
            continue
        al = roc_auc_score(y[idx], p["L"][idx])
        ar = np.mean([roc_auc_score(y[idx], p[f"R{k}"][idx]) for k in range(1, args.K + 1)])
        am = roc_auc_score(y[idx], p["M"][idx])
        D.append(al - ar); G.append(ar - am)
    D, G = np.array(D), np.array(G)
    d95, d90, g90 = ci(D, 0.95), ci(D, 0.90), ci(G, 0.90)

    summary = {
        "model": args.model, "mammo": args.mammo, "us": args.us, "seed": args.seed, "train_rule": args.rule,
        "n_images": int(len(y)), "n_patients": int(len(patients)), "K": args.K,
        "A_own": auc["own"], "A_L": A_L, "A_R": float(A_R), "A_R_mc_se": float(r_aucs.std(ddof=1) / np.sqrt(args.K)),
        "A_C": auc["C"], "A_M": A_M, "D": float(A_L - A_R), "D_CI95": d95, "D_CI90": d90,
        "A_R_minus_A_M": float(A_R - A_M), "A_R_minus_A_M_CI90": g90,
        "checks": {"own_rule_reproduces_training_report": abs(auc["own"] - reported) <= TOL,
                   "own_minus_reported": auc["own"] - reported},
        "verdict": {"inflation_CI95_above_0": d95[0] > 0,
                    "material_inflation_lower95_above_margin": d95[0] > MARGIN,
                    "no_material_inflation_CI90_within_margin": -MARGIN < d90[0] and d90[1] < MARGIN,
                    "return_to_standalone_CI90_within_margin": -MARGIN < g90[0] and g90[1] < MARGIN},
        "A_R_mc_se_within_limit": float(r_aucs.std(ddof=1) / np.sqrt(args.K)) <= MC_LIMIT,
        "bootstrap": {"replicates": args.n_boot, "single_class_skipped": skipped, "rng": 20261007},
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark},
        "pairing_maps_archived_at_run_time": True,
    }
    if args.model == "mnv3_concat_ce":  # Paper1/CNN_CHECK_PROTOCOL.md
        summary["cnn_check"] = {
            "competent_own_rule_auroc_ge_0.65": auc["own"] >= 0.65,
            "A_M_note": "Swin-T unimodal model: cross-architecture reference, not a matched MobileNet baseline",
        }
    # A failed provenance check, or a failed competence check where a protocol requires one, makes the result non-valid
    # for interpretation. Competence applies to the MobileNetV3 check and to trained models on a second ultrasound source
    # (Paper1/BUSBRA_PROTOCOL.md).
    needs_competence = args.model == "mnv3_concat_ce" or (args.us != PRIMARY_US and args.model != "late_fusion")
    summary["competent_own_rule_auroc_ge_0.65"] = bool(auc["own"] >= 0.65) if needs_competence else None
    summary["valid_for_interpretation"] = bool(summary["checks"]["own_rule_reproduces_training_report"]
                                               and summary["competent_own_rule_auroc_ge_0.65"] is not False)
    summary["provenance_tolerance"] = TOL

    # The tables first, summary.json last and atomically: its presence marks a completed evaluation.
    files_m = ds_m.df["output_path"].map(lambda s: Path(s).name).values
    files_u = ds_u.df["filename"].values
    maps = {"own": u_own, "L": u_L, "C": u_C, **{f"R{k}": u for k, u in enumerate(u_R, 1)}}
    _atomic_csv(pd.DataFrame({c: s for c, s in p.items()}).assign(label=y, patient_id=pid),
                out_dir / "predictions_wide.csv", index_label="case")
    _atomic_csv(pd.DataFrame({c: files_u[u] for c, u in maps.items()})
                .assign(patient_id=pid, mammo_file=files_m, label=y),
                out_dir / "pairing_maps.csv", index_label="case")
    atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2, default=_py))
    print(json.dumps({k: summary[k] for k in ("A_own", "A_L", "A_R", "A_M", "D", "D_CI95", "checks", "verdict")},
                     indent=2, default=_py))


if __name__ == "__main__":
    main()
