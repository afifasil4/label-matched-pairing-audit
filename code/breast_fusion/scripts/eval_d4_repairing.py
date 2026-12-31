"""
D4: fixed-model re-pairing test (Paper1/D4_PROTOCOL.md).

Holds a trained opinion-fusion model (FusionModelV2) and the mammograms fixed, changes only the ultrasound
partner, and measures the output described as mammography-only (regime="mammo").

Conditions: L (label-matched), R1..RK (label-independent re-pairings), C (counter-class), Z (zeroed ultrasound),
N (no ultrasound), B_L and B_R1 (cross-attention bypassed), both_L (regime="both") and M (the standalone
mammography model). A_L, A_R (mean over R1..RK) and A_M are AUROCs; D = A_L - A_R.
Needs the trained models and a CUDA GPU. Writes summary.json and predictions.csv to
results/d4/<mammo>_s<seed>_K<K>/.

Usage (from breast_fusion/):
    python scripts/eval_d4_repairing.py --mammo cbis_calcs --seed 2026
The default K is the protocol's 20. The reported runs use --K 50 (Paper1/D4_DEVIATIONS.md, deviation 2).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.amp import autocast
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.datasets import build_dataset  # noqa: E402
from src.data.pseudo_pair_loader import PseudoPairDataset  # noqa: E402
from src.models.fusion_model_v2 import FusionModelV2  # noqa: E402
from src.models.unimodal_model import UnimodalModel  # noqa: E402

TOL = 1e-6
MARGIN = 0.02
MC_LIMIT = 0.002


def _py(o):
    """JSON hook: numpy scalars (incl. numpy bools) -> Python values."""
    return o.item() if hasattr(o, "item") else float(o)


def stack(ds, idx):
    return torch.stack([ds[i][0] for i in idx])


@torch.no_grad()
def fusion_probs(model, ds_m, ds_u, u_idx, device, bs, mode="pair", regime="mammo", bypass=False):
    """mode: "pair" (use u_idx), "zero" (zeroed ultrasound) or "absent" (x_u=None)."""
    out = []
    for s in range(0, len(ds_m), bs):
        rows = range(s, min(s + bs, len(ds_m)))
        x_m = stack(ds_m, rows).to(device)
        if mode == "absent":
            x_u = None
        elif mode == "zero":
            x_u = torch.zeros_like(x_m)
        else:
            x_u = stack(ds_u, [u_idx[i] for i in rows]).to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f = model(x_m, x_u, regime=regime, bypass_xattn=bypass)[0]
        out.append(evid_f["probs"][:, 1].float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def unimodal_probs(model, ds, device, bs=16):
    out = []
    for s in range(0, len(ds), bs):
        x = stack(ds, range(s, min(s + bs, len(ds)))).to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid = model(x)[0]
        out.append(evid["probs"][:, 1].float().cpu().numpy())
    return np.concatenate(out)


def ci(x, level):
    a = (1 - level) / 2
    return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mammo", required=True, choices=["cbis_calcs", "cbis_masses"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--us", default="busi_grouped")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--n_boot", type=int, default=5000)
    args = ap.parse_args()

    exp = f"{args.mammo}+{args.us}"
    run_dir = Path(f"checkpoints/p1r_fusion_v2_s{args.seed}") / exp
    out_dir = Path("results/d4") / f"{args.mammo}_s{args.seed}_K{args.K}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    train_res = json.load(open(run_dir / "test_results.json"))
    targs = train_res["args"]

    model = FusionModelV2(pretrained=False, modality_dropout_p=targs["modality_dropout_p"],
                          conflict_k0=targs["conflict_k0"], conflict_temp=targs["conflict_temp"],
                          learn_reliability=not targs.get("no_reliability", False),
                          conflict_aware=not targs.get("no_conflict", False),
                          no_xattn=targs.get("no_xattn", False)).to(device)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device,
                                     weights_only=False)["model_state_dict"])
    model.eval()

    ds_m = build_dataset(args.mammo, "test")
    ds_u = build_dataset(args.us, "test")
    y = ds_m.labels.astype(int)
    labels_u = ds_u.labels.astype(int)
    bs = targs["batch_size"]

    # Pairing maps
    aligned = PseudoPairDataset(args.mammo, args.us, "test", seed=targs["seed"], pair_mode="aligned")
    u_L = np.array([p[1] for p in aligned.pairs])
    assert np.array_equal(np.array([p[2] for p in aligned.pairs]), y)
    u_R = [np.random.RandomState(1000 + k).choice(len(ds_u), len(y)) for k in range(1, args.K + 1)]
    rs = np.random.RandomState(999)
    pools = {c: np.where(labels_u == c)[0] for c in (0, 1)}
    u_C = np.array([rs.choice(pools[1 - c]) for c in y])

    # Predictions
    p = {"L": fusion_probs(model, ds_m, ds_u, u_L, device, bs)}
    for k, u in enumerate(u_R, 1):
        p[f"R{k}"] = fusion_probs(model, ds_m, ds_u, u, device, bs)
    p["C"] = fusion_probs(model, ds_m, ds_u, u_C, device, bs)
    p["Z"] = fusion_probs(model, ds_m, ds_u, None, device, bs, mode="zero")
    p["N"] = fusion_probs(model, ds_m, ds_u, None, device, bs, mode="absent")
    p["B_L"] = fusion_probs(model, ds_m, ds_u, u_L, device, bs, bypass=True)
    p["B_R1"] = fusion_probs(model, ds_m, ds_u, u_R[0], device, bs, bypass=True)
    p["both_L"] = fusion_probs(model, ds_m, ds_u, u_L, device, bs, regime="both")

    uni = UnimodalModel(pretrained=False, dropout=0.2).to(device)
    uni.load_state_dict(torch.load(f"checkpoints/unimodal_s{args.seed}/{args.mammo}/best_model.pt",
                                   map_location=device, weights_only=False)["model_state_dict"])
    uni.eval()
    p["M"] = unimodal_probs(uni, ds_m, device)

    # Provenance and structural checks
    reported_mammo = train_res["regimes"]["mammo"]["auroc"]
    saved_uni = np.load(f"checkpoints/unimodal_s{args.seed}/{args.mammo}/test_predictions.npz")
    checks = {
        "A_L_reproduces_training_report": abs(roc_auc_score(y, p["L"]) - reported_mammo) <= TOL,
        "A_L_minus_reported": roc_auc_score(y, p["L"]) - reported_mammo,
        "unimodal_labels_match_saved": bool(np.array_equal(saved_uni["y_true"], y)),
        "unimodal_max_abs_diff_vs_saved": float(np.abs(saved_uni["y_score"] - p["M"]).max()),
        "max_abs_dp_L_vs_R1": float(np.abs(p["L"] - p["R1"]).max()),
        "max_abs_dp_N_vs_B_L": float(np.abs(p["N"] - p["B_L"]).max()),
        "max_abs_dp_B_L_vs_B_R1": float(np.abs(p["B_L"] - p["B_R1"]).max()),
    }
    checks["unimodal_reproduces_saved"] = checks["unimodal_max_abs_diff_vs_saved"] <= TOL
    # Informational (not a protocol rule): bfloat16 scores can differ between software environments
    # (Paper1/D4_DEVIATIONS.md, deviation 1), so also report whether the saved and recomputed AUROCs agree.
    saved_uni_auroc = json.load(open(f"checkpoints/unimodal_s{args.seed}/{args.mammo}/test_results.json"))["auroc"]
    checks["unimodal_auroc_minus_saved"] = roc_auc_score(y, p["M"]) - saved_uni_auroc
    checks["unimodal_score_corr_vs_saved"] = float(np.corrcoef(saved_uni["y_score"], p["M"])[0, 1])
    checks["inference_dependence_on_us"] = checks["max_abs_dp_L_vs_R1"] > TOL
    checks["disconnected_paths_invariant"] = (checks["max_abs_dp_N_vs_B_L"] <= TOL
                                              and checks["max_abs_dp_B_L_vs_B_R1"] <= TOL)

    # Point estimates
    auc = {c: roc_auc_score(y, s) for c, s in p.items()}
    r_aucs = np.array([auc[f"R{k}"] for k in range(1, args.K + 1)])
    A_L, A_R, A_M = auc["L"], r_aucs.mean(), auc["M"]
    mc_se = float(r_aucs.std(ddof=1) / np.sqrt(args.K))

    # Patient-cluster bootstrap
    pid = ds_m.df["patient_id"].values
    patients = np.unique(pid)
    rows_of = {q: np.where(pid == q)[0] for q in patients}
    rng = np.random.default_rng(20261007)
    D, AR_minus_AM, AL_b, AR_b, AM_b, skipped = [], [], [], [], [], 0
    while len(D) < args.n_boot:
        idx = np.concatenate([rows_of[q] for q in rng.choice(patients, len(patients))])
        if len(np.unique(y[idx])) < 2:
            skipped += 1
            continue
        al = roc_auc_score(y[idx], p["L"][idx])
        ar = np.mean([roc_auc_score(y[idx], p[f"R{k}"][idx]) for k in range(1, args.K + 1)])
        am = roc_auc_score(y[idx], p["M"][idx])
        AL_b.append(al); AR_b.append(ar); AM_b.append(am)
        D.append(al - ar); AR_minus_AM.append(ar - am)
    D, AR_minus_AM = np.array(D), np.array(AR_minus_AM)

    d95, d90, g90 = ci(D, 0.95), ci(D, 0.90), ci(AR_minus_AM, 0.90)
    verdict = {
        "inference_time_dependence": checks["inference_dependence_on_us"] and checks["disconnected_paths_invariant"],
        "inflation_CI95_above_0": d95[0] > 0,
        "material_inflation_lower95_above_margin": d95[0] > MARGIN,
        "no_material_inflation_CI90_within_margin": -MARGIN < d90[0] and d90[1] < MARGIN,
        "return_to_standalone_CI90_within_margin": -MARGIN < g90[0] and g90[1] < MARGIN,
    }
    verdict["inconclusive"] = not (verdict["inflation_CI95_above_0"] or verdict["no_material_inflation_CI90_within_margin"])

    summary = {
        "experiment": exp, "seed": args.seed, "n_images": int(len(y)), "n_patients": int(len(patients)),
        "n_malignant": int(y.sum()), "us_bank": int(len(ds_u)), "K": args.K,
        "A_L": A_L, "A_R": float(A_R), "A_R_per_k": r_aucs.tolist(), "A_R_mc_se": mc_se,
        "A_R_mc_se_within_limit": mc_se <= MC_LIMIT, "A_M": A_M, "D": float(A_L - A_R),
        "D_CI95": d95, "D_CI90": d90, "A_R_minus_A_M": float(A_R - A_M), "A_R_minus_A_M_CI90": g90,
        "A_L_CI95": ci(np.array(AL_b), 0.95), "A_R_CI95": ci(np.array(AR_b), 0.95),
        "A_M_CI95": ci(np.array(AM_b), 0.95),
        "auroc_other_conditions": {c: auc[c] for c in ("C", "Z", "N", "B_L", "B_R1", "both_L")},
        "bootstrap": {"replicates": args.n_boot, "single_class_skipped": skipped, "rng": 20261007},
        "checks": checks, "verdict": verdict,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=_py)

    # Long-format predictions with pairing maps
    files_m = ds_m.df["output_path"].map(lambda s: Path(s).name).values
    files_u = ds_u.df["filename"].values
    maps = {"L": u_L, "C": u_C, "B_L": u_L, "B_R1": u_R[0], "both_L": u_L,
            **{f"R{k}": u for k, u in enumerate(u_R, 1)}}
    rows = []
    for c, s in p.items():
        u = maps.get(c)
        for i in range(len(y)):
            rows.append((i, pid[i], files_m[i], y[i], c, files_u[u[i]] if u is not None else "", s[i]))
    pd.DataFrame(rows, columns=["case", "patient_id", "mammo_file", "label", "condition", "us_file",
                                "p_malignant"]).to_csv(out_dir / "predictions.csv", index=False)
    print(json.dumps({k: summary[k] for k in ("A_L", "A_R", "A_M", "D", "D_CI95", "D_CI90",
                                               "A_R_minus_A_M_CI90", "checks", "verdict")}, indent=2, default=_py))


if __name__ == "__main__":
    main()
