"""
Train the gated spatial cross-attention model (spatial cross-attention + evidential reliability gating).

This release copy omits code outside the study. CHANGES_FROM_RESEARCH_CODE.md lists the removals and edits.
No reported model was trained with this copy.

Needs the processed images and split files. Writes best_model.pt, test_results.json, test_predictions.npz and figures to
<save_dir>/<experiment>/.

Illustrative examples (CORRECTED_RUNS_COMMANDS.csv has the six exact commands of the reported runs):
    python train_fusion.py --mammo_dataset cbis_masses --pairing ccmlo --num_workers 0
    python train_fusion.py --mammo_dataset cbis_calcs --pairing ccmlo --num_workers 0
Without --pairing ccmlo, the script uses its default, "pseudo": mammograms paired with ultrasound images.

With --pairing ccmlo, the first input is the CC view and the second input is the MLO view. The output keys,
messages and plots keep the names of the study's script: there, "mammo" and "_m" stand for the CC view, and
"US", "us" and "_u" stand for the MLO view. No ultrasound image is used in these runs.
"""
import sys, json, time, math, random, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.pseudo_pair_loader import build_pseudo_pair_loaders
from src.models.fusion_model import FusionModel
from src.losses.evidential_loss import composite_loss
from src.evaluation.metrics import (auroc_with_ci, operating_point_metrics,
                                     expected_calibration_error)


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer(model, lr_backbone=5e-5, lr_head=2e-4, weight_decay=1e-4):
    backbone_params, other_params = [], []
    for name, param in model.named_parameters():
        if "encoder" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    return torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": other_params, "lr": lr_head},
    ], weight_decay=weight_decay)


def build_scheduler(optimizer, num_epochs, warmup_epochs=3):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, optimizer, scaler, device, epoch,
                    grad_clip=1.0, beta_m=0.3, beta_u=0.3, gamma=0.5, t_anneal=10):
    model.train()
    total_loss, n = 0.0, 0
    loss_accum = {"evid_f": 0, "evid_m": 0, "evid_u": 0, "bce_f": 0}

    for img_m, img_u, labels in loader:
        img_m, img_u = img_m.to(device), img_u.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f, evid_m, evid_u, extras = model(img_m, img_u)
            loss, ld = composite_loss(evid_f, evid_m, evid_u, labels, epoch,
                                       beta_m=beta_m, beta_u=beta_u,
                                       gamma=gamma, t_anneal=t_anneal)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        for k in loss_accum:
            loss_accum[k] += ld.get(k, 0)
        n += 1

    avg = {k: v / max(n, 1) for k, v in loss_accum.items()}
    avg["total"] = total_loss / max(n, 1)
    return avg


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_labels, all_probs_f, all_vac_f = [], [], []
    all_probs_m, all_probs_u, all_vac_m, all_vac_u = [], [], [], []
    all_gate_m, all_gate_u = [], []

    for img_m, img_u, labels in loader:
        img_m, img_u = img_m.to(device), img_u.to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f, evid_m, evid_u, extras = model(img_m, img_u)

        all_labels.append(labels.numpy())
        all_probs_f.append(evid_f["probs"][:, 1].float().cpu().numpy())
        all_vac_f.append(evid_f["vacuity"].float().cpu().numpy())
        all_probs_m.append(evid_m["probs"][:, 1].float().cpu().numpy())
        all_probs_u.append(evid_u["probs"][:, 1].float().cpu().numpy())
        all_vac_m.append(evid_m["vacuity"].float().cpu().numpy())
        all_vac_u.append(evid_u["vacuity"].float().cpu().numpy())
        all_gate_m.append(extras["gate_m"].float().cpu().numpy())
        all_gate_u.append(extras["gate_u"].float().cpu().numpy())

    return {
        "y_true": np.concatenate(all_labels),
        "probs_f": np.concatenate(all_probs_f),
        "vac_f": np.concatenate(all_vac_f),
        "probs_m": np.concatenate(all_probs_m),
        "probs_u": np.concatenate(all_probs_u),
        "vac_m": np.concatenate(all_vac_m),
        "vac_u": np.concatenate(all_vac_u),
        "gate_m": np.concatenate(all_gate_m),
        "gate_u": np.concatenate(all_gate_u),
    }


@torch.no_grad()
def evaluate_epoch(model, loader, device, epoch, beta_m=0.3, beta_u=0.3,
                    gamma=0.5, t_anneal=10):
    model.eval()
    total_loss, n = 0.0, 0
    all_labels, all_probs = [], []

    for img_m, img_u, labels in loader:
        img_m, img_u = img_m.to(device), img_u.to(device)
        labels_d = labels.to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f, evid_m, evid_u, _ = model(img_m, img_u)
            loss, _ = composite_loss(evid_f, evid_m, evid_u, labels_d, epoch,
                                      beta_m=beta_m, beta_u=beta_u,
                                      gamma=gamma, t_anneal=t_anneal)
        all_labels.append(labels.numpy())
        all_probs.append(evid_f["probs"][:, 1].float().cpu().numpy())
        total_loss += loss.item()
        n += 1

    y_true = np.concatenate(all_labels)
    y_score = np.concatenate(all_probs)
    auc, _, _ = auroc_with_ci(y_true, y_score)
    ece = expected_calibration_error(y_true, y_score)
    ops = operating_point_metrics(y_true, y_score)

    return {"loss": total_loss / max(n, 1), "auroc": auc, "ece": ece, **ops}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mammo_dataset", required=True, choices=["cbis_masses", "cbis_calcs"])
    parser.add_argument("--us_dataset", default="busi")
    parser.add_argument("--pairing", default="pseudo", choices=["pseudo", "ccmlo"],
                        help="pseudo: mammogram + ultrasound, label-matched unless --random_us; ccmlo: paired mammography views, with lesion correspondence assumed on multi-lesion sides.")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr_backbone", type=float, default=5e-5)
    parser.add_argument("--lr_head", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--beta_m", type=float, default=0.3)
    parser.add_argument("--beta_u", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--t_anneal", type=int, default=10)
    parser.add_argument("--gate_tau", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_dir", default="checkpoints/fusion")
    parser.add_argument("--random_us", action="store_true",
                        help="label-independent pairing: draw the ultrasound partner without regard to the label.")
    parser.add_argument("--discard_weights", action="store_true",
                        help="delete best_model.pt after predictions are saved, to save disk space.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    if args.pairing == "ccmlo":
        exp_name = f"{args.mammo_dataset}_ccmlo"
        from src.data.ccmlo_loader import build_ccmlo_loaders
        print(f"\nLoading paired CC/MLO views: {exp_name}...")
        loaders, datasets = build_ccmlo_loaders(
            args.mammo_dataset, batch_size=args.batch_size,
            num_workers=args.num_workers, data_root=args.data_root,
        )
    else:
        exp_name = f"{args.mammo_dataset}+{args.us_dataset}"
        print(f"\nLoading pseudo-pairs: {exp_name}...")
        loaders, datasets = build_pseudo_pair_loaders(
            args.mammo_dataset, args.us_dataset,
            batch_size=args.batch_size, num_workers=args.num_workers,
            data_root=args.data_root, seed=args.seed,
            pair_mode="random" if args.random_us else "aligned",
        )

    print("\nBuilding fusion model...")
    model = FusionModel(pretrained=True, gate_tau=args.gate_tau).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters: {n_params:.1f}M ({n_trainable:.1f}M trainable)")

    optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = GradScaler("cuda")

    save_dir = Path(args.save_dir) / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)

    best_auroc = 0.0
    patience_ctr = 0
    history = []

    print(f"\nTraining for up to {args.epochs} epochs (patience={args.patience})...\n")
    header = f"{'Ep':>3} | {'TrLoss':>7} | {'VLoss':>7} | {'VAUROC':>7} | {'VECE':>6} | {'Best':>4} | {'LR':>9} | {'Time':>5}"
    print(header)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Reshuffle pseudo-pairs each epoch (CC/MLO pairs are fixed)
        if epoch > 1 and hasattr(datasets["train"], "reshuffle_pairs"):
            datasets["train"].reshuffle_pairs()

        train_ld = train_one_epoch(model, loaders["train"], optimizer, scaler, device,
                                    epoch, beta_m=args.beta_m, beta_u=args.beta_u,
                                    gamma=args.gamma, t_anneal=args.t_anneal)
        val_m = evaluate_epoch(model, loaders["val"], device, epoch,
                                beta_m=args.beta_m, beta_u=args.beta_u,
                                gamma=args.gamma, t_anneal=args.t_anneal)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        is_best = val_m["auroc"] > best_auroc

        if is_best:
            best_auroc = val_m["auroc"]
            patience_ctr = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                         "best_auroc": best_auroc, "args": vars(args)},
                        save_dir / "best_model.pt")
        else:
            patience_ctr += 1

        dt = time.time() - t0
        print(f"{epoch:3d} | {train_ld['total']:7.4f} | {val_m['loss']:7.4f} | "
              f"{val_m['auroc']:7.4f} | {val_m['ece']:6.4f} | "
              f"{'*' if is_best else '':>4} | {lr:9.2e} | {dt:5.1f}s")

        history.append({"epoch": epoch, "train_loss": train_ld["total"],
                        "val_loss": val_m["loss"], "val_auroc": val_m["auroc"],
                        "val_ece": val_m["ece"], "lr": lr,
                        "train_evid_f": train_ld["evid_f"],
                        "train_evid_m": train_ld["evid_m"],
                        "train_evid_u": train_ld["evid_u"],
                        "train_bce_f": train_ld["bce_f"]})

        if patience_ctr >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"Testing best model (val AUROC = {best_auroc:.4f})...")

    ckpt = torch.load(save_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    val_m = evaluate_epoch(model, loaders["val"], device, epoch=0)
    threshold = val_m["threshold"]
    print(f"Youden threshold (from val): {threshold:.4f}")

    preds = collect_predictions(model, loaders["test"], device)
    y_true, y_score = preds["y_true"], preds["probs_f"]

    auc, ci_lo, ci_hi = auroc_with_ci(y_true, y_score)
    ops = operating_point_metrics(y_true, y_score, threshold)
    ece = expected_calibration_error(y_true, y_score)

    from scipy.stats import spearmanr
    rho, pval = spearmanr(preds["vac_f"], np.abs(y_score - y_true))

    # AUROC of the two branches inside the fusion model, not of standalone models. Both follow the cross-attention.
    auc_m, _, _ = auroc_with_ci(y_true, preds["probs_m"])
    auc_u, _, _ = auroc_with_ci(y_true, preds["probs_u"])

    print(f"  Test Results: {exp_name} (FUSION)")
    print(f"  Fused AUROC:    {auc:.4f}  [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Mammo AUROC:    {auc_m:.4f}  (within fusion)")
    print(f"  US AUROC:       {auc_u:.4f}  (within fusion)")
    print(f"  Accuracy:       {ops['accuracy']:.4f}")
    print(f"  Sensitivity:    {ops['sensitivity']:.4f}")
    print(f"  Specificity:    {ops['specificity']:.4f}")
    print(f"  F1:             {ops['f1']:.4f}")
    print(f"  ECE:            {ece:.4f}")
    print(f"  Mean vacuity:   {preds['vac_f'].mean():.4f}")
    print(f"  Unc-Err rho:    {rho:.4f}")
    print(f"  Mean gate(m):   {preds['gate_m'].mean():.4f}")
    print(f"  Mean gate(u):   {preds['gate_u'].mean():.4f}")

    results = {
        "experiment": exp_name, "type": "fusion",
        "auroc_fused": float(auc), "auroc_ci": [float(ci_lo), float(ci_hi)],
        "auroc_mammo_branch": float(auc_m), "auroc_us_branch": float(auc_u),
        "accuracy": ops["accuracy"], "sensitivity": ops["sensitivity"],
        "specificity": ops["specificity"], "precision": ops["precision"],
        "f1": ops["f1"], "ece": float(ece),
        "mean_vacuity_f": float(preds["vac_f"].mean()),
        "mean_vacuity_m": float(preds["vac_m"].mean()),
        "mean_vacuity_u": float(preds["vac_u"].mean()),
        "mean_gate_m": float(preds["gate_m"].mean()),
        "mean_gate_u": float(preds["gate_u"].mean()),
        "unc_err_spearman": float(rho),
        "threshold": float(threshold), "best_val_auroc": float(best_auroc),
        "total_epochs": epoch, "args": vars(args), "history": history,
    }

    with open(save_dir / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)

    np.savez(save_dir / "test_predictions.npz", **preds)

    print("\nGenerating plots...")
    from src.analysis.visualize_training import generate_all_plots
    generate_all_plots(save_dir, y_true=y_true, y_score=y_score, vacuity=preds["vac_f"])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = save_dir / "figures"
        fig_dir.mkdir(exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].hist(preds["gate_m"], bins=30, alpha=0.7, color="steelblue", label="Mammo gate")
        axes[0].hist(preds["gate_u"], bins=30, alpha=0.7, color="coral", label="US gate")
        axes[0].set_xlabel("Gate Weight")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Gate Weight Distribution")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Gate weights by correctness
        y_pred = (y_score >= threshold).astype(int)
        correct = (y_pred == y_true)
        axes[1].scatter(preds["gate_m"][correct], preds["gate_u"][correct],
                        alpha=0.5, c="green", label=f"Correct (n={correct.sum()})", s=20)
        axes[1].scatter(preds["gate_m"][~correct], preds["gate_u"][~correct],
                        alpha=0.7, c="red", label=f"Incorrect (n={(~correct).sum()})", s=30)
        axes[1].set_xlabel("Mammo Gate Weight")
        axes[1].set_ylabel("US Gate Weight")
        axes[1].set_title("Gate Weights: Correct vs Incorrect")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].plot([0, 1], [1, 0], "k--", alpha=0.3)

        plt.tight_layout()
        plt.savefig(fig_dir / "gate_analysis.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fig_dir / 'gate_analysis.png'}")
    except Exception as e:
        print(f"  Gate plot error: {e}")

    if args.discard_weights:
        (save_dir / "best_model.pt").unlink(missing_ok=True)
        print("  Deleted best_model.pt; predictions and results kept.")

    print(f"\nAll outputs in: {save_dir}/")


if __name__ == "__main__":
    main()
