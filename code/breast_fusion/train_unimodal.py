"""
Train a standalone (unimodal) model on one dataset.

Phase A trains the projection and the head with a frozen encoder; phase B trains the whole network. Both use
class-balanced sampling and a class-weighted loss. The epoch with the highest validation AUROC of both phases is kept and tested.

Needs the processed images, the split file and norm_stats.txt of the dataset. Writes best_model.pt, test_predictions.npz,
test_results.json and figures to <save_dir>/<dataset>/. REPRODUCIBILITY.md, section 3, has the commands of the study.

Usage:
    python train_unimodal.py --dataset busi --num_workers 0
    python train_unimodal.py --dataset cbis_masses --num_workers 0
    python train_unimodal.py --dataset cbis_calcs --num_workers 0
"""

import sys, json, time, math, random, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.datasets import build_dataloaders
from src.models.unimodal_model import UnimodalModel
from src.losses.evidential_loss import unimodal_loss
from src.evaluation.metrics import (auroc_with_ci, operating_point_metrics,
                                     expected_calibration_error)


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer(model, lr_backbone=2e-5, lr_head=1e-3, weight_decay=1e-2):
    """AdamW with differential LR. Head gets much higher LR."""
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "encoder" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})
    groups.append({"params": head_params, "lr": lr_head})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def build_scheduler(optimizer, num_epochs, warmup_epochs=3):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, optimizer, scaler, device, epoch,
                    grad_clip=1.0, class_weights=None):
    model.train()
    total_loss, n = 0.0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_out, _ = model(imgs)
            loss, _ = unimodal_loss(evid_out, labels, epoch, class_weights=class_weights)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_labels, all_probs, all_vac = [], [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_out, _ = model(imgs)
        all_labels.append(labels.numpy())
        all_probs.append(evid_out["probs"][:, 1].float().cpu().numpy())
        all_vac.append(evid_out["vacuity"].float().cpu().numpy())
    return (np.concatenate(all_labels),
            np.concatenate(all_probs),
            np.concatenate(all_vac))


@torch.no_grad()
def evaluate_epoch(model, loader, device, epoch, class_weights=None):
    model.eval()
    total_loss, n = 0.0, 0
    all_labels, all_probs = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_out, _ = model(imgs)
            loss, _ = unimodal_loss(evid_out, labels, epoch, class_weights=class_weights)
        all_labels.append(labels.cpu().numpy())
        all_probs.append(evid_out["probs"][:, 1].float().cpu().numpy())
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
    parser.add_argument("--dataset", required=True, choices=["busi", "busi_grouped", "busbra", "cbis_masses", "cbis_calcs"])
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr_backbone", type=float, default=2e-5)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--freeze_epochs", type=int, default=5,
                        help="Freeze encoder for first N epochs (head-only warmup)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_dir", default="checkpoints/unimodal")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"\nLoading {args.dataset}...")
    loaders, class_weights = build_dataloaders(
        args.dataset, args.batch_size, args.num_workers, args.data_root,
        balanced_sampling=True,
    )
    class_weights = class_weights.to(device)
    print(f"  Class weights on device: {class_weights.tolist()}")

    print("\nBuilding model...")
    model = UnimodalModel(pretrained=True, dropout=0.2).to(device)
    total_p, train_p = model.count_params()
    print(f"  Total: {total_p:.1f}M, Trainable: {train_p:.1f}M")

    # Phase A: the encoder is frozen; the projection and the head are trained.
    model.freeze_encoder()
    optimizer = build_optimizer(model, lr_backbone=0, lr_head=args.lr_head,
                                weight_decay=args.weight_decay)
    scaler = GradScaler("cuda")

    save_dir = Path(args.save_dir) / args.dataset
    save_dir.mkdir(parents=True, exist_ok=True)

    best_auroc = 0.0
    patience_ctr = 0
    history = []

    print(f"\n=== Phase A: Head warmup ({args.freeze_epochs} epochs, encoder frozen) ===\n")
    header = f"{'Ep':>3} | {'TrLoss':>7} | {'VLoss':>7} | {'VAUROC':>7} | {'VECE':>6} | {'Best':>4} | {'LR':>9} | {'Time':>5}"
    print(header)

    epoch = 0
    for ep in range(1, args.freeze_epochs + 1):
        epoch = ep
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, scaler,
                                      device, epoch, class_weights=class_weights)
        val_m = evaluate_epoch(model, loaders["val"], device, epoch, class_weights=class_weights)
        is_best = val_m["auroc"] > best_auroc
        if is_best:
            best_auroc = val_m["auroc"]
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                         "best_auroc": best_auroc, "phase": "frozen"},
                        save_dir / "best_model.pt")
        dt = time.time() - t0
        lr = optimizer.param_groups[-1]["lr"]
        print(f"{epoch:3d} | {train_loss:7.4f} | {val_m['loss']:7.4f} | "
              f"{val_m['auroc']:7.4f} | {val_m['ece']:6.4f} | "
              f"{'*' if is_best else '':>4} | {lr:9.2e} | {dt:5.1f}s")
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_m["loss"], "val_auroc": val_m["auroc"],
                        "val_ece": val_m["ece"], "lr": lr})

    # Phase B: the encoder is unfrozen, the whole network is trained.
    print(f"\n=== Phase B: End-to-end fine-tuning ({args.epochs} epochs) ===\n")
    model.unfreeze_encoder()
    _, train_p = model.count_params()
    print(f"  Trainable: {train_p:.1f}M")

    optimizer = build_optimizer(model, lr_backbone=args.lr_backbone,
                                lr_head=args.lr_head * 0.1,  # reduce head LR for fine-tuning
                                weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)
    patience_ctr = 0

    print(header)

    for ep in range(1, args.epochs + 1):
        epoch = args.freeze_epochs + ep
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, scaler,
                                      device, epoch, class_weights=class_weights)
        val_m = evaluate_epoch(model, loaders["val"], device, epoch, class_weights=class_weights)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        is_best = val_m["auroc"] > best_auroc

        if is_best:
            best_auroc = val_m["auroc"]
            patience_ctr = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                         "best_auroc": best_auroc, "phase": "finetune",
                         "args": vars(args)},
                        save_dir / "best_model.pt")
        else:
            patience_ctr += 1

        dt = time.time() - t0
        print(f"{epoch:3d} | {train_loss:7.4f} | {val_m['loss']:7.4f} | "
              f"{val_m['auroc']:7.4f} | {val_m['ece']:6.4f} | "
              f"{'*' if is_best else '':>4} | {lr:9.2e} | {dt:5.1f}s")

        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_m["loss"], "val_auroc": val_m["auroc"],
                        "val_ece": val_m["ece"], "lr": lr})

        if patience_ctr >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"Testing best model (val AUROC = {best_auroc:.4f})...")

    ckpt = torch.load(save_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    val_m = evaluate_epoch(model, loaders["val"], device, epoch=0)
    threshold = val_m["threshold"]
    print(f"Youden threshold (from val): {threshold:.4f}")

    test_y, test_p, test_v = collect_predictions(model, loaders["test"], device)
    auc, ci_lo, ci_hi = auroc_with_ci(test_y, test_p)
    ops = operating_point_metrics(test_y, test_p, threshold)
    ece = expected_calibration_error(test_y, test_p)

    from scipy.stats import spearmanr
    rho, pval = spearmanr(test_v, np.abs(test_p - test_y))

    print(f"  Test Results: {args.dataset}")
    print(f"  AUROC:          {auc:.4f}  [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Accuracy:       {ops['accuracy']:.4f}")
    print(f"  Sensitivity:    {ops['sensitivity']:.4f}")
    print(f"  Specificity:    {ops['specificity']:.4f}")
    print(f"  Precision:      {ops['precision']:.4f}")
    print(f"  F1:             {ops['f1']:.4f}")
    print(f"  ECE:            {ece:.4f}")
    print(f"  Mean vacuity:   {test_v.mean():.4f}")
    print(f"  Unc-Err rho:    {rho:.4f} (p={pval:.4e})")

    results = {
        "dataset": args.dataset,
        "auroc": float(auc), "auroc_ci": [float(ci_lo), float(ci_hi)],
        "accuracy": ops["accuracy"], "sensitivity": ops["sensitivity"],
        "specificity": ops["specificity"], "precision": ops["precision"],
        "f1": ops["f1"], "ece": float(ece),
        "mean_vacuity": float(test_v.mean()),
        "unc_err_spearman": float(rho), "unc_err_pval": float(pval),
        "threshold": float(threshold), "best_val_auroc": float(best_auroc),
        "total_epochs": epoch, "args": vars(args), "history": history,
    }

    # Predictions first, carrying per-row identity keys (test loader is unshuffled: dataset row order), so readers
    # join scores by key, not by position. Completion marker (test_results.json) last and atomic.
    # Fixed-width string arrays only (no pickle); readers validate with src.data.prediction_io.load_keyed_predictions.
    from src.data.prediction_io import export_test_predictions
    export_test_predictions(save_dir / "test_predictions.npz", loaders["test"].dataset.df, test_y, test_p, test_v)
    from src.training.resume import atomic_write_text
    atomic_write_text(save_dir / "test_results.json", json.dumps(results, indent=2))

    print("\nGenerating plots...")
    try:  # plots are not part of completion
        from src.analysis.visualize_training import generate_all_plots
        generate_all_plots(save_dir, y_true=test_y, y_score=test_p, vacuity=test_v)
    except Exception as e:
        print(f"  plotting skipped: {e}")

    print(f"\nAll outputs in: {save_dir}/")


if __name__ == "__main__":
    main()
