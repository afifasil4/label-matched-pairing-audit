"""
Train a two-input comparison model or an ablation, or evaluate late averaging.

--model: concat (concatenation), global_xattn (global cross-attention), trusted_mv (trusted multi-view), late_fusion
(late averaging of two standalone models, no training), and four ablations of the gated spatial cross-attention model.
--pairing: pseudo pairs each mammogram with an ultrasound image, label-matched ("aligned") by default or
label-independent ("random") with --random_us; ccmlo uses paired CC and MLO views. With ccmlo, "_m" in the output stands
for the CC view and "_u" for the MLO view.

Needs the processed images and split files; late_fusion also needs the checkpoints of train_unimodal.py. Writes
test_predictions.npz and test_results.json (after a training also best_model.pt and figures) to
<save_dir>/<model>_<experiment>/. An interrupted training continues from last.pt (src/training/resume.py).
REPRODUCIBILITY.md, section 3, has the commands of the study.

Usage:
    # Baselines
    python train_baselines.py --model concat --mammo_dataset cbis_masses --num_workers 0 --batch_size 4
    python train_baselines.py --model global_xattn --mammo_dataset cbis_masses --num_workers 0 --batch_size 4
    python train_baselines.py --model trusted_mv --mammo_dataset cbis_masses --num_workers 0 --batch_size 4
    python train_baselines.py --model late_fusion --mammo_dataset cbis_masses --num_workers 0

    # Ablations
    python train_baselines.py --model ablation_learned_gate --mammo_dataset cbis_masses --num_workers 0 --batch_size 4
    python train_baselines.py --model ablation_non_evidential --mammo_dataset cbis_masses --num_workers 0 --batch_size 4
    python train_baselines.py --model ablation_unidir --mammo_dataset cbis_masses --num_workers 0 --batch_size 4
    python train_baselines.py --model ablation_reduced --mammo_dataset cbis_masses --num_workers 0 --batch_size 4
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
from src.models.baselines.ablations import build_model
from src.losses.evidential_loss import composite_loss
from src.losses.bce_loss import bce_only_composite_loss
from src.evaluation.metrics import (auroc_with_ci, operating_point_metrics,
                                     expected_calibration_error)
from src.training.resume import (atomic_write_text, commit_best, finish, save_best_pending, save_last,
                                 try_resume)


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
        if not param.requires_grad:
            continue
        if "encoder" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})
    groups.append({"params": other_params, "lr": lr_head})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def build_scheduler(optimizer, num_epochs, warmup_epochs=3):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


def get_loss_fn(model_name):
    """Return the appropriate loss function for each model type."""
    if model_name == "ablation_non_evidential":
        return bce_only_composite_loss
    return composite_loss


def train_one_epoch(model, loader, optimizer, scaler, device, epoch,
                    loss_fn, grad_clip=1.0, class_weights=None):
    model.train()
    total_loss, n = 0.0, 0

    for img_m, img_u, labels in loader:
        img_m, img_u = img_m.to(device), img_u.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f, evid_m, evid_u, extras = model(img_m, img_u)
            loss, ld = loss_fn(evid_f, evid_m, evid_u, labels, epoch,
                               class_weights=class_weights)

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
    all_labels, all_probs_f, all_vac_f = [], [], []
    all_gate_m, all_gate_u = [], []

    for img_m, img_u, labels in loader:
        img_m, img_u = img_m.to(device), img_u.to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f, evid_m, evid_u, extras = model(img_m, img_u)

        all_labels.append(labels.numpy())
        all_probs_f.append(evid_f["probs"][:, 1].float().cpu().numpy())
        all_vac_f.append(evid_f["vacuity"].float().cpu().numpy())
        all_gate_m.append(extras["gate_m"].float().cpu().numpy())
        all_gate_u.append(extras["gate_u"].float().cpu().numpy())

    return {
        "y_true": np.concatenate(all_labels),
        "probs_f": np.concatenate(all_probs_f),
        "vac_f": np.concatenate(all_vac_f),
        "gate_m": np.concatenate(all_gate_m),
        "gate_u": np.concatenate(all_gate_u),
    }


@torch.no_grad()
def evaluate_epoch(model, loader, device, epoch, loss_fn, class_weights=None):
    model.eval()
    total_loss, n = 0.0, 0
    all_labels, all_probs = [], []

    for img_m, img_u, labels in loader:
        img_m, img_u = img_m.to(device), img_u.to(device)
        labels_d = labels.to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f, evid_m, evid_u, _ = model(img_m, img_u)
            loss, _ = loss_fn(evid_f, evid_m, evid_u, labels_d, epoch,
                              class_weights=class_weights)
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


def run_late_fusion(args):
    """Late averaging: the mean of the scores of two standalone models. Nothing is trained. The operating point is chosen on
    the test scores, so the paper uses only the AUROC."""
    from src.models.baselines.late_fusion import LateFusionBaseline
    from src.data.pseudo_pair_loader import build_pseudo_pair_loaders

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mammo_name = args.mammo_dataset
    uni_dir = Path(args.unimodal_dir)
    mammo_ckpt = uni_dir / mammo_name / "best_model.pt"
    # ccmlo: same mammography model scores both CC and MLO views (multi-view averaging).
    us_dir = Path(args.us_unimodal_dir) if args.us_unimodal_dir else uni_dir
    us_ckpt = mammo_ckpt if args.pairing == "ccmlo" else us_dir / args.us_dataset / "best_model.pt"

    if not mammo_ckpt.exists() or not us_ckpt.exists():
        print(f"ERROR: Need pretrained unimodal checkpoints.")
        print(f"  Mammo: {mammo_ckpt} {'FOUND' if mammo_ckpt.exists() else 'MISSING'}")
        print(f"  US:    {us_ckpt} {'FOUND' if us_ckpt.exists() else 'MISSING'}")
        return

    print(f"Loading pretrained unimodal models...")
    fusion = LateFusionBaseline(str(mammo_ckpt), str(us_ckpt), device)

    if args.pairing == "ccmlo":
        from src.data.ccmlo_loader import build_ccmlo_loaders
        exp_name = f"{mammo_name}_ccmlo"
        print(f"Loading paired CC/MLO test data...")
        loaders, _ = build_ccmlo_loaders(
            mammo_name, batch_size=args.batch_size,
            num_workers=args.num_workers, data_root=args.data_root)
    else:
        exp_name = f"{mammo_name}+{args.us_dataset}"
        print(f"Loading pseudo-pair test data...")
        loaders, _ = build_pseudo_pair_loaders(
            mammo_name, args.us_dataset, batch_size=args.batch_size,
            num_workers=args.num_workers, data_root=args.data_root, seed=args.seed,
            pair_mode="random" if getattr(args, "random_us", False) else "aligned")

    print(f"Evaluating late fusion on test set...")
    preds = fusion.predict(loaders["test"])

    y_true, y_score = preds["y_true"], preds["probs_f"]
    auc, ci_lo, ci_hi = auroc_with_ci(y_true, y_score)
    ops = operating_point_metrics(y_true, y_score)
    ece = expected_calibration_error(y_true, y_score)

    from scipy.stats import spearmanr
    rho, pval = spearmanr(preds["vac_f"], np.abs(y_score - y_true))

    save_dir = Path(args.save_dir) / f"late_fusion_{exp_name}"
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  Test Results: Late Fusion ({exp_name})")
    print(f"  AUROC:     {auc:.4f}  [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Accuracy:  {ops['accuracy']:.4f}")
    print(f"  F1:        {ops['f1']:.4f}")
    print(f"  ECE:       {ece:.4f}")
    print(f"  Unc-Err:   {rho:.4f}")

    results = {
        "model": "late_fusion", "experiment": exp_name,
        "auroc_fused": float(auc), "auroc_ci": [float(ci_lo), float(ci_hi)],
        "accuracy": ops["accuracy"], "sensitivity": ops["sensitivity"],
        "specificity": ops["specificity"], "precision": ops["precision"],
        "f1": ops["f1"], "ece": float(ece),
        "unc_err_spearman": float(rho),
        "mammo_ckpt": str(mammo_ckpt), "us_ckpt": str(us_ckpt), "args": vars(args),
    }

    np.savez(save_dir / "test_predictions.npz",
             y_true=y_true, probs_f=y_score, vac_f=preds["vac_f"])
    # Completion marker last, written atomically: its presence means that the run finished.
    atomic_write_text(save_dir / "test_results.json", json.dumps(results, indent=2))
    print(f"  Saved: {save_dir / 'test_results.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=["concat", "global_xattn", "trusted_mv", "late_fusion",
                                 "ablation_learned_gate", "ablation_non_evidential",
                                 "ablation_unidir", "ablation_reduced"])
    parser.add_argument("--mammo_dataset", required=True, choices=["cbis_masses", "cbis_calcs"])
    parser.add_argument("--us_dataset", default="busi")
    parser.add_argument("--pairing", default="pseudo", choices=["pseudo", "ccmlo"],
                        help="pseudo: mammogram + ultrasound, label-matched unless --random_us; ccmlo: paired mammography views, with lesion correspondence assumed on multi-lesion sides.")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr_backbone", type=float, default=5e-5)
    parser.add_argument("--lr_head", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_dir", default="checkpoints/baselines")
    parser.add_argument("--unimodal_dir", default="checkpoints/unimodal",
                        help="Dir holding {dataset}/best_model.pt for late fusion (seed-specific).")
    parser.add_argument("--us_unimodal_dir", default=None,
                        help="Dir holding {us_dataset}/best_model.pt for late fusion; defaults to --unimodal_dir.")
    parser.add_argument("--discard_weights", action="store_true",
                        help="Delete best_model.pt after test predictions are saved, to save disk space.")
    parser.add_argument("--random_us", action="store_true",
                        help="label-independent pairing: draw the ultrasound partner without regard to the label.")
    args = parser.parse_args()

    set_seed(args.seed)

    if args.model == "late_fusion":
        run_late_fusion(args)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    if args.pairing == "ccmlo":
        from src.data.ccmlo_loader import build_ccmlo_loaders
        exp_name = f"{args.mammo_dataset}_ccmlo"
        print(f"\nLoading paired CC/MLO views: {exp_name}...")
        loaders, datasets = build_ccmlo_loaders(
            args.mammo_dataset, batch_size=args.batch_size,
            num_workers=args.num_workers, data_root=args.data_root)
    else:
        exp_name = f"{args.mammo_dataset}+{args.us_dataset}"
        print(f"\nLoading pseudo-pairs: {exp_name}...")
        loaders, datasets = build_pseudo_pair_loaders(
            args.mammo_dataset, args.us_dataset,
            batch_size=args.batch_size, num_workers=args.num_workers,
            data_root=args.data_root, seed=args.seed,
            pair_mode="random" if args.random_us else "aligned")

    # The class weights count all training images of the task, also with --pairing ccmlo; lesion pairs are not counted.
    from src.data.datasets import build_dataset
    train_ds = build_dataset(args.mammo_dataset, "train", args.data_root)
    class_weights = train_ds.get_class_weights().to(device)
    print(f"  Class weights: {class_weights.tolist()}")

    print(f"\nBuilding model: {args.model}...")
    model = build_model(args.model, pretrained=True).to(device)

    loss_fn = get_loss_fn(args.model)
    print(f"  Loss function: {loss_fn.__name__}")

    optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs)
    scaler = GradScaler("cuda")

    save_dir = Path(args.save_dir) / f"{args.model}_{exp_name}"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Fresh run: epoch 1, best 0.0, patience 0. After an interruption: continue from last.pt (src/training/resume.py).
    start_epoch, best_auroc, best_epoch, patience_ctr, history, resumes = try_resume(
        save_dir, args, model, optimizer, scheduler, scaler, device, datasets.get("train"))
    if best_auroc is None:
        best_auroc = 0.0

    print(f"\nTraining {args.model} for up to {args.epochs} epochs...\n")
    header = f"{'Ep':>3} | {'TrLoss':>7} | {'VLoss':>7} | {'VAUROC':>7} | {'VECE':>6} | {'Best':>4} | {'LR':>9} | {'Time':>5}"
    print(header)

    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        if patience_ctr >= args.patience:  # only after a resume of a run that had already stopped early
            epoch -= 1
            break
        t0 = time.time()

        if epoch > 1 and hasattr(datasets["train"], "reshuffle_pairs"):
            datasets["train"].reshuffle_pairs()

        train_loss = train_one_epoch(model, loaders["train"], optimizer, scaler,
                                      device, epoch, loss_fn, class_weights=class_weights)
        val_m = evaluate_epoch(model, loaders["val"], device, epoch, loss_fn,
                                class_weights=class_weights)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        is_best = val_m["auroc"] > best_auroc

        if is_best:
            best_auroc, best_epoch = val_m["auroc"], epoch
            patience_ctr = 0
            # Pending until last.pt for this epoch is committed (crash-consistent pair; see resume.py).
            save_best_pending(save_dir, {"epoch": epoch, "model_state_dict": model.state_dict(),
                                         "best_auroc": best_auroc, "model_name": args.model})
        else:
            patience_ctr += 1

        dt = time.time() - t0
        print(f"{epoch:3d} | {train_loss:7.4f} | {val_m['loss']:7.4f} | "
              f"{val_m['auroc']:7.4f} | {val_m['ece']:6.4f} | "
              f"{'*' if is_best else '':>4} | {lr:9.2e} | {dt:5.1f}s")

        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_m["loss"], "val_auroc": val_m["auroc"],
                        "val_ece": val_m["ece"], "lr": lr})
        save_last(save_dir, args, epoch, model, optimizer, scheduler, scaler, best_auroc, best_epoch,
                  patience_ctr, history, resumes, datasets.get("train"))
        if is_best:
            commit_best(save_dir)

        if patience_ctr >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"Testing {args.model} (val AUROC = {best_auroc:.4f})...")

    ckpt = torch.load(save_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    val_m = evaluate_epoch(model, loaders["val"], device, epoch=0, loss_fn=loss_fn)
    threshold = val_m["threshold"]

    preds = collect_predictions(model, loaders["test"], device)
    y_true, y_score = preds["y_true"], preds["probs_f"]

    auc, ci_lo, ci_hi = auroc_with_ci(y_true, y_score)
    ops = operating_point_metrics(y_true, y_score, threshold)
    ece = expected_calibration_error(y_true, y_score)

    from scipy.stats import spearmanr
    rho, pval = spearmanr(preds["vac_f"], np.abs(y_score - y_true))

    print(f"\n  Test Results: {args.model} ({exp_name})")
    print(f"  AUROC:      {auc:.4f}  [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Accuracy:   {ops['accuracy']:.4f}")
    print(f"  Sensitivity:{ops['sensitivity']:.4f}")
    print(f"  Specificity:{ops['specificity']:.4f}")
    print(f"  F1:         {ops['f1']:.4f}")
    print(f"  ECE:        {ece:.4f}")
    print(f"  Unc-Err:    {rho:.4f}")
    print(f"  Gate(m/u):  {preds['gate_m'].mean():.4f}/{preds['gate_u'].mean():.4f}")

    results = {
        "model": args.model, "experiment": exp_name,
        "auroc_fused": float(auc), "auroc_ci": [float(ci_lo), float(ci_hi)],
        "accuracy": ops["accuracy"], "sensitivity": ops["sensitivity"],
        "specificity": ops["specificity"], "precision": ops["precision"],
        "f1": ops["f1"], "ece": float(ece),
        "mean_vacuity": float(preds["vac_f"].mean()),
        "unc_err_spearman": float(rho),
        "mean_gate_m": float(preds["gate_m"].mean()),
        "mean_gate_u": float(preds["gate_u"].mean()),
        "threshold": float(threshold), "best_val_auroc": float(best_auroc), "best_epoch": best_epoch,
        "total_epochs": epoch, "args": vars(args), "history": history,
        "resumed_at_epochs": resumes,
    }

    np.savez(save_dir / "test_predictions.npz", **preds)

    # Completion marker after the predictions, written atomically: its presence means that the run finished.
    atomic_write_text(save_dir / "test_results.json", json.dumps(results, indent=2))
    finish(save_dir)

    # Plots are not part of completion (they read test_results.json); a plotting error does not affect results.
    try:
        from src.analysis.visualize_training import generate_all_plots
        generate_all_plots(save_dir, y_true=y_true, y_score=y_score, vacuity=preds["vac_f"])
    except Exception as e:
        print(f"  plotting skipped: {e}")

    if args.discard_weights:
        (save_dir / "best_model.pt").unlink(missing_ok=True)
        print("  Deleted best_model.pt; predictions and results kept.")

    print(f"\nAll outputs in: {save_dir}/")


if __name__ == "__main__":
    main()
