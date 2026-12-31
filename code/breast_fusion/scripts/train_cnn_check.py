"""
Train one run of the MobileNetV3 check (Paper1/CNN_CHECK_PROTOCOL.md): MobileNetV3-Large concatenation, softmax
cross-entropy, with label-matched (aligned) or label-independent (random) pairs.

Settings follow the protocol (and the Swin baselines): AdamW 5e-5 / 2e-4, weight decay 1e-4, 3 warm-up epochs
then cosine, up to 40 epochs, batch 8, bfloat16 autocast, early stopping on validation AUROC (patience 12) under
the run's own validation pairing rule, class-weighted cross-entropy (weights from the mammography training set).
The seed is set directly before the model is built, so the aligned and the random run of a task and seed are expected
to start from the same weights in the same environment. The script does not save or compare these weights.
Writes best_model.pt, test_predictions.npz and test_results.json to
checkpoints/p1r_cnn_<rule>_s<seed>/mnv3_concat_ce_<mammo>+<us>/.

Usage (from breast_fusion/):
    python scripts/train_cnn_check.py --mammo cbis_calcs --seed 2026 --rule aligned
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.datasets import build_dataset  # noqa: E402
from src.data.pseudo_pair_loader import build_pseudo_pair_loaders  # noqa: E402
from src.models.baselines.cnn_concat import WEIGHTS, MobileNetConcatCE  # noqa: E402
from src.training.resume import (atomic_write_text, commit_best, finish, save_best_pending,  # noqa: E402
                                 save_last, try_resume)
from train_baselines import build_optimizer, build_scheduler, set_seed  # noqa: E402

MODEL_NAME = "mnv3_concat_ce"


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for img_m, img_u, labels in loader:
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(img_m.to(device), img_u.to(device))
        ps.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        ys.append(labels.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mammo", required=True, choices=["cbis_calcs", "cbis_masses"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rule", required=True, choices=["aligned", "random"])
    ap.add_argument("--us", default="busi_grouped")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr_backbone", type=float, default=5e-5)
    ap.add_argument("--lr_head", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--max_batches", type=int, default=0, help="debug only: limit batches per epoch")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    model = MobileNetConcatCE(pretrained=True).to(device)  # built directly after seeding (see the docstring)

    loaders, datasets = build_pseudo_pair_loaders(
        args.mammo, args.us, batch_size=args.batch_size, num_workers=0, seed=args.seed,
        pair_mode=args.rule)
    class_weights = build_dataset(args.mammo, "train").get_class_weights().to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs)
    scaler = GradScaler("cuda")

    save_dir = Path(f"checkpoints/p1r_cnn_{args.rule}_s{args.seed}") / f"{MODEL_NAME}_{args.mammo}+{args.us}"
    save_dir.mkdir(parents=True, exist_ok=True)
    # Fresh run: epoch 1. After an interruption: continue from last.pt (src/training/resume.py).
    start_epoch, best, best_epoch, patience_ctr, history, resumes = try_resume(
        save_dir, args, model, optimizer, scheduler, scaler, device, datasets["train"])
    if best is None:
        best = -1.0
    for epoch in range(start_epoch, args.epochs + 1):
        if patience_ctr >= args.patience:  # only after a resume of a run that had already stopped early
            break
        t0 = time.time()
        if epoch > 1:
            datasets["train"].reshuffle_pairs()
        model.train()
        total, n = 0.0, 0
        for b, (img_m, img_u, labels) in enumerate(loaders["train"]):
            if args.max_batches and b >= args.max_batches:
                break
            optimizer.zero_grad()
            with autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(img_m.to(device), img_u.to(device)).float(), labels.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item(); n += 1
        scheduler.step()
        y_v, p_v = predict(model, loaders["val"], device)
        val_auc = roc_auc_score(y_v, p_v)
        is_best = val_auc > best
        if is_best:
            best, best_epoch, patience_ctr = val_auc, epoch, 0
            # Pending until last.pt for this epoch is committed (crash-consistent pair; see resume.py).
            save_best_pending(save_dir, {"epoch": epoch, "model_state_dict": model.state_dict(), "best_auroc": best,
                                         "model_name": MODEL_NAME})
        else:
            patience_ctr += 1
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_auroc": val_auc})
        save_last(save_dir, args, epoch, model, optimizer, scheduler, scaler, best, best_epoch, patience_ctr,
                  history, resumes, datasets["train"])
        if is_best:
            commit_best(save_dir)
        print(f"{epoch:3d} | loss {total / max(n, 1):.4f} | val AUROC {val_auc:.4f} {'*' if is_best else ' '} | "
              f"{time.time() - t0:.1f}s", flush=True)
        if patience_ctr >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(save_dir / "best_model.pt", map_location=device,
                                     weights_only=False)["model_state_dict"])
    y_t, p_t = predict(model, loaders["test"], device)
    auc = roc_auc_score(y_t, p_t)
    print(f"Test AUROC (own rule, {args.rule}): {auc:.4f}")
    import torchvision
    env = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "weights": str(WEIGHTS)}
    results = {"model": MODEL_NAME, "experiment": f"{args.mammo}+{args.us}", "rule": args.rule,
               "auroc_fused": float(auc), "best_val_auroc": float(best), "best_epoch": best_epoch,
               "total_epochs": len(history), "args": vars(args), "env": env, "history": history,
               "resumed_at_epochs": resumes}
    np.savez(save_dir / "test_predictions.npz", y_true=y_t, probs_f=p_t)
    # Written after the predictions and atomically: the presence of this file marks a finished run.
    atomic_write_text(save_dir / "test_results.json", json.dumps(results, indent=2))
    finish(save_dir)


if __name__ == "__main__":
    main()
