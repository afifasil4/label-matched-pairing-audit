"""
Train the opinion-fusion model (fusion_v2, class FusionModelV2) with modality dropout, and test it in three regimes:
"both" inputs, "mammo" only and "us" only. In the last two, cross-attention still reads the other image
(src/models/fusion_model_v2.py). Needs the processed images and split files. Writes best_model.pt, test_results.json and
test_predictions.npz to <save_dir>/<experiment>[_<tag>]/. REPRODUCIBILITY.md, section 3, has the commands of the study.

Usage:
    python train_fusion_v2.py --mammo_dataset cbis_calcs --epochs 40
    python train_fusion_v2.py --mammo_dataset cbis_masses --epochs 40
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
from src.data.ccmlo_loader import build_ccmlo_loaders
from src.models.fusion_model_v2 import FusionModelV2
from src.losses.calibration_loss import opinion_fusion_loss
from src.data.corruptions import apply_corruption
from src.evaluation.metrics import auroc_with_ci, operating_point_metrics
from src.evaluation.fusion_v2_metrics import brier_score, ece_full, aurc, net_benefit, bootstrap_auroc_ci


def set_seed(seed=2026):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer(model, lr_backbone=5e-5, lr_head=2e-4, weight_decay=1e-4):
    backbone, other = [], []
    for name, p in model.named_parameters():
        (backbone if "encoder" in name else other).append(p)
    return torch.optim.AdamW([
        {"params": backbone, "lr": lr_backbone},
        {"params": other, "lr": lr_head},
    ], weight_decay=weight_decay)


def build_scheduler(optimizer, num_epochs, warmup=3):
    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        prog = (epoch - warmup) / max(1, num_epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return LambdaLR(optimizer, lr_lambda)


def class_weights_from_labels(labels):
    labels = np.asarray(labels)
    n0, n1 = (labels == 0).sum(), (labels == 1).sum()
    w0 = len(labels) / (2 * max(n0, 1)); w1 = len(labels) / (2 * max(n1, 1))
    return torch.tensor([w0, w1], dtype=torch.float32)


_MOD_CORRUPT = {"m": ["mammo_contrast", "blur"], "u": ["us_speckle", "us_shadow"]}


def _corrupt_batch(img_m, img_u, corrupt_p):
    """With prob corrupt_p, degrade one modality at a random severity so the
    reliability net learns to associate degraded inputs with low reliability."""
    import random as _r
    if corrupt_p <= 0 or _r.random() >= corrupt_p:
        return img_m, img_u
    target = _r.choice(["m", "u"])
    name = _r.choice(_MOD_CORRUPT[target])
    sev = _r.randint(2, 5)
    if target == "m":
        img_m = apply_corruption(img_m, name, sev)
    else:
        img_u = apply_corruption(img_u, name, sev)
    return img_m, img_u


def train_one_epoch(model, loader, optimizer, scaler, device, epoch, cw,
                    grad_clip=1.0, t_anneal=10, delta=0.1, corrupt_p=0.0, zero_us=False,
                    zero_mammo=False, degrade_us=0):
    model.train()
    total, n = 0.0, 0
    accum = {"evid_f": 0, "evid_m": 0, "evid_u": 0, "bce_f": 0, "cal_f": 0}
    for img_m, img_u, labels in loader:
        img_m, img_u, labels = img_m.to(device), img_u.to(device), labels.to(device)
        if zero_us:
            img_u = torch.zeros_like(img_u)
        if zero_mammo:
            img_m = torch.zeros_like(img_m)
        if degrade_us > 0:   # dose-response: partially degrade US every batch
            img_u = apply_corruption(img_u, "us_speckle", degrade_us)
        img_m, img_u = _corrupt_batch(img_m, img_u, corrupt_p)
        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f, evid_m, evid_u, extras = model(img_m, img_u)   # random dropout inside
            loss, ld = opinion_fusion_loss(evid_f, evid_m, evid_u, labels, epoch, extras=extras,
                                   t_anneal=t_anneal, class_weights=cw, delta=delta)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer); scaler.update()
        total += loss.item()
        for k in accum:
            accum[k] += ld.get(k, 0)
        n += 1
    avg = {k: v / max(n, 1) for k, v in accum.items()}
    avg["total"] = total / max(n, 1)
    return avg


@torch.no_grad()
def collect(model, loader, device, regime="both"):
    model.eval()
    ys, pf, vf, bm, bu, cf = [], [], [], [], [], []
    for img_m, img_u, labels in loader:
        img_m, img_u = img_m.to(device), img_u.to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            evid_f, _, _, extras = model(img_m, img_u, regime=regime)
        ys.append(labels.numpy())
        pf.append(evid_f["probs"][:, 1].float().cpu().numpy())
        vf.append(evid_f["vacuity"].float().cpu().numpy())
        bm.append(extras["beta_m"].float().cpu().numpy())
        bu.append(extras["beta_u"].float().cpu().numpy())
        cf.append(extras["conflict"].float().cpu().numpy())
    return {"y_true": np.concatenate(ys), "probs": np.concatenate(pf),
            "vac": np.concatenate(vf), "beta_m": np.concatenate(bm),
            "beta_u": np.concatenate(bu), "conflict": np.concatenate(cf)}


def regime_metrics(preds, threshold=None):
    y, s = preds["y_true"], preds["probs"]
    auc, lo, hi = auroc_with_ci(y, s)
    ops = operating_point_metrics(y, s, threshold)
    from scipy.stats import spearmanr
    rho, _ = spearmanr(preds["vac"], np.abs(s - y))
    return {"auroc": float(auc), "auroc_ci": [float(lo), float(hi)],
            "ece": float(ece_full(y, s)), "brier": brier_score(y, s),
            "aurc": aurc(y, s, preds["vac"], threshold or 0.5),
            "unc_err_rho": float(rho),
            "mean_vac": float(preds["vac"].mean()),
            "mean_beta_m": float(preds["beta_m"].mean()),
            "mean_beta_u": float(preds["beta_u"].mean()),
            "mean_conflict": float(preds["conflict"].mean()),
            **{k: float(v) for k, v in ops.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mammo_dataset", required=True, choices=["cbis_masses", "cbis_calcs"])
    ap.add_argument("--us_dataset", default="busi")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr_backbone", type=float, default=5e-5)
    ap.add_argument("--lr_head", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--warmup_epochs", type=int, default=3)
    ap.add_argument("--t_anneal", type=int, default=10)
    ap.add_argument("--modality_dropout_p", type=float, default=0.3)
    ap.add_argument("--conflict_k0", type=float, default=0.5)
    ap.add_argument("--conflict_temp", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1, help="calibration loss weight")
    ap.add_argument("--corrupt_p", type=float, default=0.0, help="prob of corrupting one modality per batch (corruption-aware training)")
    ap.add_argument("--zero_us", action="store_true", help="control: zero the US input during training (tests if US signal helps the mammo branch)")
    ap.add_argument("--zero_mammo", action="store_true", help="control: zero the mammo input during training (symmetric test: does mammo help the US branch)")
    ap.add_argument("--degrade_us", type=int, default=0, help="dose-response: fixed US speckle severity 1-5 during training")
    ap.add_argument("--random_us", action="store_true", help="label-independent pairing: draw the ultrasound partner without regard to the label")
    ap.add_argument("--no_reliability", action="store_true", help="ablation: disable learned discounting")
    ap.add_argument("--no_conflict", action="store_true", help="ablation: raw Dempster (no conflict blend)")
    ap.add_argument("--no_xattn", action="store_true", help="mechanism ablation: disable cross-attention (no cross-modal interaction)")
    ap.add_argument("--tag", default="", help="suffix for save subdir (ablation runs)")
    ap.add_argument("--pairing", default="pseudo", choices=["pseudo", "ccmlo"],
                    help="pseudo: mammogram + ultrasound, label-matched unless --random_us; ccmlo: paired mammography views, with lesion correspondence assumed on multi-lesion sides")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--save_dir", default="checkpoints/fusion_v2")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp = f"{args.mammo_dataset}_ccmlo" if args.pairing == "ccmlo" else f"{args.mammo_dataset}+{args.us_dataset}"
    print(f"Device: {device} | Experiment: {exp}")

    if args.pairing == "ccmlo":
        loaders, datasets = build_ccmlo_loaders(
            args.mammo_dataset, batch_size=args.batch_size,
            num_workers=args.num_workers, data_root=args.data_root)
        train_labels = datasets["train"].labels
    else:
        loaders, datasets = build_pseudo_pair_loaders(
            args.mammo_dataset, args.us_dataset, batch_size=args.batch_size,
            num_workers=args.num_workers, data_root=args.data_root, seed=args.seed,
            pair_mode="random" if args.random_us else "aligned")
        train_labels = datasets["train"].ds_m.labels

    cw = class_weights_from_labels(train_labels).to(device)
    print(f"Class weights: {cw.tolist()}")

    model = FusionModelV2(pretrained=True, modality_dropout_p=args.modality_dropout_p,
                          conflict_k0=args.conflict_k0, conflict_temp=args.conflict_temp,
                          learn_reliability=not args.no_reliability,
                          conflict_aware=not args.no_conflict,
                          no_xattn=args.no_xattn).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M | "
          f"reliability={not args.no_reliability} conflict_aware={not args.no_conflict} "
          f"dropout_p={args.modality_dropout_p} delta={args.delta}")

    optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = GradScaler("cuda")

    sub = exp + (f"_{args.tag}" if args.tag else "")
    save_dir = Path(args.save_dir) / sub
    save_dir.mkdir(parents=True, exist_ok=True)

    best_auroc, patience_ctr, history = 0.0, 0, []
    print(f"\n{'Ep':>3} | {'TrLoss':>7} | {'Cal':>6} | {'VAUROC':>7} | {'VECE':>6} | {'Best':>4} | {'Time':>5}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if epoch > 1 and hasattr(datasets["train"], "reshuffle_pairs"):
            datasets["train"].reshuffle_pairs()
        tr = train_one_epoch(model, loaders["train"], optimizer, scaler, device,
                             epoch, cw, t_anneal=args.t_anneal, delta=args.delta,
                             corrupt_p=args.corrupt_p, zero_us=args.zero_us,
                             zero_mammo=args.zero_mammo, degrade_us=args.degrade_us)
        val = collect(model, loaders["val"], device, regime="both")
        vm = regime_metrics(val)
        scheduler.step()

        is_best = vm["auroc"] > best_auroc
        if is_best:
            best_auroc = vm["auroc"]; patience_ctr = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "best_auroc": best_auroc, "args": vars(args)},
                       save_dir / "best_model.pt")
        else:
            patience_ctr += 1
        print(f"{epoch:3d} | {tr['total']:7.4f} | {tr['cal_f']:6.4f} | {vm['auroc']:7.4f} | "
              f"{vm['ece']:6.4f} | {'*' if is_best else '':>4} | {time.time()-t0:5.1f}s")
        history.append({"epoch": epoch, "train_loss": tr["total"], "cal": tr["cal_f"],
                        "val_auroc": vm["auroc"], "val_ece": vm["ece"]})
        if patience_ctr >= args.patience:
            print(f"Early stop at epoch {epoch}"); break

    print(f"\nTesting best model (val AUROC={best_auroc:.4f})")
    ckpt = torch.load(save_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    # One Youden threshold, from the validation scores of the regime "both", is used for all three regimes.
    val = collect(model, loaders["val"], device, regime="both")
    threshold = operating_point_metrics(val["y_true"], val["probs"])["threshold"]

    results = {"experiment": exp, "type": "fusion_v2", "best_val_auroc": float(best_auroc),
               "threshold": float(threshold), "args": vars(args), "history": history, "regimes": {}}
    all_preds = {}
    for regime in ("both", "mammo", "us"):
        preds = collect(model, loaders["test"], device, regime=regime)
        rm = regime_metrics(preds, threshold)
        # Bootstrap over images, stratified by class, for the regime "both" only.
        if regime == "both":
            est, lo, hi = bootstrap_auroc_ci(preds["y_true"], preds["probs"], n_boot=2000)
            rm["auroc_boot_ci"] = [lo, hi]
        results["regimes"][regime] = rm
        all_preds[regime] = preds
        print(f"  [{regime:6s}] AUROC={rm['auroc']:.4f}  ECE={rm['ece']:.4f}  Brier={rm['brier']:.4f}  "
              f"AURC={rm['aurc']:.4f}  vac={rm['mean_vac']:.3f}  beta(m/u)={rm['mean_beta_m']:.2f}/{rm['mean_beta_u']:.2f}")

    with open(save_dir / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    np.savez(save_dir / "test_predictions.npz",
             **{f"{r}_{k}": v for r, p in all_preds.items() for k, v in p.items()})
    print(f"\nSaved to {save_dir}/")


if __name__ == "__main__":
    main()
