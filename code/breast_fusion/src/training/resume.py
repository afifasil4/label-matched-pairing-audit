"""
Epoch-level resume after an interruption such as a power cut; used by train_baselines.py and scripts/train_cnn_check.py.
  * the checkpoint is deserialized on the CPU (RNG states must be CPU tensors; model and optimizer states are copied
    to the parameters' device by load_state_dict);
  * best weights and resume state are crash-consistent: a new best is first written to best_model.pt.tmp, then
    last.pt (which records best_epoch) is committed atomically, then the tmp file is promoted. On resume, best_model.pt
    must belong to the committed generation; a promotable tmp is promoted, an uncommitted one is discarded;
  * the resumed best score is the committed one (no score imported from an uncommitted epoch);
  * a checkpoint that cannot be used is quarantined (renamed), never deleted.

What last.pt holds: model, optimizer, scheduler and grad-scaler states, epoch counters, best score and epoch, history,
resume record, and every RNG used in training (Python, NumPy, torch CPU and CUDA, the train pair-sampler's
RandomState). It is removed once the run's results are written. Every resume is recorded in the run's results.
"""

import os
import random
import time
from pathlib import Path

import numpy as np
import torch

# Arguments that must match for a checkpoint to belong to the same run.
RUN_KEYS = ("model", "mammo_dataset", "mammo", "us_dataset", "us", "seed", "random_us", "rule",
            "batch_size", "epochs", "lr_backbone", "lr_head", "weight_decay", "patience")


def rng_state(pair_dataset=None):
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    if pair_dataset is not None and hasattr(pair_dataset, "rng"):
        state["pairs"] = pair_dataset.rng.get_state()
    return state


def set_rng_state(state, pair_dataset=None):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    if pair_dataset is not None and "pairs" in state:
        pair_dataset.rng.set_state(state["pairs"])


def run_signature(args):
    a = vars(args)
    return {k: a[k] for k in RUN_KEYS if k in a}


def atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_best_pending(save_dir, payload):
    """A new best: written to best_model.pt.tmp; promoted by commit_best() after last.pt is committed."""
    torch.save(payload, Path(save_dir) / "best_model.pt.tmp")


def commit_best(save_dir):
    tmp = Path(save_dir) / "best_model.pt.tmp"
    if tmp.exists():
        os.replace(tmp, Path(save_dir) / "best_model.pt")


def save_last(save_dir, args, epoch, model, optimizer, scheduler, scaler, best_auroc, best_epoch, patience_ctr,
              history, resumes, pair_dataset=None):
    path = Path(save_dir) / "last.pt"
    tmp = path.with_name("last.pt.tmp")
    torch.save({"epoch": epoch, "signature": run_signature(args), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "best_auroc": best_auroc, "best_epoch": best_epoch,
                "patience_ctr": patience_ctr, "history": history, "resumes": resumes,
                "rng": rng_state(pair_dataset)}, tmp)
    os.replace(tmp, path)


def _quarantine(path, reason):
    dest = path.with_name(f"{path.name}.unused-{time.strftime('%Y%m%d-%H%M%S')}")
    os.replace(path, dest)
    print(f"  resume: {reason}; checkpoint kept as {dest.name}; starting from epoch 1")


def _saved_epoch(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False).get("epoch")
    except Exception:
        return None


def try_resume(save_dir, args, model, optimizer, scheduler, scaler, device, pair_dataset=None):
    """Return (start_epoch, best_auroc, best_epoch, patience_ctr, history, resumes); start_epoch 1 = fresh run."""
    save_dir = Path(save_dir)
    path = save_dir / "last.pt"
    fresh = (1, None, 0, 0, [], [])
    if not path.exists():
        return fresh
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        _quarantine(path, f"could not read last.pt ({e})")
        return fresh
    if ck.get("signature") != run_signature(args):
        _quarantine(path, "last.pt belongs to different arguments")
        return fresh
    best_epoch = ck.get("best_epoch")
    if best_epoch is None:  # earlier checkpoint format: best_model.pt may be ahead of last.pt, so do not trust it
        _quarantine(path, "last.pt has the earlier format without best_epoch")
        return fresh

    # Reconcile the best weights with the committed generation.
    tmp, best = save_dir / "best_model.pt.tmp", save_dir / "best_model.pt"
    if tmp.exists():
        if _saved_epoch(tmp) == best_epoch:
            os.replace(tmp, best)  # cut after committing last.pt but before promoting the new best
        else:
            tmp.unlink()  # a best from an epoch that was never committed
    if best_epoch > 0 and (not best.exists() or _saved_epoch(best) != best_epoch):
        _quarantine(path, "best_model.pt does not belong to the committed epoch")
        return fresh

    try:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])  # moves state to the parameters' device
        scheduler.load_state_dict(ck["scheduler"])
        if ck["scaler"]:  # a disabled GradScaler (no CUDA) saves an empty state, which cannot be loaded
            scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"], pair_dataset)
    except Exception:
        # Model/optimizer may be partly restored, so this process cannot continue safely; keep the evidence and fail.
        # The next start of the same command then begins at epoch 1.
        _quarantine(path, "restoring last.pt failed")
        raise
    resumes = ck["resumes"] + [ck["epoch"] + 1]
    print(f"  resume: continuing from epoch {ck['epoch'] + 1} (best val AUROC {ck['best_auroc']:.4f} "
          f"at epoch {best_epoch})")
    return ck["epoch"] + 1, ck["best_auroc"], best_epoch, ck["patience_ctr"], ck["history"], resumes


def finish(save_dir):
    (Path(save_dir) / "last.pt").unlink(missing_ok=True)
