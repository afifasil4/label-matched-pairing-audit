"""
Unit tests for src/training/resume.py on a toy model. They need no data. On a machine with a GPU, the CUDA random
states are loaded but not compared. Covered: checkpoints are read on the CPU; the Python, NumPy, torch CPU and
pair-sampler random streams continue identically; best_model.pt and last.pt stay consistent after a cut; a best from an
uncommitted epoch is discarded; an unusable checkpoint is renamed, not deleted.

Usage (from code/breast_fusion/):  python tests/test_resume_unit.py [empty_temp_dir]
Without a folder, the test makes a temporary one. Prints PASS or FAIL for each check, then "<n>/<n> passed"; exit code 0
only if every check passes.
"""

import argparse
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training import resume as R  # noqa: E402


class Pairs:  # stands in for PseudoPairDataset (has an np RandomState called rng)
    def __init__(self):
        self.rng = np.random.RandomState(5)


def make(seed=0):
    torch.manual_seed(seed)
    model = nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0 / (e + 1))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    return model, opt, sch, scaler


def step(model, opt, sch):
    loss = model(torch.randn(3, 4)).sum()
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()


ARGS = argparse.Namespace(model="toy", seed=1, rule="aligned", epochs=5, patience=3, batch_size=2)
CUDA = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


def epoch_commit(d, model, opt, sch, scaler, epoch, best_auroc, best_epoch, is_best, pairs, commit=True):
    if is_best:
        R.save_best_pending(d, {"epoch": epoch, "model_state_dict": model.state_dict(), "best_auroc": best_auroc})
    R.save_last(d, ARGS, epoch, model, opt, sch, scaler, best_auroc, best_epoch, 0, [{"epoch": epoch}], [], pairs)
    if is_best and commit:
        R.commit_best(d)


def main(tmp):
    tmp = Path(tmp)

    # 1. a normal resume restores the weights, the optimizer state, the learning rate and the CPU random streams
    d = tmp / "t1"; d.mkdir()
    model, opt, sch, scaler = make(); pairs = Pairs()
    for e in (1, 2):
        step(model, opt, sch)
        epoch_commit(d, model, opt, sch, scaler, e, 0.5 + e / 10, e, True, pairs)
    ref_w = model.weight.detach().clone(); ref_lr = opt.param_groups[0]["lr"]
    ref_rand = (random.random(), np.random.rand(), torch.rand(1).item(), pairs.rng.rand())
    # restore into a fresh model and re-draw: must reproduce the post-save random stream
    m2, o2, s2, sc2 = make(seed=99); p2 = Pairs()
    out = R.try_resume(d, ARGS, m2, o2, s2, sc2, CUDA, p2)
    check("1 start epoch 3", out[0] == 3)
    check("1 best epoch 2 and committed score", out[2] == 2 and abs(out[1] - 0.7) < 1e-9)
    check("1 weights restored", torch.equal(m2.weight, ref_w))
    check("1 lr schedule restored", o2.param_groups[0]["lr"] == ref_lr)
    check("1 optimizer state restored", torch.equal(o2.state_dict()["state"][0]["exp_avg"],
                                                   opt.state_dict()["state"][0]["exp_avg"]))
    check("1 RNG streams continue identically",
          (random.random(), np.random.rand(), torch.rand(1).item(), p2.rng.rand()) == ref_rand)
    check("1 resume recorded", out[5] == [3])

    # 2. cut after committing last.pt (epoch 3, new best) but before promoting the best -> promoted
    d = tmp / "t2"; d.mkdir()
    model, opt, sch, scaler = make(); pairs = Pairs()
    epoch_commit(d, model, opt, sch, scaler, 1, 0.6, 1, True, pairs)
    epoch_commit(d, model, opt, sch, scaler, 2, 0.6, 1, False, pairs)
    epoch_commit(d, model, opt, sch, scaler, 3, 0.8, 3, True, pairs, commit=False)
    out = R.try_resume(d, ARGS, *make(), CUDA, Pairs())
    best = torch.load(d / "best_model.pt", map_location="cpu", weights_only=False)
    check("2 pending best promoted", out[0] == 4 and best["epoch"] == 3 and not (d / "best_model.pt.tmp").exists())

    # 3. a best from an uncommitted epoch (tmp from epoch 4, last.pt still epoch 3 with best_epoch 2) -> discarded
    d = tmp / "t3"; d.mkdir()
    model, opt, sch, scaler = make(); pairs = Pairs()
    epoch_commit(d, model, opt, sch, scaler, 2, 0.7, 2, True, pairs)
    epoch_commit(d, model, opt, sch, scaler, 3, 0.7, 2, False, pairs)
    R.save_best_pending(d, {"epoch": 4, "model_state_dict": model.state_dict(), "best_auroc": 0.9})
    out = R.try_resume(d, ARGS, *make(), CUDA, Pairs())
    best = torch.load(d / "best_model.pt", map_location="cpu", weights_only=False)
    check("3 uncommitted best discarded, committed best kept, committed score used",
          out[0] == 4 and best["epoch"] == 2 and abs(out[1] - 0.7) < 1e-9 and not (d / "best_model.pt.tmp").exists())

    # 4. earlier checkpoint format (no best_epoch) -> quarantined, fresh start
    d = tmp / "t4"; d.mkdir()
    model, opt, sch, scaler = make()
    torch.save({"epoch": 2, "signature": R.run_signature(ARGS), "model": model.state_dict()}, d / "last.pt")
    out = R.try_resume(d, ARGS, *make(), CUDA, Pairs())
    check("4 old format quarantined", out[0] == 1 and not (d / "last.pt").exists()
          and any(p.name.startswith("last.pt.unused-") for p in d.iterdir()))

    # 5. unreadable last.pt -> quarantined, fresh start
    d = tmp / "t5"; d.mkdir()
    (d / "last.pt").write_bytes(b"truncated")
    out = R.try_resume(d, ARGS, *make(), CUDA, Pairs())
    check("5 unreadable quarantined", out[0] == 1 and any(p.name.startswith("last.pt.unused-") for p in d.iterdir()))

    # 6. different arguments -> quarantined, fresh start
    d = tmp / "t6"; d.mkdir()
    model, opt, sch, scaler = make()
    epoch_commit(d, model, opt, sch, scaler, 1, 0.6, 1, True, Pairs())
    other = argparse.Namespace(**{**vars(ARGS), "seed": 2})
    out = R.try_resume(d, other, *make(), CUDA, Pairs())
    check("6 signature mismatch quarantined", out[0] == 1 and not (d / "last.pt").exists())

    # 7. best_model.pt missing for the committed best_epoch -> quarantined
    d = tmp / "t7"; d.mkdir()
    model, opt, sch, scaler = make()
    epoch_commit(d, model, opt, sch, scaler, 1, 0.6, 1, True, Pairs())
    (d / "best_model.pt").unlink()
    out = R.try_resume(d, ARGS, *make(), CUDA, Pairs())
    check("7 missing committed best quarantined", out[0] == 1)

    n_fail = sum(1 for _, ok in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    return n_fail


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        sys.exit(1 if main(sys.argv[1] if len(sys.argv) > 1 else t) else 0)
