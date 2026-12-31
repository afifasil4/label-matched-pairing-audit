"""
GPU resume-equivalence test for src/training/resume.py: a training run that is interrupted and resumed must give the
same results as an uninterrupted run. Run it before the MobileNetV3 trainings (scripts/train_cnn_check.py). It needs a
GPU and the prepared images and split tables of cbis_calcs and busi_grouped. It uses its own seeds (9101 to 9105) and
deletes its checkpoint folders at the end of each scenario.

Scenarios (small subsets of the data; aligned = label-matched pairing, random = label-independent pairing):
  cnn_aligned      train_cnn_check.py (MobileNetV3), aligned, cut right after last.pt is committed at epoch 2
  cnn_random       same, random
  cnn_best_window  cut after last.pt is committed but BEFORE a new best is promoted (2nd best of the run)
  cnn_early_stop   patience 1: cut right after the epoch that triggers early stopping
  swin_aligned     train_baselines.py concat (Swin-T), aligned, cut after epoch 2
Each scenario runs: fresh, fresh again (noise control), interrupted (must exit 3), resumed (must exit 0 and record a
resume, at epoch 3 for the epoch-2 cut). Pass = validation history, best epoch, test AUROC, per-case test predictions
and saved best weights of the resumed run equal the fresh run within max(1e-6, observed fresh-vs-fresh difference),
and last.pt is cleaned up. tests/test_resume_unit.py checks directly that the optimizer state, the learning rate and
the CPU random streams are restored; here this is checked through its consequences. A scenario whose trigger never occurs
(e.g. no second best) is reported "not exercised", not passed.

Usage (from code/breast_fusion/):
    python tests/test_resume.py report           # all scenarios; writes results/env_check/resume_equivalence.json
    python tests/test_resume.py run <scenario> <fresh|interrupt|resume>     # called by "report"
Exit code of "report": 0 only if every exercised scenario passed, and cnn_aligned and swin_aligned are among them.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCEN = {
    "cnn_aligned": {"script": "cnn", "seed": "9101", "rule": "aligned", "epochs": "3", "patience": "12", "cut": "epoch2"},
    "cnn_random": {"script": "cnn", "seed": "9102", "rule": "random", "epochs": "3", "patience": "12", "cut": "epoch2"},
    "cnn_best_window": {"script": "cnn", "seed": "9103", "rule": "aligned", "epochs": "5", "patience": "12",
                        "cut": "second_best"},
    "cnn_early_stop": {"script": "cnn", "seed": "9104", "rule": "aligned", "epochs": "6", "patience": "1",
                       "cut": "early_stop"},
    "swin_aligned": {"script": "baselines", "seed": "9105", "rule": "aligned", "epochs": "3", "patience": "12",
                     "cut": "epoch2"},
}
NOT_TRIGGERED = 4  # exit code: the interruption point never occurred


def run_dir(s):
    if s["script"] == "cnn":
        return ROOT / f"checkpoints/p1r_cnn_{s['rule']}_s{s['seed']}"
    return ROOT / f"checkpoints/_resume_test_{s['seed']}"


def run_mode(name, mode):
    s = SCEN[name]
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    from torch.utils.data import DataLoader, Subset

    def subset_loaders(builder):
        def small(*a, **k):  # 12 cases per class and split, so every AUROC is defined
            loaders, datasets = builder(*a, **k)
            for sp in loaders:
                ds = datasets[sp]
                lab = np.array([int(q[2]) for q in ds.pairs])
                idx = np.concatenate([np.where(lab == c)[0][:12] for c in (0, 1)]).tolist()
                loaders[sp] = DataLoader(Subset(ds, idx), batch_size=4, shuffle=(sp == "train"), num_workers=0)
            return loaders, datasets
        return small

    if s["script"] == "cnn":
        import train_cnn_check as mod
        sys.argv = ["x", "--mammo", "cbis_calcs", "--seed", s["seed"], "--rule", s["rule"], "--epochs", s["epochs"],
                    "--patience", s["patience"]]
    else:
        import train_baselines as mod
        sys.argv = ["x", "--model", "concat", "--mammo_dataset", "cbis_calcs", "--us_dataset", "busi_grouped",
                    "--seed", s["seed"], "--save_dir", str(run_dir(s)), "--batch_size", "4", "--epochs", s["epochs"],
                    "--patience", s["patience"], "--num_workers", "0"]
    mod.build_pseudo_pair_loaders = subset_loaders(mod.build_pseudo_pair_loaders)

    if mode == "interrupt":
        real_save, real_commit = mod.save_last, mod.commit_best
        calls = {"commit": 0}

        def save_cut(save_dir, args, epoch, model, opt, sch, scaler, best_auroc, best_epoch, patience_ctr, *rest):
            real_save(save_dir, args, epoch, model, opt, sch, scaler, best_auroc, best_epoch, patience_ctr, *rest)
            if (s["cut"] == "epoch2" and epoch == 2) or (s["cut"] == "early_stop" and patience_ctr >= args.patience):
                print(f"SIMULATED POWER CUT after committing epoch {epoch}", flush=True)
                os._exit(3)

        def commit_cut(save_dir):
            calls["commit"] += 1
            if s["cut"] == "second_best" and calls["commit"] == 2:
                print("SIMULATED POWER CUT between last.pt commit and best promotion", flush=True)
                os._exit(3)
            real_commit(save_dir)

        mod.save_last, mod.commit_best = save_cut, commit_cut
    mod.main()
    if mode == "interrupt":
        sys.exit(NOT_TRIGGERED)  # completed without reaching the cut point


def load_run(d):
    rj = next(Path(d).rglob("test_results.json"), None)
    pz = next(Path(d).rglob("test_predictions.npz"), None)
    if rj is None or pz is None:
        return None
    import torch
    r = json.load(open(rj))
    probs = np.load(pz)["probs_f"]
    bm = next(Path(d).rglob("best_model.pt"), None)
    weights = (torch.load(bm, map_location="cpu", weights_only=False)["model_state_dict"] if bm else None)
    return {"hist": np.array([h["val_auroc"] for h in r["history"]]), "test": r["auroc_fused"], "probs": probs,
            "best_epoch": r.get("best_epoch"), "resumes": r.get("resumed_at_epochs", []), "weights": weights,
            "last_pt_left": next(Path(d).rglob("last.pt"), None) is not None}


def maxdiff(a, b):
    """Largest absolute difference over validation history, test AUROC, per-case test scores and best weights."""
    if (a is None or b is None or len(a["hist"]) != len(b["hist"]) or len(a["probs"]) != len(b["probs"])
            or a["weights"] is None or b["weights"] is None or a["weights"].keys() != b["weights"].keys()):
        return float("inf")
    w = max(float((a["weights"][k].double() - b["weights"][k].double()).abs().max()) if a["weights"][k].numel() else 0.0
            for k in a["weights"] if a["weights"][k].is_floating_point())
    return float(max(np.abs(a["hist"] - b["hist"]).max(), np.abs(a["probs"] - b["probs"]).max(),
                     abs(a["test"] - b["test"]), w))


def scenario(name):
    s, py = SCEN[name], sys.executable
    d = run_dir(s)
    keep = {k: Path(str(d) + suffix) for k, suffix in (("A", "_A"), ("A2", "_A2"))}
    for p in (d, *keep.values()):
        shutil.rmtree(p, ignore_errors=True)
    rc = {}
    rc["fresh"] = subprocess.run([py, __file__, "run", name, "fresh"], cwd=ROOT).returncode
    if d.exists():
        d.rename(keep["A"])
    rc["fresh_again"] = subprocess.run([py, __file__, "run", name, "fresh"], cwd=ROOT).returncode
    if d.exists():
        d.rename(keep["A2"])
    rc["interrupt"] = subprocess.run([py, __file__, "run", name, "interrupt"], cwd=ROOT).returncode
    if rc["interrupt"] == NOT_TRIGGERED:
        out = {"status": "not exercised", "exit_codes": rc}
    else:
        rc["resume"] = subprocess.run([py, __file__, "run", name, "resume"], cwd=ROOT).returncode
        a, a2, b = load_run(keep["A"]), load_run(keep["A2"]), load_run(d)
        noise = maxdiff(a, a2)
        tol = max(1e-6, noise if np.isfinite(noise) else 0.0)
        diff = maxdiff(a, b)
        checks = {
            "exit_codes_ok": rc["fresh"] == 0 and rc["fresh_again"] == 0 and rc["interrupt"] == 3 and rc["resume"] == 0,
            "resume_recorded": bool(b and (b["resumes"] == [3] if s["cut"] == "epoch2" else len(b["resumes"]) == 1)),
            "equal_within_tolerance": bool(np.isfinite(diff) and diff <= tol),
            "best_epoch_equal": bool(b and a and a["best_epoch"] == b["best_epoch"]),
            "last_pt_cleaned_up": bool(b and not b["last_pt_left"]),
        }
        out = {"status": "pass" if all(checks.values()) else "FAIL", "checks": checks, "exit_codes": rc,
               "fresh_vs_fresh_noise": noise, "tolerance": tol, "fresh_vs_resumed_maxdiff": diff,
               "resumed_at_epochs": b["resumes"] if b else None}
    for p in (d, *keep.values()):
        shutil.rmtree(p, ignore_errors=True)
    print(name, json.dumps(out, default=float), flush=True)
    return out


def report():
    res = {name: scenario(name) for name in SCEN}
    exercised = {k: v for k, v in res.items() if v["status"] != "not exercised"}
    passed = (all(v["status"] == "pass" for v in exercised.values())
              and res["cnn_aligned"]["status"] == "pass" and res["swin_aligned"]["status"] == "pass")
    out = {"overall_pass": passed, "scenarios": res}
    (ROOT / "results/env_check").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results/env_check/resume_equivalence.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("OVERALL", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    if sys.argv[1] == "report":
        sys.exit(report())
    elif sys.argv[1] == "run":
        run_mode(sys.argv[2], "interrupt" if sys.argv[3] == "interrupt" else sys.argv[3])
