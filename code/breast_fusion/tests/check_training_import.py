"""Training-import check.

Imports three training entry points (train_unimodal.py, train_baselines.py, train_fusion_v2.py) without running them
(each has an `if __name__ == "__main__"` guard) and checks that train_fusion_v2.py (opinion fusion) binds the five
metric names it imports to the function objects of this release's src/evaluation/fusion_v2_metrics.py, and that every
module was loaded from its path in this release.
Run in PowerShell from code/breast_fusion/ with the environment's own interpreter:
    & <venv>/Scripts/python.exe -m tests.check_training_import
Expected last line: "OK (4 modules, 5 names)". Exit 0 only if every check passes; exit 2 if run from another folder.
Needs only the installed packages; no data, weights or withheld files. Importing executes module top-level code only.
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # code/breast_fusion of this release
if Path.cwd().resolve() != ROOT:
    print(f"REFUSED: run from {ROOT}, not {Path.cwd().resolve()}")
    sys.exit(2)
EXPECTED_FILES = {
    "train_unimodal": ROOT / "train_unimodal.py",
    "train_baselines": ROOT / "train_baselines.py",
    "train_fusion_v2": ROOT / "train_fusion_v2.py",
    "src.evaluation.fusion_v2_metrics": ROOT / "src" / "evaluation" / "fusion_v2_metrics.py",
}
NAMES = ("brier_score", "ece_full", "aurc", "net_benefit", "bootstrap_auroc_ci")  # imported by train_fusion_v2.py
print("interpreter:", sys.executable)
failures, mods = [], {}
for name, path in EXPECTED_FILES.items():
    try:
        mods[name] = importlib.import_module(name)
    except Exception as e:
        failures.append(f"import {name}: {type(e).__name__}: {e}")
        continue
    got = Path(mods[name].__file__).resolve()
    if got != path.resolve():
        failures.append(f"{name} loaded from {got}, expected {path.resolve()}")
    else:
        print("loaded:", name, "from", got)
if "train_fusion_v2" in mods and "src.evaluation.fusion_v2_metrics" in mods:
    tf, mt = mods["train_fusion_v2"], mods["src.evaluation.fusion_v2_metrics"]
    for fn in NAMES:
        if fn not in vars(tf):
            failures.append(f"train_fusion_v2 has no name {fn}")
        elif fn not in vars(mt):
            failures.append(f"fusion_v2_metrics has no name {fn}")
        elif vars(tf)[fn] is not vars(mt)[fn]:
            failures.append(f"train_fusion_v2.{fn} is not fusion_v2_metrics.{fn}")
        else:
            print("identical object:", fn)
print("FAILURES:" if failures else f"OK ({len(EXPECTED_FILES)} modules, {len(NAMES)} names)", *failures, sep="\n")
sys.exit(1 if failures else 0)