"""Path check of make_corrected_crops_v2.py. Needs no data and builds no crop.

Run from code/paper1_mass_correction/v2/ with the environment's own interpreter, ideally after copying the release to a
folder whose path contains spaces:
    <venv>/Scripts/python.exe check_crop_paths.py
Checks, each in a fresh subprocess:
 1. with P1_PROJECT_ROOT unset, the tool resolves no root (PHD is None) and preflight() refuses with "REFUSED";
 2. with P1_PROJECT_ROOT set to a temporary folder whose name contains spaces, PHD is exactly that folder and the
    documented sub-paths resolve under it.
Expected last line: "OK (2 cases)". Exit 0 only if both cases pass; exit 2 if run from another folder.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if Path.cwd().resolve() != HERE:
    print(f"REFUSED: run from {HERE}, not {Path.cwd().resolve()}")
    sys.exit(2)


def child(code, env):
    return subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=HERE, env=env, capture_output=True, text=True)


base = {k: v for k, v in os.environ.items() if k not in ("P1_PROJECT_ROOT",)}
failures = []
c1 = ("import sys; sys.path.insert(0, '.'); import make_corrected_crops_v2 as T; assert T.PHD is None, T.PHD\n"
      "try:\n    T.preflight('unused_report.json', 1.0758)\nexcept SystemExit as e:\n    print('EXIT', e)\n")
r1 = child(c1, base)
if r1.returncode != 0 or "REFUSED" not in r1.stdout:
    failures.append(f"case 1: rc={r1.returncode} out={r1.stdout!r} err={r1.stderr[-400:]!r}")
with tempfile.TemporaryDirectory(prefix="p1 crop root ") as td:
    env = dict(base, P1_PROJECT_ROOT=td)
    c2 = ("import sys, pathlib; sys.path.insert(0, '.'); import make_corrected_crops_v2 as T\n"
          f"assert T.PHD == pathlib.Path({td!r}), T.PHD\n"
          "print((T.PHD / T.ENTRIES_REL).as_posix()); print((T.PHD / T.RAW_REL).as_posix())\n")
    r2 = child(c2, env)
    if r2.returncode != 0 or not r2.stdout.startswith(Path(td).as_posix()):
        failures.append(f"case 2: rc={r2.returncode} out={r2.stdout!r} err={r2.stderr[-400:]!r}")
print("FAILURES:" if failures else "OK (2 cases)", *failures, sep="\n")
sys.exit(1 if failures else 0)