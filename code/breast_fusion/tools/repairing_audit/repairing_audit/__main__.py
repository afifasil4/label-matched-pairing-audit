"""
Command line:  python -m repairing_audit scores.csv [options] > report.json

scores.csv has one row per test case with columns for the label, the patient identifier, the score under the
evaluation's own partner assignment, and one column per label-independent re-pairing (all columns starting with the
re-pairing prefix followed by a number, e.g. R1..R50).
"""

import argparse
import csv
import json
import re
import sys

import numpy as np

from .core import partial_matching, repairing_audit


def _label(text, line):
    """A label must be exactly 0 or 1 ("0", "1", "0.0" or "1.0"); it is checked before conversion, never rounded."""
    try:
        v = float(text)
    except ValueError:
        raise ValueError(f"line {line}: label {text!r} is not a number") from None
    if v not in (0.0, 1.0):
        raise ValueError(f"line {line}: label {text!r} is not 0 or 1")
    return int(v)


def _score(text, line, column):
    try:
        v = float(text)
    except ValueError:
        raise ValueError(f"line {line}: {column} = {text!r} is not a number") from None
    if not np.isfinite(v):
        raise ValueError(f"line {line}: {column} = {text!r} is not finite")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(prog="repairing_audit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--label", default="label")
    ap.add_argument("--patient", default="patient_id")
    ap.add_argument("--matched", default="L", help="column with scores under the evaluated assignment")
    ap.add_argument("--random-prefix", default="R", help="prefix of the label-independent re-pairing columns")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--partial", action="store_true", help="also report the partial-matching curve")
    a = ap.parse_args(argv)

    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("empty file")
    pat = re.compile(rf"^{re.escape(a.random_prefix)}(\d+)$")
    rcols = sorted((c for c in rows[0] if pat.match(c)), key=lambda c: int(pat.match(c).group(1)))
    if len(rcols) < 2:
        sys.exit(f"need at least two columns named {a.random_prefix}1, {a.random_prefix}2, ...")
    missing = [c for c in (a.label, a.patient, a.matched) if c not in rows[0]]
    if missing:
        sys.exit(f"error: missing columns {missing}")
    try:
        y = np.array([_label(r[a.label], i) for i, r in enumerate(rows, start=2)])
        pid = np.array([r[a.patient] for r in rows])
        sL = np.array([_score(r[a.matched], i, a.matched) for i, r in enumerate(rows, start=2)])
        sR = np.array([[_score(r[c], i, c) for c in rcols] for i, r in enumerate(rows, start=2)])
        out = repairing_audit(y, pid, sL, sR, margin=a.margin, n_boot=a.n_boot, seed=a.seed)
        out["random_columns"] = rcols
        if a.partial:
            out["partial_matching"] = partial_matching(y, pid, sL, sR, n_boot=a.n_boot, seed=a.seed)
    except ValueError as e:
        sys.exit(f"error: {e}")
    json.dump(out, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
