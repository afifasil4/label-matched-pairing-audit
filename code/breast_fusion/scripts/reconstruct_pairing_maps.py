"""
Model-free reconstruction of the pairing maps for the 24 Swin cross-evaluations of the submitted analyses that ran
before the maps were saved at run time (Paper1/CROSSEVAL_PROTOCOL.md, Amendment 2). The corrected analyses saved
their maps and do not need this script.

Maps are regenerated with the construction used by scripts/eval_crosspair.py (own, L, C, R1..R50) and first
validated, every condition and every row, against all maps archived at run time:
  - the cross-evaluations whose summary records pairing_maps_archived_at_run_time (6 Swin + 4 CNN);
  - the 6 runs of the fixed-model re-pairing test D4 with K = 50 (results/d4/*_K50/predictions.csv; conditions L, C,
    R1..R50; same construction in scripts/eval_d4_repairing.py).
Reconstructed maps are written only if every validation passes. Agreement on later runs checks this reconstruction
code; it does not prove retrospectively what the earlier runs executed.

Outputs (originals are never modified):
  results/crosspair/<run>/pairing_maps_reconstructed.csv   for each run without an archived map
  results/crosspair/pairing_maps_reconstruction.json       validation results and provenance (hashes, versions)

Usage (from breast_fusion/; CPU only, reads split CSVs, loads no images or models):
    python scripts/reconstruct_pairing_maps.py
"""

import datetime
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.datasets import build_dataset  # noqa: E402
from src.data.pseudo_pair_loader import PseudoPairDataset  # noqa: E402

K = 50
US = "busi_grouped"


def build_maps(mammo, seed, rule):
    """Same construction as scripts/eval_crosspair.py main() (maps and the pairing_maps.csv frame)."""
    ds_m = build_dataset(mammo, "test")
    ds_u = build_dataset(US, "test")
    y = ds_m.labels.astype(int)
    labels_u = ds_u.labels.astype(int)
    own = PseudoPairDataset(mammo, US, "test", seed=seed, pair_mode=rule)
    aligned = PseudoPairDataset(mammo, US, "test", seed=seed, pair_mode="aligned")
    u_own = np.array([q[1] for q in own.pairs])
    u_L = np.array([q[1] for q in aligned.pairs])
    u_R = [np.random.RandomState(1000 + k).choice(len(ds_u), len(y)) for k in range(1, K + 1)]
    rs = np.random.RandomState(999)
    pools = {c: np.where(labels_u == c)[0] for c in (0, 1)}
    u_C = np.array([rs.choice(pools[1 - c]) for c in y])
    files_m = ds_m.df["output_path"].map(lambda s: Path(s).name).values
    files_u = ds_u.df["filename"].values
    pid = ds_m.df["patient_id"].values
    maps = {"own": u_own, "L": u_L, "C": u_C, **{f"R{k}": u for k, u in enumerate(u_R, 1)}}
    df = (pd.DataFrame({c: files_u[u] for c, u in maps.items()})
          .assign(patient_id=pid, mammo_file=files_m, label=y))
    df.index.name = "case"
    return df


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frames_equal(a, b, cols):
    a = a[cols].astype(str).reset_index(drop=True)
    b = b[cols].astype(str).reset_index(drop=True)
    if a.shape != b.shape:
        return False, f"shape {a.shape} vs {b.shape}"
    bad = (a != b)
    if bad.values.any():
        r, c = np.argwhere(bad.values)[0]
        return False, f"{int(bad.values.sum())} cells differ; first at row {r}, column {cols[c]}"
    return True, "identical"


def main():
    xp = ROOT / "results" / "crosspair"
    report = {"validation": {}, "reconstructed": {}, "all_validations_pass": None}
    cache = {}

    def maps(mammo, seed, rule):
        if (mammo, seed, rule) not in cache:
            cache[(mammo, seed, rule)] = build_maps(mammo, seed, rule)
        return cache[(mammo, seed, rule)]

    # 1. Validate against run-time archives (crosspair: every column; D4: L, C, R1..R50).
    to_reconstruct = []
    for d in sorted(p for p in xp.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        mammo, seed, rule = s["mammo"], int(s["seed"]), s["train_rule"]
        if (d / "pairing_maps.csv").exists():
            arch = pd.read_csv(d / "pairing_maps.csv")
            regen = maps(mammo, seed, rule)
            ok, msg = frames_equal(arch, regen.reset_index(), list(arch.columns))
            report["validation"][d.name] = {"source": "crosspair archive", "pass": ok, "detail": msg,
                                            "columns": len(arch.columns), "rows": len(arch)}
        else:
            to_reconstruct.append((d, mammo, seed, rule))
    for d in sorted((ROOT / "results" / "d4").glob("*_K50")):
        long = pd.read_csv(d / "predictions.csv")
        mammo = "cbis_calcs" if d.name.startswith("cbis_calcs") else "cbis_masses"
        seed = int(d.name.split("_s")[1].split("_")[0])
        conds = ["L", "C"] + [f"R{k}" for k in range(1, K + 1)]
        wide = (long[long["condition"].isin(conds)].pivot(index="case", columns="condition", values="us_file")
                .sort_index())
        first = long[long["condition"] == "L"].set_index("case").sort_index()
        wide["patient_id"], wide["mammo_file"], wide["label"] = first["patient_id"], first["mammo_file"], first["label"]
        regen = maps(mammo, seed, "aligned")
        cols = conds + ["patient_id", "mammo_file", "label"]
        ok, msg = frames_equal(wide.reset_index(), regen.reset_index(), ["case"] + cols)
        report["validation"][f"d4/{d.name}"] = {"source": "D4 original (predictions.csv)", "pass": ok,
                                                "detail": msg, "columns": len(cols) + 1, "rows": len(wide)}

    n_val = len(report["validation"])
    all_ok = n_val > 0 and all(v["pass"] for v in report["validation"].values())
    report["all_validations_pass"] = all_ok
    print(f"validations: {sum(v['pass'] for v in report['validation'].values())}/{n_val} pass")
    for k, v in report["validation"].items():
        if not v["pass"]:
            print("  FAIL", k, v["detail"])

    # 2. Reconstruct only if every validation passed; also check row order against the saved predictions.
    if all_ok:
        for d, mammo, seed, rule in to_reconstruct:
            regen = maps(mammo, seed, rule)
            pw = pd.read_csv(d / "predictions_wide.csv")
            order_ok, msg = frames_equal(pw, regen.reset_index(), ["case", "patient_id", "label"])
            entry = {"mammo": mammo, "seed": seed, "train_rule": rule, "order_matches_predictions_wide": order_ok,
                     "detail": msg}
            if order_ok:
                out = d / "pairing_maps_reconstructed.csv"
                regen.assign(reconstructed=True).to_csv(out)
                entry["file"] = str(out.relative_to(ROOT))
            report["reconstructed"][d.name] = entry
        print(f"reconstructed: {sum(1 for e in report['reconstructed'].values() if 'file' in e)}"
              f"/{len(to_reconstruct)} (row order checked against predictions_wide.csv)")
    else:
        print("validation failed; nothing reconstructed")

    report["provenance"] = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "status": "reconstructed (model-free); not an original run-time artifact",
        "K": K, "us": US, "R_seeds": "RandomState(1000 + k), k = 1..50", "C_seed": "RandomState(999)",
        "own_L_seed": "PseudoPairDataset(seed = run seed)",
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [
            ROOT / "data/splits/busi_grouped_splits.csv", ROOT / "data/splits/cbis_calcs_splits.csv",
            ROOT / "data/splits/cbis_masses_splits.csv", ROOT / "src/data/pseudo_pair_loader.py",
            ROOT / "src/data/datasets.py", ROOT / "scripts/eval_crosspair.py", Path(__file__)]},
    }
    (xp / "pairing_maps_reconstruction.json").write_text(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
