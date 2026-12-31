"""
Partner-only control (leakage control), computed from saved outputs (CPU only).

The standalone ultrasound model scores the ultrasound image of each test pseudo-pair, and that
score is evaluated against the MAMMOGRAM's label. The ultrasound image comes from a different
patient, so, apart from chance, an AUROC above 0.5 reflects how the pairing rule chose it. Under
label-matched pairing (L) the score is compared with the standalone mammography model on its own
images (A_M); under the 50 label-independent pairings (R_k) it should fall to about 0.5.

Inputs:
  results/d4/<task>_s<seed>_K50/predictions.csv   pairing maps and mammography-model scores (condition M)
  checkpoints/p1r_unimodal_s<seed>/busi_grouped/test_predictions.npz
      ultrasound-model scores, in busi_grouped test order (unshuffled loader; the labels are compared
      row for row)
Inference: patient-cluster bootstrap, 5,000 replicates, default_rng(20261007), as in the fixed-model
re-pairing test (D4).
Output: results/leakage_control/summary.json (all seeds that have a D4 result).

Usage (from breast_fusion/):
    python scripts/eval_leakage_control.py                      # BUSI, all seeds
    python scripts/eval_leakage_control.py --us busbra --seed 2026
        Second ultrasound source (Paper1/BUSBRA_PROTOCOL.md): maps and mammography scores come from the run-time
        archives of the BUS-BRA late-averaging cross-evaluations (pairing_maps.csv, predictions_wide.csv, joined on
        case); ultrasound scores from checkpoints/p1r_busbra_unimodal_s<seed>/busbra, joined on file name. Output
        results/leakage_control_busbra/summary.json for every seed; refuses to overwrite, so rename the file before
        the next seed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.datasets import build_dataset  # noqa: E402

N_BOOT = 5000


def ci(x, level=0.95):
    a = (1 - level) / 2
    return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def control(y, pid, p_m, pairs):
    """Shared estimator: partner-only AUROC under L and mean over R_k, versus the mammography model."""
    r_keys = sorted((c for c in pairs if c != "L"), key=lambda c: int(c[1:]))
    a_us_L = roc_auc_score(y, pairs["L"])
    a_us_R = float(np.mean([roc_auc_score(y, pairs[c]) for c in r_keys]))
    a_m = roc_auc_score(y, p_m)
    patients = np.unique(pid)
    rows_of = {q: np.where(pid == q)[0] for q in patients}
    rng = np.random.default_rng(20261007)
    diff, us_l, us_r = [], [], []
    while len(diff) < N_BOOT:
        idx = np.concatenate([rows_of[q] for q in rng.choice(patients, len(patients))])
        if len(np.unique(y[idx])) < 2:
            continue
        ul = roc_auc_score(y[idx], pairs["L"][idx])
        diff.append(ul - roc_auc_score(y[idx], p_m[idx]))
        us_l.append(ul)
        us_r.append(np.mean([roc_auc_score(y[idx], pairs[c][idx]) for c in r_keys]))
    return {
        "n_images": int(len(y)), "n_patients": int(len(patients)), "K": len(r_keys),
        "us_model_on_partner_L": a_us_L, "us_model_on_partner_L_CI95": ci(np.array(us_l)),
        "us_model_on_partner_R_mean": a_us_R, "us_model_on_partner_R_CI95": ci(np.array(us_r)),
        "mammo_model_on_own_image": a_m,
        "L_minus_mammo": a_us_L - a_m, "L_minus_mammo_CI95": ci(np.array(diff)),
    }


def secondary(us, seed, K=50):
    out_path = Path(f"results/leakage_control_{us}/summary.json")
    if out_path.exists():
        sys.exit(f"refusing to overwrite {out_path}")
    # Ultrasound scores keyed by file name, with label and Case checked per key (src/data/prediction_io.py); never by
    # position. A permutation of complete keyed records aligns correctly; keys cannot detect scores reassigned to
    # otherwise valid records.
    run = Path(f"checkpoints/p1r_{us}_unimodal_s{seed}/{us}")
    json.loads((run / "test_results.json").read_text())  # completed, readable run required
    from src.data.prediction_io import load_keyed_predictions
    ds_u = build_dataset(us, "test")
    kp = load_keyed_predictions(run / "test_predictions.npz", ds_u.df)
    us_score = dict(zip(kp["filename"], kp["score"]))
    out = {"us": us, "seed": seed, "K": K, "us_scores": str(run)}
    for task in ("cbis_calcs", "cbis_masses"):
        d = Path(f"results/crosspair/late_fusion_{task}_s{seed}_aligned_{us}_K50")
        # The source archive must be complete and belong to this task, ultrasound source, seed, rule and K.
        s = json.loads((d / "summary.json").read_text())
        assert (s["model"], s["mammo"], s.get("us"), int(s["seed"]), s["train_rule"], int(s["K"])) == \
            ("late_fusion", task, us, seed, "aligned", K), f"source archive identity mismatch: {d}"
        maps, pw = pd.read_csv(d / "pairing_maps.csv"), pd.read_csv(d / "predictions_wide.csv")
        expected = ["L"] + [f"R{k}" for k in range(1, K + 1)]
        assert all(c in maps.columns for c in expected), "pairing maps lack L or R1..RK"
        assert sorted(c for c in maps.columns if c.startswith("R") and c[1:].isdigit()) == sorted(expected[1:])
        assert maps["case"].is_unique and pw["case"].is_unique, "case keys not unique"
        j = maps.merge(pw[["case", "M", "label", "patient_id"]], on="case", suffixes=("", "_pw"),
                       how="outer", indicator=True, validate="one_to_one")
        assert (j["_merge"] == "both").all() and len(j) == s["n_images"], "case join incomplete"
        assert (j["label"] == j["label_pw"]).all() and (j["patient_id"] == j["patient_id_pw"]).all()
        j = j.sort_values("case")
        assert all(j[c].isin(us_score.keys()).all() for c in expected), "unknown donor file in maps"
        pairs = {c: j[c].map(us_score).values for c in expected}
        out[task] = control(j["label"].values, j["patient_id"].values, j["M"].values, pairs)
        out[task]["source"] = str(d)
        out[task]["source_valid_for_interpretation"] = s.get("valid_for_interpretation")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, out_path)  # atomic completion marker
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--us", default="busi_grouped")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    if a.us != "busi_grouped":
        secondary(a.us, a.seed)
        return
    ds_u = build_dataset("busi_grouped", "test")
    files_u = ds_u.df["filename"].values
    out = {}
    for task in ("cbis_calcs", "cbis_masses"):
        for seed in (2026, 2027, 2028):
            d4 = Path(f"results/d4/{task}_s{seed}_K50/predictions.csv")
            if not d4.exists():
                continue
            pr = pd.read_csv(d4)
            z = np.load(f"checkpoints/p1r_unimodal_s{seed}/busi_grouped/test_predictions.npz")
            assert np.array_equal(z["y_true"], ds_u.labels)
            us_score = dict(zip(files_u, z["y_score"]))

            m = pr[pr.condition == "M"].sort_values("case")
            y, pid, p_m = m.label.values, m.patient_id.values, m.p_malignant.values
            pairs = {c: pr[pr.condition == c].sort_values("case").us_file.map(us_score).values
                     for c in pr.condition.unique() if c == "L" or (c.startswith("R") and c[1:].isdigit())}
            r_keys = sorted((c for c in pairs if c != "L"), key=lambda c: int(c[1:]))

            a_us_L = roc_auc_score(y, pairs["L"])
            a_us_R = float(np.mean([roc_auc_score(y, pairs[c]) for c in r_keys]))
            a_m = roc_auc_score(y, p_m)

            patients = np.unique(pid)
            rows_of = {q: np.where(pid == q)[0] for q in patients}
            rng = np.random.default_rng(20261007)
            diff, us_l, us_r = [], [], []
            while len(diff) < N_BOOT:
                idx = np.concatenate([rows_of[q] for q in rng.choice(patients, len(patients))])
                if len(np.unique(y[idx])) < 2:
                    continue
                ul = roc_auc_score(y[idx], pairs["L"][idx])
                diff.append(ul - roc_auc_score(y[idx], p_m[idx]))
                us_l.append(ul)
                us_r.append(np.mean([roc_auc_score(y[idx], pairs[c][idx]) for c in r_keys]))
            out[f"{task}_s{seed}"] = {
                "n_images": int(len(y)), "n_patients": int(len(patients)), "K": len(r_keys),
                "us_model_on_partner_L": a_us_L, "us_model_on_partner_L_CI95": ci(np.array(us_l)),
                "us_model_on_partner_R_mean": a_us_R, "us_model_on_partner_R_CI95": ci(np.array(us_r)),
                "mammo_model_on_own_image": a_m,
                "L_minus_mammo": a_us_L - a_m, "L_minus_mammo_CI95": ci(np.array(diff)),
            }
    Path("results/leakage_control").mkdir(parents=True, exist_ok=True)
    with open("results/leakage_control/summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"{'run':18s} {'US on partner (L)':>18} {'US on partner (R)':>18} {'mammo own':>10} {'L - mammo [95% CI]':>24}")
    for k, s in out.items():
        print(f"{k:18s} {s['us_model_on_partner_L']:18.3f} {s['us_model_on_partner_R_mean']:18.3f} "
              f"{s['mammo_model_on_own_image']:10.3f}   {s['L_minus_mammo']:.3f} "
              f"[{s['L_minus_mammo_CI95'][0]:.3f}, {s['L_minus_mammo_CI95'][1]:.3f}]")


if __name__ == "__main__":
    main()
