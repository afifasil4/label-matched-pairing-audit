"""
Partial label matching (O2), computed from saved scores (Paper1/PARTIAL_MATCHING_PROTOCOL.md).

The protocol names 40 evaluations. The corrected analyses have 48, because MobileNetV3 is evaluated at all three seeds
instead of seed 2026 only; the 40 of the original analysis are also written on their own.

Refuses to run unless results/partial_matching/batch_check.json exists and passed for every model class. The
protocol's direct-inference branch for a failed check is not implemented. Refuses to overwrite.

For each of the 48 evaluations (6 of the fixed-model re-pairing test D4, 30 Swin and 12 MobileNetV3 cross-evaluations;
the list is asserted exactly), with L = label-matched partners and R_r = label-independent map r:
  u[r] = default_rng([20261009, t, r]).random(n_t), r = 1..50, t = 0 (calcifications) / 1 (masses); shared by all runs
  of a task and nested over p; s_i(p, r) = L_i if u[r, i] < p else R_{r,i};
  a_r(p) = AUROC(y, s(p, r)); d_r(p) = a_r(p) - a_r(0); A(p) = mean_r a_r(p); Delta(p) = mean_r d_r(p);
  MCSE_A(p) = SD_r a_r(p) / sqrt(50); MCSE_Delta(p) = SD_r d_r(p) / sqrt(50) (ddof = 1);
  identity test: A(0) = primary A_R and A(1) = primary A_L to 1e-12;
  patient-cluster bootstrap with the primary recipe (sorted unique patients, draws with replacement from
  default_rng(20261007), rows concatenated in draw order, single-class draws skipped, 5,000 accepted); within each
  draw A(p) and Delta(p) = A(p) - A(0); pointwise percentile 95% intervals; SHA-256 of the drawn patient-index arrays;
  realised L-rule fraction and partner-label agreement per p (mean and range over r) beside their expected values;
  optional descriptive marker: smallest grid p with point Delta(p) > 0.02, with any later re-crossing.

Outputs results/partial_matching/: masks_<task>.npz, <run>/curve.csv, <run>/summary.json (atomic),
bootstrap_draws_sha256.json, summary_all.json (all 48, atomic), summary_original_40.json (the 40 evaluations of the
original analysis, written last, atomic).
Usage (from breast_fusion/):  python scripts/eval_partial_matching.py
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.data.datasets import build_dataset  # noqa: E402

OUT = ROOT / "results/partial_matching"
P = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
K, N_BOOT, MARGIN = 50, 5000, 0.02
TASKS = {"cbis_calcs": 0, "cbis_masses": 1}
SEEDS = (2026, 2027, 2028)


def auc_cols(y, S):
    """AUROC of every column of S (n x m) against binary y; Mann-Whitney with average ranks for ties."""
    r = rankdata(S, axis=0)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def weighted_auc_batch(y, s, W):
    """AUROC of the score vector s (n,) under every row of multiplicity weights W (B x n). Equals the AUROC computed
    on the rows repeated W[b, i] times (Mann-Whitney with ties counted 1/2): the patient-cluster bootstrap draws whole
    patients, so each drawn sample is the case list with patient multiplicities. Exact up to floating rounding."""
    pos = y == 1
    sp, sn = s[pos], s[~pos]
    M = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
    Wp, Wn = W[:, pos], W[:, ~pos]
    return ((Wp @ M) * Wn).sum(axis=1) / (Wp.sum(axis=1) * Wn.sum(axis=1))


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def load_runs():
    """Exact 48-run manifest -> {run: dict(task, L, R (n x K), y, pid, files, donors_L, donors_R, primary A_L/A_R)}."""
    runs = {}
    for t in TASKS:
        for s in SEEDS:
            d = ROOT / f"results/d4/{t}_s{s}_K50"
            pr = pd.read_csv(d / "predictions.csv")
            sm = json.loads((d / "summary.json").read_text())
            conds = ["L"] + [f"R{k}" for k in range(1, K + 1)]
            pr = pr[pr["condition"].isin(conds)]
            sc = pr.pivot(index="case", columns="condition", values="p_malignant").sort_index()
            us = pr.pivot(index="case", columns="condition", values="us_file").sort_index()
            first = pr[pr["condition"] == "L"].set_index("case").sort_index()
            runs[f"d4_{t}_s{s}"] = dict(task=t, group="D4 nominal mammography-only (label-matched training)",
                                        L=sc["L"].values, R=sc[conds[1:]].values, y=first["label"].values,
                                        pid=first["patient_id"].values, files=first["mammo_file"].values,
                                        dL=us["L"].values, dR=us[conds[1:]].values,
                                        A_L=sm["A_L"], A_R=sm["A_R"], source=str(d.relative_to(ROOT)))
    expected = {(m, t, s, ru) for t in TASKS for s in SEEDS for m in ("concat", "trusted_mv") for ru in ("aligned", "random")}
    expected |= {("late_fusion", t, s, "aligned") for t in TASKS for s in SEEDS}
    expected |= {("mnv3_concat_ce", t, s, ru) for t in TASKS for s in SEEDS for ru in ("aligned", "random")}
    seen = set()
    for d in sorted((ROOT / "results/crosspair").iterdir()):
        if not (d / "summary.json").exists():
            continue
        sm = json.loads((d / "summary.json").read_text())
        if sm.get("us", "busi_grouped") != "busi_grouped":
            continue
        key = (sm["model"], sm["mammo"], int(sm["seed"]), sm["train_rule"])
        assert key not in seen and int(sm["K"]) == K, f"duplicate or wrong K: {d}"
        seen.add(key)
        pw = pd.read_csv(d / "predictions_wide.csv").sort_values("case").set_index("case")
        mf = d / "pairing_maps.csv" if (d / "pairing_maps.csv").exists() else d / "pairing_maps_reconstructed.csv"
        mp = pd.read_csv(mf).sort_values("case").set_index("case")
        assert pw.index.equals(mp.index) and (pw["label"] == mp["label"]).all() and (pw["patient_id"] == mp["patient_id"]).all()
        conds = [f"R{k}" for k in range(1, K + 1)]
        grp = {"late_fusion": "Late averaging (not trained)",
               "mnv3_concat_ce": f"MobileNetV3 fused output, {sm['train_rule']} training"}.get(
            sm["model"], f"Swin-T fused output, {sm['train_rule']} training")
        runs[d.name] = dict(task=sm["mammo"], group=grp, L=pw["L"].values, R=pw[conds].values,
                            y=pw["label"].values, pid=pw["patient_id"].values, files=mp["mammo_file"].values,
                            dL=mp["L"].values, dR=mp[conds].values, A_L=sm["A_L"], A_R=sm["A_R"],
                            source=str(d.relative_to(ROOT)), maps=mf.name)
    assert seen == expected, f"manifest mismatch: missing {expected - seen}, extra {seen - expected}"
    assert len(runs) == 48
    # identical case keys across every run of a task
    for t in TASKS:
        ref = next(r for r in runs.values() if r["task"] == t)
        for name, r in runs.items():
            if r["task"] == t:
                assert (np.array_equal(r["y"], ref["y"]) and np.array_equal(r["pid"].astype(str), ref["pid"].astype(str))
                        and np.array_equal(r["files"].astype(str), ref["files"].astype(str))), f"case keys differ: {name}"
    return runs


def main():
    bc = OUT / "batch_check.json"
    if not bc.exists():
        sys.exit("batch_check.json missing: run scripts/check_batch_independence.py first")
    bcj = json.loads(bc.read_text())
    if not bcj["all_pass"]:
        sys.exit(f"batch check failed for {bcj['failing_classes']}: the direct-inference branch is required")
    for name in ("summary_all.json", "summary_original_40.json"):
        if (OUT / name).exists():
            sys.exit(f"refusing to overwrite results/partial_matching/{name}")
    runs = load_runs()
    ds_u = build_dataset("busi_grouped", "test")
    u_lab = dict(zip(ds_u.df["filename"].values, ds_u.labels.astype(int)))
    pi_U = float(np.mean(ds_u.labels))

    masks = {}
    for t, ti in TASKS.items():
        ref = next(r for r in runs.values() if r["task"] == t)
        n = len(ref["y"])
        u = np.stack([np.random.default_rng([20261009, ti, r]).random(n) for r in range(1, K + 1)])  # K x n
        masks[t] = u
        np.savez(OUT / f"masks_{t}.npz", u=u, seeds=np.array([[20261009, ti, r] for r in range(1, K + 1)]),
                 mammo_file=ref["files"].astype(str), patient_id=ref["pid"].astype(str), label=ref["y"])

    draw_hashes, all_summ = {}, {}
    for name, r in runs.items():
        t, y, L, R = r["task"], r["y"].astype(int), r["L"].astype(np.float64), r["R"].astype(np.float64)
        u = masks[t]
        n = len(y)
        mixed = {p: np.where(u.T < p, L[:, None], R) for p in P}  # n x K each
        a = {p: auc_cols(y, mixed[p]) for p in P}
        d = {p: a[p] - a[0.0] for p in P}
        A0, A1 = a[0.0].mean(), a[1.0].mean()
        ident = {"A0_minus_primary_A_R": float(A0 - r["A_R"]), "A1_minus_primary_A_L": float(A1 - r["A_L"])}
        assert abs(ident["A0_minus_primary_A_R"]) <= 1e-12 and abs(ident["A1_minus_primary_A_L"]) <= 1e-12, (name, ident)

        pi_M = float(y.mean())
        base_agree = pi_M * pi_U + (1 - pi_M) * (1 - pi_U)
        donor_y_L = np.array([u_lab[f] for f in r["dL"]])
        donor_y_R = np.vectorize(u_lab.get)(r["dR"])  # n x K
        realised = {}
        for p in P:
            use_L = u.T < p
            frac = use_L.mean(axis=0)
            agree = (np.where(use_L, donor_y_L[:, None], donor_y_R) == y[:, None]).mean(axis=0)
            realised[p] = dict(L_fraction_expected=p, L_fraction_mean=float(frac.mean()),
                               L_fraction_range=[float(frac.min()), float(frac.max())],
                               agreement_expected=float(p + (1 - p) * base_agree),
                               agreement_mean=float(agree.mean()), agreement_range=[float(agree.min()), float(agree.max())])

        # patient-cluster bootstrap (primary recipe: same draws, same acceptance rule, same order)
        patients = np.unique(r["pid"])
        rows_of = {q: np.where(r["pid"] == q)[0] for q in patients}
        case_patient = np.searchsorted(patients, r["pid"])
        rng = np.random.default_rng(20261007)
        draws, skipped, h = [], 0, hashlib.sha256()
        while len(draws) < N_BOOT:
            draw = rng.choice(patients, len(patients))
            idx = np.concatenate([rows_of[q] for q in draw])
            if len(np.unique(y[idx])) < 2:
                skipped += 1
                continue
            di = np.searchsorted(patients, draw)
            h.update(di.astype(np.int64).tobytes())
            draws.append(di)
        draw_hashes.setdefault(t, set()).add(h.hexdigest())
        # multiplicity of each case in each accepted draw (all images of a drawn patient, once per draw)
        W = np.stack([np.bincount(di, minlength=len(patients))[case_patient] for di in draws]).astype(np.float64)
        boot = {p: (weighted_auc_batch(y, L, W) if p == 1.0  # every column equals L at p = 1
                    else np.mean([weighted_auc_batch(y, mixed[p][:, k], W) for k in range(K)], axis=0)) for p in P}
        # implementation check: weighted form equals AUROC on the concatenated rows (first 20 draws, every p)
        for b in range(20):
            idx = np.concatenate([rows_of[q] for q in patients[draws[b]]])
            for p in P:
                direct = auc_cols(y[idx], mixed[p][idx]).mean()
                assert abs(direct - boot[p][b]) <= 1e-12, (name, p, b, direct, boot[p][b])
        boot_A = {p: boot[p] for p in P}
        boot_D = {p: boot[p] - boot[0.0] for p in P}

        rows, crossing = [], None
        for p in P:
            Dp = float(d[p].mean())
            rows.append({"p": p, "A": float(a[p].mean()),
                         "A_CI95": [float(np.quantile(boot_A[p], .025)), float(np.quantile(boot_A[p], .975))],
                         "Delta": Dp,
                         "Delta_CI95": [float(np.quantile(boot_D[p], .025)), float(np.quantile(boot_D[p], .975))],
                         "MCSE_A": float(a[p].std(ddof=1) / np.sqrt(K)), "MCSE_Delta": float(d[p].std(ddof=1) / np.sqrt(K)),
                         **realised[p]})
        above = [row["Delta"] > MARGIN for row in rows]
        if any(above):
            first = above.index(True)
            crossing = {"first_grid_p_point_Delta_above_0.02": P[first],
                        "later_recrossings_at_p": [P[i] for i in range(first + 1, len(P)) if not above[i]],
                        "note": "descriptive and grid-dependent; not an onset, threshold or test"}
        out_dir = OUT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()} for row in rows]) \
            .to_csv(out_dir / "curve.csv", index=False)
        summ = {"run": name, "task": t, "group": r["group"], "source": r["source"], "maps": r.get("maps", "predictions.csv"),
                "n_images": int(n), "n_patients": int(len(patients)), "K": K, "grid": P, "identity_checks": ident,
                "bootstrap": {"accepted": N_BOOT, "single_class_skipped": skipped, "rng": 20261007,
                              "draws_sha256": h.hexdigest()},
                "pi_M": pi_M, "pi_U": pi_U, "curve": rows, "descriptive_marker": crossing,
                "intervals": "per-run pointwise percentile 95%; conditional on fitted models, donor bank, maps and masks"}
        atomic_json(out_dir / "summary.json", summ)
        all_summ[name] = {"group": r["group"], "task": t,
                          "Delta": {str(row["p"]): row["Delta"] for row in rows},
                          "Delta_CI95": {str(row["p"]): row["Delta_CI95"] for row in rows}}
        print(f"{name:45s} " + " ".join(f"{row['Delta']:+.3f}" for row in rows), flush=True)

    atomic_json(OUT / "bootstrap_draws_sha256.json", {t: sorted(v) for t, v in draw_hashes.items()})
    import scipy
    head = {"protocol": "Paper1/PARTIAL_MATCHING_PROTOCOL.md (frozen 2026-10-10)",
            "route": "saved-score assembly (batch check passed)", "grid": P,
            "numpy": np.__version__, "scipy": scipy.__version__}
    atomic_json(OUT / "summary_all.json", {**head, "runs": all_summ})
    original = {k: v for k, v in all_summ.items() if not k.startswith("mnv3_concat_ce_") or "_s2026_" in k}
    assert len(all_summ) == 48 and len(original) == 40
    atomic_json(OUT / "summary_original_40.json",
                {**head, "selection": "the 40 evaluations of the original analysis: MobileNetV3 at seed 2026 only", "runs": original})
    print("done")


if __name__ == "__main__":
    main()
