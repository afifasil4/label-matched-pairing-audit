"""
Real-plan validator tests for scripts/busbra_queue.py: CPU only, temporary folders, no training and no GPU. They need
the three split files, the normalisation stats and, for part (3), saved results of the primary analysis; these files
are not in this package.

A complete set of BUS-BRA artifacts is built in a temporary root holding copies of the three frozen split files and
the normalisation stats of the three datasets:
  - unimodal predictions written by the real exporter (src/data/prediction_io.export_test_predictions) from the
    dataset frame the training loader uses (build_dataset);
  - the competence summary written by the real script, run as the queue runs it (scripts/busbra_us_competence.py);
  - fusion predictions/results and cross-evaluation archives synthesised in the formats train_baselines.py and
    eval_crosspair.py write (same arrays, columns, index label, JSON fields and validity logic; scores synthetic);
  - the leakage-control summary written by the real secondary() of scripts/eval_leakage_control.py, with the
    bootstrap shortened to 200 replicates for speed (no validator depends on that file's replicate count);
  - weights as real torch archives (torch.save of a tiny state dict).
Then (1) every validator of the real plan (busbra_steps()) accepts the complete set, and the engine skips all 15
steps without running anything; (2) each malformed variant is rejected by the validator of its own step, for the
expected reason, and legitimate false flags are accepted; (3) positive controls on real archived artifacts of the
primary analysis (read-only) show that the fusion-prediction, weights and cross-evaluation-table validators accept
actual writer output.

Usage (from breast_fusion/):  python scripts/test_busbra_artifacts.py
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import busbra_queue as Q  # noqa: E402
from src.data.datasets import build_dataset  # noqa: E402
from src.data.prediction_io import export_test_predictions  # noqa: E402

SEED, US, K = Q.SEED, Q.US, Q.K
UNI = f"checkpoints/p1r_busbra_unimodal_s{SEED}/{US}"
results = []


def check(name, cond, detail=None):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"\n       {detail}" if detail and not cond else ""))


def problems(root, step_name):
    st = next(s for s in Q.busbra_steps() if s["name"] == step_name)
    out = []
    for v in st["validate"]:
        try:
            m = v(root)
        except Exception as e:  # as in the engine
            m = f"validator error: {type(e).__name__}: {e}"
        if m:
            out.append(m)
    return out


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def weights(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": {"w": torch.zeros(4)}, "epoch": 1}, path)


def synth(rng, y, signal):
    return np.clip(signal * y + rng.uniform(0, 1 - signal, len(y)), 0, 1).astype(np.float32)


def crosspair_archive(root, rng, model, task, rule, ds_m, ds_u):
    """Written as eval_crosspair.py writes it (columns, order, index label, summary fields, validity logic)."""
    out = root / f"results/crosspair/{model}_{task}_s{SEED}_{rule}_{US}_K{K}"
    out.mkdir(parents=True, exist_ok=True)
    y, pid = ds_m.labels.astype(int), ds_m.df["patient_id"].values
    y_u, n, nu = ds_u.labels.astype(int), len(ds_m), len(ds_u)
    pools = {c: np.where(y_u == c)[0] for c in (0, 1)}
    u_L = np.array([rng.choice(pools[c]) for c in y])
    u_R = [np.random.RandomState(1000 + k).choice(nu, n) for k in range(1, K + 1)]
    rs = np.random.RandomState(999)
    u_C = np.array([rs.choice(pools[1 - c]) for c in y])
    u_own = u_L if rule == "aligned" else u_R[0]
    maps = {"own": u_own, "L": u_L, "C": u_C, **{f"R{k}": u for k, u in enumerate(u_R, 1)}}
    sig = 0.02 if (model, rule) == ("concat", "random") else 0.2  # weak random-rule concat: non-competent cells
    p = {c: np.clip(sig * y + 0.2 * y_u[u] + rng.uniform(0, 0.6, n), 0, 1).astype(np.float32) for c, u in maps.items()}
    p["M"] = synth(rng, y, 0.2)
    auc = {c: roc_auc_score(y, s) for c, s in p.items()}
    r = np.array([auc[f"R{k}"] for k in range(1, K + 1)])
    A_L, A_R, A_M = auc["L"], float(r.mean()), auc["M"]
    D, G = A_L - A_R, A_R - A_M
    competent = None if model == "late_fusion" else bool(auc["own"] >= 0.65)
    summary = {
        "model": model, "mammo": task, "us": US, "seed": SEED, "train_rule": rule,
        "n_images": n, "n_patients": int(len(np.unique(pid))), "K": K,
        "A_own": auc["own"], "A_L": A_L, "A_R": A_R, "A_R_mc_se": float(r.std(ddof=1) / np.sqrt(K)),
        "A_C": auc["C"], "A_M": A_M, "D": D, "D_CI95": [D - 0.05, D + 0.05], "D_CI90": [D - 0.04, D + 0.04],
        "A_R_minus_A_M": G, "A_R_minus_A_M_CI90": [G - 0.04, G + 0.04],
        "checks": {"own_rule_reproduces_training_report": True, "own_minus_reported": 0.0},
        "verdict": {"inflation_CI95_above_0": bool(D - 0.05 > 0), "material_inflation_lower95_above_margin": bool(D - 0.05 > 0.02),
                    "no_material_inflation_CI90_within_margin": False, "return_to_standalone_CI90_within_margin": False},
        "A_R_mc_se_within_limit": True,
        "bootstrap": {"replicates": 5000, "single_class_skipped": 0, "rng": 20261007},
        "env": {"torch": torch.__version__}, "pairing_maps_archived_at_run_time": True,
        "competent_own_rule_auroc_ge_0.65": competent,
        "valid_for_interpretation": competent is not False,
        "provenance_tolerance": 1e-6,  # eval_d4_repairing.TOL, as eval_crosspair.py records it
    }
    files_m = ds_m.df["output_path"].map(lambda s: Path(s).name).values
    files_u = ds_u.df["filename"].values
    pd.DataFrame({c: s for c, s in p.items()}).assign(label=y, patient_id=pid).to_csv(
        out / "predictions_wide.csv", index_label="case")
    pd.DataFrame({c: files_u[u] for c, u in maps.items()}).assign(patient_id=pid, mammo_file=files_m, label=y).to_csv(
        out / "pairing_maps.csv", index_label="case")
    write_json(out / "summary.json", summary)
    return summary


def build(root):
    for f in ("data/splits/busbra_splits.csv", "data/splits/cbis_calcs_splits.csv",
              "data/splits/cbis_masses_splits.csv", "data/processed/busbra/norm_stats.txt",
              "data/processed/cbis_calcs/norm_stats.txt", "data/processed/cbis_masses/norm_stats.txt"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, root / f)
    (root / "PROTO.md").write_text("# fixture\n\n**Status: FROZEN (test fixture)**\n")
    rng = np.random.default_rng(20261010)
    data = str(root / "data")

    ds_u = build_dataset(US, "test", data_root=data)  # the frame train_unimodal.py exports from
    y_u = ds_u.labels.astype(int)
    s_u, v_u = synth(rng, y_u, 0.15), rng.uniform(0.1, 0.6, len(y_u)).astype(np.float32)
    (root / UNI).mkdir(parents=True, exist_ok=True)
    export_test_predictions(root / UNI / "test_predictions.npz", ds_u.df, y_u, s_u, v_u)
    weights(root / UNI / "best_model.pt")
    write_json(root / UNI / "test_results.json", {"dataset": US, "auroc": float(roc_auc_score(y_u, s_u)),
                                                  "auroc_ci": [0.5, 0.9], "args": {"dataset": US, "seed": SEED}})
    r = subprocess.run([sys.executable, str(ROOT / "scripts/busbra_us_competence.py"), "--seed", str(SEED)],
                       cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"busbra_us_competence.py failed:\n{r.stderr}")

    cells = {}
    for task in Q.TASKS:
        ds_m = build_dataset(task, "test", data_root=data)
        y, n = ds_m.labels.astype(int), len(ds_m)
        lf = root / f"checkpoints/p1r_busbra_aligned_s{SEED}/late_fusion_{task}+{US}"
        p_lf = synth(rng, y, 0.3)
        lf.mkdir(parents=True, exist_ok=True)
        np.savez(lf / "test_predictions.npz", y_true=y, probs_f=p_lf, vac_f=rng.uniform(0.1, 0.6, n).astype(np.float32))
        write_json(lf / "test_results.json", {
            "model": "late_fusion", "experiment": f"{task}+{US}", "auroc_fused": float(roc_auc_score(y, p_lf)),
            "auroc_ci": [0.5, 0.9], "mammo_ckpt": str(Path(f"checkpoints/unimodal_s{SEED}") / task / "best_model.pt"),
            "us_ckpt": str(Path(f"checkpoints/p1r_busbra_unimodal_s{SEED}") / US / "best_model.pt"),
            "args": {"model": "late_fusion", "mammo_dataset": task, "us_dataset": US, "seed": SEED, "random_us": False}})
        for rule in ("aligned", "random"):
            cc = root / f"checkpoints/p1r_busbra_{rule}_s{SEED}/concat_{task}+{US}"
            p_cc = synth(rng, y, 0.3 if rule == "aligned" else 0.05)
            cc.mkdir(parents=True, exist_ok=True)
            np.savez(cc / "test_predictions.npz", y_true=y, probs_f=p_cc,
                     vac_f=rng.uniform(0.1, 0.6, n).astype(np.float32),
                     gate_m=np.full(n, 0.5, np.float32), gate_u=np.full(n, 0.5, np.float32))
            weights(cc / "best_model.pt")
            write_json(cc / "test_results.json", {
                "model": "concat", "experiment": f"{task}+{US}", "auroc_fused": float(roc_auc_score(y, p_cc)),
                "auroc_ci": [0.5, 0.9], "best_val_auroc": 0.7,
                "args": {"model": "concat", "mammo_dataset": task, "us_dataset": US, "seed": SEED,
                         "random_us": rule == "random"}})
        for model, rule in (("late_fusion", "aligned"), ("concat", "aligned"), ("concat", "random")):
            cells[(model, task, rule)] = crosspair_archive(root, rng, model, task, rule, ds_m, ds_u)

    import eval_leakage_control as E  # the real reader and estimator; bootstrap shortened for test speed
    E.N_BOOT = 200
    cwd = os.getcwd()
    os.chdir(root)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            E.secondary(US, SEED)
    finally:
        os.chdir(cwd)
    return cells


@contextlib.contextmanager
def mutated(root, rel, fn):
    p = root / rel
    backup = p.read_bytes()
    try:
        fn(p)
        yield
    finally:
        p.write_bytes(backup)


def json_edit(edit):
    def fn(p):
        d = json.loads(p.read_text())
        edit(d)
        p.write_text(json.dumps(d))
    return fn


def npz_edit(edit):
    def fn(p):
        with np.load(p) as z:
            a = {k: z[k] for k in z.files}
        edit(a)
        np.savez(p, **a)
    return fn


def csv_edit(edit):
    def fn(p):
        edit(pd.read_csv(p)).to_csv(p, index=False)
    return fn


def truncate(p):
    p.write_bytes(p.read_bytes()[: p.stat().st_size // 2])


def empty(p):
    p.write_bytes(b"")


def rejects(root, step, rel, fn, label, expect):
    with mutated(root, rel, fn):
        pr = problems(root, step)
    ok = bool(pr) and any(expect.lower() in m.lower() for m in pr)
    check(f"rejected: {label}", ok, detail=pr or "no problem reported")


def accepts(root, step, rel, fn, label):
    with mutated(root, rel, fn):
        pr = problems(root, step)
    check(f"accepted: {label}", not pr, detail=pr)


def _parts(path_keys):  # a tuple names keys that contain dots
    return list(path_keys) if isinstance(path_keys, tuple) else path_keys.split(".")


def set_key(path_keys, value):
    def edit(d):
        *parents, last = _parts(path_keys)
        for k in parents:
            d = d[k]
        d[last] = value
    return edit


def del_key(path_keys):
    def edit(d):
        *parents, last = _parts(path_keys)
        for k in parents:
            d = d[k]
        del d[last]
    return edit


def main():
    root = Path(tempfile.mkdtemp())
    try:
        return run_checks(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_checks(root):
    cells = build(root)
    steps = Q.busbra_steps()

    # (1) the complete set
    bad = {st["name"]: problems(root, st["name"]) for st in steps}
    bad = {k: v for k, v in bad.items() if v}
    check(f"all {len(steps)} real-plan steps validate on the complete artifact set", not bad, detail=bad)
    comp = json.loads((root / "results/busbra_us_competence.json").read_text())
    check("competence written by the real script from the real export; a benchmark miss (benchmark_met false) "
          "validates", comp["benchmark_met"] is False and not problems(root, steps[1]["name"]),
          detail=comp)
    lcs = json.loads((root / "results/leakage_control_busbra/summary.json").read_text())
    check("leakage control written by the real reader from the real export and the archives validates",
          not problems(root, "leakage control busbra"))
    invalid = [k for k, s in cells.items() if s["valid_for_interpretation"] is False]
    check(f"fixture includes legitimately non-valid cells (incompetent concat: {invalid}) and they validate",
          bool(invalid) and all(not problems(root, f"crosspair {m} {t} {r}") for m, t, r in invalid))

    def must_not_run(cmd, **kw):
        raise AssertionError(f"ran {cmd}")
    rc = Q.run_queue(root, Q.busbra_steps(), lambda r: {}, lambda: {"python": "fixture"}, "PROTO.md",
                     "manifest.json", "status.json", Q.Log(root / "log.txt"), runner=must_not_run)
    check("engine with the real plan: all 15 steps skipped, nothing run, COMPLETE",
          rc == 0 and Q.read_json(root / "status.json")["status"] == "COMPLETE")

    # (2) malformed artifacts, each against the validators of its own step
    u, un = f"{UNI}/test_predictions.npz", "unimodal busbra"

    def object_case(a):
        a["case"] = np.array([str(c) for c in a["case"]], dtype=object)  # saved by numpy as a pickled array
    rejects(root, un, u, npz_edit(object_case), "unimodal NPZ with an object-dtype Case array", "allow_pickle")
    rejects(root, un, u, truncate, "truncated unimodal NPZ", "validator error")
    rejects(root, un, u, empty, "empty unimodal NPZ", "validator error")
    rejects(root, un, u, npz_edit(lambda a: a.pop("case")), "unimodal NPZ without the case array", "missing arrays")

    def nan_score(a):
        a["y_score"][3] = np.nan
    rejects(root, un, u, npz_edit(nan_score), "unimodal NPZ with a NaN score", "non-finite")

    def dup_key(a):
        a["key"][1] = a["key"][0]
    rejects(root, un, u, npz_edit(dup_key), "unimodal NPZ with a duplicate file key", "duplicate keys")

    def shuffle_scores(a):
        a["y_score"] = np.random.default_rng(1).permutation(a["y_score"])
    rejects(root, un, u, npz_edit(shuffle_scores), "unimodal scores shuffled across records (AUROC changes)",
            "AUROC differs")
    rejects(root, un, f"{UNI}/test_results.json", json_edit(set_key("args.seed", 2027)),
            "unimodal results with the wrong seed", "args.seed")
    rejects(root, un, f"{UNI}/test_results.json", json_edit(del_key("auroc")),
            "unimodal results without auroc", "auroc missing")
    rejects(root, un, f"{UNI}/best_model.pt", empty, "empty unimodal weights", "missing or empty")
    rejects(root, un, f"{UNI}/best_model.pt", truncate, "truncated unimodal weights", "not a complete torch archive")

    cn, cj = steps[1]["name"], "results/busbra_us_competence.json"
    rejects(root, cn, cj, json_edit(del_key("auroc_CI95_case_clustered")), "competence without its interval",
            "auroc_CI95_case_clustered missing")
    rejects(root, cn, cj, json_edit(set_key("auroc", 0.99)), "competence AUROC not matching the unimodal run",
            "does not match")
    rejects(root, cn, cj, json_edit(set_key("bootstrap.replicates", 200)), "competence with the wrong replicate count",
            "bootstrap.replicates")

    task = "cbis_calcs"
    lf = f"checkpoints/p1r_busbra_aligned_s{SEED}/late_fusion_{task}+{US}"
    ln = f"late_fusion {task}"
    rejects(root, ln, f"{lf}/test_results.json",
            json_edit(set_key("us_ckpt", "checkpoints\\p1r_unimodal_s2026\\busi_grouped\\best_model.pt")),
            "late averaging that used the BUSI ultrasound model", "us_ckpt")
    rejects(root, ln, f"{lf}/test_predictions.npz", npz_edit(lambda a: a.pop("vac_f")),
            "late-averaging NPZ without vac_f", "missing arrays")

    def reverse_labels(a):
        a["y_true"] = a["y_true"][::-1].copy()
    rejects(root, ln, f"{lf}/test_predictions.npz", npz_edit(reverse_labels), "late-averaging labels out of split order",
            "y_true differs")

    def short(a):
        for k in a:
            a[k] = a[k][:-1]
    rejects(root, ln, f"{lf}/test_predictions.npz", npz_edit(short), "late-averaging NPZ one row short", "not 1-D")

    def out_of_range(a):
        a["probs_f"][0] = 1.5
    rejects(root, ln, f"{lf}/test_predictions.npz", npz_edit(out_of_range), "late-averaging score outside [0, 1]",
            "outside [0, 1]")

    cc = f"checkpoints/p1r_busbra_random_s{SEED}/concat_{task}+{US}"
    ccn = f"concat {task} random"
    rejects(root, ccn, f"{cc}/best_model.pt", empty, "empty concat weights (eval_crosspair.py needs them)",
            "missing or empty")

    def object_gate(a):
        a["gate_m"] = a["gate_m"].astype(object)
    rejects(root, ccn, f"{cc}/test_predictions.npz", npz_edit(object_gate), "concat NPZ with a pickled array",
            "allow_pickle")
    rejects(root, ccn, f"{cc}/test_results.json", json_edit(set_key("args.random_us", False)),
            "concat results from the other training rule", "args.random_us")

    model, rule = "concat", "aligned"
    out = f"results/crosspair/{model}_{task}_s{SEED}_{rule}_{US}_K{K}"
    xn = f"crosspair {model} {task} {rule}"
    sj, pw, pm = f"{out}/summary.json", f"{out}/predictions_wide.csv", f"{out}/pairing_maps.csv"
    rejects(root, xn, sj, json_edit(del_key("D_CI95")), "cross-evaluation summary without D_CI95", "D_CI95 missing")
    rejects(root, xn, sj, json_edit(lambda d: d.update(D_CI95=d["D_CI95"][::-1])), "reversed D_CI95",
            "D_CI95 missing or not interval")
    rejects(root, xn, sj, json_edit(del_key("valid_for_interpretation")), "summary without the validity flag",
            "valid_for_interpretation missing")
    accepts(root, xn, sj, json_edit(set_key("valid_for_interpretation", False)),
            "summary with valid_for_interpretation false (a legitimate result)")
    rejects(root, xn, sj, json_edit(set_key(("competent_own_rule_auroc_ge_0.65",), None)),
            "concat summary without a competence verdict", "competent_own_rule_auroc_ge_0.65 missing or not bool")
    rejects(root, xn, sj, json_edit(del_key(("competent_own_rule_auroc_ge_0.65",))),
            "concat summary missing the competence key", "competent_own_rule_auroc_ge_0.65 missing")
    rejects(root, xn, sj, json_edit(lambda d: d.update(A_L=d["A_L"] + 0.01)),
            "summary A_L not matching the archived scores", "differ from predictions_wide.csv")
    rejects(root, xn, sj, json_edit(set_key("n_images", 325)), "summary with the wrong test-set size", "n_images")
    rejects(root, xn, sj, json_edit(set_key("provenance_tolerance", 1e-4)),
            "summary with a widened provenance tolerance (frozen at 1e-6)", "provenance_tolerance")
    rejects(root, xn, pw, csv_edit(lambda d: d.drop(columns=["R50"])), "predictions without R50",
            "missing columns ['R50']")
    rejects(root, xn, pw, csv_edit(lambda d: d.assign(R51=d["R1"])), "predictions with an extra R51",
            "not exactly R1..R50")
    rejects(root, xn, pw, csv_edit(lambda d: d.iloc[:-1]), "predictions one row short", "cases are not")

    def nan_cell(d):
        d.loc[5, "L"] = np.nan
        return d
    rejects(root, xn, pw, csv_edit(nan_cell), "predictions with a missing score", "not finite probabilities")

    def unknown_donor(d):
        d.loc[7, "R3"] = "bus_9999-l.png"
        return d
    rejects(root, xn, pm, csv_edit(unknown_donor), "pairing map naming an unknown ultrasound image",
            f"not a {US} test image")

    def flip_label(d):
        d.loc[2, "label"] = 1 - d.loc[2, "label"]
        return d
    rejects(root, xn, pm, csv_edit(flip_label), "pairing map with a flipped label", "labels or patients differ")

    def dup_case(d):
        d.loc[4, "case"] = 3
        return d
    rejects(root, xn, pm, csv_edit(dup_case), "pairing map with a duplicated case", "cases are not")
    lfx = f"results/crosspair/late_fusion_{task}_s{SEED}_aligned_{US}_K{K}/summary.json"
    rejects(root, f"crosspair late_fusion {task} aligned", lfx,
            json_edit(set_key(("competent_own_rule_auroc_ge_0.65",), True)),
            "late-averaging summary with a competence verdict (not applicable)", "not null")

    lc, lcn = "results/leakage_control_busbra/summary.json", "leakage control busbra"
    rejects(root, lcn, lc, json_edit(del_key("cbis_masses")), "leakage control without the masses block", "cbis_masses")
    accepts(root, lcn, lc, json_edit(set_key(f"{task}.source_valid_for_interpretation", False)),
            "leakage control propagating a false source-validity flag")
    rejects(root, lcn, lc, json_edit(del_key(f"{task}.source_valid_for_interpretation")),
            "leakage control without the source-validity flag", "source_valid_for_interpretation missing")
    rejects(root, lcn, lc, json_edit(set_key(f"{task}.L_minus_mammo_CI95", ["a", "b"])),
            "leakage control with a non-numeric interval", "L_minus_mammo_CI95 missing or not interval")
    rejects(root, lcn, lc,
            json_edit(set_key(f"{task}.source", f"results\\crosspair\\late_fusion_{task}_s{SEED}_aligned_K50")),
            "leakage control computed from the BUSI archive", "source")

    before = (root / pw).read_bytes()
    with mutated(root, pw, csv_edit(lambda d: d.iloc[:-1])):
        damaged = (root / pw).read_bytes()
        rc = Q.run_queue(root, Q.busbra_steps(), lambda r: {}, lambda: {"python": "fixture"}, "PROTO.md",
                         "manifest.json", "status.json", Q.Log(root / "log.txt"), runner=must_not_run)
        st = Q.read_json(root / "status.json")
        untouched = (root / pw).read_bytes() == damaged
    check("engine with the real plan: an invalid archive stops the queue (exit 1, INCOMPLETE), nothing rerun or "
          "overwritten", rc == 1 and st["status"] == "INCOMPLETE" and xn in st["reason"] and untouched)
    check("fixture restored after mutations", (root / pw).read_bytes() == before)

    # (3) positive controls: real archived artifacts of the primary analysis (read-only)
    for d in sorted(p.parent for p in (ROOT / "results/crosspair").glob("*/pairing_maps.csv")):
        t = "cbis_calcs" if "cbis_calcs" in d.name else "cbis_masses"
        msg = Q.v_crosspair_tables(d.relative_to(ROOT).as_posix(), t, us="busi_grouped")(ROOT)
        check(f"real eval_crosspair.py archive accepted: {d.name}", msg is None, detail=msg)
    for run, arrays in ((f"checkpoints/p1r_aligned_s{SEED}/concat_cbis_calcs+busi_grouped",
                         ["y_true", "probs_f", "vac_f", "gate_m", "gate_u"]),
                        (f"checkpoints/p1r_random_s{SEED}/concat_cbis_masses+busi_grouped",
                         ["y_true", "probs_f", "vac_f", "gate_m", "gate_u"]),
                        (f"checkpoints/p1r_aligned_s{SEED}/late_fusion_cbis_calcs+busi_grouped",
                         ["y_true", "probs_f", "vac_f"])):
        t = "cbis_calcs" if "cbis_calcs" in run else "cbis_masses"
        msg = Q.v_npz(f"{run}/test_predictions.npz", arrays, t, f"{run}/test_results.json")(ROOT)
        check(f"real train_baselines.py predictions accepted: {run.split('/')[-1]}", msg is None, detail=msg)
    msg = Q.v_weights(f"checkpoints/unimodal_s{SEED}/cbis_calcs/best_model.pt")(ROOT)
    check("real checkpoint accepted as a complete torch archive (not loaded)", msg is None, detail=msg)

    n_fail = sum(1 for _, ok in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
