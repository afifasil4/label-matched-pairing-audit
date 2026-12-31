"""
Run queue of the BUS-BRA replication (O3) with seed 2026 (Paper1/BUSBRA_PROTOCOL.md): executable manifest with
fail-closed safeguards. CORRECTED_RUNS_COMMANDS.csv lists the commands of the corrected analyses.

Guarantees
  - Refuses to start unless the protocol header reads "**Status: FROZEN" (exit 3; only a NOT_STARTED status is
    written).
  - The environment (package versions, CUDA, GPU) is probed in a child process; a probe error or missing CUDA
    device stops the queue before the manifest or any output is written (exit 1).
  - Run manifest results/busbra_run_manifest.json, written once and atomically before the first step: every command,
    SHA-256 of every immutable input (protocol, split, normalisation stats, preprocessing report, the processed
    BUS-BRA images as one tree hash, CBIS splits/stats/checkpoints, all code under src/ and the scripts run), and the
    environment. On every restart the inputs and environment are recomputed and compared; any drift, or an
    unreadable or malformed manifest, stops the queue (exit 2) and nothing is overwritten. An authorised change must
    be documented in a separate amendment file.
  - A step is skipped only if its completion artifacts validate completely: typed result fields and run identity in
    the JSON, every NPZ array loaded without pickle (lengths, finite scores, labels in split order, keyed file names
    and Case for the ultrasound model), CSV columns, rows and case coverage, known partner images, AUROCs recomputed
    from the saved scores, and weight files that are complete torch archives (not loaded). A completion marker that
    exists but does not validate stops the queue (exit 1); nothing is retrained over it.
  - A step without a completion marker is (re)run; training scripts resume from last.pt where they support it.
    Existing partial files are listed in the log.
  - Any nonzero exit, a step that cannot be started, a step whose outputs fail validation after running, or any
    operational error (input hashing, file system) stops the queue: status INCOMPLETE, exit 1. Success (exit 0)
    requires every planned artifact to validate. A fully recorded but scientifically non-valid cell
    (valid_for_interpretation false) is not a failure.
  - Status file results/busbra_queue_status.json: RUNNING before any work, then the final state of that invocation
    (COMPLETE, INCOMPLETE, STOPPED, NOT_STARTED), always written atomically, so an earlier COMPLETE cannot survive a
    later failed invocation. Failures write only the status file and the log.

Usage (from breast_fusion/):  python scripts/busbra_queue.py
The functions take a root and a step list, so scripts/test_busbra_queue.py can exercise the engine's failure paths
with mock commands on CPU, and scripts/test_busbra_artifacts.py can run the real plan's validators against complete
and malformed artifact sets in a temporary root.
"""

import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # validators use the analysis readers (src/data/prediction_io.py)
PY = sys.executable
SEED, US, K = 2026, "busbra", 50
PROVENANCE_TOL = 1e-6  # BUSBRA_PROTOCOL.md "Provenance"; equals TOL in scripts/eval_d4_repairing.py
TASKS = ("cbis_calcs", "cbis_masses")


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_tree(d):
    """One hash over relative paths and contents of every file under d (sorted)."""
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(d)).replace("\\", "/").encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg):
        line = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {msg}"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)


# Validators return None if the artifact is valid, else a message.
# Each validator reads the real artifact completely: typed JSON result fields, every NPZ
# array materialized without pickle, CSV columns, rows and case coverage, and agreement between artifacts of the same
# run. A false scientific-validity flag is a legitimate result; only a missing or mistyped flag fails. Expected sizes
# come from the frozen split files under the root being checked (hashed in the manifest). Weight files are checked
# as torch zip archives without loading a model.
_MISSING = object()


def _get(d, dotted):
    """Value at a dotted path; a key may itself contain dots (competent_own_rule_auroc_ge_0.65)."""
    if not isinstance(d, dict):
        return _MISSING
    if dotted in d:
        return d[dotted]
    parts = dotted.split(".")
    for i in range(1, len(parts)):
        head = ".".join(parts[:i])
        if head in d:
            got = _get(d[head], ".".join(parts[i:]))
            if got is not _MISSING:
                return got
    return _MISSING


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


KINDS = {
    "num": _is_num,
    "prob": lambda v: _is_num(v) and 0 <= v <= 1,
    "nonneg": lambda v: _is_num(v) and v >= 0,
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "interval": lambda v: isinstance(v, list) and len(v) == 2 and all(_is_num(x) for x in v) and v[0] <= v[1],
}


def test_split(root, dataset):
    """Test rows of a frozen split file, in file order (= dataset order; checked for all three)."""
    import pandas as pd
    df = pd.read_csv(Path(root) / f"data/splits/{dataset}_splits.csv")
    col = "split" if "split" in df.columns else "final_split"
    return df[df[col] == "test"].reset_index(drop=True)


def n_test(dataset):
    return lambda root: len(test_split(root, dataset))


def _norm(p):
    return str(p).replace("\\", "/")


def v_json(path, fields=None, paths=None, match=None, **identity):
    """Readable JSON object; identity values equal (a callable value is evaluated on the root); `fields` maps dotted
    keys to a KINDS type; `paths` compares path strings independent of separators; `match` requires a number equal
    (within 1e-9) to a field of another JSON file of the same run."""
    def check(root):
        r = read_json(root / path)
        if not isinstance(r, dict):
            return f"missing or unreadable {path}"
        for k, want in identity.items():
            want = want(root) if callable(want) else want
            got = _get(r, k)
            if got is _MISSING or got != want:
                return f"{path}: {k} = {None if got is _MISSING else got!r}, expected {want!r}"
        for k, kind in (fields or {}).items():
            got = _get(r, k)
            if got is _MISSING or not KINDS[kind](got):
                return f"{path}: {k} missing or not {kind} ({None if got is _MISSING else got!r})"
        for k, want in (paths or {}).items():
            got = _get(r, k)
            if got is _MISSING or _norm(got) != want:
                return f"{path}: {k} = {None if got is _MISSING else got!r}, expected {want}"
        for k, (other, other_k) in (match or {}).items():
            o = read_json(root / other)
            a, b = _get(r, k), _get(o, other_k) if isinstance(o, dict) else _MISSING
            if not (_is_num(a) and _is_num(b) and abs(a - b) <= 1e-9):
                return f"{path}: {k} does not match {other}:{other_k}"
        return None
    return check


def v_weights(path):
    """Retained weights: a non-empty torch zip archive with a data.pkl entry (truncated or empty files fail).
    The model is not loaded."""
    def check(root):
        import zipfile
        p = root / path
        if not p.is_file() or p.stat().st_size == 0:
            return f"missing or empty {path}"
        if not zipfile.is_zipfile(p):
            return f"{path}: not a complete torch archive"
        with zipfile.ZipFile(p) as z:
            if not any(n.endswith("/data.pkl") for n in z.namelist()):
                return f"{path}: archive has no data.pkl"
        return None
    return check


def v_npz(path, arrays, task, results=None):
    """Fusion test predictions (train_baselines.py): every listed array materialized without pickle, 1-D, one row per
    test mammogram; y_true equal to the split labels in order; all scores finite; probs_f in [0, 1]; the AUROC of
    probs_f equal to auroc_fused in the run's test_results.json."""
    def check(root):
        import numpy as np
        from sklearn.metrics import roc_auc_score
        with np.load(root / path) as z:  # allow_pickle=False
            missing = [k for k in arrays if k not in z.files]
            if missing:
                return f"{path}: missing arrays {missing}"
            arr = {k: z[k] for k in arrays}  # materializes every array; object arrays raise
        labels = test_split(root, task)["label"].to_numpy()
        bad = [k for k, v in arr.items() if v.ndim != 1 or len(v) != len(labels)]
        if bad:
            return f"{path}: arrays {bad} are not 1-D with {len(labels)} rows"
        if not np.array_equal(arr["y_true"], labels):
            return f"{path}: y_true differs from the {task} test labels"
        if not all(np.isfinite(v.astype(float)).all() for k, v in arr.items() if k != "y_true"):
            return f"{path}: non-finite values"
        if not ((arr["probs_f"] >= 0) & (arr["probs_f"] <= 1)).all():
            return f"{path}: probs_f outside [0, 1]"
        if results:
            r = read_json(root / results)
            got = r.get("auroc_fused") if isinstance(r, dict) else None
            if not (_is_num(got) and abs(roc_auc_score(labels, arr["probs_f"]) - got) <= 1e-9):
                return f"{path}: AUROC differs from {results}"
        return None
    return check


def v_keyed(path, dataset, results):
    """Unimodal test predictions: the reader the analysis scripts use (src/data/prediction_io.py) against the frozen
    split (arrays, lengths, finite scores, unique keys, one-to-one file names, label and Case per key), plus the AUROC
    equal to the run's test_results.json."""
    def check(root):
        from sklearn.metrics import roc_auc_score
        from src.data.prediction_io import load_keyed_predictions
        j = load_keyed_predictions(root / path, test_split(root, dataset))
        r = read_json(root / results)
        got = r.get("auroc") if isinstance(r, dict) else None
        if not (_is_num(got) and abs(roc_auc_score(j["y"], j["score"]) - got) <= 1e-9):
            return f"{path}: AUROC differs from {results}"
        return None
    return check


def v_crosspair_tables(outdir, task, us=US, k_maps=K):
    """eval_crosspair.py archives: predictions_wide.csv and pairing_maps.csv with the required columns and exactly
    R1..RK; one row per test mammogram (case 0..n-1); labels, patients and mammogram files equal to the split in
    order; finite probability scores; every partner a known test image of the ultrasound source; and A_L, A_R, A_M
    recomputed from the scores equal to summary.json."""
    def check(root):
        import numpy as np
        import pandas as pd
        from sklearn.metrics import roc_auc_score
        sm, su = test_split(root, task), test_split(root, us)
        n, rk = len(sm), [f"R{k}" for k in range(1, k_maps + 1)]
        conds = ["own", "L", "C"] + rk
        pw = pd.read_csv(root / outdir / "predictions_wide.csv")
        maps = pd.read_csv(root / outdir / "pairing_maps.csv")
        for name, df, extra in (("predictions_wide.csv", pw, ["M", "label", "patient_id"]),
                                ("pairing_maps.csv", maps, ["patient_id", "mammo_file", "label"])):
            missing = [c for c in ["case"] + conds + extra if c not in df.columns]
            if missing:
                return f"{outdir}/{name}: missing columns {missing}"
            if sorted(c for c in df.columns if c.startswith("R") and c[1:].isdigit()) != sorted(rk):
                return f"{outdir}/{name}: re-pairing columns are not exactly R1..R{k_maps}"
            if len(df) != n or list(df["case"]) != list(range(n)):
                return f"{outdir}/{name}: cases are not 0..{n - 1}, once each"
            if list(df["label"]) != list(sm["label"]) or \
                    list(df["patient_id"].astype(str)) != list(sm["patient_id"].astype(str)):
                return f"{outdir}/{name}: labels or patients differ from the {task} test split"
        if list(maps["mammo_file"].astype(str)) != [Path(p).name for p in sm["output_path"]]:
            return f"{outdir}/pairing_maps.csv: mammogram files differ from the {task} test split"
        if not maps[conds].astype(str).isin(list(su["filename"].astype(str))).all().all():
            return f"{outdir}/pairing_maps.csv: a partner is not a {us} test image"
        sc = pw[conds + ["M"]].to_numpy(dtype=float)
        if not (np.isfinite(sc).all() and (sc >= 0).all() and (sc <= 1).all()):
            return f"{outdir}/predictions_wide.csv: scores not finite probabilities"
        s = read_json(root / outdir / "summary.json")
        if not isinstance(s, dict):
            return f"{outdir}/summary.json missing or unreadable"
        y = pw["label"].to_numpy()
        again = {"A_L": roc_auc_score(y, pw["L"]), "A_M": roc_auc_score(y, pw["M"]),
                 "A_R": float(np.mean([roc_auc_score(y, pw[c]) for c in rk]))}
        off = [k for k, v in again.items() if not (_is_num(s.get(k)) and abs(s[k] - v) <= 1e-9)]
        return f"{outdir}: summary {off} differ from predictions_wide.csv" if off else None
    return check


CROSSPAIR_FIELDS = {
    **{k: "prob" for k in ("A_own", "A_L", "A_R", "A_C", "A_M")},
    "A_R_mc_se": "nonneg", "D": "num", "A_R_minus_A_M": "num", "n_patients": "int",
    **{k: "interval" for k in ("D_CI95", "D_CI90", "A_R_minus_A_M_CI90")},
    "checks.own_rule_reproduces_training_report": "bool", "A_R_mc_se_within_limit": "bool",
    **{f"verdict.{k}": "bool" for k in ("inflation_CI95_above_0", "material_inflation_lower95_above_margin",
                                         "no_material_inflation_CI90_within_margin",
                                         "return_to_standalone_CI90_within_margin")},
    "valid_for_interpretation": "bool",  # false is a legitimate, recorded result
}


def busbra_steps():
    s, steps = str(SEED), []
    uni = f"checkpoints/p1r_busbra_unimodal_s{SEED}/{US}"
    steps.append({
        "name": "unimodal busbra", "marker": f"{uni}/test_results.json", "outdir": uni,
        "cmd": [PY, "-u", "train_unimodal.py", "--dataset", US, "--epochs", "45", "--patience", "12",
                "--batch_size", "16", "--num_workers", "0", "--seed", s, "--save_dir", f"checkpoints/p1r_busbra_unimodal_s{SEED}"],
        "validate": [v_json(f"{uni}/test_results.json", fields={"auroc": "prob", "auroc_ci": "interval"},
                            dataset=US, **{"args.dataset": US, "args.seed": SEED}),
                     v_weights(f"{uni}/best_model.pt"),
                     v_keyed(f"{uni}/test_predictions.npz", US, f"{uni}/test_results.json")]})
    steps.append({
        "name": "unimodal benchmark (reported, never exclusionary)", "marker": "results/busbra_us_competence.json",
        "cmd": [PY, "-u", "scripts/busbra_us_competence.py", "--seed", s],
        "validate": [v_json("results/busbra_us_competence.json",
                            fields={"auroc": "prob", "auroc_CI95_case_clustered": "interval",
                                    "benchmark_met": "bool", "bootstrap.single_class_skipped": "int"},
                            match={"auroc": (f"{uni}/test_results.json", "auroc")},
                            seed=SEED, n_images=n_test(US), n_cases=lambda r: test_split(r, US)["Case"].nunique(),
                            operational_benchmark=0.80, **{"bootstrap.replicates": 2000, "bootstrap.rng": 20261010})]})
    for task in TASKS:
        lf = f"checkpoints/p1r_busbra_aligned_s{SEED}/late_fusion_{task}+{US}"
        steps.append({
            "name": f"late_fusion {task}", "marker": f"{lf}/test_results.json", "outdir": lf,
            "cmd": [PY, "-u", "train_baselines.py", "--model", "late_fusion", "--mammo_dataset", task, "--seed", s,
                    "--us_dataset", US, "--unimodal_dir", f"checkpoints/unimodal_s{SEED}",
                    "--us_unimodal_dir", f"checkpoints/p1r_busbra_unimodal_s{SEED}",
                    "--save_dir", f"checkpoints/p1r_busbra_aligned_s{SEED}", "--batch_size", "8", "--num_workers", "0"],
            "validate": [v_json(f"{lf}/test_results.json", fields={"auroc_fused": "prob", "auroc_ci": "interval"},
                                paths={"mammo_ckpt": f"checkpoints/unimodal_s{SEED}/{task}/best_model.pt",
                                       "us_ckpt": f"{uni}/best_model.pt"},
                                model="late_fusion", experiment=f"{task}+{US}", **{
                                    "args.us_dataset": US, "args.mammo_dataset": task, "args.seed": SEED}),
                         v_npz(f"{lf}/test_predictions.npz", ["y_true", "probs_f", "vac_f"], task,
                               f"{lf}/test_results.json")]})
        for rule in ("aligned", "random"):
            cc = f"checkpoints/p1r_busbra_{rule}_s{SEED}/concat_{task}+{US}"
            steps.append({
                "name": f"concat {task} {rule}", "marker": f"{cc}/test_results.json", "outdir": cc,
                "cmd": [PY, "-u", "train_baselines.py", "--model", "concat", "--mammo_dataset", task, "--seed", s,
                        "--us_dataset", US, "--save_dir", f"checkpoints/p1r_busbra_{rule}_s{SEED}", "--batch_size", "8",
                        "--num_workers", "0"] + (["--random_us"] if rule == "random" else []),
                "validate": [v_json(f"{cc}/test_results.json",
                                    fields={"auroc_fused": "prob", "auroc_ci": "interval", "best_val_auroc": "prob"},
                                    model="concat", experiment=f"{task}+{US}", **{
                                        "args.us_dataset": US, "args.mammo_dataset": task, "args.seed": SEED,
                                        "args.random_us": rule == "random"}),
                             v_weights(f"{cc}/best_model.pt"),  # retained: eval_crosspair.py loads it
                             v_npz(f"{cc}/test_predictions.npz", ["y_true", "probs_f", "vac_f", "gate_m", "gate_u"],
                                   task, f"{cc}/test_results.json")]})
        for model, rule in (("late_fusion", "aligned"), ("concat", "aligned"), ("concat", "random")):
            out = f"results/crosspair/{model}_{task}_s{SEED}_{rule}_{US}_K{K}"
            # Competence applies to trained models on a non-primary ultrasound source, not to late averaging.
            fields = {**CROSSPAIR_FIELDS, "competent_own_rule_auroc_ge_0.65": "null" if model == "late_fusion" else "bool"}
            steps.append({
                "name": f"crosspair {model} {task} {rule}", "marker": f"{out}/summary.json", "outdir": out,
                "cmd": [PY, "-u", "scripts/eval_crosspair.py", "--model", model, "--mammo", task, "--seed", s,
                        "--rule", rule, "--us", US],
                "validate": [v_json(f"{out}/summary.json", fields=fields, model=model, mammo=task, us=US, seed=SEED,
                                    train_rule=rule, K=K, n_images=n_test(task),
                                    provenance_tolerance=PROVENANCE_TOL,  # frozen value; never widened
                                    **{"bootstrap.replicates": 5000, "bootstrap.rng": 20261007}),
                             v_crosspair_tables(out, task)]})
    lc = "results/leakage_control_busbra/summary.json"
    lc_fields, lc_identity, lc_paths = {}, {}, {}
    for task in TASKS:
        lc_fields.update({f"{task}.{k}": "prob" for k in ("us_model_on_partner_L", "us_model_on_partner_R_mean",
                                                           "mammo_model_on_own_image")})
        lc_fields.update({f"{task}.{k}": "interval" for k in ("us_model_on_partner_L_CI95",
                                                               "us_model_on_partner_R_CI95", "L_minus_mammo_CI95")})
        lc_fields.update({f"{task}.L_minus_mammo": "num", f"{task}.n_patients": "int",
                          f"{task}.source_valid_for_interpretation": "bool"})  # may be false (propagated)
        lc_identity.update({f"{task}.K": K, f"{task}.n_images": n_test(task)})
        lc_paths[f"{task}.source"] = f"results/crosspair/late_fusion_{task}_s{SEED}_aligned_{US}_K{K}"
    steps.append({
        "name": "leakage control busbra", "marker": lc, "outdir": "results/leakage_control_busbra",
        "cmd": [PY, "-u", "scripts/eval_leakage_control.py", "--us", US, "--seed", s],
        "validate": [v_json(lc, fields=lc_fields, paths=lc_paths, us=US, seed=SEED, K=K, **lc_identity)]})
    return steps


def busbra_inputs(root):
    files = ["Paper1/BUSBRA_PROTOCOL.md", "data/splits/busbra_splits.csv", "data/processed/busbra/norm_stats.txt",
             "data/processed/busbra/preprocess_report.json", "data/splits/cbis_calcs_splits.csv",
             "data/splits/cbis_masses_splits.csv", "data/processed/cbis_calcs/norm_stats.txt",
             "data/processed/cbis_masses/norm_stats.txt", "checkpoints/unimodal_s2026/cbis_calcs/best_model.pt",
             "checkpoints/unimodal_s2026/cbis_masses/best_model.pt", "train_unimodal.py", "train_baselines.py",
             "scripts/eval_crosspair.py", "scripts/eval_d4_repairing.py", "scripts/eval_leakage_control.py",
             "scripts/busbra_us_competence.py", "scripts/busbra_queue.py", "scripts/p1r_busbra.ps1"]
    files += sorted(str(p.relative_to(root)).replace("\\", "/") for p in (root / "src").rglob("*.py"))
    out = {f: sha256_file(root / f) for f in files}
    out["data/processed/busbra/ (tree)"] = sha256_tree(root / "data/processed/busbra")
    return out


ENV_PROBE = (
    "import json, platform, numpy, pandas, sklearn, timm, torch\n"
    "ok = torch.cuda.is_available()\n"
    "print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,"
    " 'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0) if ok else None,"
    " 'timm': timm.__version__, 'numpy': numpy.__version__, 'pandas': pandas.__version__,"
    " 'sklearn': sklearn.__version__, **({} if ok else {'error': 'CUDA not available'})}))\n")


def environment():
    """Versions and GPU, probed in a child process so the queue itself never initialises CUDA. An "error" entry
    (missing package, no CUDA device, failed probe) makes run_queue stop before anything is written."""
    try:
        r = subprocess.run([PY, "-c", ENV_PROBE], capture_output=True, text=True, timeout=300)
        env = json.loads(r.stdout.strip().splitlines()[-1])
        if not isinstance(env, dict):
            raise ValueError("probe output is not a JSON object")
        return env
    except Exception as e:
        return {"python": platform.python_version(), "error": f"environment probe failed: {type(e).__name__}: {e}"}


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _manifest_ok(rec):
    return (isinstance(rec, dict) and isinstance(rec.get("inputs_sha256"), dict)
            and isinstance(rec.get("environment"), dict) and isinstance(rec.get("commands"), list))


def run_queue(root, steps, inputs_fn, env_fn, protocol, manifest, status, log, runner=subprocess.run):
    """Exit codes: 0 COMPLETE; 1 INCOMPLETE (step failure, invalid artifact, rejected environment or any operational
    error); 2 STOPPED (manifest unreadable, malformed or drifting); 3 NOT_STARTED (protocol not frozen). The status
    file always describes the latest invocation: RUNNING is written before any work and replaced by the final state,
    so an earlier COMPLETE never survives a later failed invocation (a RUNNING status left behind means the process
    was killed). If RUNNING cannot be written, nothing starts (exit 1); if COMPLETE cannot be written, the exit code
    is 1, not 0; an earlier COMPLETE is removed when a new status cannot be written. Failures write only the status
    file and the log: outputs and the manifest are never altered."""
    root, started = Path(root), _now()

    def say(msg):
        try:
            log(msg)
        except Exception:
            print(msg, flush=True)

    def persist(state, code, reason=None):
        """True if the status file was written. Otherwise the error goes to the log and stderr, and an older COMPLETE
        status is removed so that it cannot describe this invocation."""
        try:
            atomic_json(root / status, {"status": state, "exit_code": code, "reason": reason,
                                        "started": started, "time": _now()})
            return True
        except Exception as e:
            msg = f"could not write status {state}: {type(e).__name__}: {e}"
            say(msg)
            print(msg, file=sys.stderr, flush=True)
            try:
                if (read_json(root / status) or {}).get("status") == "COMPLETE":
                    (root / status).unlink()
                    say("removed the earlier COMPLETE status")
            except Exception as e2:
                print(f"could not remove the earlier status: {type(e2).__name__}: {e2}", file=sys.stderr, flush=True)
            return False

    def record(state, code, reason=None):
        """Final state; a status that cannot be persisted never yields exit 0."""
        return code if persist(state, code, reason) or code != 0 else 1

    def fail(msg):
        say(msg)
        return record("INCOMPLETE", 1, msg)

    def problems_of(st):
        out = []
        for v in st["validate"]:
            try:
                m = v(root)
            except Exception as e:  # a validator that cannot read an artifact reports it as invalid
                m = f"validator error: {type(e).__name__}: {e}"
            if m:
                out.append(m)
        return out

    try:
        lines = (root / protocol).read_text(encoding="utf-8").splitlines() if (root / protocol).exists() else []
        if not any(l.startswith("**Status: FROZEN") for l in lines):
            say("protocol not frozen; nothing started")
            return record("NOT_STARTED", 3, "protocol not frozen")
        if not persist("RUNNING", None):
            say("status cannot be persisted; nothing started")
            return 1

        inputs, env = inputs_fn(root), env_fn()
        if not isinstance(env, dict) or "error" in env:
            return fail(f"environment rejected; nothing started: {env}")
        commands = [{"name": s["name"], "cmd": [Path(c).name if c == PY else c for c in s["cmd"]]} for s in steps]
        if (root / manifest).exists():
            rec = read_json(root / manifest)
            if not _manifest_ok(rec):
                say("manifest exists but is unreadable or malformed; stopping")
                return record("STOPPED", 2, "manifest unreadable or malformed")
            drift = sorted(k for k in set(inputs) | set(rec["inputs_sha256"])
                           if inputs.get(k) != rec["inputs_sha256"].get(k))
            if drift or env != rec["environment"] or commands != rec["commands"]:
                msg = (f"DRIFT against the archived manifest; stopping. inputs: {drift}; environment changed: "
                       f"{env != rec['environment']}; commands changed: {commands != rec['commands']}")
                say(msg)
                return record("STOPPED", 2, msg)
            say("manifest matches; resuming")
        else:
            atomic_json(root / manifest, {"created": _now(), "inputs_sha256": inputs, "environment": env,
                                          "commands": commands})
            say(f"manifest written ({len(inputs)} inputs, {len(commands)} steps)")

        for st in steps:
            marker = root / st["marker"]
            if marker.exists():
                problems = problems_of(st)
                if problems:
                    return fail(f"{st['name']}: completion marker exists but does not validate: {problems}")
                say(f"{st['name']}: complete, skipped")
                continue
            outdir = root / st["outdir"] if st.get("outdir") else None  # step-specific folder, if the step has one
            partial = [str(p.relative_to(root)) for p in outdir.glob("*")] if outdir and outdir.exists() else []
            say(f"start {st['name']}" + (f" (partial files present: {partial})" if partial else ""))
            logfile = root / "logs" / ("p1r_busbra_" + st["name"].replace(" ", "_").replace("(", "").replace(")", "")
                                       .replace(",", "") + ".log")
            logfile.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(logfile, "a", encoding="utf-8") as lf:
                    rc = runner(st["cmd"], cwd=root, stdout=lf, stderr=subprocess.STDOUT).returncode
            except Exception as e:
                return fail(f"{st['name']}: could not run: {type(e).__name__}: {e}")
            if rc != 0:
                return fail(f"{st['name']}: exit {rc}; see {logfile.name}")
            problems = problems_of(st)
            if problems:
                return fail(f"{st['name']}: exit 0 but outputs do not validate: {problems}")
            say(f"{st['name']}: done")

        final = [m for st in steps for m in problems_of(st)]
        if final:
            return fail(f"final check failed: {final}")
        say("queue COMPLETE")
        return record("COMPLETE", 0)
    except KeyboardInterrupt:
        record("INCOMPLETE", 1, "interrupted")
        raise
    except Exception as e:  # operational error (input hashing, file system, ...): recorded, nothing else touched
        return fail(f"operational error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    sys.exit(run_queue(ROOT, busbra_steps(), busbra_inputs, environment, "Paper1/BUSBRA_PROTOCOL.md",
                       "results/busbra_run_manifest.json", "results/busbra_queue_status.json",
                       Log(ROOT / "logs/p1r_busbra.log")))
