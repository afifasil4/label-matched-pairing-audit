"""Two calculations from saved scores whose results the evaluation scripts do not save. Reads only.

  python -I -B pc2_saved_scores_r1.py known <E1 folder> <E2 folder> <control> <new output folder>
  python -I -B pc2_saved_scores_r1.py new <run folder> <new output folder>

new: the job with the corrected labels. known: the two earlier jobs. E1, E2, <control> and the quantities A_L, A_M are explained in
pc2_tables_r1.py. S4 is the protocol of the corrected analyses (folder protocols/); a number after it is a section.
1. Partner-only control (Tables 5 and S34), 12 results: two ultrasound sources, two tasks, three seeds. The saved summary holds the
   mean AUROC over the 50 re-pairings, but not its Monte Carlo error (S4, 4.4) and not the scores (S4, 10.3). Both come here from the
   saved maps and the saved ultrasound scores. Error: standard deviation (ddof = 1) of the 50 AUROC values, divided by sqrt(50).
2. Standalone mammography models, 6 results. The fixed-model re-pairing test scored each model again. Its scores are compared with
   those that the training saved: largest difference, changed orders and ties of a malignant and a benign case, AUROC (S4, 7.3).
Output: partner_only.csv (pc2_tables_r1.py reads its Monte Carlo errors), partner_only_scores.csv, standalone_scores.csv, RECORD.json.
Known answers, each within 1e-12: the saved AUROC values of part 1; the recorded Monte Carlo errors of the fixed-model test, with
the same formula; the recorded AUROC and differences of part 2.
No model is loaded and no image is scored. The reader of pc2_tables_r1.py accepts only files with their recorded SHA-256.
Exit 0: every known answer came out again. 3: all files are written, but one did not. 1: stopped, nothing written.
"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pc2_tables_r1 as tables  # noqa: E402  its reader, its names and its limits; nothing in it runs at the import

need, K, TINY = tables.need, tables.K, tables.TINY
MAPS = ["L"] + [f"R{k}" for k in range(1, K + 1)]  # the label-matched map and the label-independent re-pairings
ULTRASOUND = {tables.BUSI: "checkpoints/p1r_unimodal_s{}/busi_grouped/test_predictions.npz",
              tables.BRA: "checkpoints/p1r_busbra_unimodal_s{}/busbra/test_predictions.npz"}
BUSI_TABLE = "data/splits/busi_grouped_splits.csv"
DIFFERENT = []  # known answers that did not come out again


def recorded(run, rel, given=False):
    """A recorded file. GIVEN: the new job got it from the start (ultrasound scores, BUSI table) and did not make it."""
    data = run.recorded(rel)
    need(run.label != "NEW" or (rel in run.start) is given, f"NEW/{rel}: given to the job or made by it, not as planned")
    return data


def rows_of(run, rel, given=False):
    return list(csv.DictReader(io.StringIO(recorded(run, rel, given).decode("utf-8"), newline="")))


def arrays_of(run, rel, given=False):
    """Labels, scores and, where they exist, names. Other arrays of the file are not opened."""
    with np.load(io.BytesIO(recorded(run, rel, given)), allow_pickle=False) as z:
        return {name: z[name] for name in ("y_true", "y_score", "key") if name in z.files}


def known_answer(name, got, want):
    if not abs(got - want) < TINY:
        DIFFERENT.append(f"{name}: {got!r}, recorded {want!r}")


def auroc(y, s):
    """Share of the pairs in which the malignant case has the higher score; a tie counts one half. Counted in whole numbers."""
    high, low = s[y == 1], np.sort(s[y == 0])
    twice = int(np.searchsorted(low, high, "left").sum()) + int(np.searchsorted(low, high, "right").sum())
    return twice / (2 * len(high) * len(low))


def monte_carlo(values):
    """Standard deviation and Monte Carlo error of the mean of K values, with the formula of eval_d4_repairing.py."""
    sd = float(np.std(values, ddof=1))
    return sd, float(sd / np.sqrt(len(values)))


def cases(part):
    """(number, patient, label) of every test case, in the order of the test table."""
    found = [(int(x["case"]), x["patient_id"], int(x["label"])) for x in part]
    need([x[0] for x in found] == list(range(len(found))) and {x[2] for x in found} == {0, 1}, "the test cases are not complete")
    return found


def fixed_test(run, task, seed):
    """The saved scores of the fixed-model test: {condition: its rows in the order of the cases}."""
    parts = {}
    for x in rows_of(run, f"results/d4/{task}_s{seed}_K{K}/predictions.csv"):
        parts.setdefault(x["condition"], []).append(x)
    for part in parts.values():
        part.sort(key=lambda x: int(x["case"]))
    first = cases(parts["L"])
    need(len(first) == tables.IMAGES[task] and all(cases(parts[m]) == first for m in MAPS + ["M"]),
         f"{run.label}, {task}, {seed}: other test cases")
    return first, parts


def ultrasound(run, bank, seed):
    """{ultrasound file: saved score of the ultrasound model}."""
    given = run.label == "NEW"  # the six ultrasound models are not trained again
    z = arrays_of(run, ULTRASOUND[bank].format(seed), given)
    if bank == tables.BUSI:  # these files hold no names: their rows follow the test rows of the BUSI table
        table = [x for x in rows_of(run, BUSI_TABLE, given) if x["split"] == "test"]
        need([int(x["label"]) for x in table] == z["y_true"].tolist(), f"{run.label}, BUSI, {seed}: other labels than its table")
        names = [x["filename"] for x in table]
    else:
        names = z["key"].tolist()
    need(len(set(names)) == len(names) == len(z["y_score"]) and np.isfinite(z["y_score"]).all(),
         f"{run.label}, {bank}, {seed}: not one score for each image")
    return dict(zip(names, z["y_score"].tolist()))


def partner_only(runs, control):
    """Part 1. Returns the 12 results and the score of every case under every map."""
    results, scores = [], []
    for bank, run, saved_in in ((tables.BUSI, runs[0], runs[0]), (tables.BRA, runs[-1], control)):
        for seed in tables.SEEDS:
            score = ultrasound(run, bank, seed)
            for task in tables.TASKS:
                if bank == tables.BUSI:
                    who, parts = fixed_test(run, task, seed)
                    partner = {m: [x["us_file"] for x in parts[m]] for m in MAPS}
                else:
                    part = rows_of(run, f"results/crosspair/{tables.LATE}_{task}_s{seed}_aligned_{bank}_K{K}/pairing_maps.csv")
                    part.sort(key=lambda x: int(x["case"]))
                    who, partner = cases(part), {m: [x[m] for x in part] for m in MAPS}
                    need(len(who) == tables.IMAGES[task], f"{bank}, {task}, {seed}: other test cases")
                y = np.array([x[2] for x in who])
                own = {m: np.array([score[name] for name in partner[m]]) for m in MAPS}
                values = [auroc(y, own[m]) for m in MAPS]
                mean, (sd, error) = float(np.mean(values[1:])), monte_carlo(values[1:])
                saved, name = tables.partner(saved_in, task, seed, bank), f"partner-only, {bank}, {task}, {seed}"
                known_answer(name + ", L", values[0], saved["us_model_on_partner_L"])
                known_answer(name + ", mean over R", mean, saved["us_model_on_partner_R_mean"])
                results.append([bank, task, seed, len(y), int(y.sum()), values[0], mean, sd, error,
                                "above" if error > tables.MC_LIMIT else "within", min(values[1:]), max(values[1:])])
                scores += [[bank, task, seed, *x, *(float(own[m][i]) for m in MAPS)] for i, x in enumerate(who)]
    return results, scores


def standalone(run):
    """Part 2, and the check of the error formula on the fixed-model test."""
    out = []
    for task in tables.TASKS:
        for seed in tables.SEEDS:
            e = json.loads(recorded(run, f"results/d4/{task}_s{seed}_K{K}/summary.json"))
            name, checks = f"fixed-model test, {task}, {seed}", e["checks"]
            known_answer(name + ", Monte Carlo error", monte_carlo(e["A_R_per_k"])[1], e["A_R_mc_se"])
            who, parts = fixed_test(run, task, seed)
            y = np.array([x[2] for x in who])
            again = np.array([float(x["p_malignant"]) for x in parts["M"]], dtype=np.float32)  # the type in the evaluation script
            z = arrays_of(run, f"checkpoints/unimodal_s{seed}/{task}/test_predictions.npz")
            old = z["y_score"]
            need(np.array_equal(z["y_true"], y) and len(old) == len(y), f"{name}: the saved scores have other labels")
            largest, before, after = float(np.abs(old - again).max()), auroc(y, old), auroc(y, again)
            known_answer(name + ", largest difference", largest, checks["unimodal_max_abs_diff_vs_saved"])
            known_answer(name + ", A_M", after, e["A_M"])
            known_answer(name + ", AUROC difference", after - before, checks["unimodal_auroc_minus_saved"])
            a, b = (np.sign(s[y == 1][:, None] - s[y == 0][None, :]) for s in (old, again))
            changed, created, broken = (int(x.sum()) for x in (a * b < 0, (a != 0) & (b == 0), (a == 0) & (b != 0)))
            out.append([task, seed, len(y), a.size, largest, changed, created, broken, before, after, after - before,
                        "same" if changed + created + broken == 0 else "changed"])
    return out


def main(args):
    need((args[0] if args else "", len(args)) in (("known", 5), ("new", 3)), __doc__)
    known, out = args[0] == "known", Path(args[-1])
    need(not out.exists(), "the output folder exists already")
    need(not any(Path(a).resolve() in out.resolve().parents for a in args[1:-1]), "the output lies in an input folder")
    runs = [tables.Run("E1", args[1], True), tables.Run("E2", args[2])] if known else [tables.Run("NEW", args[1], True)]
    results, scores = partner_only(runs, tables.Control("CONTROL", args[3]) if known else runs[0])
    single = standalone(runs[0])

    files = {"partner_only.csv": [["bank", "task", "seed", "n_images", "n_malignant", "A_L", "mean_R", "SD", "MC_SE", "limit_0.002",
                                   "lowest_R", "highest_R"], *results],
             "partner_only_scores.csv": [["bank", "task", "seed", "case", "patient_id", "label", *MAPS], *scores],
             "standalone_scores.csv": [["task", "seed", "n_images", "pairs", "largest_difference", "changed_orders", "created_ties",
                                        "broken_ties", "AUROC_saved", "AUROC_again", "AUROC_difference", "order_and_ties"], *single]}
    record = {"about": "Record of pc2_saved_scores_r1.py", "mode": args[0], "python": sys.version.split()[0],
              "numpy": np.__version__, "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper(),
              "reader_sha256": hashlib.sha256(Path(tables.__file__).read_bytes()).hexdigest().upper(),
              "jobs": [run.facts for run in runs], "known_answers": 2 * len(results) + 4 * len(single), "different": DIFFERENT,
              "everything_held": not DIFFERENT, "files_read": tables.READ, "files_written": {}}
    out.mkdir()
    for name, rows in files.items():
        text = io.StringIO()
        csv.writer(text, lineterminator="\n").writerows(rows)
        (out / name).write_bytes(text.getvalue().encode("utf-8"))
        record["files_written"][name] = hashlib.sha256((out / name).read_bytes()).hexdigest().upper()
    (out / "RECORD.json").write_bytes(json.dumps(record, indent=1).encode("utf-8"))
    print(f"{len(tables.READ)} files read, {len(files) + 1} written; {record['known_answers']} known answers, "
          f"{len(DIFFERENT)} different")
    return 0 if not DIFFERENT else 3


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except tables.Stop as stop:
        print("STOPPED:", stop)
    except Exception as error:  # its text can hold a local path or a file name, so only the kind of error and the line are shown
        at, step = "?", error.__traceback__
        while step:
            at, step = step.tb_lineno if step.tb_frame.f_code.co_filename == __file__ else at, step.tb_next
        print(f"STOPPED: {type(error).__name__} in line {at}")
    sys.exit(1)
