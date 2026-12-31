"""Compares the two statistics programs (s7_first.py, s7_second.py) and writes the results of the stored-score analyses. From
these files and those of s6_checks.py, s6_tables_r1.py makes Supplementary Tables S24 to S29. README below explains the files
and the names in them.

  s7_results.py <plan> <SHA-256 of the plan> <run folder>

Every value, interval limit, Monte Carlo error and AUROC of a map must agree within 1e-12 between the two programs. Both must have
used the same order file, cases, banks and patient draws, and they must have calculated exactly the sets that the checks allow.
Otherwise the job stops, and no result is written. The numbers in the files are those of program 1.

New files in results/: README.txt, S7_STATUS.csv, S7_RESULTS.csv, S7_FOLDS.csv, S7_MODELS.csv, S7_PER_MAP.npz, and at last
S7_COUNTS.json. No result is printed. Exit codes: 0 done, 2 stopped."""
import io
import json
import os
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I leaves this folder out
import s6_checks as checks  # noqa: E402
import s6_sets as sets  # noqa: E402
import s7_first as first  # noqa: E402

LIMIT = 1e-12
PRECISION = 0.002  # the limit for a Monte Carlo error, above which it is listed
SAME_ERROR = {"D": "A_R", "D_S": "A_S"}  # because A_L comes from one fixed map
PARTS = [(task, part) for task in sets.TASKS for part in sets.BANKS + ("e5",)]
WITH_DRAWS = ("O3", "O6", "O8", "O9", "O10")
NUMBER_OF_BANK = {"O9": 1, "O10": 2}  # as in the records of the two programs: 0 is the full bank, 100 + f a fold
README = """Results with 500 re-pairings, corrected labels (analyses E3, E4 and E5)

S7_STATUS.csv   One row for each planned result set: reported, or withheld with the failed checks. The numbers of maps and of
                patient draws are the planned ones, also for a withheld set.
S7_RESULTS.csv  One row for each number of the reported sets: value, percentile 95% interval, 90% interval (only for D),
                Monte Carlo error. An empty field means that this quantity has none, or that it stands in O6: the intervals
                of A_L (in O3) and of D with the full bank (D_full).
S7_FOLDS.csv    The 44 groups of BUSI test images that are left out one by one.
S7_MODELS.csv   The table and the model file, with its SHA-256, behind every planned source and control.
S7_PER_MAP.npz  The AUROC of every map (O3: permuted maps; O6, O9, O10: re-pairings), and the label agreement (O5).
S7_COUNTS.json  Counts: sets, checks, Monte Carlo errors, permuted maps, and the agreement of the two programs. An error is
                counted once: D has the error of A_R, and D_S the error of A_S, because A_L comes from one fixed map.

Names of the sets
  O3  permutation control      O4  outputs that do not use the partner      O5  label agreement of the permuted maps
  O6  A_L, A_R, D              O7  Monte Carlo errors of O6                 O8  partial label matching
  O9  without three groups     O10 without three images                     O11 without each of the 44 groups

Quantities
  A_L  AUROC with label-matched partners            A_R  mean AUROC over the re-pairings       D    A_L - A_R
  A_S  mean AUROC over the permuted partners        D_S  A_L - A_S                             D_minus_D_S  A_S - A_R
  A(p), Delta(p)  partial matching: mean AUROC at p, and its difference from A(0)
  D_full_minus_D_reduced  D with the full bank minus D without the images. A positive value means that D is smaller without
                          them. A text that gives reduced minus full has the opposite sign.
  smallest_change, largest_change  the lowest and the highest of its 44 values in O11, with their signs
  largest_signed_change   the one of these 44 values that is farthest from 0, with its sign; its group stands beside it

Intervals are conditional on the fitted model, the bank and the maps. D_full_minus_D_reduced, O4, O5, O7 and O11 have none.
"""


class Stop(Exception):
    """A reason that may be printed. It holds no result."""


def one_part(folder, task, part, order_sha256):
    """The record and the arrays of one step of a statistics program."""
    stem = os.path.join(folder, "%s_%s" % (task, part))
    record = json.loads(first.read(stem + ".json").decode("ascii"))
    if (record["task"], record["part"], record["order_sha256"]) != (task, part, order_sha256):
        raise Stop("a statistics step belongs to another order: %s, %s" % (task, part))
    z = np.load(io.BytesIO(first.read(stem + ".npz", record["arrays_sha256"])), allow_pickle=False)
    return record, {name: z[name] for name in z.files}


def flat(numbers):
    """{(set, quantity, field): number or two limits} of {set: {quantity: {field: ...}}}."""
    return {(one, quantity, field): value for one, quantities in numbers.items() for quantity, parts in quantities.items()
            for field, value in parts.items()}


def agree(one, other, what):
    """(How many values were compared, their largest difference). Another name, another shape or a difference above the limit stops
    the job. The reason gives only numbers of values, no value."""
    if one.keys() != other.keys():
        raise Stop("not the same values were calculated: " + what)
    if any(np.shape(one[k]) != np.shape(other[k]) for k in one):
        raise Stop("values with another shape: " + what)
    far = [float(np.abs(np.asarray(one[k]) - np.asarray(other[k])).max()) for k in one]
    if not all(v <= LIMIT for v in far):
        raise Stop("%d of %d values do not agree within 1e-12: %s" % (sum(not v <= LIMIT for v in far), len(far), what))
    return sum(int(np.size(v)) for v in one.values()), max(far, default=0.0)


def fields_of(one):
    """[analysis, task, bank, family, training rule, seed, output, fold] of a set."""
    parts = one.split("|")
    return parts[:7] + [parts[7].replace("fold", "") if len(parts) == 8 else ""]


def result_rows(numbers):
    for one, quantities in numbers.items():
        for quantity, parts in quantities.items():
            name, _, p = quantity.rstrip(")").partition("(")
            yield ([one] + fields_of(one) + [p, name, parts["value"]] + parts.get("ci95", ["", ""]) + parts.get("ci90", ["", ""])
                   + [parts.get("mcse", "")])


def status_rows(planned, left_out, records):
    for one, source in planned.items():
        fields, record = fields_of(one), records[sets.part_of(one)]
        analysis, fold = fields[0], fields[-1]
        banks = {number: rest for number, *rest in record["banks"]}
        if analysis == "O4" or fold == "summary":  # no partner at all, or 45 banks
            donors = ["", ""]
        else:
            donors = banks[100 + int(fold) if fold else NUMBER_OF_BANK.get(analysis, 0)]
        failed = left_out.get(source, [])
        yield ([one] + fields + ["withheld" if failed else "reported", "; ".join(failed)] + record["cases"] + donors
               + [record["K"], record["draws"]["accepted"] if analysis in WITH_DRAWS else 0])


def fold_rows(banks):
    """The 44 groups by number, without their names. BANKS: [number, images, malignant images], the full bank first."""
    (_, images, malignant), folds = banks[0], [one for one in banks if one[0] > 100]
    for number, n, m in folds:
        yield [number - 100, images - n, malignant - m, (images - n) - (malignant - m)]


def model_rows(plan, left_out):
    used = dict(sets.sources(), **{control: {"row": table} for control, table in sets.controls().items()})
    for one, tables in used.items():
        for role, table in tables.items():
            model = plan["tables"][table]["model"]
            yield [one, "withheld" if one in left_out else "reported", role, table,
                   os.path.relpath(model["path"], plan["root"]).replace("\\", "/"), model["sha256"]]


def monte_carlo(numbers):
    """{analysis: {quantity: [errors, above 0.002, largest]}}. Left out are errors that are 0 by definition or repeat another one: O4,
    D_full, partial matching at p = 0 and p = 1, and D and D_S beside A_R and A_S. (The groups of O11 have D alone.)"""
    found = {}
    for (one, quantity, field), value in flat(numbers).items():
        if field != "mcse" or quantity == "D_full" or quantity.endswith(("(0)", "(1)")) or one.startswith("O4|"):
            continue
        if SAME_ERROR.get(quantity) not in numbers[one]:
            found.setdefault(one.split("|")[0], {}).setdefault(quantity, []).append(value)
    return {analysis: {q: [len(v), sum(e > PRECISION for e in v), max(v)] for q, v in by.items()} for analysis, by in found.items()}


def counts(order, planned, numbers, arrays, folds):
    """The counts for the text. They say how many results lie on each side, and give no AUROC."""
    by_analysis = {}
    for one, source in planned.items():
        eligible = by_analysis.setdefault(one.split("|")[0], {"eligible": 0, "computed": 0, "withheld": 0})
        eligible["eligible"] += 1
        eligible["withheld" if source in order["withheld"] else "computed"] += 1
    limits = [q["D_minus_D_S"]["ci95"] for one, q in numbers.items() if one.startswith("O3|")]
    nine = [fold for fold, _, malignant, _ in folds if malignant == 9]
    if len(nine) != 1:
        raise Stop("not exactly one group has nine malignant images")
    changes = [numbers["O11|%s|fold%d" % (one, nine[0])]["D_full_minus_D_reduced"]["value"] for one in order["reduced"]]
    agreement = [values for name, values in arrays.items() if name.startswith("O5.")]
    return {"sets": by_analysis, "checks_made": order["made"], "checks_passed": order["passed"], "checks_failed": order["failed"],
            "permuted_maps": {"made": len(sets.map_sets()) * 500, "passed_the_check_of_images_and_class_totals": sum(map(len, agreement))},
            "D_minus_D_S_95_percent_intervals": {"above_zero": sum(low > 0 for low, _ in limits),
                                                 "below_zero": sum(high < 0 for _, high in limits),
                                                 "with_zero": sum(low <= 0 <= high for low, high in limits)},
            "monte_carlo_errors_number_above_0.002_largest": monte_carlo(numbers),
            "without_the_group_with_nine_malignant_images": {"fold": nine[0], "D_lower": sum(c > 0 for c in changes),
                                                             "D_higher": sum(c < 0 for c in changes), "D_equal": sum(c == 0 for c in changes)}}


def main(plan_path, plan_sha256, root):
    plan = json.loads(first.read(plan_path, plan_sha256).decode("ascii"))
    data = first.read(os.path.join(root, "checks", "S6_CHECKS.json"))
    order, order_sha256 = json.loads(data.decode("ascii")), first.sha(data)
    if order["plan_sha256"] != plan_sha256:
        raise Stop("the checks belong to another plan")
    records, numbers, arrays, compared = {}, {}, {}, []
    for part in PARTS:
        (one, values), (other, again) = (one_part(os.path.join(root, folder), *part, order_sha256) for folder in ("first", "second"))
        if any(one[k] != other[k] for k in ("cases", "K", "banks", "draws")):
            raise Stop("the two programs used other cases, banks or patient draws: %s, %s" % part)
        compared += [agree(flat(one["numbers"]), flat(other["numbers"]), "numbers of %s, %s" % part),
                     agree(values, again, "maps of %s, %s" % part)]
        records[part] = one
        numbers.update(one["numbers"])
        arrays.update(values)
    planned, left_out = sets.planned(), order["withheld"]
    if numbers.keys() != {one for one, source in planned.items() if source not in left_out}:
        raise Stop("other sets were calculated than the checks allow")
    folds = [list(fold_rows(records[task, "e5"]["banks"])) for task in sets.TASKS]
    if folds[0] != folds[1] or len(folds[0]) != 44:
        raise Stop("the two tasks do not have the same 44 groups")

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    head = ("set", "analysis") + sets.FIELDS + ("fold",)
    content = {
        "README.txt": README.encode("ascii"),
        "S7_STATUS.csv": checks.csv_bytes(head + ("status", "failed_checks", "cases", "malignant_cases", "patients", "donor_images",
                                                  "malignant_donor_images", "maps", "patient_draws"), status_rows(planned, left_out, records)),
        "S7_RESULTS.csv": checks.csv_bytes(head + ("p", "quantity", "value", "ci95_low", "ci95_high", "ci90_low", "ci90_high",
                                                   "monte_carlo_error"), result_rows(numbers)),
        "S7_FOLDS.csv": checks.csv_bytes(("fold", "images_left_out", "malignant", "benign"), folds[0]),
        "S7_MODELS.csv": checks.csv_bytes(("source", "status", "role", "table", "model_file", "sha256"), model_rows(plan, left_out)),
        "S7_PER_MAP.npz": buffer.getvalue()}
    record = {"plan_sha256": plan_sha256, "order_sha256": order_sha256, "program_sha256": first.sha(first.read(os.path.abspath(__file__))),
              "compared_between_the_programs": sum(n for n, _ in compared), "largest_difference": max(far for _, far in compared),
              **counts(order, planned, numbers, arrays, folds[0])}
    record["files"] = {name: checks.write_new(os.path.join(root, "results", name), data) for name, data in content.items()}
    checks.write_new(os.path.join(root, "results", "S7_COUNTS.json"), json.dumps(record, indent=1, allow_nan=False).encode("ascii"))
    print("RESULTS: %d of %d sets reported, %d withheld; %d values of the two programs agree within 1e-12" % (
        len(numbers), len(planned), len(planned) - len(numbers), record["compared_between_the_programs"]))


if __name__ == "__main__":
    try:
        if len(sys.argv) != 4:
            raise Stop("usage: see the first lines of this file")
        main(*sys.argv[1:])
    except Exception as e:  # an unexpected text is left out, because it could hold a result
        places = [(os.path.basename(f.filename), f.lineno) for f in traceback.extract_tb(e.__traceback__)]
        print("STOP %s: %s" % (type(e).__name__, e if isinstance(e, (Stop, first.Stop)) else places))
        sys.exit(2)
