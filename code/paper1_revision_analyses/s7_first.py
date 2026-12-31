"""The statistics of the stored-score analyses with 500 re-pairings, program 1 (Supplementary Tables S24 to S28).

It calculates the permutation control (E3), the label-independent re-pairings and partial label matching (E4), and the reduced
BUSI banks (E5). s6_sets.py explains the numbers O3 to O11 of the results. The estimators and the patient draws are those of
s1_stats.py, and the rules of the maps those of s1_maps.py, both from the first job of these analyses (S1). Added here are the
lookup of the scores, the loops, and four numbers that S1 did not save: the 95% interval of D - D_S, its Monte Carlo error,
the 90% interval of D, and, for the reduced banks of O9 and O10, the Monte Carlo error of the change of D.

  s7_first.py <order file> <task> <busi_grouped | busbra | e5> <output folder>

The order file (JSON) is checks/S6_CHECKS.json of s6_checks.py. It names the folder with the test tables ("root") and their
SHA-256 ("splits"), every score table with its SHA-256 ("tables"), and what may be calculated: "sources", "reduced" and
"controls". A result that a failed check withholds is not in it, so it is not calculated. This program prints no result.
New files: <task>_<part>.npz (the AUROC of every map for O3, O6, O9 and O10, and the label agreement for O5) and at last
<task>_<part>.json. Exit codes: 0 done, 2 stopped."""
import hashlib
import io
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I leaves this folder out
import s1_maps as M  # noqa: E402
import s1_stats as S  # noqa: E402

NUMBERS = range(1, M.K + 1)
SHAPES = {"pair": lambda n, B: (n, B), "row": lambda n, B: (n,), "bank": lambda n, B: (B,)}


class Stop(Exception):
    """A reason that may be printed. It holds no result."""


def sha(data):
    return hashlib.sha256(data).hexdigest().upper()


def read(path, sha256=None):
    with open(path, "rb") as f:
        data = f.read()
    if sha256 is not None and sha(data) != sha256:
        raise Stop("not the file that the order names: " + path)
    return data


def table(order, name, shape):
    """One table of scores, after its SHA-256, its shape and its type were compared."""
    values = np.load(io.BytesIO(read(order["tables"][name]["path"], order["tables"][name]["sha256"])), allow_pickle=False)
    if values.shape != shape or values.dtype != np.float32:
        raise Stop("the table %s has another shape or type: %s, %s" % (name, values.shape, values.dtype))
    return values


def lookup(tables):
    """A function that gives, for a map, the score of every test mammogram with its donor. The means of late averaging are
    calculated in float32, as in S1."""
    if "pair" in tables:
        rows = np.arange(len(tables["pair"]))
        return lambda donors: tables["pair"][rows, donors]
    if "row" in tables:
        return lambda donors: (tables["row"] + tables["bank"][donors]) / np.float32(2)
    return lambda donors: tables["bank"][donors]


def columns(score, maps):
    return np.stack([score(donors) for donors in maps], axis=1)


def policy(y, own, others, draws):
    """S.policy, and the values of all patient draws behind its three intervals. S.policy hands them to S.interval one after the
    other: A_L, the mean over the maps, and their difference. The stand-in keeps a copy and changes nothing."""
    kept, interval = [], S.interval

    def keep(values):
        kept.append(np.array(values))
        return interval(values)
    S.interval = keep
    try:
        found = S.policy(y, own, others, draws)
    finally:
        S.interval = interval
    if len(kept) != 3 or not np.array_equal(kept[2], kept[0] - kept[1]):
        raise Stop("s1_stats.py gave its intervals in another order")
    return found, kept


def number(value, ci95=None, ci90=None, mcse=None):
    """One result. What does not exist for it is left out."""
    parts = {"value": float(value), "ci95": ci95, "ci90": ci90, "mcse": mcse}
    return {name: part for name, part in parts.items() if part is not None}


def interval90(values):
    return [float(v) for v in np.quantile(values, (0.05, 0.95))]


def together(one, other):
    """The Monte Carlo error of a difference of two means over separate sets of maps."""
    return float(np.sqrt(one ** 2 + other ** 2))


def full_bank(rows, bank, draws, order, sources, found, arrays):
    """E3 and E4: O3 and O5 to O8."""
    own_map = {s: M.check_map(M.L_map(rows, bank, s), rows, bank.ids) for s in M.SEEDS}
    others = [M.check_map(M.R_map(rows, bank, k), rows, bank.ids) for k in NUMBERS]
    masks = np.stack([M.U_mask(rows, k) for k in NUMBERS])
    mixed = {}
    for s in M.SEEDS:
        mixed[s] = [M.check_map(M.S_map(rows, s, k, own_map[s]), rows, bank.ids) for k in NUMBERS]
        for one in mixed[s]:
            M.check_shuffle(one, own_map[s], bank)  # the same images, equally often, and the same class totals; or it stops
        name = "O5|%s|%s|maps|None|%d|label_agreement" % (rows.task, bank.name, s)
        arrays[name] = M.label_agreement(rows, bank, np.stack(mixed[s]))
        found[name] = {"mean": number(arrays[name].mean()), "smallest": number(arrays[name].min()), "largest": number(arrays[name].max())}

    for source in sources:
        seed = int(source.split("|")[4])
        score = lookup({role: table(order, name, SHAPES[role](rows.n, bank.B)) for role, name in order["sources"][source].items()})
        own, paired, permuted = score(own_map[seed]), columns(score, others), columns(score, mixed[seed])
        for one in (own, paired[:, 0]):
            S.check_weighted(rows.y, one, draws)
        e4, (_, drawn_R, drawn_D) = policy(rows.y, own, paired, draws)
        e3, (_, drawn_S, _) = policy(rows.y, own, permuted, draws)
        curve = S.partial_curve(rows.y, own, paired, masks, e4["A_X"], e4["A_L"])
        ends = {0.0: e4["CI95"]["A_X"], 1.0: e4["CI95"]["A_L"]}  # A(0) is A_R and A(1) is A_L; S1 compares this itself
        found["O3|" + source] = {
            "A_L": number(e3["A_L"]),
            "A_S": number(e3["A_X"], e3["CI95"]["A_X"], mcse=e3["MCSE_X"]),
            "D_S": number(e3["D"], e3["CI95"]["D"], mcse=e3["MCSE_D"]),
            "D_minus_D_S": number(e3["A_X"] - e4["A_X"], S.interval(drawn_S - drawn_R), mcse=together(e3["MCSE_X"], e4["MCSE_X"]))}
        found["O6|" + source] = {
            "A_L": number(e4["A_L"], e4["CI95"]["A_L"]),
            "A_R": number(e4["A_X"], e4["CI95"]["A_X"], mcse=e4["MCSE_X"]),
            "D": number(e4["D"], e4["CI95"]["D"], interval90(drawn_D), e4["MCSE_D"])}
        found["O7|" + source] = {"MCSE_A_R": number(e4["MCSE_X"]), "MCSE_D": number(e4["MCSE_D"])}
        found["O8|" + source] = {}
        for line in curve:
            found["O8|" + source]["A(%g)" % line["p"]] = number(line["A"], ends.get(line["p"]), mcse=line["MCSE_A"])
            found["O8|" + source]["Delta(%g)" % line["p"]] = number(line["Delta"], mcse=line["MCSE_Delta"])
        arrays["O3|" + source], arrays["O6|" + source] = np.array(e3["per_map"]), np.array(e4["per_map"])


def control_rows(rows, order, controls, found):
    """O4: outputs that do not depend on the partner. Every map gives the same scores."""
    for control in controls:
        values = table(order, order["controls"][control], (rows.n,))
        e3 = S.policy(rows.y, values, np.repeat(values[:, None], M.K, axis=1))
        found["O4|" + control] = {"A_L": number(e3["A_L"]), "A_S": number(e3["A_X"], mcse=e3["MCSE_X"]), "D_S": number(e3["D"], mcse=e3["MCSE_D"])}


def reduced_banks(rows, bank, draws, order, sources, found, arrays, banks):
    """E5: O9 (without the three complete groups), O10 (without the three images), O11 (without each of the 44 groups)."""
    def maps(bank_id, allowed):
        banks.append([bank_id, int(len(allowed)), int(bank.y[allowed].sum())])
        return ({s: M.check_map(M.L_map(rows, bank, s, allowed), rows, allowed) for s in M.SEEDS},
                [M.check_map(M.reduced_R_map(rows, bank, bank_id, k, allowed), rows, allowed) for k in NUMBERS])

    own_map, others = {s: M.L_map(rows, bank, s) for s in M.SEEDS}, [M.R_map(rows, bank, k) for k in NUMBERS]
    small = {"O9": maps(M.BANK_ID["e5a"], M.e5a_allowed(bank)), "O10": maps(M.BANK_ID["e5a3"], M.e5a3_allowed(bank))}
    folds = {f: maps(100 + f, allowed) for f, _, allowed in M.e5b_folds(bank)}
    for source in sources:
        seed = int(source.split("|")[4])
        score = lookup({role: table(order, name, SHAPES[role](rows.n, bank.B)) for role, name in order["sources"][source].items()})
        full = S.policy(rows.y, score(own_map[seed]), columns(score, others))
        D_full = number(full["D"], mcse=full["MCSE_D"])
        for what, (own, paired) in small.items():
            one, (_, _, drawn_D) = policy(rows.y, score(own[seed]), columns(score, paired), draws)
            found["%s|%s" % (what, source)] = {
                "A_L": number(one["A_L"], one["CI95"]["A_L"]),
                "A_R": number(one["A_X"], one["CI95"]["A_X"], mcse=one["MCSE_X"]),
                "D": number(one["D"], one["CI95"]["D"], interval90(drawn_D), one["MCSE_D"]),
                "D_full": D_full,
                "D_full_minus_D_reduced": number(full["D"] - one["D"], mcse=together(full["MCSE_D"], one["MCSE_D"]))}
            arrays["%s|%s" % (what, source)] = np.array(one["per_map"])
        each = [(f, S.policy(rows.y, score(own[seed]), columns(score, paired))) for f, (own, paired) in folds.items()]
        change = S.e5b_changes(full, each)
        for (f, one), line in zip(each, change["folds"]):
            found["O11|%s|fold%d" % (source, f)] = {"D": number(one["D"], mcse=one["MCSE_D"]),
                                                    "D_full_minus_D_reduced": number(line["change"], mcse=line["MC"])}
        found["O11|%s|summary" % source] = {
            "D_full": D_full,
            "smallest_D": number(min(one["D"] for _, one in each)), "largest_D": number(max(one["D"] for _, one in each)),
            "smallest_change": number(change["range"][0]), "largest_change": number(change["range"][1]),
            "largest_signed_change": number(change["largest_signed_change"]["change"]),
            "fold_of_the_largest_signed_change": number(change["largest_signed_change"]["fold"])}


def main(order_path, task, part, out):
    began = time.time()
    data = read(order_path)
    order = json.loads(data.decode("ascii"))
    for name, sha256 in order["splits"].items():  # s1_maps.py holds the SHA-256 of the tables before the label correction
        M.SPLITS[name] = (M.SPLITS[name][0], sha256, M.SPLITS[name][2])
    rows, bank = M.Rows(task, order["root"]), M.Bank("busi_grouped" if part == "e5" else part, order["root"])
    draws = S.bootstrap_draws(rows.pid, rows.y)
    mine = [one for one in (order["reduced"] if part == "e5" else order["sources"]) if one.split("|")[:2] == [task, bank.name]]
    found, arrays, banks = {}, {}, [[0, int(bank.B), int(bank.y.sum())]]  # banks: number of the bank, images, malignant images
    if part == "e5":
        reduced_banks(rows, bank, draws, order, mine, found, arrays, banks)
    else:
        full_bank(rows, bank, draws, order, mine, found, arrays)
        control_rows(rows, order, [one for one in order["controls"] if one.split("|")[:2] == [task, bank.name]], found)

    buffer = io.BytesIO()
    np.savez(buffer, **{name.replace("|", "."): values for name, values in arrays.items()})
    stem = os.path.join(out, "%s_%s" % (task, part))
    with open(stem + ".npz", "xb") as f:
        f.write(buffer.getvalue())
    programs = (os.path.abspath(__file__), M.__file__, S.__file__)
    record = {"program": "first", "task": task, "part": part, "order_sha256": sha(data), "arrays_sha256": sha(buffer.getvalue()),
              "program_sha256": {os.path.basename(path): sha(read(path)) for path in programs},
              "cases": [rows.n, int(rows.y.sum()), len(draws.patients)], "K": M.K, "banks": banks,
              "draws": {k: v for k, v in draws.record().items() if k in ("accepted", "skipped_single_class", "seed", "sha256")},
              "numbers": found}
    with open(stem + ".json", "x", encoding="ascii", newline="\n") as f:
        json.dump(record, f, indent=1, allow_nan=False)
    print("PROGRAM 1, %s, %s: %d sources, %d sets, %d numbers, %.0f s" % (
        task, part, len(mine), len(found), sum(map(len, found.values())), time.time() - began))


if __name__ == "__main__":
    try:
        if len(sys.argv) != 5 or sys.argv[3] not in ("busi_grouped", "busbra", "e5"):
            raise Stop("usage: see the first lines of this file")
        main(*sys.argv[1:])
    except Exception as e:  # an unexpected text is left out, because it could hold a result
        places = [(os.path.basename(f.filename), f.lineno) for f in traceback.extract_tb(e.__traceback__)]
        print("STOP %s: %s" % (type(e).__name__, e if isinstance(e, Stop) else places))
        sys.exit(2)
