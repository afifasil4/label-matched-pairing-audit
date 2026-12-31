"""The statistics of the stored-score analyses, program 2: the numbers of program 1 (s7_first.py) once more, calculated in
another way. s7_results.py compares the two. s6_sets.py explains the numbers O3 to O11 of the results.

It imports nothing of program 1 and no s1_ file. Its own are: the reading of the test tables, the lookup, the AUROC, the patient
draws, the intervals, the Monte Carlo errors and the rules of the reduced banks. Shared with program 1 are the order file, the
score tables and the libraries. The maps come from files that the preparation made with s1_maps.py; program 1 makes them again.

How it calculates. A pair of a malignant and a benign test case gets 2 points when the malignant case has the higher score, and
1 point for a tie. The AUROC is the sum of the points divided by twice the number of pairs. A patient draw takes every patient a
certain number of times, so a pair counts (times of the one patient) x (times of the other patient). The mean over the 500 maps
needs only the points added up over the maps. This gives one product of matrices for all 5,000 draws, instead of 500 x 5,000
sorted lists. All sums before the last division are whole numbers and exact.

  s7_second.py <order file> <task> <busi_grouped | busbra | e5> <output folder>

New files: <task>_<part>.npz and at last <task>_<part>.json, in the form of program 1. No result is printed.
Exit codes: 0 done, 2 stopped."""
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
import traceback

import numpy as np

MAPS, DRAWS, SEED = 500, 5000, 20261007
SHARES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)  # partial matching: the share of the cases that keep the partner of the L map
SEEDS = (2026, 2027, 2028)                      # the places of the seeds in the files with the maps
THREE_GROUPS = {"<group 1>", "<group 2>", "<group 3>"}  # RELEASE COPY: names of BUSI groups removed
THREE_IMAGES = {"<image 1>", "<image 2>", "<image 3>"}  # RELEASE COPY: names of BUSI images removed


class Halt(Exception):
    """A reason that may be printed. It holds no result."""


def content(path, sha256=None):
    with open(path, "rb") as f:
        data = f.read()
    if sha256 is not None and hashlib.sha256(data).hexdigest().upper() != sha256:
        raise Halt("another file than the order says: " + path)
    return data


def arrays_of(item):
    return np.load(io.BytesIO(content(item["path"], item["sha256"])), allow_pickle=False)


def test_rows(order, name):
    path = os.path.join(order["root"], "data", "splits", name + "_splits.csv")
    text = content(path, order["splits"][name]).decode("utf-8")
    column = "final_split" if name.startswith("cbis_") else "split"
    return [row for row in csv.DictReader(io.StringIO(text, newline="")) if row[column] == "test"]


def mean(values):
    return math.fsum(values) / len(values)


def error(values):
    """The Monte Carlo error of a mean over the maps: the standard deviation (n - 1) divided by the root of n."""
    middle = mean(values)
    return math.sqrt(math.fsum((v - middle) ** 2 for v in values) / (len(values) - 1) / len(values))


def limits(values, low, high):
    """Two percentiles. Between two neighbours of the sorted list the way is a straight line."""
    ordered, found = np.sort(values), []
    for share in (low, high):
        place = share * (len(ordered) - 1)
        here = int(place)
        step = ordered[here + 1] - ordered[here] if here + 1 < len(ordered) else 0.0
        found.append(float(ordered[here] + (place - here) * step))
    return found


class Cases:
    """The test cases of a task, with the 5,000 patient draws."""

    def __init__(self, rows):
        self.label = np.array([int(row["label"]) for row in rows])
        self.ill, self.well = np.flatnonzero(self.label == 1), np.flatnonzero(self.label == 0)
        names = sorted({row["patient_id"] for row in rows})
        number = {name: i for i, name in enumerate(names)}
        patient = np.array([number[row["patient_id"]] for row in rows])
        self.patients, self.of_ill, self.of_well = len(names), patient[self.ill], patient[self.well]
        ill, well = (np.bincount(of, minlength=len(names)) for of in (self.of_ill, self.of_well))
        generator, digest = np.random.default_rng(SEED), hashlib.sha256()
        self.left_out, times = 0, []
        while len(times) < DRAWS:
            drawn = generator.choice(len(names), len(names))
            if not ill[drawn].any() or not well[drawn].any():  # only malignant or only benign cases: no AUROC
                self.left_out += 1
                continue
            digest.update(drawn.astype("<i8").tobytes())
            times.append(np.bincount(drawn, minlength=len(names)))
        self.digest = digest.hexdigest().upper()
        self.times = np.array(times, dtype=np.float64)                 # draws x patients
        self.pairs = (self.times @ ill) * (self.times @ well)          # the number of pairs in every draw

    def points(self, scores):
        """SCORES: maps x cases. Returns the points of every pair, added up over the maps, and the AUROC of every map."""
        scores = np.atleast_2d(scores)
        if scores.shape[1] != len(self.label) or not np.isfinite(scores).all():
            raise Halt("a score is missing")
        high, low = scores[:, self.ill, None], scores[:, None, self.well]
        points = 2 * (high > low).astype(np.uint8) + (high == low).astype(np.uint8)
        each = points.sum(axis=(1, 2), dtype=np.int64) / (2 * len(self.ill) * len(self.well))
        return points.sum(axis=0, dtype=np.int64), each.tolist()

    def in_draws(self, points, maps):
        """The mean AUROC over the maps, for every patient draw."""
        by_patient = np.zeros((self.patients, self.patients))
        np.add.at(by_patient, (self.of_ill[:, None], self.of_well[None, :]), points)
        return ((self.times @ by_patient) * self.times).sum(axis=1) / (2 * maps * self.pairs)


class Condition:
    """The scores under one map, or under all 500 maps of a kind."""

    def __init__(self, cases, scores):
        self.cases = cases
        self.points, self.each = cases.points(scores)
        self.value = mean(self.each)
        self.mcse = error(self.each) if len(self.each) > 1 else 0.0

    def drawn(self):
        return self.cases.in_draws(self.points, len(self.each))


def result(value, ci95=None, ci90=None, mcse=None):
    found = {"value": float(value)}
    for name, part in (("ci95", ci95), ("ci90", ci90), ("mcse", mcse)):
        if part is not None:
            found[name] = part
    return found


def ninety_five(drawn):
    return limits(drawn, 0.025, 0.975)


def both(a, b):
    return math.sqrt(a * a + b * b)


def scores_with(order, source, rows, donors):
    """The lookup: a function that gives maps x cases for a set of maps. Late averaging is half and half, in float32."""
    read = {role: arrays_of(order["tables"][name]) for role, name in order["sources"][source].items()}
    want = {"pair": (rows, donors), "row": (rows,), "bank": (donors,)}
    for role, values in read.items():
        if values.shape != want[role] or values.dtype != np.float32:
            raise Halt("a table of %s has another shape or type" % source)
    half, place = np.float32(0.5), np.arange(rows)

    def give(maps):
        maps = np.atleast_2d(maps)
        if "pair" in read:
            return read["pair"][place[None, :], maps]
        partner = np.take(read["bank"], maps)
        return half * read["row"][None, :] + half * partner if "row" in read else partner
    return give


def all_partners(order, cases, bank, sources, task, name, found, arrays):
    """O3 and O5 to O8, with the full bank."""
    z, masks = arrays_of(order["maps"]["maps_%s_%s.npz" % (task, name)]), arrays_of(order["maps"]["masks_%s.npy" % task])
    own, others, mixed = z["L"], z["R"], z["S"]
    n, B = len(cases.label), len(bank)
    if own.shape != (3, n) or others.shape != (MAPS, n) or mixed.shape != (3, MAPS, n) or masks.shape != (MAPS, n):
        raise Halt("the maps have another shape")
    if min(own.min(), others.min(), mixed.min()) < 0 or max(own.max(), others.max(), mixed.max()) >= B:
        raise Halt("a map names a donor that the bank does not have")
    if not np.array_equal(bank[own], np.tile(cases.label, (3, 1))):
        raise Halt("a label-matched map has a partner with the other label")
    if not np.array_equal(np.sort(mixed, axis=2), np.repeat(np.sort(own, axis=1)[:, None, :], MAPS, axis=1)):
        raise Halt("a permuted map does not keep the partner images")
    for place, seed in enumerate(SEEDS):
        share = (bank[mixed[place]] == cases.label[None, :]).sum(axis=1) / n
        key = "O5|%s|%s|maps|None|%d|label_agreement" % (task, name, seed)
        found[key] = {"mean": result(mean(share.tolist())), "smallest": result(share.min()), "largest": result(share.max())}
        arrays[key] = share

    for source in sources:
        place = SEEDS.index(int(source.split("|")[4]))
        give = scores_with(order, source, n, B)
        L, R, P = (Condition(cases, give(maps)) for maps in (own[place], others, mixed[place]))
        in_L, in_R, in_P = L.drawn(), R.drawn(), P.drawn()
        found["O3|" + source] = {
            "A_L": result(L.value), "A_S": result(P.value, ninety_five(in_P), mcse=P.mcse),
            "D_S": result(L.value - P.value, ninety_five(in_L - in_P), mcse=P.mcse),
            "D_minus_D_S": result(P.value - R.value, ninety_five(in_P - in_R), mcse=both(P.mcse, R.mcse))}
        found["O6|" + source] = {
            "A_L": result(L.value, ninety_five(in_L)), "A_R": result(R.value, ninety_five(in_R), mcse=R.mcse),
            "D": result(L.value - R.value, ninety_five(in_L - in_R), limits(in_L - in_R, 0.05, 0.95), R.mcse)}
        found["O7|" + source] = {"MCSE_A_R": result(R.mcse), "MCSE_D": result(R.mcse)}
        curve = {}
        for share in SHARES:  # the donor itself is chosen here, and the score is looked up afterwards
            step = Condition(cases, give(np.where(masks < share, own[place][None, :], others)))
            gain = [a - b for a, b in zip(step.each, R.each)]
            ci95 = ninety_five(in_R) if share == 0 else ninety_five(in_L) if share == 1 else None
            curve["A(%g)" % share] = result(step.value, ci95, mcse=step.mcse)
            curve["Delta(%g)" % share] = result(mean(gain), mcse=error(gain))
        found["O8|" + source] = curve
        arrays["O3|" + source], arrays["O6|" + source] = np.array(P.each), np.array(R.each)


def without_partner(order, cases, controls, found):
    """O4: one score for each case, whatever the map is."""
    for control in controls:
        values = arrays_of(order["tables"][order["controls"][control]])
        if values.shape != cases.label.shape or values.dtype != np.float32:
            raise Halt("a table of %s has another shape or type" % control)
        one = Condition(cases, values)
        found["O4|" + control] = {"A_L": result(one.value), "A_S": result(one.value, mcse=0.0), "D_S": result(0.0, mcse=0.0)}


def smaller_banks(order, cases, rows_of_bank, bank, sources, task, found, arrays, banks):
    """O9 to O11, with images left out of the BUSI bank."""
    z = arrays_of(order["maps"]["reduced_%s.npz" % task])
    full = arrays_of(order["maps"]["maps_%s_busi_grouped.npz" % task])
    full_L, full_R = full["L"], full["R"]
    group = [row["group_id"] for row in rows_of_bank]
    leave = {"e5a": np.array([one in THREE_GROUPS for one in group]),
             "e5a3": np.array([row["filename"] in THREE_IMAGES for row in rows_of_bank])}
    groups = sorted(set(group))
    leave.update({f: np.array([one == name for one in group]) for f, name in enumerate(groups, 1)})
    if leave["e5a"].sum() != 12 or leave["e5a3"].sum() != 3 or len(groups) != 44:
        raise Halt("the images to leave out are not the planned ones")

    maps = {"e5a": (z["e5a_L"], z["e5a_R"]), "e5a3": (z["e5a3_L"], z["e5a3_R"])}
    fold_L, fold_R = z["fold_L"], z["fold_R"]
    if fold_L.shape != (44, 3, len(cases.label)) or fold_R.shape != (44, MAPS, len(cases.label)):
        raise Halt("the maps of the 44 banks have another shape")
    maps.update({f: (fold_L[f - 1], fold_R[f - 1]) for f in range(1, 45)})
    for number, what in [(1, "e5a"), (2, "e5a3")] + [(100 + f, f) for f in range(1, 45)]:
        own, others = maps[what]
        if own.shape != (3, len(cases.label)) or others.shape != (MAPS, len(cases.label)):
            raise Halt("the maps of a smaller bank have another shape")
        if leave[what][own].any() or leave[what][others].any() or not np.array_equal(bank[own], np.tile(cases.label, (3, 1))):
            raise Halt("a map of a smaller bank uses an image that was left out, or a partner with the other label")
        banks.append([number, int((~leave[what]).sum()), int(bank[~leave[what]].sum())])

    for source in sources:
        place = SEEDS.index(int(source.split("|")[4]))
        give = scores_with(order, source, len(cases.label), len(bank))
        L, R = Condition(cases, give(full_L[place])), Condition(cases, give(full_R))
        D = L.value - R.value
        for number, what in (("O9", "e5a"), ("O10", "e5a3")):
            own, others = Condition(cases, give(maps[what][0][place])), Condition(cases, give(maps[what][1]))
            in_own, in_others = own.drawn(), others.drawn()
            found["%s|%s" % (number, source)] = {
                "A_L": result(own.value, ninety_five(in_own)), "A_R": result(others.value, ninety_five(in_others), mcse=others.mcse),
                "D": result(own.value - others.value, ninety_five(in_own - in_others), limits(in_own - in_others, 0.05, 0.95), others.mcse),
                "D_full": result(D, mcse=R.mcse),
                "D_full_minus_D_reduced": result(D - (own.value - others.value), mcse=both(R.mcse, others.mcse))}
            arrays["%s|%s" % (number, source)] = np.array(others.each)
        reduced = {}
        for f in range(1, 45):
            own, others = Condition(cases, give(maps[f][0][place])), Condition(cases, give(maps[f][1]))
            reduced[f] = own.value - others.value
            found["O11|%s|fold%d" % (source, f)] = {
                "D": result(reduced[f], mcse=others.mcse),
                "D_full_minus_D_reduced": result(D - reduced[f], mcse=both(R.mcse, others.mcse))}
        change = {f: D - reduced[f] for f in reduced}
        most = max(change, key=lambda f: abs(change[f]))  # the first of equal ones
        found["O11|%s|summary" % source] = {
            "D_full": result(D, mcse=R.mcse), "smallest_D": result(min(reduced.values())), "largest_D": result(max(reduced.values())),
            "smallest_change": result(min(change.values())), "largest_change": result(max(change.values())),
            "largest_signed_change": result(change[most]), "fold_of_the_largest_signed_change": result(most)}


def main(order_path, task, part, out):
    began = time.time()
    data = content(order_path)
    order = json.loads(data.decode("ascii"))
    name = "busi_grouped" if part == "e5" else part
    cases, rows_of_bank = Cases(test_rows(order, task)), test_rows(order, name)
    bank = np.array([int(row["label"]) for row in rows_of_bank])
    here = "%s|%s|" % (task, name)
    found, arrays, banks = {}, {}, [[0, len(bank), int(bank.sum())]]
    if part == "e5":
        mine = [one for one in order["reduced"] if one.startswith(here)]
        smaller_banks(order, cases, rows_of_bank, bank, mine, task, found, arrays, banks)
    else:
        mine = [one for one in order["sources"] if one.startswith(here)]
        all_partners(order, cases, bank, mine, task, name, found, arrays)
        without_partner(order, cases, [one for one in order["controls"] if one.startswith(here)], found)

    buffer = io.BytesIO()
    np.savez(buffer, **{key.replace("|", "."): values for key, values in arrays.items()})
    stem = os.path.join(out, task + "_" + part)
    with open(stem + ".npz", "xb") as f:
        f.write(buffer.getvalue())
    own = os.path.abspath(__file__)
    record = {"program": "second", "task": task, "part": part, "order_sha256": hashlib.sha256(data).hexdigest().upper(),
              "arrays_sha256": hashlib.sha256(buffer.getvalue()).hexdigest().upper(),
              "program_sha256": {os.path.basename(own): hashlib.sha256(content(own)).hexdigest().upper()},
              "cases": [len(cases.label), len(cases.ill), cases.patients], "K": MAPS, "banks": banks,
              "draws": {"accepted": DRAWS, "skipped_single_class": cases.left_out, "seed": SEED, "sha256": cases.digest},
              "numbers": found}
    with open(stem + ".json", "x", encoding="ascii", newline="\n") as f:
        json.dump(record, f, indent=1, allow_nan=False)
    print("PROGRAM 2, %s, %s: %d sources, %d sets, %.0f s" % (task, part, len(mine), len(found), time.time() - began))


if __name__ == "__main__":
    try:
        if len(sys.argv) != 5 or sys.argv[3] not in ("busi_grouped", "busbra", "e5"):
            raise Halt("usage: see the first lines of this file")
        main(*sys.argv[1:])
    except Exception as problem:  # an unexpected text is left out, because it could hold a result
        lines = [step.lineno for step in traceback.extract_tb(problem.__traceback__) if step.filename == __file__]
        print("STOP %s: %s" % (type(problem).__name__, problem if isinstance(problem, Halt) else "lines %s" % lines))
        sys.exit(2)
