"""Check of Tables S24 to S29 as s6_tables_r1.py makes them.

  python -I -B s6_tables_check_r1.py <finished run folder> <SHA-256 of results/S7_COUNTS.json> <output folder of s6_tables_r1.py>

A separate way from the recorded results to the printed cells. The cells are taken from the .tex files. The result set of a row is found
from the printed labels of that row, not from cells.csv. The numbers are rounded from their exact decimal value. Then the printed
numbers and states are compared, and cells.csv must repeat the .tex files. Not compared with the recorded results are the row names in
the table of result sets and, in the table of failed checks, the cells for task and bank, score path, map and criterion.
In text_numbers.csv, five lines for each of the four model groups (permutation, D - D_S, Monte Carlo error, reduced banks, one group
left out), the four rows for the letter (the authors' response to the reviewers), and the numbers of changed signs and moved intervals
are compared; the other lines stay for a reader. monte_carlo_above_limit.csv is compared as a whole. Both programs read the same
recorded results, so an error in these results would not be seen here.
The terms and the numbers O3 to O11 of the result sets are explained in s6_tables_r1.py.

It reads only and writes nothing. It prints the numbers of tables, rows and cells, and the places of differences without their content.
Exit codes: 0 all equal, 1 differences, 2 stopped."""
import csv
import hashlib
import io
import json
import re
import sys
import traceback
from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal
from pathlib import Path

TASK = {"Calc.": "cbis_calcs", "Mass": "cbis_masses"}
BANK = {"BUSI": "busi_grouped", "BUS-BRA": "busbra"}
MODEL = {"Concatenation": ("concat", "fused_evid"), "Trusted multi-view": ("trusted_mv", "fused_evid"),
         "MobileNetV3 concatenation": ("mnv3_concat_ce", "fused_softmax"), "Opinion fusion, both inputs": ("fusion_v2", "fv2_both"),
         "Opinion fusion, nominal output": ("fusion_v2", "fv2_nominal_mammo"), "Late averaging": ("late_avg", "late_avg"),
         "Partner-only": ("partner_only", "partner_only"), "Standalone mammography": ("standalone_m", "standalone_m"),
         "Opinion fusion, ultrasound absent": ("fusion_v2", "fv2_absent"), "Opinion fusion, ultrasound bypassed": ("fusion_v2", "fv2_bypass")}
TRAINING = {"matched": "aligned", "random": "random", "--": "None"}
KIND = {"Stored against": "fixed map", "Single-image": "single scores", "Partner-only": "partner-only", "Late averaging": "late averaging",
        "Bypass path": "bypass", "Sampled batches": "repeat"}
GRID = ("0", "0.1", "0.25", "0.5", "0.75", "0.9", "1")
WORDS = {"models trained with label-matched partners": lambda f: f[3] == "aligned",
         "models trained with label-independent partners": lambda f: f[3] == "random",
         "late averaging": lambda f: f[2] == "late_avg", "the partner-only model": lambda f: f[2] == "partner_only"}
LETTER = {"fixed-model test": lambda f: f[5] == "fv2_nominal_mammo",
          "cross-evaluation, BUSI": lambda f: f[1] == "busi_grouped" and f[2] in ("concat", "trusted_mv", "mnv3_concat_ce", "late_avg"),
          "BUS-BRA replication": lambda f: f[1] == "busbra" and f[2] in ("concat", "late_avg"),
          "partner-only control": lambda f: f[2] == "partner_only"}
WRONG, SEEN = [], {"tables": 0, "rows": 0, "cells": 0, "lines": 0}
STATUS, RESULT, CHECKS, FAILED = {}, {}, [], []


class Stop(Exception):
    """A reason that may be printed. It holds no result."""


def need(ok, text):
    if not ok:
        raise Stop(text)


def same(printed, expected, place):
    SEEN["cells"] += 1
    if printed != expected:
        WRONG.append(place)


# Rounding from the exact value of the recorded number.

def n(x, places=3):
    value = Decimal(x).quantize(Decimal(1).scaleb(-places), ROUND_HALF_EVEN)
    return ("$-$" if value < 0 else "") + format(abs(value), "f")


def ci(e, places):
    return "%s [%s, %s]" % (n(e["value"], places), n(e["low"], places), n(e["high"], places))


def span(values, places, between=" to "):
    one, other = n(min(values), places), n(max(values), places)
    return one if one == other else one + between + other


def bound(x, places):
    """Rounded up, but not for a rest of the size of a rounding error."""
    unit = Decimal(1).scaleb(-places)
    return n(((Decimal(x) / unit - Decimal("1e-9")).to_integral_value(ROUND_CEILING)) * unit, places)


def power(x):
    if x == 0:
        return "0"
    value = Decimal(x)
    e = value.adjusted()
    lead = (value.scaleb(2 - e) - Decimal("1e-9")).to_integral_value(ROUND_CEILING)
    if lead >= 1000:
        lead, e = Decimal(100), e + 1
    return "$%s\\times10^{%d}$" % (format(lead.scaleb(-2).quantize(Decimal("0.01")), "f"), e)


def rows_of(data):
    return list(csv.DictReader(io.StringIO(data.decode("ascii"), newline="")))


def recorded(path, sha256):
    data = path.read_bytes()
    need(hashlib.sha256(data).hexdigest().upper() == sha256.upper(), "not the recorded file: " + path.name)
    return data


def load(run, counts_sha256):
    counts = json.loads(recorded(run / "results" / "S7_COUNTS.json", counts_sha256))
    order = json.loads(recorded(run / "checks" / "S6_CHECKS.json", counts["order_sha256"]))
    for row in rows_of(recorded(run / "results" / "S7_STATUS.csv", counts["files"]["S7_STATUS.csv"])):
        STATUS[row["set"]] = row
    for row in rows_of(recorded(run / "results" / "S7_RESULTS.csv", counts["files"]["S7_RESULTS.csv"])):
        name = row["quantity"] + ("(%s)" % row["p"] if row["p"] else "")
        RESULT.setdefault(row["set"], {})[name] = {key: float(row[column]) if row[column] else None for key, column in (
            ("value", "value"), ("low", "ci95_low"), ("high", "ci95_high"), ("error", "monte_carlo_error"))}
    folds = rows_of(recorded(run / "results" / "S7_FOLDS.csv", counts["files"]["S7_FOLDS.csv"]))
    CHECKS.extend(rows_of(recorded(run / "checks" / "S6_CHECKS.csv", order["files"]["S6_CHECKS.csv"])))
    FAILED.extend(row["check"] for row in CHECKS if row["decides"] == "yes" and row["result"] == "failed")
    direct = rows_of(recorded(run / "checks" / "S6_COMPARED_DIRECTLY.csv", order["files"]["S6_COMPARED_DIRECTLY.csv"]))
    nine = [row["fold"] for row in folds if row["malignant"] == "9"]
    need(len(nine) == 1 and len(folds) == 44, "not 44 groups, or not one with nine malignant images")
    return nine[0], direct


def table(out, name):
    """(The head, the rows) of a .tex file, as lists of printed cells."""
    lines = (out / "supplement" / name).read_bytes().decode("ascii").split("\n")
    need(lines[0].startswith("\\begin{tabular}") and lines[1] == "\\toprule" and lines[3] == "\\midrule", "another form of table: " + name)
    need(lines[-3:] == ["\\bottomrule", "\\end{tabular}", ""], "another end of table: " + name)
    body = [line for line in lines[4:-3] if line != "\\midrule"]
    need(all(line.endswith(" \\\\") for line in [lines[2]] + body), "a row without its end: " + name)
    split = [line[:-3].split(" & ") for line in [lines[2]] + body]
    need(len({len(row) for row in split}) == 1, "rows of different length: " + name)
    SEEN["tables"] += 1
    SEEN["rows"] += len(body)
    return split[0], split[1:]


def plain(name):
    return name.replace("\\textsuperscript{b}", "")


def state(one):
    row = STATUS[one]
    if row["status"] == "reported":
        return "reported"
    return "withheld (%s)" % ", ".join(str(k) for k, check in enumerate(FAILED, 1) if check in row["failed_checks"].split("; "))


def expected_cells(name, source, nine):
    """The printed numbers of one row of Tables S24 to S28, in the order of the columns. NINE: the group with nine malignant images."""
    full = RESULT["O6|" + source]
    if "S24" in name:
        return [ci(full["A_L"], 3), ci(full["A_R"], 3), ci(full["D"], 4), n(full["A_R"]["error"], 5)]
    if "S25" in name:
        curve = RESULT["O8|" + source]
        return [n(curve["A(%s)" % p]["value"]) for p in GRID] + [n(max(curve["A(%s)" % p]["error"] for p in GRID[1:6]), 5)]
    if "S26" in name:
        e = RESULT["O3|" + source]
        return [ci(e["A_S"], 3), ci(e["D_S"], 4), n(e["D_S"]["error"], 5), n(full["D"]["value"], 4), ci(e["D_minus_D_S"], 4),
                n(e["D_minus_D_S"]["error"], 5)]
    if "S27" in name:
        found = [n(full["D"]["value"], 4)]
        for number in ("O9|", "O10|"):  # the change is calculated again from the two values of D, and not taken from its own row
            e = RESULT[number + source]
            found += [ci(e["D"], 4), n(e["D"]["value"] - e["D_full"]["value"], 4), n(e["D_full_minus_D_reduced"]["error"], 5)]
        return found
    folds = {f: RESULT["O11|%s|fold%d" % (source, f)] for f in range(1, 45)}
    changes = {f: e["D"]["value"] - RESULT["O11|%s|summary" % source]["D_full"]["value"] for f, e in folds.items()}
    return [n(full["D"]["value"], 4), span([e["D"]["value"] for e in folds.values()], 4), span(list(changes.values()), 4),
            n(changes[int(nine)], 4), n(max(e["D_full_minus_D_reduced"]["error"] for e in folds.values()), 5)]


def model_tables(out, nine):
    planned = [one[3:] for one in STATUS if one.startswith("O6|")]
    small = [one[3:] for one in STATUS if one.startswith("O9|")]
    need((len(planned), len(small)) == (84, 36), "not 84 and 36 planned rows")
    for name, wanted, labels in (
            [("tabS_S%d_part%d.tex" % (k, part), [one for one in planned if one.startswith(task + "|")], 5)
             for k in (24, 25, 26) for part, task in enumerate(TASK.values(), 1)] + [("tabS_S27.tex", small, 4), ("tabS_S28.tex", small, 4)]):
        _, rows = table(out, name)
        found = []
        for k, row in enumerate(rows, 1):
            task, bank, (model, training, seed) = TASK[row[0]], BANK[row[1]] if labels == 5 else "busi_grouped", row[labels - 3:labels]
            family, mode = MODEL[plain(model)]
            source = "|".join((task, bank, family, TRAINING[training], seed, mode))
            need(source in wanted, "a row that is not planned: %s, row %d" % (name, k))
            found.append(source)
            held = STATUS["O6|" + source]["status"] == "reported"
            numbers = expected_cells(name, source, nine) if held else ["--"] * (len(row) - labels - 1)
            need(len(numbers) == len(row) - labels - 1, "another number of columns: " + name)
            for j, (printed, right) in enumerate(zip(row[labels:], numbers + [state("O6|" + source)]), labels + 1):
                same(printed, right, "%s, row %d, column %d" % (name, k, j))
        need(sorted(found) == sorted(wanted), "a planned row is missing or stands twice: " + name)


def other_tables(out):
    name = "tabS_S26_agreement.tex"
    found = []
    for k, row in enumerate(table(out, name)[1], 1):
        for bank in BANK.values() if row[1] == "both" else [BANK[row[1]]]:
            one = "O5|%s|%s|maps|None|%s|label_agreement" % (TASK[row[0]], bank, row[2])
            found.append(one)
            for j, quantity in enumerate(("mean", "smallest", "largest"), 3):
                same(row[j], n(RESULT[one][quantity]["value"]), "%s, row %d, column %d" % (name, k, j + 1))
    need(sorted(found) == sorted(one for one in STATUS if one.startswith("O5|")), "other rows of label agreement than planned")
    name = "tabS_S26_controls.tex"
    found = []
    for k, row in enumerate(table(out, name)[1], 1):
        family, mode = MODEL[row[1]]
        one = "O4|%s|busi_grouped|%s|%s|%s|%s" % (TASK[row[0]], family, "None" if family == "standalone_m" else "aligned", row[2], mode)
        found.append(one)
        e = RESULT.get(one)
        right = ["--"] * 3 if e is None else [n(e["A_L"]["value"]), n(e["A_S"]["value"]), power(abs(e["D_S"]["value"]))]
        for j, (printed, value) in enumerate(zip(row[3:], right + [state(one)]), 4):
            same(printed, value, "%s, row %d, column %d" % (name, k, j))
    need(sorted(found) == sorted(one for one in STATUS if one.startswith("O4|")), "other control rows than planned")


# Table S29.

def orders(row):
    return " / ".join(row[k] or "--" for k in ("changed_order", "created_ties", "broken_ties"))


def table_29(out, direct):
    def whole(name, rows, right):
        need(len(rows) == len(right) + 1, "another number of rows: " + name)
        right = right + [[sum(column) for column in zip(*right)]]
        for k, (row, values) in enumerate(zip(rows, right), 1):
            for j, (printed, value) in enumerate(zip(row[1:], values), 2):
                same(printed, str(value), "%s, row %d, column %d" % (name, k, j))

    name = "tabS_S29_part1_checks.tex"
    rows, right = table(out, name)[1], []
    for row in rows[:-1]:
        kind = [k for start, k in KIND.items() if row[0].startswith(start)]
        need(len(kind) == 1, "an unknown kind of check in the table")
        held = [c["result"] for c in CHECKS if c["decides"] == "yes" and c["kind"] == kind[0]]
        right.append([len(held), held.count("passed"), held.count("failed")])
    need(sum(one[0] for one in right) == 402 and len(right) == 6, "not the 402 planned checks")
    whole(name, rows, right)
    name = "tabS_S29_part1_sets.tex"
    right = []
    for k in range(3, 12):
        held = [row["status"] for one, row in STATUS.items() if one.startswith("O%d|" % k)]
        right.append([len(held), held.count("reported"), held.count("withheld")])
    need(sum(one[0] for one in right) == 2058, "not the 2,058 planned sets")
    whole(name, table(out, name)[1], right)

    name = "tabS_S29_part1_failed.tex"
    if FAILED:
        rows = table(out, name)[1]
        need(len(rows) == len(FAILED), "another number of failed checks in the table")
        by_name = {row["check"]: row for row in CHECKS}
        for k, (row, check) in enumerate(zip(rows, FAILED), 1):
            c = by_name[check]
            depend = sum(check in one["failed_checks"].split("; ") for one in STATUS.values())
            for j, value in ((0, str(k)), (4, c["scores"]), (5, power(float(c["largest_difference"]))), (6, c["not_equal"]), (7, orders(c)),
                             (9, str(depend))):
                same(row[j], value, "%s, row %d, column %d" % (name, k, j + 1))
    else:
        need((out / "supplement" / name).read_bytes() == b"No check failed.\n", "a table of failed checks without a failed check")

    def compared(kind, task, bank, family, rule, mode, place):
        held = [c for c in CHECKS if (c["kind"], c["task"], c["bank"], c["family"], c["training_rule"], c["mode"], c["map"]) == (
            kind + ", original layout", task, bank, family, rule, mode, place)]
        need(len(held) < 2, "a comparison stands twice")
        return power(float(held[0]["largest_difference"])) + "; " + orders(held[0]) if held else "--"

    places = {"L": "L_2026", "own label-independent pairs": "rand_2026", "L, group-complete bank": "e5a_L_2026",
              "R$_1$, group-complete bank": "e5a_R_1"}
    places.update({"R$_%d$" % k: "R_%d" % k for k in range(1, 6)}, **{"S$_%d$" % k: "S_%d" % k for k in (1, 2)})
    places.update({"L, without group %d" % f: "fold%d_L_2026" % f for f in (1, 2, 5, 12)})
    shown = 0
    for part, task in enumerate(TASK.values(), 1):
        name = "tabS_S29_part2_maps%d.tex" % part
        head, rows = table(out, name)
        need([places[row[0]] for row in rows] and len({row[0] for row in rows}) == len(rows) == 15 and len(head) == 7, "other maps: " + name)
        for j, title in enumerate(head[1:], 1):
            bank = "busbra" if title.endswith(", BUS-BRA") else "busi_grouped"
            model, training = plain(title.replace(", BUS-BRA", "")).split("; ")
            for k, row in enumerate(rows, 1):
                value = compared("fixed map", task, bank, MODEL[model][0], TRAINING[training], MODEL[model][1], places[row[0]])
                shown += value != "--"
                same(row[j], value, "%s, row %d, column %d" % (name, k, j + 1))
    name = "tabS_S29_part2_lookups.tex"
    rows = table(out, name)[1]
    need(len(rows) == 8 and len({tuple(row[:3]) for row in rows}) == 8, "not the eight planned rows: " + name)
    for k, row in enumerate(rows, 1):
        kind, (family, mode) = {"Partner-only": "partner-only", "Late averaging": "late averaging"}[row[2]], MODEL[row[2]]
        for j, place in ((3, "L_2026"), (4, "R_1")):
            value = compared(kind, TASK[row[0]], BANK[row[1]], family, "none", mode, place)
            shown += value != "--"
            same(row[j], value, "%s, row %d, column %d" % (name, k, j + 1))
    need(shown == 184, "not the 184 comparisons with the original layout")
    name = "tabS_S29_part2_coverage.tex"
    rows = table(out, name)[1]
    held = {row["source"]: row for row in direct if "O6|" + row["source"] in STATUS and row["maps_compared_directly"] != "0"}
    found = []
    for k, row in enumerate(rows, 1):
        family, mode = MODEL[plain(row[2])]
        source = "|".join((TASK[row[0]], BANK[row[1]], family, TRAINING[row[3]], row[4], mode))
        found.append(source)
        for j, column in enumerate(("maps_compared_directly", "of_these_used_in_the_results", "maps_used_in_the_results",
                                    "used_and_not_compared_directly"), 5):
            same(row[j], held[source][column], "%s, row %d, column %d" % (name, k, j + 1))
    need(sorted(found) == sorted(held), "other rows of coverage than recorded")


# The numbers for the text, and the two lists cells.csv and monte_carlo_above_limit.csv.

def text_numbers(out, nine):
    words = [row["words"] for row in rows_of((out / "text_numbers.csv").read_bytes())]
    SEEN["lines"] = len(words)

    def line(pattern, right, place):
        found = [m.groups() for m in (re.fullmatch(pattern, w) for w in words) if m]
        need(len(found) == 1, "a line of text_numbers.csv is missing or stands twice: " + place)
        for j, (printed, value) in enumerate(zip(found[0], right), 1):
            same(printed, str(value), "text_numbers.csv, %s, number %d" % (place, j))
        need(len(found[0]) == len(right), "another number of values: " + place)

    for group, belongs in WORDS.items():
        planned = [one[3:] for one in STATUS if one.startswith("O6|") and belongs(one[3:].split("|"))]
        held = [one for one in planned if STATUS["O6|" + one]["status"] == "reported"]
        some, tail = re.escape(group), r"(?: \(of \d+ planned; the others are withheld\))?"
        if held:
            e3, e4 = [RESULT["O3|" + one] for one in held], [RESULT["O6|" + one] for one in held]
            line(some + r", (\d+) evaluations" + tail + r": A_L (.+); A_S (.+); D_S (.+), lowest lower 95% bound (.+); D (.+)", [
                len(held), span([e["A_L"]["value"] for e in e4], 3), span([e["A_S"]["value"] for e in e3], 3),
                span([e["D_S"]["value"] for e in e3], 3), n(min(e["D_S"]["low"] for e in e3)),
                span([e["D"]["value"] for e in e4], 3)], group + ", permutation")
            limits = [e["D_minus_D_S"] for e in e3]
            line(some + r": D - D_S (.+); 95% interval above zero in (\d+), below zero in (\d+), with zero in (\d+); largest Monte Carlo "
                 r"error (.+)", [span([e["value"] for e in limits], 4), sum(e["low"] > 0 for e in limits), sum(e["high"] < 0 for e in limits),
                                 sum(e["low"] <= 0 <= e["high"] for e in limits), bound(max(e["error"] for e in limits), 5)], group + ", D - D_S")
            line(some + r", K = 500: Monte Carlo error of A_R above 0\.002 in (\d+) of (\d+), largest (.+); lowest lower 95% bound of D (.+)", [
                sum(e["A_R"]["error"] > 0.002 for e in e4), len(held), bound(max(e["A_R"]["error"] for e in e4), 5),
                n(min(e["D"]["low"] for e in e4))], group + ", Monte Carlo error")
        small = [one for one in held if "O9|" + one in STATUS]
        if small:
            a, b, full = ([RESULT[k + one]["D"] for one in small] for k in ("O9|", "O10|", "O6|"))
            line(some + r", (\d+) evaluations with BUSI" + tail + r": D (.+) with the full bank, (.+) group-complete, (.+) without the three "
                 r"images; lowest lower 95% bounds (.+) and (.+)", [len(small)] + [span([e["value"] for e in by], 3) for by in (full, a, b)]
                 + [n(min(e["low"] for e in by)) for by in (a, b)], group + ", reduced banks")
            each = [[RESULT["O11|%s|fold%d" % (one, f)]["D"]["value"] for f in range(1, 45)] for one in small]
            changes = [[value - RESULT["O11|%s|summary" % one]["D_full"]["value"] for value in values] for values, one in zip(each, small)]
            out_9 = [-RESULT["O11|%s|fold%s" % (one, nine)]["D_full_minus_D_reduced"]["value"] for one in small]
            line(some + r", one group left out: D between (.+); largest absolute change (.+); without the nine-malignant group, change (.+), D "
                 r"lower in (\d+), higher in (\d+), equal in (\d+) of (\d+)", [
                     span([v for values in each for v in values], 3, " and "), bound(max(abs(v) for values in changes for v in values), 4),
                     span(out_9, 4), sum(v < 0 for v in out_9), sum(v > 0 for v in out_9), sum(v == 0 for v in out_9), len(small)],
                 group + ", one group left out")
            flips = sum(any(v * e["value"] < 0 for v in values + [x["value"], y["value"]]) for values, e, x, y in zip(each, full, a, b))
            moved = sum((x["low"] > 0.02) != (e["low"] > 0.02) for by in (a, b) for x, e in zip(by, full))
            TOTAL["flips"] += flips
            TOTAL["moved"] += moved
    for group, belongs in LETTER.items():
        planned = [one[3:] for one in STATUS if one.startswith("O6|") and belongs(one[3:].split("|"))]
        errors = [RESULT["O6|" + one]["A_R"]["error"] for one in planned if STATUS["O6|" + one]["status"] == "reported"]
        line(re.escape(group) + r", K = 500: error of A_R (.+); above 0\.002 in (\d+) of (\d+) reported \((\d+) planned\)", [
            span(errors, 5) if errors else "not reported", sum(x > 0.002 for x in errors), len(errors), len(planned)], group + ", letter")
    same(sum(w.startswith("sign of D changed: ") for w in words), TOTAL["flips"], "text_numbers.csv, number of changed signs")
    same(sum(w.startswith("95% interval moved to or from lying above 0.02: ") for w in words), TOTAL["moved"], "text_numbers.csv, moved intervals")

    listed = [(row["set"], row["quantity"], float(row["monte_carlo_error"])) for row in rows_of((out / "monte_carlo_above_limit.csv").read_bytes())]
    right = [(one, quantity, e["error"]) for one, held in RESULT.items() if not one.startswith("O4|") for quantity, e in held.items()
             if e["error"] is not None and e["error"] > 0.002 and quantity != "D_full" and not quantity.endswith(("(0)", "(1)"))
             and not (quantity == "D" and "A_R" in held) and not (quantity == "D_S" and "A_S" in held)]
    same(sorted(listed), sorted(right), "monte_carlo_above_limit.csv")


TOTAL = {"flips": 0, "moved": 0}


def same_cells(out):
    """cells.csv must repeat the .tex files: the same tables, the same rows, the same titles and the same printed texts."""
    listed = {}
    for row in rows_of((out / "cells.csv").read_bytes()):
        listed.setdefault(row["table"], []).append((int(row["row"]), row["column"], row["printed"]))
    names = sorted(path.name for path in (out / "supplement").iterdir())
    need(sorted(listed) == [name for name in names if FAILED or name != "tabS_S29_part1_failed.tex"], "cells.csv names other tables")
    before = dict(SEEN)
    for name, cells in listed.items():
        head, rows = table(out, name)
        if cells != [(k, title, text) for k, row in enumerate(rows, 1) for title, text in zip(head, row)]:
            WRONG.append("cells.csv does not repeat " + name)
    SEEN.update(before)  # these tables were counted before


def main(run, counts_sha256, out):
    run, out = Path(run), Path(out)
    record = json.loads((out / "RECORD.json").read_bytes())
    files = {str(path.relative_to(out)).replace("\\", "/") for path in out.rglob("*") if path.is_file()}
    need(files == set(record["written"]) | {"RECORD.json"}, "other files than the record names")
    for name, sha256 in record["written"].items():
        recorded(out / name, sha256)
    need(record["read"]["results/S7_COUNTS.json"] == counts_sha256.upper(), "the tables were made from another record")
    nine, direct = load(run, counts_sha256)
    model_tables(out, nine)
    other_tables(out)
    table_29(out, direct)
    text_numbers(out, nine)
    same_cells(out)
    for place in WRONG:
        print("DIFFERS: " + place)
    print("TABLES CHECK: %d tables, %d rows, %d values compared, %d differences" % (SEEN["tables"], SEEN["rows"], SEEN["cells"], len(WRONG)))
    return 1 if WRONG else 0


if __name__ == "__main__":
    try:
        need(len(sys.argv) == 4, "usage: see the first lines of this file")
        sys.exit(main(*sys.argv[1:]))
    except Stop as e:
        print("STOP: " + str(e))
        sys.exit(2)
    except Exception as e:  # an unexpected text could hold a result
        print("STOP %s: lines %s" % (type(e).__name__, [f.lineno for f in traceback.extract_tb(e.__traceback__)]))
        sys.exit(2)
