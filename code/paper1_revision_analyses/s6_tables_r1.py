"""Tables S24 to S29 of Supplementary File 1 and the numbers for the text, from the recorded results of the analyses with stored scores:
500 re-pairings, permutation control and bank variations (protocol S4, sections 6, 7.1, 7.4 and 10.1). Reads only. It calculates no
AUROC, no interval and no new error: it selects, turns signs, counts, takes the lowest and the highest value, and rounds.

  python -I -B s6_tables_r1.py <finished run folder> <SHA-256 of results/S7_COUNTS.json> <new output folder>

Read are results/S7_COUNTS.json, S7_STATUS.csv, S7_RESULTS.csv, S7_FOLDS.csv and checks/S6_CHECKS.json, S6_CHECKS.csv,
S6_COMPARED_DIRECTLY.csv (S6 is the job of these analyses, S7 its statistics). S7_COUNTS.json is compared with the given SHA-256, and
every other file with the SHA-256 that stands in S7_COUNTS.json or S6_CHECKS.json. S7_PER_MAP.npz and the score tables are not opened.
S6_CHECKS.json holds local paths; nothing of them is copied.

Terms: A_L is the AUROC with label-matched partners, A_R the mean AUROC over 500 label-independent re-pairings, D = A_L - A_R, A_S the mean
AUROC over 500 permutations of the label-matched partners, D_S = A_L - A_S, and A(p) the AUROC of partial label matching. The bank is the
set of ultrasound test images from which partners come. A source is one evaluation, named by task, bank, model family, training rule
("aligned" = label-matched, "random" = label-independent), seed and output. A set is one planned result of a source; its number, O3 to
O11, is the analysis (see ANALYSES). These numbers are not the names O2 and O3 of the protocols (partial label matching, BUS-BRA
replication). In the names of variables, e3, e4 and e5 are the permutation control, the 500 re-pairings and the bank variations. "Letter"
in the printed places means the authors' response to the reviewers.

Written are supplement/tabS_S24_part1.tex and the other tables, cells.csv (where each printed cell comes from), text_numbers.csv,
monte_carlo_above_limit.csv, and at last RECORD.json. A folder without RECORD.json is not a finished output. The program prints
hashes, the number of files and the number of table cells, no result. Exit 0: done. 2: stopped."""
import csv
import hashlib
import io
import json
import math
import sys
import traceback
from pathlib import Path

LIMIT, MARGIN, SAME = 0.002, 0.02, 1e-12  # limit of the Monte Carlo error, audit margin, rounding of the computer
TASKS = {"cbis_calcs": "Calc.", "cbis_masses": "Mass"}
BANKS = {"busi_grouped": "BUSI", "busbra": "BUS-BRA"}
SEEDS = ("2026", "2027", "2028")
RULES = {"aligned": "matched", "random": "random", "None": "--", "none": "--"}
GRID = ("0", "0.1", "0.25", "0.5", "0.75", "0.9", "1")
FOLDS = range(1, 45)
BOTH, ONE = ("aligned", "random"), ("busi_grouped",)
MODELS = (  # family, output, printed name, training rules, banks: the order of Tables S15 to S19
    ("concat", "fused_evid", "Concatenation", BOTH, tuple(BANKS)),
    ("trusted_mv", "fused_evid", "Trusted multi-view", BOTH, ONE),
    ("mnv3_concat_ce", "fused_softmax", "MobileNetV3 concatenation", BOTH, ONE),
    ("fusion_v2", "fv2_both", "Opinion fusion, both inputs", ("aligned",), ONE),
    ("fusion_v2", "fv2_nominal_mammo", "Opinion fusion, nominal output\\textsuperscript{b}", ("aligned",), ONE),
    ("late_avg", "late_avg", "Late averaging", ("None",), tuple(BANKS)),
    ("partner_only", "partner_only", "Partner-only", ("None",), tuple(BANKS)))
REDUCED = ("concat", "trusted_mv", "late_avg", "partner_only")
CONTROLS = (("standalone_m", "None", "standalone_m", "Standalone mammography"),
            ("fusion_v2", "aligned", "fv2_absent", "Opinion fusion, ultrasound absent"),
            ("fusion_v2", "aligned", "fv2_bypass", "Opinion fusion, ultrasound bypassed"))
NAMES = {(family, mode): name for family, mode, name, _, _ in MODELS}
NAMES.update({(family, mode): name for family, _, mode, name in CONTROLS})
NAMES["standalone_u", "standalone_u"] = "Ultrasound model, single images"
GROUPS = {  # in say_permutation and say_bank, a line for one group never mixes these four
    "matched": "models trained with label-matched partners", "random": "models trained with label-independent partners",
    "late_avg": "late averaging", "partner_only": "the partner-only model"}
PLANNED = {"matched": (36, 12), "random": (24, 12), "late_avg": (12, 6), "partner_only": (12, 6)}  # all, and with reduced banks
MADE = {"fixed map": 168, "single scores": 4, "partner-only": 8, "late averaging": 8, "bypass": 10, "repeat": 204}
KINDS = {"fixed map": "Stored against separately computed scores, fixed maps (seed 2026)",
         "single scores": "Single-image scores, two programs, every image (seed 2026)",
         "partner-only": "Partner-only, scores of two maps (seed 2026)",
         "late averaging": "Late averaging, scores of two maps (seed 2026)",
         "bypass": "Bypass path, five other partner assignments and the absent path (seed 2026)",
         "repeat": "Sampled batches repeated in a new process, bit for bit (all seeds)"}
ANALYSES = {"O3": "Permutation control", "O4": "Negative controls", "O5": "Label agreement of the permuted maps",
            "O6": "$A_L$, $A_R$ and $D$", "O7": "Monte Carlo errors of $A_R$ and $D$", "O8": "Partial label matching",
            "O9": "Group-complete bank", "O10": "Three images removed", "O11": "Leave-one-group-out"}
# The 15 fixed maps, in the order of the table: L label-matched, R re-pairings, S permutations, e5a without the three groups that hold
# the unresolved similarity candidates, fold without one group.
MAPS = {"L_2026": "L", "rand_2026": "own label-independent pairs"}
MAPS.update({"R_%d" % k: "R$_%d$" % k for k in range(1, 6)})
MAPS.update({"S_%d" % k: "S$_%d$" % k for k in (1, 2)})
MAPS.update({"e5a_L_2026": "L, group-complete bank", "e5a_R_1": "R$_1$, group-complete bank"})
MAPS.update({"fold%d_L_2026" % f: "L, without group %d" % f for f in (1, 2, 5, 12)})
SAME_ERROR = {"D": "A_R", "D_S": "A_S"}  # A_L comes from one fixed map, so these errors are equal and count once
F_STATUS, F_RESULTS, F_CHECKS, F_DIRECT = "S7_STATUS.csv", "S7_RESULTS.csv", "S6_CHECKS.csv", "S6_COMPARED_DIRECTLY.csv"

STATUS, RESULT, CHECKS, FAILED, FILES, SAID, CELLS = {}, {}, [], {}, {}, [], []


class Stop(Exception):
    """A reason that may be printed. It holds no result."""


def need(ok, text):
    if not ok:
        raise Stop(text)


def sha(data):
    return hashlib.sha256(data).hexdigest().upper()


def rows_of(data):
    return list(csv.DictReader(io.StringIO(data.decode("ascii"), newline="")))


def make_sources():
    """{source: its fields, printed name and group}, in the order of the tables."""
    found = {}
    for task in TASKS:
        for bank in BANKS:
            for family, mode, name, rules, banks in MODELS:
                for rule in rules if bank in banks else ():
                    for seed in SEEDS:
                        found["|".join((task, bank, family, rule, seed, mode))] = {
                            "task": task, "bank": bank, "family": family, "rule": rule, "seed": seed, "name": name,
                            "group": {"aligned": "matched", "random": "random"}.get(rule, family),
                            "reduced": bank == "busi_grouped" and family in REDUCED}
    return found


SOURCES = make_sources()


def sets_of(source):
    found = [number + "|" + source for number in ("O3", "O6", "O7", "O8")]
    if SOURCES[source]["reduced"]:
        found += ["O9|" + source, "O10|" + source, "O11|%s|summary" % source] + ["O11|%s|fold%d" % (source, f) for f in FOLDS]
    return found


def controls():
    return {"|".join((task, "busi_grouped", family, rule, seed, mode)): (task, name, seed)
            for task in TASKS for family, rule, mode, name in CONTROLS for seed in SEEDS}


def agreement_set(task, bank, seed):
    return "O5|%s|%s|maps|None|%s|label_agreement" % (task, bank, seed)


def number(text):
    value = float(text)
    need(math.isfinite(value), "a value is not a finite number")
    return value


def limits(row, name):
    low, high = row[name + "_low"], row[name + "_high"]
    need((low == "") == (high == ""), "an interval has one limit only")
    return None if low == "" else (number(low), number(high))


def load(root, counts_sha256):
    """Fills STATUS, RESULT, CHECKS and FAILED. Returns the counts, the groups, the coverage and the SHA-256 of every file read."""
    read = {}

    def data(folder, name, expected):
        content = (root / folder / name).read_bytes()
        read[folder + "/" + name] = sha(content)
        need(sha(content) == expected.upper(), "not the recorded file: %s/%s" % (folder, name))
        return content

    counts = json.loads(data("results", "S7_COUNTS.json", counts_sha256).decode("ascii"))
    order = json.loads(data("checks", "S6_CHECKS.json", counts["order_sha256"]).decode("ascii"))
    need(order["plan_sha256"] == counts["plan_sha256"], "the checks belong to another plan")
    for row in rows_of(data("results", F_STATUS, counts["files"][F_STATUS])):
        need(row["set"] not in STATUS and row["status"] in ("reported", "withheld"), "a set stands twice or has another status")
        need((row["status"] == "withheld") == bool(row["failed_checks"]), "a withheld set without a reason, or the opposite")
        STATUS[row["set"]] = row
    for row in rows_of(data("results", F_RESULTS, counts["files"][F_RESULTS])):
        quantity = row["quantity"] + ("(%s)" % row["p"] if row["p"] else "")
        held = RESULT.setdefault(row["set"], {})
        need(quantity not in held, "a quantity stands twice in a set")
        held[quantity] = {"value": number(row["value"]), "ci95": limits(row, "ci95"),
                          "mcse": None if row["monte_carlo_error"] == "" else number(row["monte_carlo_error"])}
    folds = rows_of(data("results", "S7_FOLDS.csv", counts["files"]["S7_FOLDS.csv"]))
    CHECKS.extend(rows_of(data("checks", F_CHECKS, order["files"][F_CHECKS])))
    coverage = rows_of(data("checks", F_DIRECT, order["files"][F_DIRECT]))
    need(len({row["check"] for row in CHECKS}) == len(CHECKS), "a check stands twice")
    for row in CHECKS:
        if row["decides"] == "yes" and row["result"] == "failed":
            FAILED[row["check"]] = len(FAILED) + 1  # the number of its row in Table S29
    return counts, folds, coverage, read


def reported(source):
    return STATUS["O6|" + source]["status"] == "reported"


def change(e5):
    """D with the reduced bank minus D with the full bank. The job wrote the opposite difference, so the sign is turned here, once."""
    return -e5["D_full_minus_D_reduced"]["value"]


def folds_of(source):
    return {f: RESULT["O11|%s|fold%d" % (source, f)] for f in FOLDS}


def near(a, b, text):
    need(abs(a - b) <= SAME, "values that must be equal are not: " + text)


def check(counts, folds):
    """The files must hold exactly the planned sets, agree with each other and with the counts of the job. Returns the number of the
    group with nine malignant images."""
    planned = [one for source in SOURCES for one in sets_of(source)] + ["O4|" + one for one in controls()]
    planned += [agreement_set(task, bank, seed) for task in TASKS for bank in BANKS for seed in SEEDS]
    need(len(SOURCES) == 84 and len(planned) == 2058 and set(planned) == set(STATUS), "other sets than the 2,058 planned ones")
    need({one for one, row in STATUS.items() if row["status"] == "reported"} == set(RESULT), "results and status do not agree")
    for source in SOURCES:
        need(len({(STATUS[one]["status"], STATUS[one]["failed_checks"]) for one in sets_of(source)}) == 1, "one source, two states")
    for name, sizes in PLANNED.items():
        mine = [s["reduced"] for s in SOURCES.values() if s["group"] == name]
        need((len(mine), sum(mine)) == sizes, "a group of another size: " + name)
    found = {kind: [row["result"] for row in CHECKS if row["decides"] == "yes" and row["kind"] == kind] for kind in MADE}
    need(sum(map(len, found.values())) == sum(row["decides"] == "yes" for row in CHECKS) == 402, "not the 402 planned checks")
    need({kind: len(held) for kind, held in found.items()} == MADE == counts["checks_made"], "other kinds of checks than planned")
    need({kind: held.count("passed") for kind, held in found.items()} == counts["checks_passed"], "another number of passed checks")
    need(sorted(FAILED) == sorted(counts["checks_failed"]), "other failed checks than the job recorded")
    need(all(reason in FAILED for row in STATUS.values() for reason in row["failed_checks"].split("; ") if reason), "an unknown reason")
    need(set(counts["sets"]) == set(ANALYSES), "other analyses than planned")
    for analysis, held in counts["sets"].items():
        mine = [row["status"] for row in STATUS.values() if row["analysis"] == analysis]
        need((len(mine), mine.count("reported"), mine.count("withheld")) == (held["eligible"], held["computed"], held["withheld"]),
             "another number of sets: " + analysis)
    nine = counts["without_the_group_with_nine_malignant_images"]["fold"]
    need([int(row["fold"]) for row in folds] == list(FOLDS), "not the 44 groups")
    need([int(row["fold"]) for row in folds if int(row["malignant"]) == 9] == [nine], "another group with nine malignant images")

    for source, facts in SOURCES.items():
        if not reported(source):
            continue
        e3, e4, curve = (RESULT[one + "|" + source] for one in ("O3", "O6", "O8"))
        near(e3["A_L"]["value"], e4["A_L"]["value"], "A_L")
        near(e3["D_S"]["value"], e3["A_L"]["value"] - e3["A_S"]["value"], "D_S")
        near(e4["D"]["value"], e4["A_L"]["value"] - e4["A_R"]["value"], "D")
        near(e3["D_minus_D_S"]["value"], e4["D"]["value"] - e3["D_S"]["value"], "D minus D_S")
        near(e4["D"]["mcse"], e4["A_R"]["mcse"], "errors of A_R and D")
        near(e3["D_S"]["mcse"], e3["A_S"]["mcse"], "errors of A_S and D_S")
        near(curve["A(0)"]["value"], e4["A_R"]["value"], "A(0)")
        near(curve["A(1)"]["value"], e4["A_L"]["value"], "A(1)")
        if facts["reduced"]:
            for one in ("O9", "O10"):
                e5 = RESULT[one + "|" + source]
                near(e5["D_full"]["value"], e4["D"]["value"], "D with the full bank")
                near(change(e5), e5["D"]["value"] - e4["D"]["value"], "change")
            each, summary = folds_of(source), RESULT["O11|%s|summary" % source]
            near(summary["D_full"]["value"], e4["D"]["value"], "D with the full bank, groups")
            # smallest_change and largest_change of the job are full minus reduced: with the sign they change places
            near(min(change(e) for e in each.values()), -summary["largest_change"]["value"], "lowest change")
            near(max(change(e) for e in each.values()), -summary["smallest_change"]["value"], "highest change")
            near(min(e["D"]["value"] for e in each.values()), summary["smallest_D"]["value"], "smallest D")
            near(max(e["D"]["value"] for e in each.values()), summary["largest_D"]["value"], "largest D")
    return nine


# Printing: the rounding of pc2_tables_r1.py. Every comparison with 0, 0.002 or 0.02 uses the values before rounding.

def n(x, d=3):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$") if s.startswith("-") else s


def up(x, d):
    return n(math.ceil(x * 10 ** d - 1e-9) / 10 ** d, d)


def ci(e, d):
    return "%s [%s, %s]" % (n(e["value"], d), n(e["ci95"][0], d), n(e["ci95"][1], d))


def rng(values, d, sep=" to "):
    low, high = n(min(values), d), n(max(values), d)
    return low if low == high else low + sep + high


def sci(x):
    """A small positive number with two decimals, rounded up, so that a printed bound is never below the value."""
    if x == 0:
        return "0"
    power = math.floor(math.log10(x))
    lead = math.ceil(x / 10 ** power * 100 - 1e-9) / 100
    if lead >= 10:
        lead, power = 1, power + 1
    return f"${lead:.2f}\\times10^{{{power}}}$"


def state(row):
    """Reported, or withheld with the numbers of the failed checks in Table S29."""
    if row["status"] == "reported":
        return "reported"
    return "withheld (%s)" % ", ".join(str(k) for k in sorted(FAILED[reason] for reason in row["failed_checks"].split("; ")))


def cell(text, one, quantity, file=F_RESULTS):
    """A printed text and where it comes from: the file, the set (or the check, or the source), and the quantity."""
    return str(text), file, one, quantity


def tabular(name, cols, head, rows):
    """ROWS holds lists of cells; None is a line. The rows are counted from 1, without the lines."""
    body, count = "", 0
    for row in rows:
        if row is None:
            body += "\\midrule\n"
            continue
        count += 1
        need(len(row) == len(head), "another number of cells: " + name)
        body += " & ".join(text for text, _, _, _ in row) + " \\\\\n"
        CELLS.extend([name, count, title, text, file, one, quantity] for title, (text, file, one, quantity) in zip(head, row))
    FILES["supplement/" + name] = ("\\begin{tabular}{" + cols + "}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n" + body
                                   + "\\bottomrule\n\\end{tabular}\n")


def model_table(name, sources, head, cells, bank=True):
    """One row for each planned source, also for a withheld one. A line stands between two banks and between two tasks."""
    first = ["Task"] + (["Bank"] if bank else []) + ["Model", "Training", "Seed"]
    rows, before = [], None
    for source in sources:
        s, one = SOURCES[source], "O6|" + source
        if before not in (None, (s["task"], s["bank"])):
            rows.append(None)
        before = s["task"], s["bank"]
        labels = [TASKS[s["task"]]] + ([BANKS[s["bank"]]] if bank else []) + [s["name"], RULES[s["rule"]], s["seed"]]
        body = cells(source) if reported(source) else [cell("--", one, "withheld", F_STATUS)] * len(head)
        rows.append([cell(text, one, "name", F_STATUS) for text in labels] + body + [cell(state(STATUS[one]), one, "status", F_STATUS)])
    tabular(name, "l" * len(first) + "c" * len(head) + "l", first + head + ["Status"], rows)


# The functions cells_24 to cells_28 make the cells of one row of Tables S24 to S28.

def cells_24(source):
    one = "O6|" + source
    e = RESULT[one]
    return [cell(ci(e["A_L"], 3), one, "A_L: value, ci95"), cell(ci(e["A_R"], 3), one, "A_R: value, ci95"),
            cell(ci(e["D"], 4), one, "D: value, ci95"), cell(n(e["A_R"]["mcse"], 5), one, "A_R: error")]


def cells_25(source):
    one = "O8|" + source
    e = RESULT[one]
    return [cell(n(e["A(%s)" % p]["value"]), one, "A(%s): value" % p) for p in GRID] + [
        cell(n(max(e["A(%s)" % p]["mcse"] for p in GRID[1:-1]), 5), one, "A(0.1) to A(0.9): largest error")]


def cells_26(source):
    one, other = "O3|" + source, "O6|" + source
    e = RESULT[one]
    return [cell(ci(e["A_S"], 3), one, "A_S: value, ci95"), cell(ci(e["D_S"], 4), one, "D_S: value, ci95"),
            cell(n(e["A_S"]["mcse"], 5), one, "A_S: error"), cell(n(RESULT[other]["D"]["value"], 4), other, "D: value"),
            cell(ci(e["D_minus_D_S"], 4), one, "D_minus_D_S: value, ci95"), cell(n(e["D_minus_D_S"]["mcse"], 5), one, "D_minus_D_S: error")]


def cells_27(source):
    found = [cell(n(RESULT["O6|" + source]["D"]["value"], 4), "O6|" + source, "D: value")]
    for one in ("O9|" + source, "O10|" + source):
        e = RESULT[one]
        found += [cell(ci(e["D"], 4), one, "D: value, ci95"), cell(n(change(e), 4), one, "minus D_full_minus_D_reduced: value"),
                  cell(n(e["D_full_minus_D_reduced"]["mcse"], 5), one, "D_full_minus_D_reduced: error")]
    return found


def cells_28(nine):
    def cells(source):
        each, folds = folds_of(source), "O11|%s|fold1 to fold44" % source
        return [cell(n(RESULT["O6|" + source]["D"]["value"], 4), "O6|" + source, "D: value"),
                cell(rng([e["D"]["value"] for e in each.values()], 4), folds, "D: lowest and highest value"),
                cell(rng([change(e) for e in each.values()], 4), folds, "minus D_full_minus_D_reduced: lowest and highest value"),
                cell(n(change(each[nine]), 4), "O11|%s|fold%d" % (source, nine), "minus D_full_minus_D_reduced: value"),
                cell(n(max(e["D_full_minus_D_reduced"]["mcse"] for e in each.values()), 5), folds, "D_full_minus_D_reduced: largest error")]
    return cells


def tables_24_to_28(nine):
    interval = " [95\\% CI]"
    for part, task in enumerate(TASKS, 1):
        mine = [source for source, s in SOURCES.items() if s["task"] == task]
        model_table("tabS_S24_part%d.tex" % part, mine, ["$A_L$" + interval, "$A_R$" + interval, "$D$" + interval, "MC SE"], cells_24)
        model_table("tabS_S25_part%d.tex" % part, mine, ["$A(%s)$" % p for p in GRID] + ["Largest MC SE"], cells_25)
        model_table("tabS_S26_part%d.tex" % part, mine, ["$A_S$" + interval, "$D_S$" + interval, "MC SE of $D_S$", "$D$",
                                                         "$D - D_S$" + interval, "MC SE of $D - D_S$"], cells_26)
    small = [source for source, s in SOURCES.items() if s["reduced"]]
    model_table("tabS_S27.tex", small, ["$D$, full bank", "$D$" + interval + ", group-complete bank", "Change (a)", "MC SE (a)",
                                        "$D$" + interval + ", three images removed", "Change (b)", "MC SE (b)"], cells_27, bank=False)
    model_table("tabS_S28.tex", small, ["$D$, full bank", "$D$, 44 banks", "Change, 44 banks",
                                        "Change without the nine-malignant group", "Largest MC SE"], cells_28(nine), bank=False)

    rows = []  # below Table S26: label agreement; one row where the two banks have the same three numbers
    for task in TASKS:
        for seed in SEEDS:
            held = {bank: [RESULT[agreement_set(task, bank, seed)][q]["value"] for q in ("mean", "smallest", "largest")] for bank in BANKS}
            same = held["busi_grouped"] == held["busbra"]
            for bank in ["busi_grouped"] if same else BANKS:
                one = agreement_set(task, bank, seed)
                rows.append([cell(text, one, "name", F_STATUS) for text in (TASKS[task], "both" if same else BANKS[bank], seed)]
                            + [cell(n(x), one, q + ": value") for q, x in zip(("mean", "smallest", "largest"), held[bank])])
    tabular("tabS_S26_agreement.tex", "lllccc", ["Task", "Bank", "Seed", "Mean over 500 maps", "Smallest map", "Largest map"], rows)
    rows = []  # below Table S26: the outputs that do not use the partner
    for control, (task, name, seed) in controls().items():
        one = "O4|" + control
        e = RESULT.get(one)
        body = [cell("--", one, "withheld", F_STATUS)] * 3 if e is None else [
            cell(n(e["A_L"]["value"]), one, "A_L: value"), cell(n(e["A_S"]["value"]), one, "A_S: value"),
            cell(sci(abs(e["D_S"]["value"])), one, "D_S: absolute value")]
        rows.append([cell(text, one, "name", F_STATUS) for text in (TASKS[task], name, seed)] + body
                    + [cell(state(STATUS[one]), one, "status", F_STATUS)])
    tabular("tabS_S26_controls.tex", "lllcccl", ["Task", "Output", "Seed", "$A_L$", "$A_S$", "$|D_S|$", "Status"], rows)


# Table S29.

def path_name(row):
    rule = RULES[row["training_rule"]]
    return NAMES[row["family"], row["mode"]] + ("" if rule == "--" else "; " + rule) + ", seed " + row["seed"]


def where(row):
    return ", ".join(short[row[k]] for k, short in (("task", TASKS), ("bank", BANKS)) if row[k] != "none")


def orders(row):
    return " / ".join(row[k] or "--" for k in ("changed_order", "created_ties", "broken_ties"))


def criterion(row):
    """What the failed check did not meet (S4, 7.1). For the bypass path, only the size of the difference decides."""
    if row["kind"] == "repeat":
        return "bit for bit"
    order_decides = row["kind"] != "bypass"
    found = [name for name, failed in (
        ("tolerance", int(row["above_the_limit"]) > 0), ("ordering", order_decides and int(row["changed_order"]) > 0),
        ("ties", order_decides and int(row["created_ties"]) + int(row["broken_ties"]) > 0)) if failed]
    need(found, "a failed check without a criterion that was not met")
    return ", ".join(found)


def with_sum(rows):
    """The rows, a line, and their sum. The first cell is the name; the other cells are whole numbers."""
    return rows + [None, [cell("All", "all rows", "name", F_CHECKS)] + [
        cell(sum(int(row[k][0]) for row in rows), "all rows", "sum of this column", F_CHECKS) for k in range(1, len(rows[0]))]]


def table_29(counts, coverage):
    """Part 1: totals, result sets and failed checks. Part 2: comparison with the original layout for each map, and the coverage."""
    rows = [[cell(name, kind, "name", F_CHECKS), cell(MADE[kind], kind, "decides yes", F_CHECKS),
             cell(counts["checks_passed"][kind], kind, "decides yes, passed", F_CHECKS),
             cell(MADE[kind] - counts["checks_passed"][kind], kind, "decides yes, failed", F_CHECKS)] for kind, name in KINDS.items()]
    tabular("tabS_S29_part1_checks.tex", "lrrr", ["Kind of check", "Made", "Passed", "Failed"], with_sum(rows))
    rows = [[cell(name, one, "name", F_STATUS)] + [cell(counts["sets"][one][k], one, k, F_STATUS) for k in ("eligible", "computed", "withheld")]
            for one, name in ANALYSES.items()]
    tabular("tabS_S29_part1_sets.tex", "lrrr", ["Result sets", "Planned", "Computed", "Withheld"], with_sum(rows))
    if FAILED:
        rows = []
        for row in (row for row in CHECKS if row["check"] in FAILED):
            depend = sum(row["check"] in one["failed_checks"].split("; ") for one in STATUS.values())
            texts = {"row number": FAILED[row["check"]], "task, bank": where(row), "family, mode, training_rule, seed": path_name(row),
                     "map": MAPS.get(row["map"], row["map"]), "scores": row["scores"], "largest_difference": sci(number(row["largest_difference"])),
                     "not_equal": row["not_equal"], "changed_order, created_ties, broken_ties": orders(row),
                     "criterion, from the counts": criterion(row), "sets with this check in failed_checks": depend}
            rows.append([cell(text, row["check"], quantity, F_CHECKS) for quantity, text in texts.items()])
        tabular("tabS_S29_part1_failed.tex", "rlllrrrcll", ["\\#", "Task, bank", "Score path", "Map", "Scores", "Max $|\\Delta|$",
                "Not identical", "Orderings reversed / ties created / broken", "Criterion not met", "Result sets withheld"], rows)
    else:
        FILES["supplement/tabS_S29_part1_failed.tex"] = "No check failed.\n"

    old = {}  # the comparison with the original layout: {(kind, task): {(score path, bank): {map: row}}}
    for row in CHECKS:
        if row["kind"].endswith(", original layout"):
            need(row["decides"] == "no", "a comparison with the original layout decides")
            old.setdefault((row["kind"].split(",")[0], row["task"]), {}).setdefault((path_name(row), row["bank"]), {})[row["map"]] = row
    need(sum(len(maps) for by in old.values() for maps in by.values()) == 184, "not the 184 planned comparisons with the original layout")

    def compared(row):
        if row is None:
            return cell("--", "no such map for this model", "", F_CHECKS)
        return cell(sci(number(row["largest_difference"])) + "; " + orders(row), row["check"],
                    "largest_difference; changed_order, created_ties, broken_ties", F_CHECKS)
    for part, task in enumerate(TASKS, 1):
        by = old["fixed map", task]
        need(all(set(maps) <= set(MAPS) for maps in by.values()), "an unknown fixed map")
        head = [name.replace(", seed 2026", "") + ("" if bank == "busi_grouped" else ", BUS-BRA") for name, bank in by]
        tabular("tabS_S29_part2_maps%d.tex" % part, "l" + "c" * len(by), ["Map (%s)" % TASKS[task]] + head, [
            [cell(text, place, "map", F_CHECKS)] + [compared(maps.get(place)) for maps in by.values()] for place, text in MAPS.items()])
    rows = [[cell(text, name, "name", F_CHECKS) for text in (TASKS[task], BANKS[bank], name.replace(", seed 2026", ""))]
            + [compared(maps[place]) for place in ("L_2026", "R_1")]
            for (kind, task), by in old.items() if kind != "fixed map" for (name, bank), maps in by.items()]
    tabular("tabS_S29_part2_lookups.tex", "lllcc", ["Task", "Bank", "Model", "Map L", "Map R$_1$"], rows)
    every = [row for by in old.values() for maps in by.values() for row in maps.values()]
    outside = [row for row in every if any(int(row[k]) > 0 for k in ("above_the_limit", "changed_order", "created_ties", "broken_ties"))]
    say("supplement, Table S29, original layout", "%d of %d maps had a difference above 1e-6, a changed ordering, or a created or broken "
        "tie%s" % (len(outside), len(every), "".join("; %s, %s, %s: %s, %s" % (where(row), path_name(row), MAPS.get(row["map"], row["map"]), sci(
            number(row["largest_difference"])), orders(row)) for row in outside)))
    other = [row for row in CHECKS if row["kind"] == "repeat, other outputs of the same runs"]
    need(len(every) + len(other) + 402 == len(CHECKS), "an unknown kind of comparison")
    say("supplement, Table S29, only reported", "other outputs of the repeated batches: %d comparisons, unequal scores in %d" % (
        len(other), sum(int(row["not_equal"]) > 0 for row in other)))

    mine = [row for row in coverage if row["source"] in SOURCES]
    need(len(mine) == 84 and len(coverage) == 102, "the coverage names other sources")
    direct, rows = [row for row in mine if int(row["maps_compared_directly"]) > 0], []
    for row in direct:
        s = SOURCES[row["source"]]
        rows.append([cell(text, row["source"], "name", F_DIRECT) for text in (
            TASKS[s["task"]], BANKS[s["bank"]], s["name"], RULES[s["rule"]], s["seed"])] + [cell(row[k], row["source"], k, F_DIRECT) for k in (
                "maps_compared_directly", "of_these_used_in_the_results", "maps_used_in_the_results", "used_and_not_compared_directly")])
    tabular("tabS_S29_part2_coverage.tex", "lllllrrrr", ["Task", "Bank", "Model", "Training", "Seed", "Maps compared directly",
            "Of these, used in the results", "Maps used in the results", "Used, not compared directly"], rows)
    say("supplement, Table S29, coverage", "%d of the 84 evaluations were compared directly on at least one map, all at seed %s; the other "
        "%d were not" % (len(direct), " and ".join(sorted({SOURCES[row["source"]]["seed"] for row in direct})), 84 - len(direct)))


# Numbers for the text. Places are sections of the manuscript, tables of the supplement and items of the letter.

def say(places, words):
    SAID.append([places, words])


def label(source):
    s = SOURCES[source]
    return "%s %s %s, training %s, seed %s" % (TASKS[s["task"]], BANKS[s["bank"]], s["name"], RULES[s["rule"]], s["seed"])


def group(name, reduced=False):
    """(The reported sources of a group, the planned number, a note if some are withheld)."""
    planned = [one for one, s in SOURCES.items() if s["group"] == name and (s["reduced"] or not reduced)]
    held = [one for one in planned if reported(one)]
    return held, len(planned), "" if len(held) == len(planned) else " (of %d planned; the others are withheld)" % len(planned)


def side(pair):
    return "above" if pair[0] > 0 else "below" if pair[1] < 0 else "with"


def say_permutation():
    for name, words in GROUPS.items():
        held, planned, note = group(name)
        place = "Section IV-H; Discussion, What D can and cannot isolate; letter R1.4, R2.4"
        if not held:
            say(place, "%s: all %d evaluations are withheld" % (words, planned))
            continue
        e3, e4 = [RESULT["O3|" + one] for one in held], [RESULT["O6|" + one] for one in held]
        sides = [side(e["D_minus_D_S"]["ci95"]) for e in e3]
        say(place, "%s, %d evaluations%s: A_L %s; A_S %s; D_S %s, lowest lower 95%% bound %s; D %s" % (
            words, len(held), note, *(rng([e[q]["value"] for e in e3], 3) for q in ("A_L", "A_S", "D_S")),
            n(min(e["D_S"]["ci95"][0] for e in e3)), rng([e["D"]["value"] for e in e4], 3)))
        say(place, "%s: D - D_S %s; 95%% interval above zero in %d, below zero in %d, with zero in %d; largest Monte Carlo error %s" % (
            words, rng([e["D_minus_D_S"]["value"] for e in e3], 4), sides.count("above"), sides.count("below"), sides.count("with"),
            up(max(e["D_minus_D_S"]["mcse"] for e in e3), 5)))
        if name == "random":
            out = [one for one in held if side(RESULT["O3|" + one]["D_S"]["ci95"]) != "with"]
            say("Section IV-H", "%s: the 95%% interval of D_S excludes zero in %d of %d: %s" % (words, len(out), len(held), "; ".join(
                label(one) + ": " + ci(RESULT["O3|" + one]["D_S"], 4) for one in out) or "none"))
        say("Limitations, Statistics; letter R1.5", "%s, K = 500: Monte Carlo error of A_R above 0.002 in %d of %d, largest %s; lowest lower 95%% "
            "bound of D %s" % (words, sum(e["A_R"]["mcse"] > LIMIT for e in e4), len(held), up(max(e["A_R"]["mcse"] for e in e4), 5),
                               n(min(e["D"]["ci95"][0] for e in e4))))
        curves = [[RESULT["O8|" + one]["A(%s)" % p]["value"] for p in GRID] for one in held]
        say("supplement, Table S25", "%s: A(p) rose at every step of the grid in %d of %d" % (
            words, sum(all(a < b for a, b in zip(v, v[1:])) for v in curves), len(held)))
    values = [RESULT[agreement_set(task, bank, seed)]["mean"]["value"] for task in TASKS for bank in BANKS for seed in SEEDS]
    say("Section IV-H; letter R1.4", "mean label agreement of the permuted maps " + rng(values, 3))
    zero = [abs(RESULT["O4|" + one]["D_S"]["value"]) for one in controls() if "O4|" + one in RESULT]
    say("Section IV-H", "negative controls: largest absolute D_S %s over %d of 18 evaluations" % (sci(max(zero, default=0)), len(zero)))


def say_errors():
    """The four rows of the table of Monte Carlo errors in the letter. The groups are those of the analyses with 50 re-pairings."""
    rows = {"fixed-model test": [one for one in SOURCES if one.endswith("|fv2_nominal_mammo")],
            "cross-evaluation, BUSI": [one for one, s in SOURCES.items() if s["bank"] == "busi_grouped" and s["family"] not in (
                "fusion_v2", "partner_only")],
            "BUS-BRA replication": [one for one, s in SOURCES.items() if s["bank"] == "busbra" and s["family"] != "partner_only"],
            "partner-only control": [one for one, s in SOURCES.items() if s["family"] == "partner_only"]}
    need([len(mine) for mine in rows.values()] == [6, 42, 18, 12], "other groups than in the table of the letter")
    for words, mine in rows.items():
        held = [RESULT["O6|" + one]["A_R"]["mcse"] for one in mine if reported(one)]
        say("letter R1.5, table of Monte Carlo errors", "%s, K = 500: error of A_R %s; above 0.002 in %d of %d reported (%d planned)" % (
            words, rng(held, 5) if held else "not reported", sum(x > LIMIT for x in held), len(held), len(mine)))


def say_bank(nine):
    place = "Section IV-I; letter R1.1, R2.3, R3.2"
    for name, words in GROUPS.items():
        held, planned, note = group(name, reduced=True)
        if not held:
            say(place, "%s, bank sensitivity: all %d evaluations are withheld" % (words, planned))
            continue
        full, each = {one: RESULT["O6|" + one]["D"] for one in held}, {one: folds_of(one) for one in held}
        a, b = ({one: RESULT[number_ + "|" + one]["D"] for one in held} for number_ in ("O9", "O10"))
        say(place, "%s, %d evaluations with BUSI%s: D %s with the full bank, %s group-complete, %s without the three images; lowest lower "
            "95%% bounds %s and %s" % (words, len(held), note, *(rng([e["value"] for e in by.values()], 3) for by in (full, a, b)),
                                      *(n(min(e["ci95"][0] for e in by.values())) for by in (a, b))))
        turned = [change(folds[nine]) for folds in each.values()]
        say(place, "%s, one group left out: D between %s; largest absolute change %s; without the nine-malignant group, change %s, D lower in "
            "%d, higher in %d, equal in %d of %d" % (
                words, rng([e["D"]["value"] for folds in each.values() for e in folds.values()], 3, " and "),
                up(max(abs(change(e)) for folds in each.values() for e in folds.values()), 4), rng(turned, 4),
                sum(x < 0 for x in turned), sum(x > 0 for x in turned), sum(x == 0 for x in turned), len(held)))
        for one in held:
            modified = [a[one]["value"], b[one]["value"]] + [e["D"]["value"] for e in each[one].values()]
            flipped = [x for x in modified if x * full[one]["value"] < 0]
            if flipped:
                say(place, "sign of D changed: %s; full bank %s; in %d of 46 modified banks, there %s" % (
                    label(one), n(full[one]["value"], 4), len(flipped), rng(flipped, 4)))
            for text, by in (("group-complete bank", a), ("three images removed", b)):
                if (by[one]["ci95"][0] > MARGIN) != (full[one]["ci95"][0] > MARGIN):
                    say(place, "95%% interval moved to or from lying above 0.02: %s; full bank %s; %s %s" % (
                        label(one), ci(full[one], 4), text, ci(by[one], 4)))
    every = [(change(RESULT[k + "|" + one]), one, text) for one in SOURCES if SOURCES[one]["reduced"] and reported(one)
             for k, text in (("O9", "group-complete bank"), ("O10", "three images removed"))]
    every += [(change(e), one, "without group %d" % f) for one in SOURCES if SOURCES[one]["reduced"] and reported(one)
              for f, e in folds_of(one).items()]
    if every:
        value, one, text = max(every, key=lambda found: abs(found[0]))
        say("Limitations, Data and identity", "largest change of D for a single model over all modified banks: %s (%s; %s)" % (n(value, 4), label(one), text))


def say_checks(counts):
    maps, withheld = counts["permuted_maps"], sum(row["status"] == "withheld" for row in STATUS.values())
    say("Section III-M; letter R1.4", "%d permuted maps made, %d passed the check of partner images, multiplicities and class totals" % (
        maps["made"], maps["passed_the_check_of_images_and_class_totals"]))
    say("Section III-O, Stored scores and their checks", "%d values of the two statistics programs compared; largest difference %s" % (
        counts["compared_between_the_programs"], sci(counts["largest_difference"])))
    say("Section III-O; Limitations, Recomputation checks; letter R1.5", "%d of the 402 checks failed; %d of the 2,058 planned result sets withheld, %d reported" % (
        len(FAILED), withheld, len(STATUS) - withheld))


def monte_carlo(counts):
    """Every Monte Carlo error above 0.002 (S4, 6.2), each counted once, and the comparison with the counts of the job."""
    found, rows = {}, []
    for one, quantities in RESULT.items():
        for quantity, e in quantities.items():
            if e["mcse"] is None or one.startswith("O4|") or quantity == "D_full" or quantity.endswith(("(0)", "(1)")):
                continue  # none; 0 by definition; or the error of another quantity
            if SAME_ERROR.get(quantity) in quantities:
                continue
            found.setdefault(one.split("|")[0], {}).setdefault(quantity, []).append(e["mcse"])
            if e["mcse"] > LIMIT:
                rows.append([one, quantity, repr(e["mcse"])])
    mine = {a: {q: [len(v), sum(x > LIMIT for x in v), max(v)] for q, v in by.items()} for a, by in found.items()}
    need(mine == counts["monte_carlo_errors_number_above_0.002_largest"], "other Monte Carlo errors than the job counted")
    for analysis, by in mine.items():
        say("Section III-O; supplement, Tables S24 to S28; letter R1.5", "Monte Carlo errors, %s: %s" % (ANALYSES[analysis], "; ".join(
            "%s: %d of %d above 0.002, largest %s" % (q, above, made, up(largest, 5)) for q, (made, above, largest) in by.items())))
    put_csv("monte_carlo_above_limit.csv", ["set", "quantity", "monte_carlo_error"], rows)


def put_csv(name, head, rows):
    text = io.StringIO(newline="")
    csv.writer(text, lineterminator="\n").writerows([head, *rows])
    FILES[name] = text.getvalue()


def main(run, counts_sha256, out):
    run, out = Path(run), Path(out)
    need(not out.exists(), "the output folder exists")
    counts, folds, coverage, read = load(run, counts_sha256)
    nine = check(counts, folds)
    tables_24_to_28(nine)
    table_29(counts, coverage)
    say_checks(counts)
    say_permutation()
    say_errors()
    say_bank(nine)
    monte_carlo(counts)
    put_csv("cells.csv", ["table", "row", "column", "printed", "source_file", "set", "quantity"], CELLS)
    put_csv("text_numbers.csv", ["place", "words"], SAID)
    files = {name: text.encode("ascii") for name, text in FILES.items()}
    record = {"program_sha256": sha(Path(__file__).read_bytes()), "read": read, "written": {name: sha(data) for name, data in files.items()},
              "lines_for_the_text": len(SAID)}  # not printed: it depends on the results
    (out / "supplement").mkdir(parents=True)
    for name, data in {**files, "RECORD.json": json.dumps(record, indent=1).encode("ascii")}.items():
        with open(out / name, "xb") as f:
            f.write(data)
        print("%s  %s" % (sha(data), name))
    print("%d files, %d table cells" % (len(files) + 1, len(CELLS)))


if __name__ == "__main__":
    try:
        need(len(sys.argv) == 4, "usage: see the first lines of this file")
        main(*sys.argv[1:])
    except Stop as e:
        print("STOP: " + str(e))
        sys.exit(2)
    except Exception as e:  # the text of an unexpected error could hold a result, so only its type and its lines are printed
        print("STOP %s: lines %s" % (type(e).__name__, [f.lineno for f in traceback.extract_tb(e.__traceback__)]))
        sys.exit(2)
