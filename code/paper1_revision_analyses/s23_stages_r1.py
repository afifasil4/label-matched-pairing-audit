"""Table S23, the main results at three stages of the study, and the list of changed decisions (protocol S4, sections 5 and 9). Reads
only.

  python -I -B s23_stages_r1.py <output folder of stage S8> <SHA-256 of its S8_RECORD.json> <new output folder>

Stage 1: the submitted results. 49 summary files beside this program, listed in stage1_files_r1.csv (not in this package).
Stage 2: corrected mass crops, original labels. The CSV files of pc2_tables_r1.py in its mode "known", looked for
         in paper1_s8_rehearsal_r1/tables_known/csv in the folder named by the environment variable P1_RUNS (default "runs").
Stage 3: corrected crops and corrected labels. The CSV files of pc2_tables_r1.py in its mode "new". "Stage S8" in the usage line and in
one message is the step of the study that made these tables; it is not a fourth stage of the results.
All three are results with K = 50 re-pairings. No calcification crop changed, so with BUSI partners stage 2 repeats stage 1 there,
except for MobileNetV3, which was trained again.

D is the AUROC with label-matched partners minus the mean AUROC over the label-independent re-pairings (A_R), and A_M is the AUROC of the
standalone mammography model. In the keys, "fixed" is the fixed-model re-pairing test, "cross" the cross-evaluation with BUSI partners,
"busbra" the replication with BUS-BRA partners, "partner" and "partner_busbra" the partner-only control, and "views" the CC/MLO comparison.
A decision is a category of S4, section 5; for D: M = material inflation, N = no inflation of that size, I = inconclusive.

A decision is compared only between stages that hold the same question, task, model, training rule, seed and partner bank. Its category
is found here again from the limits before rounding, and it must agree with the category that the table program wrote. Only the
dependence on the ultrasound input is taken from the table program at stages 2 and 3. A decision has changed if its category is another
one. For D the category has two parts, and one changed part is enough. A result that is marked, not valid for interpretation or withheld
is listed with its state, and Table S23 gives no range and no count over a group that holds one at stage 3. A changed or unchanged decision does not show the effect of the label correction (S4, 9.3).

Before anything is written, stages 1 and 2 must give the numbers printed in Table S23 of draft 46, an earlier version of the manuscript,
and the recorded numbers of changes (CHANGED_1_2). The program prints hashes and names of files, and no result.
Written are tabS_S23.tex, tabS_S23_changes_pairing.tex, tabS_S23_changes_ccmlo.tex, decisions.csv, change_counts.csv and, at last,
RECORD.json. Exit 0: done. 2: stopped."""
import csv
import hashlib
import io
import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIST_1 = "4B88C50FE946286EC38AAAA1EA1BC59A4E16C6F854D8FB2E5B1CD70FC1EEB0D1"
FOLDER_2 = Path(os.environ.get("P1_RUNS", "runs")) / "paper1_s8_rehearsal_r1" / "tables_known" / "csv"
FILES_2 = {"results.csv": "43B6870356369334B5F8F11F9955E12FF634694483D1F9076E1205FB4335C4B7",
           "macros.csv": "42377A2B07FFB9C9121F9CB5587167F6228668035E7449B072AD7118C33EBBFB"}
MARGIN, SAME, TINY, K = 0.02, 1e-6, 1e-12, 50  # limits of S4, section 5; rounding of the computer; number of re-pairings
TASKS, SEEDS = {"cbis_masses": "Masses", "cbis_calcs": "Calcifications"}, ("2026", "2027", "2028")
RULES, BUSI, BRA, LATE, CNN = {"aligned": "matched", "random": "random"}, "busi_grouped", "busbra", "late_fusion", "mnv3_concat_ce"
D, BACK, PARTNER, VIEW = "D", "A_R minus A_M", "L minus A_M", "AUROC minus late averaging"
USES, PATTERN = "largest score change, L against R1", "full pattern"
QUESTIONS = {D: "D", BACK: "Return to standalone performance", USES: "Dependence on the ultrasound input", PATTERN: "Full pattern",
             PARTNER: "Partner-only minus mammography", VIEW: "CC/MLO method minus late averaging"}
MODELS = {"opinion_fusion": "Opinion fusion", "concat": "Concatenation", "trusted_mv": "Trusted multi-view", LATE: "Late averaging",
          CNN: "MobileNetV3 concatenation", "partner-only": "Partner-only"}
SINGLE = ("CC view", "MLO view")
WORDS = (("no inflation of that size", "N"), ("material inflation", "M"), ("inconclusive", "I"), ("95% interval includes 0", "contains 0"),
         ("95% interval ", ""), (" to standalone", ""))  # from the words of the table program to those of this one
PATTERNS = {"full pattern replicated": "full pattern", "material label-matched inflation replicated": "matched part only",
            "did not replicate (equivalence within the margin)": "did not replicate", "reverse effect": "reverse effect",
            "partial or inconclusive": "partial or inconclusive",
            "full qualitative aligned / random pattern replicated (CNN protocol, row 2)": "full pattern",
            "material pairing sensitivity extends to this pipeline (CNN protocol, row 1)": "matched part only",
            "partial support / inconclusive / failed training; every run reported (CNN protocol, row 3)": "partial or inconclusive"}
CLOSED = "withheld"  # the category of a result without numbers
READ, FILES = {}, {}

# The rows of Table S23: name, number of runs for each task, question, and which decisions belong to it.
SWIN = ("concat", "trusted_mv")
ROWS = (("Fixed-model test", 3, D, lambda k: k[1] == "fixed"),
        ("Swin, label-matched training", 6, D, lambda k: k[1] == "cross" and k[3] in SWIN and k[4] == "matched"),
        ("Late averaging", 3, D, lambda k: k[1] == "cross" and k[3] == LATE),
        ("Swin, label-independent training", 6, D, lambda k: k[1] == "cross" and k[3] in SWIN and k[4] == "random"),
        ("Partner-only minus mammography", 3, PARTNER, lambda k: k[1] == "partner"))
PRINTED = {  # Table S23 of draft 46, stages 1 and 2 for masses; for calcifications stage 1, which stage 2 must repeat
    "Fixed-model test": ("0.413 to 0.471", "0.424 to 0.454", "0.324 to 0.386"),
    "Swin, label-matched training": ("0.273 to 0.470", "0.252 to 0.466", "0.299 to 0.369"),
    "Late averaging": ("0.271 to 0.297", "0.297 to 0.329", "0.273 to 0.305"),
    "Swin, label-independent training": ("0.000 to 0.001", "$-$0.001 to 0.005", "$-$0.001 to 0.000"),
    "Partner-only minus mammography": ("0.125 to 0.154", "0.140 to 0.166", "0.165 to 0.190"),
    "CC/MLO: intervals below zero": ("20", "19", "7")}
CHANGED_MASSES = {"Changed decisions: re-pairing": "4", "Changed decisions: partner-only": "0", "Changed decisions: CC/MLO": "9"}  # stage 2
CHANGED_1_2 = {  # recorded before from the files of stages 1 and 2: (decisions held at both stages, changed decisions)
    "D, BUSI partners": (40, 3), "D, BUS-BRA partners": (6, 1), "Return to standalone performance, BUSI partners": (40, 0),
    "Return to standalone performance, BUS-BRA partners": (6, 0), "Dependence on the ultrasound input, BUSI partners": (6, 0),
    "Full pattern, BUSI partners": (1, 0), "Full pattern, BUS-BRA partners": (2, 0),
    "Partner-only minus mammography, BUSI partners": (6, 0), "Partner-only minus mammography, BUS-BRA partners": (2, 0),
    "CC/MLO, jointly trained methods": (48, 9), "CC/MLO, single views": (12, 3)}


class Stop(Exception):
    """A reason that may be printed. It holds no result."""


def need(ok, text):
    if not ok:
        raise Stop(text)


def data(path, sha256, label):
    content = path.read_bytes()
    READ[label] = hashlib.sha256(content).hexdigest().upper()
    need(READ[label] == sha256.upper(), "not the recorded file: " + label)
    return content


def rows_of(content):
    return list(csv.DictReader(io.StringIO(content.decode("utf-8"), newline="")))


def side(c):
    return "above 0" if c[0] > 0 else "below 0" if c[1] < 0 else "contains 0"


def inside(c):
    return -MARGIN < c[0] and c[1] < MARGIN


def category(question, c95, c90):
    """The category of S4, section 5, from the limits before rounding."""
    if question == D:
        return "%s; %s" % ("M" if c95[0] > MARGIN else "N" if inside(c90) else "I", side(c95))
    if question == BACK:
        return "return" if inside(c90) else "no return"
    return side(c95)


def decision(value, c95, c90, said, status):
    return {"value": value, "c95": c95, "c90": c90, "category": said, "status": status}


def planned_1():
    """The 46 submitted evaluations of D: the parts of their key, and the folder of the summary."""
    for task in TASKS:
        for seed in SEEDS:
            yield "fixed", task, "opinion_fusion", "matched", seed, BUSI, "d4/%s_s%s_K50" % (task, seed)
            for model in SWIN:
                for rule, word in RULES.items():
                    yield "cross", task, model, word, seed, BUSI, "crosspair/%s_%s_s%s_%s_K50" % (model, task, seed, rule)
            yield "cross", task, LATE, "--", seed, BUSI, "crosspair/%s_%s_s%s_aligned_K50" % (LATE, task, seed)
        for rule, word in RULES.items():
            yield "cross", task, CNN, word, "2026", BUSI, "crosspair/%s_%s_s2026_%s_K50" % (CNN, task, rule)
            yield "busbra", task, "concat", word, "2026", BRA, "crosspair/concat_%s_s2026_%s_busbra_K50" % (task, rule)
        yield "busbra", task, LATE, "--", "2026", BRA, "crosspair/%s_%s_s2026_aligned_busbra_K50" % (LATE, task)


def stage_1():
    listed = rows_of(data(HERE / "stage1_files_r1.csv", LIST_1, "stage1_files_r1.csv"))
    files = {x["file"]: json.loads(data(HERE / "stage1" / x["file"], x["sha256"], "stage1/" + x["file"])) for x in listed}
    need(len(files) == 49, "not the 49 submitted summary files")
    marks = {}  # the rule of S4, 7.3 for a standalone score, looked up in the submitted fixed-model tests
    for task in TASKS:
        for seed in SEEDS:
            largest = files["d4/%s_s%s_K50/summary.json" % (task, seed)]["checks"]["unimodal_max_abs_diff_vs_saved"]
            marks[task, seed] = "marked" if largest > SAME else "reported"
    found = {}
    for analysis, task, model, training, seed, bank, folder in planned_1():
        e, key = files[folder + "/summary.json"], (analysis, task, model, training, seed, bank)
        need((e["K"], str(e["seed"])) == (K, seed) and abs(e["A_L"] - e["A_R"] - e["D"]) < TINY
             and e.get("valid_for_interpretation", True) is True, "another submitted evaluation: " + folder)
        c95, c90 = e["D_CI95"], e["D_CI90"]
        found[(D, *key)] = decision(e["D"], c95, c90, category(D, c95, c90), "reported")
        c90 = e["A_R_minus_A_M_CI90"]
        found[(BACK, *key)] = decision(e["A_R_minus_A_M"], None, c90, category(BACK, None, c90), marks[task, seed])
        if analysis == "fixed":
            x = e["checks"]
            stable = max(x["max_abs_dp_N_vs_B_L"], x["max_abs_dp_B_L_vs_B_R1"]) <= SAME
            uses = "depends on ultrasound" if x["max_abs_dp_L_vs_R1"] > SAME and stable else "no dependence shown"
            found[(USES, *key)] = decision(x["max_abs_dp_L_vs_R1"], None, None, uses, "reported")
    partner = {("partner", task, seed, BUSI): files["leakage_control/summary.json"]["%s_s%s" % (task, seed)]
               for task in TASKS for seed in SEEDS}
    partner.update({("partner_busbra", task, "2026", BRA): files["leakage_control_busbra/summary.json"][task] for task in TASKS})
    for (analysis, task, seed, bank), e in partner.items():
        c95 = e["L_minus_mammo_CI95"]
        found[PARTNER, analysis, task, "partner-only", "", seed, bank] = decision(
            e["L_minus_mammo"], c95, None, side(c95), marks[task, seed])
    for task, methods in files["ccmlo_context/summary.json"].items():
        for model, by_seed in methods.items():
            for seed in SEEDS if model != "late averaging" else ():
                e = by_seed[seed]
                c95 = e["minus_late averaging_CI95"]
                found[VIEW, "views", task, model, "", seed, ""] = decision(e["minus_late averaging"], c95, None, side(c95), "reported")
    need(len(found) == 46 + 46 + 6 + 8 + 60, "not the 166 submitted decisions")
    return found


def later_stage(content, name):
    """The decisions in a results.csv of the table program."""
    found = {}
    for x in rows_of(content):
        if x["quantity"] not in (D, BACK, USES, PARTNER, VIEW) or x["analysis"] == "replication":
            continue
        key = tuple(x[part] for part in ("quantity", "analysis", "task", "model", "training", "seed", "bank"))
        need(key not in found, "%s: a decision stands twice" % name)
        if x["value"] == "":
            need(x["status"] == "withheld", "%s: a result without a number is not withheld" % name)
            found[key] = decision(None, None, None, CLOSED, x["status"])
            continue
        c95, c90 = ((float(x[c + "_low"]), float(x[c + "_high"])) if x[c + "_low"] else None for c in ("CI95", "CI90"))
        said = x["category"]
        for old, new in WORDS:
            said = said.replace(old, new)
        own = said if key[0] == USES else category(key[0], c95, c90)
        need(said in (own, "not interpreted") and (said == own or x["status"] != "reported"),
             "%s: another category than the table program wrote" % name)
        found[key] = decision(float(x["value"]), c95, c90, own, x["status"])
    need(len(found) == 66 + 66 + 6 + 12 + 60, "%s: not the 210 planned decisions" % name)
    return found


# The full pattern of the convolutional check and of the BUS-BRA replication, for each seed.

def pattern(stage, analysis, model, bank, seed):
    """The rules of verdict_cnn and verdict_busbra in the table program. None if this stage has no such runs."""
    matched, free = ([stage[key] for key in ((D, analysis, task, model, word, seed, bank) for task in TASKS) if key in stage]
                     for word in ("--" if model == LATE else "matched", "random"))
    if not matched:
        return None
    if all(e["status"] == "reported" for e in matched + free):
        if all(e["category"].startswith("M") for e in matched):
            return "full pattern" if free and all(inside(e["c90"]) for e in free) else "matched part only"
        if analysis == "busbra" and all(inside(e["c90"]) for e in matched):
            return "did not replicate"
        if analysis == "busbra" and any(e["c95"][1] < -MARGIN for e in matched):
            return "reverse effect"
    return "partial or inconclusive"


def add_patterns(stage, macros=None):
    """Adds the patterns. MACROS, {name: text} of the table program, must give the same ones."""
    for seed, numeral in zip(SEEDS, ("xxvi", "xxvii", "xxviii")):
        for analysis, model, bank, macro in (("cross", CNN, BUSI, "EtwoMNVerdictS"), ("busbra", "concat", BRA, "EtwoBBVerdictConcatS"),
                                             ("busbra", LATE, BRA, "EtwoBBVerdictLateS")):
            said = pattern(stage, analysis, model, bank, seed)
            if said is not None:
                need(macros is None or PATTERNS[macros[macro + numeral]] == said, "another pattern than the table program wrote")
                stage[PATTERN, analysis, "both", model, "", seed, bank] = decision(None, None, None, said, "reported")
    return stage


def group(key, first):
    question, _, _, model, _, _, bank = key
    if question == VIEW:
        return "CC/MLO, " + ("single views" if model in SINGLE else "jointly trained methods")
    return "%s, %s partners%s" % (QUESTIONS[question], "BUS-BRA" if bank == BRA else "BUSI",
                                  "" if key in first else ", seeds that the submitted version did not have")


def compare(a, b, keys):
    """(decisions at both stages, of them withheld at a stage, changed, changed with a marked or not valid result)."""
    both = [k for k in keys if k in a and k in b]
    closed = [k for k in both if CLOSED in (a[k]["category"], b[k]["category"])]
    changed = [k for k in both if k not in closed and a[k]["category"] != b[k]["category"]]
    noted = [k for k in changed if (a[k]["status"], b[k]["status"]) != ("reported", "reported")]
    return len(both), len(closed), len(changed), len(noted)


# Printing: the rounding of pc2_tables_r1.py.

def n(x, d=3):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$") if s.startswith("-") else s


def span(values):
    low, high = n(min(values)), n(max(values))
    return low if low == high else low + " to " + high


def joint(key):
    return key[0] == VIEW and key[3] not in SINGLE


def table_s23(stages):
    """The rows of Table S23: (name, task, stage 1, stage 2, stage 3)."""
    first, second, third = stages

    def last(keys, text):
        """TEXT, or why stage 3 gives no range and no count over this group."""
        out = sum(third[k]["status"] != "reported" for k in keys)
        return text(third) if out == 0 else "not given: %d of %d marked, not valid or withheld" % (out, len(keys))

    rows = []
    for name, size, question, belongs in ROWS:
        for task in TASKS:
            keys = [k for k in third if k[0] == question and k[2] == task and belongs(k)]
            need(len(keys) == size and all(k in first and k in second for k in keys), "another number of runs: " + name)
            rows.append(["%s (%d runs)" % (name, size), task] + [span([stage[k]["value"] for k in keys]) for stage in (first, second)]
                        + [last(keys, lambda stage: span([stage[k]["value"] for k in keys]))])
    for task in TASKS:
        keys = [k for k in third if joint(k) and k[2] == task]
        need(len(keys) == 24, "not 24 CC/MLO comparisons")
        below = [str(sum(stage[k]["category"] == "below 0" for k in keys)) for stage in (first, second)]
        rows.append(["CC/MLO: intervals below zero (of 24)", task, *below,
                     last(keys, lambda stage: str(sum(stage[k]["category"] == "below 0" for k in keys)))])
    for name, size, belongs in (("Changed decisions: re-pairing", 23, lambda k: k[0] == D),
                                ("Changed decisions: partner-only", 4, lambda k: k[0] == PARTNER), ("Changed decisions: CC/MLO", 24, joint)):
        for task in TASKS:
            keys = [k for k in third if k in first and k[2] == task and belongs(k)]
            need(len(keys) == size, "another number of decisions: " + name)
            rows.append(["%s (of %d)" % (name, size), task, "--", str(compare(first, second, keys)[2]),
                         last(keys, lambda stage: str(compare(first, stage, keys)[2]))])
    for name, task, one, two, _ in rows:  # the printed numbers of stages 1 and 2 must come out again
        short = name.split(" (")[0]
        want = PRINTED[short] if short in PRINTED else ("--", CHANGED_MASSES[short], None)
        need((one, two) == (want[:2] if task == "cbis_masses" else (want[2], want[2]) if want[2] else ("--", "0")),
             "Table S23 of draft 46 differs: " + name)
    return rows


def tabular(cols, head, rows):
    return ("\\begin{tabular}{" + cols + "}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n"
            + "".join("\\midrule\n" if row is None else " & ".join(row) + " \\\\\n" for row in rows) + "\\bottomrule\n\\end{tabular}\n")


def changes(stages, views):
    """Every decision that is not the same at all stages that hold it. A dagger: marked or not valid for interpretation."""
    rows = []
    for key in stages[2]:
        held = [stage.get(key) for stage in stages]
        if (key[0] == VIEW) is not views or len({e["category"] for e in held if e}) == 1:
            continue
        question, _, task, model, training, seed, bank = key
        shown = ["--" if e is None else e["category"] + ("" if e["status"] in ("reported", CLOSED) else "\\textsuperscript{\\dag}")
                 for e in held]
        rows.append([QUESTIONS[question].replace("D", "$D$", question == D), TASKS.get(task, "Both"), MODELS.get(model, model[0].upper() + model[1:]),
                     training or "--", seed, {BUSI: "BUSI", BRA: "BUS-BRA"}.get(bank, "--")] + shown)
    if not rows:
        return "No decision differs between the stages.\n"
    return tabular("lllllllll", ["Decision", "Task", "Model", "Training", "Seed", "Bank", "Stage 1", "Stage 2", "Stage 3"], rows)


def put_csv(name, head, rows):
    text = io.StringIO(newline="")
    csv.writer(text, lineterminator="\n").writerows([head, *rows])
    FILES[name] = text.getvalue()


def main(s8, record_sha256, out):
    s8, out = Path(s8), Path(out)
    need(not out.exists(), "the output folder exists")
    first = add_patterns(stage_1())
    old = {name: data(FOLDER_2 / name, value, "stage 2/" + name) for name, value in FILES_2.items()}
    record = json.loads(data(s8 / "S8_RECORD.json", record_sha256, "stage 3/S8_RECORD.json"))
    need(not any(name.startswith(("tables", "saved", "before", "after")) for name in record["failed"]), "stage S8 has a failed check of its tables")
    new = {name: data(s8 / "tables" / "csv" / name, record["files"]["tables/csv/" + name], "stage 3/" + name) for name in FILES_2}
    second, third = (add_patterns(later_stage(held["results.csv"], name), {x["macro"]: x["value"] for x in rows_of(held["macros.csv"])
                                                                           if "Verdict" in x["macro"]})
                     for name, held in (("stage 2", old), ("stage 3", new)))
    stages = first, second, third
    need(set(second) == set(third) and set(first) < set(third), "the stages do not hold the same planned decisions")
    # No calcification crop changed, so the calcification results without BUS-BRA partners must be the submitted ones. The exception is
    # MobileNetV3, which was trained again for stage 2.
    for key, e in first.items():
        if key[2] == "cbis_calcs" and key[6] != BRA and key[3] != CNN:
            need({**second[key], "c95": None, "c90": None, "status": ""} == {**e, "c95": None, "c90": None, "status": ""}
                 and all(list(second[key][c] or ()) == list(e[c] or ()) for c in ("c95", "c90")), "a calcification result of stage 2 is another one")

    names = {}
    for key in third:
        names.setdefault(group(key, first), []).append(key)
    counts = []
    for name, keys in names.items():
        for before, after in ((0, 1), (0, 2), (1, 2)):
            made = compare(stages[before], stages[after], keys)
            if made[0]:
                counts.append([name, "stage %d to stage %d" % (before + 1, after + 1), len(keys), *made])
    known = {name: (both, changed) for name, pair, _, both, closed, changed, _ in counts if pair == "stage 1 to stage 2"}
    need(known == CHANGED_1_2, "stages 1 and 2 give other numbers of changes than read before")
    rows = table_s23(stages)

    printed = [["" if task == "cbis_calcs" else name, TASKS[task], one, "no crop changed" if task == "cbis_calcs" else two, three]
               for name, task, one, two, three in rows]
    FILES["tabS_S23.tex"] = tabular("llccc", ["Comparison", "Task", "Stage 1", "Stage 2", "Stage 3"], printed[:12] + [None] + printed[12:])
    FILES["tabS_S23_changes_pairing.tex"], FILES["tabS_S23_changes_ccmlo.tex"] = changes(stages, False), changes(stages, True)
    put_csv("change_counts.csv", ["group", "stages", "planned at stage 3", "held at both stages", "of these withheld at a stage", "changed",
                                  "of these with a marked or not valid result"], counts)
    fields = ["value", "CI95_low", "CI95_high", "CI90_low", "CI90_high", "category", "status"]
    listed = []
    for key in third:
        line = [group(key, first), *key]
        for stage in stages:
            e = stage.get(key)
            line += [""] * 7 if e is None else ["" if e["value"] is None else repr(e["value"]), *(e["c95"] or ("", "")), *(e["c90"] or ("", "")),
                                                e["category"], e["status"]]
        listed.append(line)
    put_csv("decisions.csv", ["group", "quantity", "analysis", "task", "model", "training", "seed", "bank"]
            + ["stage %d %s" % (k, field) for k in (1, 2, 3) for field in fields], listed)

    files = {name: text.encode("ascii") for name, text in FILES.items()}
    done = {"program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper(), "read": READ,
            "written": {name: hashlib.sha256(content).hexdigest().upper() for name, content in files.items()}}
    out.mkdir(parents=True)
    for name, content in {**files, "RECORD.json": json.dumps(done, indent=1).encode("ascii")}.items():
        with open(out / name, "xb") as f:
            f.write(content)
        print("%s  %s" % (hashlib.sha256(content).hexdigest().upper(), name))
    print("STAGES OK: the printed numbers and the numbers of changes of stages 1 and 2 came out again; %d files" % (len(files) + 1))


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
