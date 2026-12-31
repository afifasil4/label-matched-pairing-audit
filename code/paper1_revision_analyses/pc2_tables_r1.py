"""Tables, numbers in the text and figure data of the paper, made from the recorded summaries (JSON) of the evaluations. Reads only.

  python -I -B pc2_tables_r1.py known <E1 folder> <E2 folder> <draft 43 folder> <control> [<saved scores>] <new output folder>
  python -I -B pc2_tables_r1.py new <run folder> <saved scores> <new output folder>

new:   the job with the corrected labels.
known: known-answer run on two earlier jobs with the original labels: E1, the analyses with the corrected mass crops, and E2, further
       MobileNetV3 and BUS-BRA runs. The output is compared, value by value, with draft 43, an earlier version of the manuscript.
<control>: the three summaries of the partner-only control with BUS-BRA in draft 43, which were calculated outside these two jobs.
<saved scores>: the output of pc2_saved_scores_r1.py for the same job. It adds the Monte Carlo error of the partner-only means.

Output: LaTeX files for Tables 4 to 8, S1 to S5, S12 (panel A) and S31 to S34; the numbers in the text as LaTeX macros; CSV files with
all results and with the values of Figs. 3, 4, S1 and S2 (fig5.csv is Fig. S2); RECORD.json.

Quantities, all on the test images: A_L is the AUROC with label-matched partners, A_R the mean AUROC over K = 50 label-independent
re-pairings, D = A_L - A_R, A_M the AUROC of the standalone mammography model, A_C the AUROC with partners of the other class, A_N the
AUROC without ultrasound, and A_own the AUROC under the rule used in training. The bank is the set of ultrasound test images from which
partners come.
Names in files and fields: d4 = fixed-model re-pairing test; crosspair = cross-evaluation; leakage_control = partner-only control;
partial_matching and o2 = partial label matching; o1 = binormal illustration; ccmlo = paired CC and MLO views; aligned = label-matched;
random = label-independent; late_fusion = late averaging; opinion_fusion and fusion_v2 = opinion fusion.
S4 is the protocol of the corrected analyses (folder protocols/); a number after it is a section.

A result file of a job is used only if its SHA-256 equals the one in the record of that job, and a file of <control> only if it
equals the one in this program. The files of draft 43 and the records themselves are not compared with a recorded SHA-256.
Everything is calculated before the output folder is made. Exit 0: everything held. 3: all files written, but a value differs from
draft 43 (known), or a result is marked, withheld or not valid (new). 1: stopped. A folder without RECORD.json is not a finished output.
"""
import csv
import hashlib
import io
import json
import math
import re
import sys
from itertools import zip_longest
from operator import itemgetter as field
from pathlib import Path
from statistics import NormalDist

JOBS = {"E1": "paper1_mass_correction_training", "E2": "paper1_e2_seeds", "NEW": "paper1_route_a_training"}
# Settings and planned sizes of S4 (3.5, 4.4, 4.7, 5, 7.3, 8.3): number of re-pairings, margin for D, limit of the provenance checks,
# limit of the Monte Carlo error, lowest own-rule AUROC of a competent model, limit of the batch check. No result stands in this program.
K, MARGIN, TOL, MC_LIMIT, COMPETENT, SCREEN = 50, 0.02, 1e-6, 0.002, 0.65, 1e-3
GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
IMAGES = {"cbis_calcs": 326, "cbis_masses": 378}
MALIGNANT = {"cbis_calcs": 129, "cbis_masses": 147}  # corrected labels, checked in mode "new" only
LESIONS = {"cbis_calcs": 137, "cbis_masses": 154}  # the same
TINY = 1e-12  # floating-point rounding, not a tolerance of the protocol

TASKS = {"cbis_calcs": "Calcifications", "cbis_masses": "Masses"}
ABBR = {"cbis_calcs": "Calc.", "cbis_masses": "Mass"}
KEY = {"cbis_calcs": "Calc", "cbis_masses": "Mass"}
SEEDS = (2026, 2027, 2028)
ROMAN = {2026: "xxvi", 2027: "xxvii", 2028: "xxviii"}
RULES = {"aligned": "matched", "random": "random"}
BUSI, BRA, OPINION, CNN, LATE = "busi_grouped", "busbra", "opinion_fusion", "mnv3_concat_ce", "late_fusion"
MODELS = {"concat": "Concatenation", "trusted_mv": "Trusted multi-view", LATE: "Late averaging",
          CNN: "MobileNetV3 concatenation"}
SHORT = {"concat": "Concat", "trusted_mv": "TMV", LATE: "Late avg.", CNN: "MNv3", OPINION: "Opinion fusion"}
SWIN = ("concat", "trusted_mv")
CHECKED = {**MODELS, "fusion_v2": "Opinion fusion"}  # model classes of the batch check
REFERENCE = "late averaging"
VIEWS = ("CC view", "MLO view", REFERENCE, "concatenation", "global cross-attention", "trusted multi-view",
         "gated spatial cross-attention", "ablation: learned gate", "ablation: non-evidential",
         "ablation: unidirectional", "ablation: reduced")
MAIN_VIEWS = VIEWS[:3] + (VIEWS[5], VIEWS[6], VIEWS[3], VIEWS[4])  # the order of Table 7
JOINT = re.compile(r"(ablation_ccmlo_s20\d\d/ablation_(learned_gate|non_evidential|reduced|unidir)"
                   r"|baselines_ccmlo_s20\d\d/(concat|global_xattn|trusted_mv)_|fusion_ccmlo_s20\d\d/cbis_)")
SHARES = ("p", "L_fraction_expected", "L_fraction_mean", "L_fraction_range", "agreement_expected", "agreement_mean",
          "agreement_range")
NOT_VALID, WITHHELD = "not valid for interpretation", "withheld"
DAGGER = "\\textsuperscript{\\dag}"  # marks a single run that is not valid for interpretation; its numbers stay (S4, 7.3)
DOUBLE_DAGGER = "\\textsuperscript{\\ddag}"  # marks a row of the corrected job whose A_M is marked; see marked()
USES_A_M = re.compile("Gap|DfourAMrange|LeakMrange|LeakDiff|XevRandomNbelow|XevNreturn|OOneMaxAbsDiff")  # macros
CONTROL = {  # <control>: the file and its SHA-256, under the name that the new job gives to the same result
    "results/leakage_control_busbra/summary_s2026.json": (
        "leakage_control_busbra_s2026.json", "0881C63E646D83D97D221E9161E32691D6B4CFC12B29BD1CFF2E9BA958A245C7"),
    "results/leakage_control_busbra/summary_s2027.json": (
        "leakage_control_busbra_s2027.json", "CDB2320E8CD67897992B9DE82C052BED776DC336E97CC12A5C7D7DDF0AF89B90"),
    "results/leakage_control_busbra/summary_s2028.json": (
        "leakage_control_busbra_s2028.json", "AE6CC1471CE635D971FBD591D167F0BB07624FA63AEB859920118931C02DAD22")}
# Draft 43 defines these macros but prints only the verdicts of seed 2026. This program makes all six.
NEXT = tuple(f"EtwoBBVerdict{model}S{seed}" for model in ("Concat", "Late") for seed in ("xxvii", "xxviii"))
# Macros that the text uses and that no evaluation summary holds. They are listed in numbers.tex, not made.
ELSEWHERE = {
    "CBIS-DDSM split tables": "MethCalcTrainImg MethCalcTrainPat MethCalcValImg MethCalcValPat MethMassTrainImg "
    "MethMassTrainPat MethMassValImg MethMassValPat",
    "BUSI split table and duplicate audit": "MethBusiBenign MethBusiMalignant MethBusiTotal MethDupListedMedian "
    "MethDupRandomMedian MethDupRandomMax MethGrpExcluded MethGrpTrain MethGrpVal MethGrpTest MethGrpTestBenign "
    "MethGrpTestMal MethOldTestCopies MethOldTestN",
    "BUS-BRA split table": "BBTotalImg BBTotalCase BBTrainImg BBTrainCase BBValImg BBValCase BBTestImg BBTestMal "
    "BBTestCase BBTestMalCase",
    "mask-scale audit of the first crops": "MaskN MaskTrain MaskVal MaskTest MaskScale MaskCalcN MaskCalcDevMax",
    "earlier runs": "EnvNexact EnvNtotal DevMCtwenty SensNimages"}
OLD_TABLES = {"main": ("tab_d4", "tab_leakage", "tab_crosseval", "tab_ccmlo", "tab_busbra", "tab_crosseval_mnv3_rows"),
              "supplement": ("tabS_crosseval", "tabS_ccmlo", "tabS_o2a", "tabS_o2b", "tabS_o1", "tabS_c51")}

# Filled while the program runs: SHA-256 of the files read, texts to write, rows of results.csv, notes, and all results.
READ, FILES, ROWS, NOTED, ALL = {}, {}, [], [], []
MARK = {}  # (task, seed) -> why every endpoint that uses A_M is marked (S4, 7.3)
MACROS, E2_MACROS, LISTED, TYPED = {}, {}, {}, []


class Stop(Exception):
    """A check failed."""


def need(ok, text):
    if not ok:
        raise Stop(text)


def no_constant(word):
    raise Stop(f"a summary holds {word} instead of a number")


class Folder:
    """A folder that is only read. Records and messages name its files by its label, never by a local path."""

    def __init__(self, label, path):
        self.label, self.path = label, Path(path)

    def data(self, rel, sha=None):
        need((self.path / rel).is_file(), f"{self.label}/{rel} is missing")
        data = (self.path / rel).read_bytes()
        got = hashlib.sha256(data).hexdigest().upper()
        need(sha is None or got == sha.upper(), f"{self.label}/{rel}: the SHA-256 is not the recorded one")
        READ[f"{self.label}/{rel}"] = got
        return data

    def text(self, rel, sha=None):
        return self.data(rel, sha).decode("utf-8")


class Run(Folder):
    """A finished job. Only files whose SHA-256 stands in its own record can be loaded."""

    def __init__(self, label, path, start_files=False):
        super().__init__(label, path)
        state = json.loads(self.text("queue_status.json"))
        need(state["job"] == JOBS[label], f"{label}: this is another job")
        need(state["status"] == "COMPLETE" and state["current"] is None and state["reason"] is None
             and len(state["done"]) == state["n_steps"], f"{label}: the job is not complete")
        self.sha, self.start = {}, {}
        for step in state["done"]:
            for rel, sha in step["hashes"].items():
                need(self.sha.setdefault(rel, sha) == sha, f"{label}/{rel}: two recorded SHA-256 values")
        # Files that a job was given at its start. For the tables, only E1 needs them: the calcification results of the first analyses.
        # pc2_saved_scores_r1.py and s30_tables_r1.py also read start files of the new job (ultrasound scores, split tables).
        if start_files:
            listed = json.loads(self.text("start_manifest.json", state["start_manifest_sha256"]))["files"]
            self.start = {rel: sha for rel, sha in listed.items() if rel not in self.sha}
            self.sha.update(self.start)
        self.facts = {"label": label, "job": state["job"], "steps": state["n_steps"], "finished": state["finished"],
                      "restarts": state.get("recovery", {}).get("total", "not recorded")}

    def recorded(self, rel):
        need(rel in self.sha, f"{self.label}/{rel}: not among the recorded files of the job")
        return self.data(rel, self.sha[rel])

    def load(self, rel):
        return json.loads(self.recorded(rel).decode("utf-8"), parse_constant=no_constant)

    def source(self, rel):
        return f"{self.label}/{rel}" + (" (start file)" if rel in self.start else "")


class Control(Folder):
    """The summaries of the partner-only control with BUS-BRA in draft 43, for the known-answer run."""

    def load(self, rel):
        return json.loads(self.text(*CONTROL[rel]), parse_constant=no_constant)

    def source(self, rel):
        return f"{self.label}/{CONTROL[rel][0]}"


# Printing: the same rounding as make_paper1_tables.py, except sci(), which rounds up here.

def n(x, d=3):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$") if s.startswith("-") else s


def up(x, d):
    return n(math.ceil(x * 10 ** d - 1e-9) / 10 ** d, d)


def down(x, d):
    return n(math.floor(x * 10 ** d + 1e-9) / 10 ** d, d)


def se(x):
    return "$<$0.0001" if x < 0.00005 else n(x, 4)


def rng(values, d=3, sep=" to "):
    low, high = n(min(values), d), n(max(values), d)
    return low if low == high else f"{low}{sep}{high}"


def trng(values):
    return rng(values, 3, " to " if min(values) < 0 else "--")


def ci(c, d=3):
    return f"[{n(c[0], d)}, {n(c[1], d)}]"


def with_ci(x, c):
    return f"{n(x)} {ci(c)}"


def sci(x, d=0):
    """A small positive number, rounded up, so that a printed bound is never below the value."""
    if x == 0:
        return "0"
    power = math.floor(math.log10(x))
    lead = math.ceil(x / 10 ** power * 10 ** d - 1e-9) / 10 ** d
    if lead >= 10:
        lead, power = 1, power + 1
    return f"${lead:.{d}f}\\times10^{{{power}}}$"


def inside(c):
    return -MARGIN < c[0] and c[1] < MARGIN


def side(c):
    return "95% interval above 0" if c[0] > 0 else "95% interval below 0" if c[1] < 0 else "95% interval includes 0"


def tag(e, run, rel, **names):
    """Adds the identity, the source and the status to a summary."""
    e.update({"src": run.source(rel), "folder": run, "rule": "", "training": "", "bank": "", "status": "reported",
              "reason": "", **names})
    e["usable"] = e["status"] == "reported"
    return e


def marked(e):
    """The A_M of this result is marked (S4, 7.3): shown with its mark, but in no range, count or verdict. Only for the corrected
    job: draft 43 prints the marked A_M of the earlier jobs in its ranges, and the known-answer run must give them again."""
    return e["folder"].label == "NEW" and (e["task"], e["seed"]) in MARK


def pick(analysis, models=None, rule=None, task=None, seed=None):
    return [e for e in ALL if e["analysis"] == analysis and (models is None or e["model"] in models)
            and rule in (None, e["rule"]) and task in (None, e["task"]) and seed in (None, e["seed"])]


def evaluation(runs, analysis, model, task, seed, rule, bank):
    """A fixed-model test or a cross-evaluation, with its checks (S4, 7.3) and its categories (S4, 5)."""
    # known: draft 43 takes MobileNetV3 and BUS-BRA from E2, except the seed-2026 mass runs of MobileNetV3 and of the
    # BUS-BRA concatenation, which are in E1.
    first = task == "cbis_masses" and seed == 2026 and model != LATE
    run = runs[-1 if analysis == "replication" or ((model == CNN or bank == BRA) and not first) else 0]
    tail = "_busbra" if bank == BRA else ""
    rel = f"results/crosspair/{model}_{task}_s{seed}_{rule}{tail}_K{K}/summary.json"
    if model == OPINION:
        rel = f"results/d4/{task}_s{seed}_K{K}/summary.json"
    e, src = run.load(rel), run.source(rel)
    checks, reasons = e["checks"], []
    if model == OPINION:
        said, asked = (e["experiment"], e["seed"], e["K"]), (f"{task}+{BUSI}", seed, K)
        passed, gap = checks["A_L_reproduces_training_report"], checks["A_L_minus_reported"]
        if not passed:
            reasons.append(f"label-matched AUROC differs from the training report by {gap:.1e}")
    else:
        said = (e["model"], e["mammo"], e.get("us", BUSI), e["seed"], e["train_rule"], e["K"])
        asked = (model, task, bank, seed, rule, K)
        passed, gap = checks["own_rule_reproduces_training_report"], checks["own_minus_reported"]
        if not passed:
            reasons.append(f"own-rule AUROC differs from the training report by {gap:.1e}")
        if (model == CNN or (model == "concat" and bank == BRA)) and e["A_own"] < COMPETENT:
            reasons.append(f"own-rule AUROC below {COMPETENT}")
        # Only the start files of E1 were written before the field "valid_for_interpretation" existed.
        need(rel in run.start or e["valid_for_interpretation"] is (not reasons), f"{src}: another recorded validity")
    flags = {"inflation_CI95_above_0": e["D_CI95"][0] > 0,
             "material_inflation_lower95_above_margin": e["D_CI95"][0] > MARGIN,
             "no_material_inflation_CI90_within_margin": inside(e["D_CI90"]),
             "return_to_standalone_CI90_within_margin": inside(e["A_R_minus_A_M_CI90"])}
    _, material, small, back = flags.values()
    need(said == asked and e["n_images"] == IMAGES[task], f"{src}: this is another evaluation")
    need(all(e["verdict"][name] is flag for name, flag in flags.items()) and passed is (abs(gap) <= TOL)
         and e["A_R_mc_se_within_limit"] is (e["A_R_mc_se"] <= MC_LIMIT)
         and abs(e["A_L"] - e["A_R"] - e["D"]) < TINY and abs(e["A_R"] - e["A_M"] - e["A_R_minus_A_M"]) < TINY,
         f"{src}: a recorded flag or difference does not follow from the recorded numbers")
    category = "material inflation" if material else "no inflation of that size" if small else "inconclusive"
    if model == OPINION:
        largest = checks["unimodal_max_abs_diff_vs_saved"]
        stable = max(checks["max_abs_dp_N_vs_B_L"], checks["max_abs_dp_B_L_vs_B_R1"]) <= TOL
        need(checks["unimodal_labels_match_saved"], f"{src}: the standalone model was tested with other labels")
        need(run.label != "NEW" or e["n_malignant"] == MALIGNANT[task], f"{src}: not the corrected labels")
        need(checks["unimodal_reproduces_saved"] is (largest <= TOL)
             and checks["disconnected_paths_invariant"] is stable
             and e["verdict"]["inference_time_dependence"] is (checks["max_abs_dp_L_vs_R1"] > TOL and stable)
             and len(e["A_R_per_k"]) == K and abs(math.fsum(e["A_R_per_k"]) / K - e["A_R"]) < TINY,
             f"{src}: a recorded check does not follow from the recorded numbers")
        if largest > TOL:
            MARK[task, seed] = (f"standalone scores differ from the saved ones by up to {largest:.1e}, their AUROC by "
                                f"{checks['unimodal_auroc_minus_saved']:.1e}")
        if e["verdict"]["inconclusive"] is not (category == "inconclusive"):
            NOTED.append(f"{src}: the stored flag 'inconclusive' uses another rule than S4, section 5")
    return tag(e, run, rel, analysis=analysis, model=model, task=task, rule=rule, bank=bank,
               training="--" if model == LATE else RULES[rule], reason="; ".join(reasons),
               status="reported" if not reasons else WITHHELD if model == OPINION else NOT_VALID,
               category=f"{category}; {side(e['D_CI95'])}",
               gap_category="return to standalone" if back else "no return to standalone")


def partner(run, task, seed, bank):
    """The ultrasound model that sees only the partner. Its summaries hold no Monte Carlo error; add_errors() adds it."""
    rel = "results/leakage_control/summary.json"
    if bank == BRA:
        rel = f"results/leakage_control_busbra/summary_s{seed}.json"
    whole = run.load(rel)
    e = whole[f"{task}_s{seed}"] if bank == BUSI else whole[task]
    valid = bank == BUSI or e["source_valid_for_interpretation"]
    need((e["K"], e["n_images"]) == (K, IMAGES[task]) and (bank == BUSI or (whole["us"], whole["seed"]) == (BRA, seed))
         and abs(e["us_model_on_partner_L"] - e["mammo_model_on_own_image"] - e["L_minus_mammo"]) < TINY,
         f"{run.source(rel)}: another evaluation, or a wrong difference")
    return tag(e, run, rel, analysis="partner" if bank == BUSI else "partner_busbra", model="partner-only", task=task,
               seed=seed, bank=bank, status="reported" if valid else NOT_VALID,
               reason="" if valid else "the late-averaging evaluation with the scores is not valid")


def partial(run, base):
    """The curve of one evaluation. It takes the status of that evaluation, and its ends must be A_R and A_L."""
    name = f"{base['model']}_{base['task']}_s{base['seed']}_{base['rule']}_K{K}"
    if base["model"] == OPINION:
        name = f"d4_{base['task']}_s{base['seed']}"
    rel = f"results/partial_matching/{name}/summary.json"
    e, src = run.load(rel), run.source(rel)
    curve = e["curve"]
    need((e["run"], e["task"], e["K"], e["n_images"]) == (name, base["task"], K, base["n_images"])
         and tuple(x["p"] for x in curve) == GRID and ("random training" in e["group"]) is (base["rule"] == "random")
         and (run.label != "NEW" or round(e["pi_M"] * e["n_images"]) == MALIGNANT[e["task"]]),
         f"{src}: this is another evaluation")
    need(max(abs(curve[0]["A"] - base["A_R"]), abs(curve[-1]["A"] - base["A_L"]), curve[-1]["MCSE_A"]) < TINY
         and all(abs(x["A"] - curve[0]["A"] - x["Delta"]) < TINY for x in curve),
         f"{src}: the curve does not start at A_R and end at A_L of the main evaluation")
    return tag(e, run, rel, analysis="partial",
               **{k: base[k] for k in ("model", "seed", "rule", "training", "bank", "status", "reason")})


def add_errors(folder):
    """The Monte Carlo errors of the partner-only means (S4, 4.4), from the output of pc2_saved_scores_r1.py for the same job."""
    record = json.loads(folder.text("RECORD.json"))
    need(record["about"] == "Record of pc2_saved_scores_r1.py" and record["everything_held"] is True,
         "saved scores: not a finished record in which every saved value came out again")
    same = [name for name, sha in record["files_read"].items() if READ.get(name) == sha]
    other = [name for name, sha in record["files_read"].items() if READ.get(name, sha) != sha]
    need(not other and any(name.endswith("/queue_status.json") for name in same), "saved scores: made from another job")
    found = csv.DictReader(io.StringIO(folder.text("partner_only.csv", record["files_written"]["partner_only.csv"])))
    errors = {(x["bank"], x["task"], int(x["seed"])): x for x in found}
    for e in pick("partner") + pick("partner_busbra"):
        x = errors[e["bank"], e["task"], e["seed"]]
        need(abs(float(x["mean_R"]) - e["us_model_on_partner_R_mean"]) < TINY, f"{e['src']}: the saved scores have another mean")
        e["R_mc_se"] = float(x["MC_SE"])


def read_all(runs, control, known):
    main = runs[0]
    plan = [("fixed", OPINION, "aligned", BUSI)]
    plan += [("cross", m, rule, BUSI) for m in MODELS for rule in RULES if (m, rule) != (LATE, "random")]
    plan += [("busbra", m, r, BRA) for m, r in (("concat", "aligned"), ("concat", "random"), (LATE, "aligned"))]
    for analysis, m, rule, bank in plan:
        ALL.extend(evaluation(runs, analysis, m, t, s, rule, bank) for t in TASKS for s in SEEDS)
    if known:  # Table S12 compares the BUS-BRA calcification runs with the runs that E2 trained again
        ALL.extend(evaluation(runs, "replication", "concat", "cbis_calcs", s, "aligned", BUSI) for s in SEEDS)
    for run, bank in ((main, BUSI), (control, BRA)):
        ALL.extend(partner(run, t, s, bank) for t in TASKS for s in SEEDS)
    bases = [e for e in pick("fixed") + pick("cross") if not known or e["model"] != CNN or e["seed"] == 2026]
    ALL.extend(partial(main, e) for e in bases)
    rel = "results/ccmlo_context/summary.json"
    context = main.load(rel)
    need(all(set(context[t]) == set(VIEWS) for t in TASKS), f"{main.source(rel)}: other methods than planned")
    ALL.extend(tag(context[t][m][str(s)], main, rel, analysis="views", model=m, task=t, seed=s)
               for m in VIEWS for t in TASKS for s in SEEDS)


def read_checks(main):
    """The batch check, the identity checks of the CC/MLO comparison and the realized shares."""
    rel = "results/partial_matching/batch_check.json"  # its fields checkpoint_sha256 and branch are never used
    batch = main.load(rel)
    need(batch["screen"] == SCREEN and set(batch["runs"]) == {f"{m}/{t}" for m in CHECKED for t in TASKS},
         f"{main.source(rel)}: another check")
    for name, x in batch["runs"].items():
        ok = x["max_abs_change"] <= SCREEN and sum(x["changed_relations"].values()) == 0
        need(x["pass"] is ok, f"{main.source(rel)}: {name} has a flag that does not follow from its numbers")
    need(batch["all_pass"], "a model class failed the batch check; S4, 4.7 asks for direct scoring: no program exists")
    report = main.load("results/ccmlo_ids/report.json")
    order = main.load("results/ccmlo_ids/order_report.json")
    joint = [x for t in TASKS for x in order[t] if JOINT.search(x["run"].replace("\\", "/"))]
    single = [report[t]["single_view_recompute"][str(s)] for t in TASKS for s in SEEDS]
    need(len(joint) == 48 and all(x["labels_match"] for x in joint + single), "CC/MLO: not 48 runs with these labels")
    need(main.label != "NEW" or all(report[t]["n_lesions"] == LESIONS[t] for t in TASKS), "CC/MLO: other lesions")
    shares = {}
    for e in pick("partial"):
        own = [[x[name] for name in SHARES] for x in e["curve"]]
        need(shares.setdefault(e["task"], own) == own, f"{e['src']}: other realized shares than the runs of its task")
    return batch["runs"], report, joint, single, shares


# results.csv: one row for each number, in full precision.

def row(e, quantity, value, ci95=None, ci90=None, error="", category="", uses_a_m=False):
    mark = MARK.get((e["task"], e["seed"]), "") if uses_a_m else ""
    numbers = [value, *(ci95 or ("", "")), *(ci90 or ("", "")), error]
    ROWS.append([e["analysis"], e["task"], e["model"], e["training"], e["seed"], e["bank"], quantity,
                 *(numbers if e["status"] != WITHHELD else [""] * 6),
                 category if e["usable"] and not mark else "not interpreted",
                 "marked" if mark and e["usable"] else e["status"], "; ".join(x for x in (e["reason"], mark) if x),
                 e["src"]])


def fill_rows():
    for e in ALL:
        if e["analysis"].startswith("partner"):
            row(e, "US on partner, L", e["us_model_on_partner_L"], e["us_model_on_partner_L_CI95"])
            error = e.get("R_mc_se", "")
            row(e, "US on partner, R", e["us_model_on_partner_R_mean"], e["us_model_on_partner_R_CI95"], error=error,
                category="Monte Carlo error above 0.002" if error != "" and error > MC_LIMIT else "")
            row(e, "A_M", e["mammo_model_on_own_image"], uses_a_m=True)
            row(e, "L minus A_M", e["L_minus_mammo"], e["L_minus_mammo_CI95"], uses_a_m=True,
                category=side(e["L_minus_mammo_CI95"]))
        elif e["analysis"] == "views":
            row(e, "AUROC", e["auroc"], e["auroc_CI95"])
            if e["model"] != REFERENCE:
                row(e, "AUROC minus late averaging", e["minus_late averaging"], e["minus_late averaging_CI95"],
                    category=side(e["minus_late averaging_CI95"]))
        elif e["analysis"] == "partial":
            for x in e["curve"]:
                row(e, f"A({x['p']:g})", x["A"], x["A_CI95"], error=x["MCSE_A"])
                row(e, f"Delta({x['p']:g})", x["Delta"], x["Delta_CI95"], error=x["MCSE_Delta"])
        else:
            error, checks = e["A_R_mc_se"], e["checks"]
            row(e, "A_L", e["A_L"], e.get("A_L_CI95"))
            row(e, "A_R", e["A_R"], e.get("A_R_CI95"), error=error,
                category="" if error <= MC_LIMIT else "Monte Carlo error above 0.002")
            row(e, "A_M", e["A_M"], e.get("A_M_CI95"), uses_a_m=True)
            row(e, "D", e["D"], e["D_CI95"], e["D_CI90"], error, e["category"])
            row(e, "A_R minus A_M", e["A_R_minus_A_M"], None, e["A_R_minus_A_M_CI90"], error, e["gap_category"], True)
            if e["model"] == OPINION:
                for name, value in e["auroc_other_conditions"].items():
                    row(e, "A_" + name, value)
                row(e, "largest score change, L against R1", checks["max_abs_dp_L_vs_R1"], category=
                    "depends on ultrasound" if e["verdict"]["inference_time_dependence"] else "no dependence shown")
            else:
                row(e, "A_own", e["A_own"])
                row(e, "A_C", e["A_C"])
                row(e, "A_own minus training report", checks["own_minus_reported"])


def lines(cols, rows):
    """Rows from (labels, runs, cells). The protocols ask for every run in full. So the row of one run that is not valid for
    interpretation keeps its numbers, with a dagger. A withheld run, a row over several runs with one that may not be used, and
    a row of Table 6 with such a run (it gives a verdict) show the reason instead of numbers."""
    out = []
    for item in rows:
        if item is None:
            out.append("\\addlinespace\n")
            continue
        labels, group, cells = item
        labels = [str(x) for x in labels]
        bad = [f"seed {e['seed']}: {e['status']}, {e['reason']}" for e in group if not e["usable"]]
        if bad and len(group) == 1 and group[0]["status"] == NOT_VALID and cells is not cells_range:
            out.append(f"% The next row is marked. {bad.pop()}\n")
            labels[-1] += DAGGER
        if cells in (cells_fixed, cells_partner, cells_run, cells_busbra, cells_binormal) and marked(group[0]):
            out.append(f"% A_M of the next row is marked: {MARK[group[0]['task'], group[0]['seed']]}\n")
            labels[-1] += DOUBLE_DAGGER
        body = cells(group) if not bad else [
            "\\multicolumn{" + str(len(cols) - len(labels)) + "}{c}{\\textit{" + "; ".join(bad) + "}}"]
        out.append(" & ".join(labels + body) + " \\\\\n")
    return "".join(out)


def table(name, cols, head, rows):
    FILES[name] = ("\\begin{tabular}{" + cols + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + lines(cols, rows)
                   + "\\bottomrule\n\\end{tabular}\n")


def spaced(blocks):
    out = []
    for block in blocks:
        out += ([None] if out else []) + block
    return out


def cells_fixed(g):
    e, other = g[0], g[0]["auroc_other_conditions"]
    return [n(e["A_L"]), f"{n(e['A_R'])} ({se(e['A_R_mc_se'])})", with_ci(e["D"], e["D_CI95"]), n(other["C"]),
            n(other["N"]), n(e["A_M"])]


def cells_partner(g):
    e = g[0]
    mean = n(e["us_model_on_partner_R_mean"]) + (f" ({se(e['R_mc_se'])})" if "R_mc_se" in e else "")
    return [with_ci(e["us_model_on_partner_L"], e["us_model_on_partner_L_CI95"]), mean, n(e["mammo_model_on_own_image"]),
            with_ci(e["L_minus_mammo"], e["L_minus_mammo_CI95"])]


def cells_run(g):
    e = g[0]
    return [n(e["A_own"]), n(e["A_L"]), n(e["A_R"]), se(e["A_R_mc_se"]), with_ci(e["D"], e["D_CI95"]), ci(e["D_CI90"]),
            with_ci(e["A_R_minus_A_M"], e["A_R_minus_A_M_CI90"])]


def cells_busbra(g):
    own, a_l, a_r, error, *rest = cells_run(g)
    return [own, a_l, f"{a_r} ({error})", *rest]


def cells_range(g):
    matched = g[0]["rule"] == "aligned"
    met = sum(e["category"].startswith("material" if matched else "no inflation") for e in g)
    low, high = min(e["D_CI90"][0] for e in g), max(e["D_CI90"][1] for e in g)
    return [trng([e[name] for e in g]) for name in ("A_L", "A_R", "D")] + [
        n(min(e["D_CI95"][0] for e in g)) if matched else "--", "--" if matched else f"{n(low)}, {n(high)}",
        f"{'M' if matched else 'N'} {met}/{len(g)}"]


def cells_views(g):
    out = []
    for t in TASKS:
        part = [e for e in g if e["task"] == t]
        out.append(n(sum(e["auroc"] for e in part) / len(part)))
        if g[0]["model"] == REFERENCE:
            out.append("reference")
        else:
            below = sum(e["minus_late averaging_CI95"][1] < 0 for e in part)
            out.append(f"{rng([e['minus_late averaging'] for e in part])} ({below}/{len(part)})")
    return out


def cells_view(g):
    e = g[0]
    return [with_ci(e["auroc"], e["auroc_CI95"]), "reference" if e["model"] == REFERENCE else
            with_ci(e["minus_late averaging"], e["minus_late averaging_CI95"])]


def cells_binormal(g):
    late, only = g
    a_m, a_u = late["A_M"], only["us_model_on_partner_L"]
    return [n(a_m), n(a_u), *(n(x) for x in binormal(a_m, a_u)), n(late["A_L"])]


def binormal(a_m, a_u):
    """The binormal illustration of Note S1: the AUROC of the two scores combined with equal weights, and with optimal weights."""
    normal = NormalDist()
    z_m, z_u = normal.inv_cdf(a_m), normal.inv_cdf(a_u)
    return normal.cdf((z_m + z_u) / math.sqrt(2)), normal.cdf(math.sqrt(z_m ** 2 + z_u ** 2))


def cells_banks(g):
    busi, busbra = g
    source = "this job"
    if busi["folder"].label != "NEW":
        source = "corrected crops\\textsuperscript{b}"
        if busi["analysis"] == "replication":
            source = "replication\\textsuperscript{a}"
        elif busi["src"].endswith("(start file)"):
            source = "original analysis\\textsuperscript{c}"
    return [n(busi["D"]), source, n(busbra["D"]), n(busbra["D"] - busi["D"])]


def bank_pairs():
    """Table S12, panel A: the BUSI run and the BUS-BRA run of the same model, task and seed."""
    out = []
    for m in ("concat", LATE):
        for e in pick("busbra", (m,), "aligned"):
            same = (m,), "aligned", e["task"], e["seed"]
            out.append(((pick("replication", *same) or pick("cross", *same))[0], e))
    return out


def make_tables(batch, shares):
    cross = pick("cross")
    table("main/tab_d4.tex", "llccccccc", "Task & Seed & $A_L$ & $A_R$ (MC SE) & $D$ [95\\% CI] & $A_C$ & $A_N$ & "
          "$A_M$", [([TASKS[e["task"]], e["seed"]], [e], cells_fixed) for e in pick("fixed")])
    for analysis, name in (("partner", "main/tab_leakage"), ("partner_busbra", "supplement/tabS_partner_busbra")):
        errors = " (MC SE)" if "R_mc_se" in pick(analysis)[0] else ""
        table(name + ".tex", "llcccc", "Task & Seed & US on partner, L [95\\% CI] & US on partner, $R$" + errors + " & "
              "Mammography & Difference [95\\% CI]",
              [([TASKS[e["task"]], e["seed"]], [e], cells_partner) for e in pick(analysis)])
    blocks = []
    for m in ("concat", "trusted_mv", LATE):
        groups = [pick("cross", (m,), rule, t) for rule in RULES for t in TASKS]
        blocks.append([([SHORT[m], g[0]["training"], ABBR[g[0]["task"]], len(g)], g, cells_range) for g in groups if g])
    single = [([f"MNv3 ({s})", RULES[rule], ABBR[t], 1], pick("cross", (CNN,), rule, t, s), cells_range)
              for s in SEEDS for rule in RULES for t in TASKS]
    table("main/tab_crosseval.tex", "lllccccccc", "Model & Training & Task & $n$ & $A_L$ & $A_R$ & $D$ & "
          "Min.\\ 95\\% low & 90\\% envelope & Verdict", spaced(blocks + [single]))
    FILES["main/tab_crosseval_mnv3_rows.tex"] = "% The MobileNetV3 rows of Table 6.\n" + lines("lllccccccc", single)
    table("main/tab_ccmlo.tex", "lcccc", " & \\multicolumn{2}{c}{Calcifications} & \\multicolumn{2}{c}{Masses} \\\\\n"
          "Method & Mean AUROC & Minus late averaging (CI below 0) & Mean AUROC & Minus late averaging (CI below 0)",
          [([m[0].upper() + m[1:]], pick("views", (m,)), cells_views) for m in MAIN_VIEWS])
    table("main/tab_busbra.tex", "llllcccccc", "Seed & Model & Training & Task & $A_{\\mathrm{own}}$ & $A_L$ & "
          "$A_R$ (MC SE) & $D$ [95\\% CI] & $D$ 90\\% CI & $A_R-A_M$ [90\\% CI]", spaced(
              [[([s, SHORT[e["model"]], e["training"], TASKS[e["task"]]], [e], cells_busbra)
                for e in pick("busbra", seed=s)] for s in SEEDS]))
    table("supplement/tabS_crosseval.tex", "llllccccccc", "Model & Training & Task & Seed & $A_{\\mathrm{own}}$ & "
          "$A_L$ & $A_R$ & MC SE & $D$ [95\\% CI] & $D$ 90\\% CI & $A_R-A_M$ [90\\% CI]",
          [([MODELS[e["model"]], e["training"], TASKS[e["task"]], e["seed"]], [e], cells_run) for e in cross])
    table("supplement/tabS_ccmlo.tex", "lllcc", "Method & Task & Seed & AUROC [95\\% CI] & "
          "Minus late averaging [95\\% CI]", spaced(
              [[([m[0].upper() + m[1:], TASKS[e["task"]], e["seed"]], [e], cells_view) for e in pick("views", (m,))]
               for m in VIEWS[2:]]))
    table("supplement/tabS_o1.tex", "llccccc", "Task & Seed & $A_M$ & $A_U$ & Equal-weight binormal & "
          "Optimal binormal & Observed $A_L$",
          [([TASKS[e["task"]], e["seed"]], [e] + pick("partner", None, None, e["task"], e["seed"]), cells_binormal)
           for e in pick("cross", (LATE,))])
    table("supplement/tabS_c51.tex", "lllcccc", "\\multicolumn{7}{l}{\\emph{Panel A. BUS-BRA versus BUSI partners, "
          "same model, task and seed (descriptive)}}\\\\\nModel & Task & Seed & $D$, BUSI & BUSI source & "
          "$D$, BUS-BRA & Difference",
          [([MODELS[b["model"]], TASKS[b["task"]], b["seed"]], [a, b], cells_banks) for a, b in bank_pairs()])

    # Partial matching: Tables S3 (o2a), S4 (o2b) and S33 (files tabS_S34_part1 and _part2), with the same rows in the same order.
    runs = sorted(pick("partial"), key=lambda e: (SHORT[e["model"]], e["training"], e["task"], e["seed"]))

    def curves(cells):
        return spaced([[([SHORT[m], ABBR[e["task"]], e["seed"], e["training"]], [e], cells) for e in runs
                        if e["model"] == m] for m in sorted(SHORT, key=SHORT.get)])

    def delta(part):
        return lambda g: [with_ci(x["Delta"], x["Delta_CI95"]) for x in g[0]["curve"][part]]

    def level(part):  # at p = 1 there is one map only, so the Monte Carlo error is zero
        return lambda g: [f"{with_ci(x['A'], x['A_CI95'])} ({'0' if x['p'] == 1 else se(x['MCSE_A'])})"
                          for x in g[0]["curve"][part]]

    def ends(g):
        return delta(slice(4, 6))(g) + [n(g[0]["curve"][6]["Delta"]), se(max(x["MCSE_Delta"] for x in g[0]["curve"]))]

    first = "Model & Task & Seed & Training & "
    table("supplement/tabS_o2a.tex", "llllccc", first + " & ".join(
        f"$\\Delta({p:g})$ [95\\% CI]" for p in GRID[1:4]), curves(delta(slice(1, 4))))
    table("supplement/tabS_o2b.tex", "llllcccc", first + " & ".join(
        f"$\\Delta({p:g})$ [95\\% CI]" for p in GRID[4:6]) + " & $\\Delta(1)=D$ & max MC SE$_\\Delta$", curves(ends))
    for name, part in (("supplement/tabS_S34_part1.tex", slice(0, 4)), ("supplement/tabS_S34_part2.tex", slice(4, 7))):
        table(name, "llll" + "c" * len(GRID[part]), first + " & ".join(
            f"$A({p:g})$ [95\\% CI] (MC SE)" for p in GRID[part]), curves(level(part)))

    # Table S31 (files tabS_S32a and tabS_S32b): counter-class partners, and opinion fusion in the setting for both inputs (another
    # output of the model; context only).
    def three(analysis, e):
        cells = [n(x["A_C"]) + ("" if x["usable"] else DAGGER) for x in pick(analysis, (e["model"],), e["rule"], e["task"])]
        return lambda g: cells

    table("supplement/tabS_S32a.tex", "llllccc", "Model & Training & Task & Ultrasound & 2026 & 2027 & 2028",
          [([SHORT[e["model"]], e["training"], ABBR[e["task"]], bank], [], three(analysis, e))
           for analysis, bank in (("cross", "BUSI"), ("busbra", "BUS-BRA")) for e in pick(analysis, seed=2026)])
    table("supplement/tabS_S32b.tex", "lccc", "Task & 2026 & 2027 & 2028",
          [([TASKS[t]], pick("fixed", task=t), lambda g: [n(e["auroc_other_conditions"]["both_L"]) for e in g])
           for t in TASKS])

    # Table S32 (files tabS_S33a and tabS_S33b): realized shares, one set for each task, and the batch check.
    rows = [[t, *x] for t in TASKS for x in shares[t]]
    put_csv("shares.csv", ["task", *SHARES[:3], "L_low", "L_high", *SHARES[4:6], "agreement_low", "agreement_high"],
            [[*x[:4], *x[4], *x[5:7], *x[7]] for x in rows])
    table("supplement/tabS_S33a.tex", "lccccccc", "Task & $p$ & \\multicolumn{3}{c}{Label-matched rule: expected, "
          "mean, range} & \\multicolumn{3}{c}{Same label: expected, mean, range}",
          [([TASKS[x[0]], f"{x[1]:g}", n(x[2]), n(x[3]), trng(x[4]), n(x[5]), n(x[6]), trng(x[7])], [], lambda g: [])
           for x in rows])
    rows = [[m, t, re.search(r"_s(20\d\d)_", batch[f"{m}/{t}"]["source"]).group(1), batch[f"{m}/{t}"]]
            for m in CHECKED for t in TASKS]
    counts = ("saved_vs_Lnb", "saved_vs_R1nb", "Lnb_vs_R1nb")
    sizes = ("max_abs_change", "median_abs_change", "max_probe_auroc_change", "bs1_diagnostic_max_abs_vs_saved")
    put_csv("batch_check.csv", ["class", "task", "seed", *sizes, *counts, "pass"],
            [[m, t, s, *(x[k] for k in sizes), *(x["changed_relations"][k] for k in counts), x["pass"]]
             for m, t, s, x in rows])
    table("supplement/tabS_S33b.tex", "lllcccccc", "Model & Task & Seed & Largest change & Median change & "
          "Changed relations & Largest AUROC change & Largest change, batch size 1 & Result",
          [([CHECKED[m], ABBR[t], s, sci(x[sizes[0]], 1), sci(x[sizes[1]], 1),
             " / ".join(str(x["changed_relations"][k]) for k in counts), sci(x[sizes[2]], 1), sci(x[sizes[3]], 1),
             "passed" if x["pass"] else "failed"], [], lambda g: []) for m, t, s, x in rows])


def verdict_busbra(model, seed):
    """The interpretation table of the BUS-BRA protocol, as in the function verdict of make_paper1_tables.py."""
    matched, free = (pick("busbra", (model,), rule, None, seed) for rule in RULES)
    if all(e["usable"] for e in matched + free):
        if all(e["D_CI95"][0] > MARGIN for e in matched):
            full = free and all(inside(e["D_CI90"]) for e in free)
            return "full pattern replicated" if full else "material label-matched inflation replicated"
        if all(inside(e["D_CI90"]) for e in matched):
            return "did not replicate (equivalence within the margin)"
        if any(e["D_CI95"][1] < -MARGIN for e in matched):
            return "reverse effect"
    return "partial or inconclusive"


def verdict_cnn(seed):
    """Rows 1 to 3 of the interpretation table in the protocol of the convolutional check (CNN_CHECK_PROTOCOL.md)."""
    matched, free = (pick("cross", (CNN,), rule, None, seed) for rule in RULES)
    if all(e["usable"] for e in matched + free) and all(e["D_CI95"][0] > MARGIN for e in matched):
        if all(inside(e["D_CI90"]) for e in free):
            return "full qualitative aligned / random pattern replicated (CNN protocol, row 2)"
        return "material pairing sensitivity extends to this pipeline (CNN protocol, row 1)"
    return "partial support / inconclusive / failed training; every run reported (CNN protocol, row 3)"


def macro(name, group, get, form, target=MACROS):
    """A range or a count never leaves out a run without saying so."""
    usable = group and all(e["usable"] and not (USES_A_M.search(name) and marked(e)) for e in group)
    target[name] = form([get(e) for e in group]) if usable else "\\textit{not every run usable}"


def make_macros(batch, report, joint, single):
    def four(v):
        return rng(v, 4)

    def count(v):
        return str(sum(v))

    def low(v):
        return n(min(v))

    def same(v):
        need(len(set(v)) == 1, "a count of the test set differs between seeds")
        return f"{v[0]:,}"

    def top(d):
        return lambda v: up(max(v), d)

    def one(e):
        return 1

    def low95(e):
        return e["D_CI95"][0]

    def gap_top(e):
        return e["A_R_minus_A_M_CI90"][1]

    def other(name):
        return lambda e: e["auroc_other_conditions"][name]

    def check(name):
        return lambda e: e["checks"][name]

    def flag(name):
        return lambda e: e["verdict"][name]

    def at(p, name="Delta"):
        return lambda e: e["curve"][GRID.index(p)][name]

    d, a_l, a_r, a_m, gap, error = (field(x) for x in ("D", "A_L", "A_R", "A_M", "A_R_minus_A_M", "A_R_mc_se"))
    material, small, back = (flag(x) for x in ("material_inflation_lower95_above_margin",
                                               "no_material_inflation_CI90_within_margin",
                                               "return_to_standalone_CI90_within_margin"))
    fixed, only, cross, late = pick("fixed"), pick("partner"), pick("cross"), pick("cross", (LATE,))
    matched, free = pick("cross", SWIN, "aligned"), pick("cross", SWIN, "random")
    cnn_free, fusion = pick("cross", (CNN,), "random"), pick("views", VIEWS[3:])
    curves, controls = pick("partial"), pick("partial", None, "random")
    inflated = pick("partial", None, "aligned")
    for name, group, get, form in (
            ("DfourALrange", fixed, a_l, rng), ("DfourARrange", fixed, a_r, rng), ("DfourDrange", fixed, d, rng),
            ("DfourLowMin", fixed, low95, low), ("DfourACrange", fixed, other("C"), rng),
            ("DfourANrange", fixed, other("N"), rng), ("DfourAZrange", fixed, other("Z"), rng),
            ("DfourAMrange", fixed, a_m, rng), ("DfourMCrange", fixed, error, four), ("DfourGaprange", fixed, gap, rng),
            ("DfourGapUpperMax", fixed, gap_top, lambda v: n(max(v))), ("DfourNmaterial", fixed, material, count),
            ("DevMaxDiffRange", fixed, check("unimodal_max_abs_diff_vs_saved"), rng),
            ("DevCorrMin", fixed, check("unimodal_score_corr_vs_saved"), lambda v: down(min(v), 5)),
            ("DevAucDiffMax", fixed, lambda e: abs(e["checks"]["unimodal_auroc_minus_saved"]), top(5)),
            ("DfourDmin", fixed, d, low),
            ("DevRatio", fixed, lambda e: (e["D"], e["A_R_mc_se"]), lambda v: str(math.floor(
                min(x[0] for x in v) / max(x[1] for x in v) / 10) * 10)),
            ("DfourNdependent", fixed, flag("inference_time_dependence"), count),
            ("DfourNinvariant", fixed, check("disconnected_paths_invariant"), count),
            ("LeakLrange", only, field("us_model_on_partner_L"), rng),
            ("LeakRrange", only, field("us_model_on_partner_R_mean"), rng),
            ("LeakMrange", only, field("mammo_model_on_own_image"), rng),
            ("LeakDiffrange", only, field("L_minus_mammo"), rng),
            ("LeakDiffLowMin", only, lambda e: e["L_minus_mammo_CI95"][0], low),
            ("XevAlignedN", matched, one, count), ("XevAlignedALrange", matched, a_l, rng),
            ("XevAlignedARrange", matched, a_r, rng), ("XevAlignedDrange", matched, d, rng),
            ("XevAlignedLowMin", matched, low95, low), ("XevAlignedNmaterial", matched, material, count),
            ("XevAlignedGaprange", matched, gap, rng), ("XevLateALrange", late, a_l, rng),
            ("XevLateARrange", late, a_r, rng), ("XevLateDrange", late, d, rng),
            ("XevLateNmaterial", late, material, count), ("XevRandomN", free, one, count),
            ("XevRandomDrange", free, d, four), ("XevRandomNwithin", free, small, count),
            ("XevRandomGaprange", free, gap, rng), ("XevRandomNbelow", free, lambda e: gap_top(e) < 0, count),
            ("XevNreturn", cross, back, count), ("XevNtotal", cross, one, count),
            ("XevMCinflrange", matched + late, error, four), ("XevMCrandmax", free + cnn_free, error, top(4)),
            ("CcNfusionAbove", fusion, lambda e: e["minus_late averaging"] > 0, count),
            ("CcNfusionCells", fusion, one, count),
            ("CcNfusionBelowCI", fusion, lambda e: e["minus_late averaging_CI95"][1] < 0, count),
            ("OTwoDeltaTenrange", inflated, at(0.1), rng), ("OTwoDeltaQuarterrange", inflated, at(0.25), rng),
            ("OTwoDeltaHalfrange", inflated, at(0.5), rng),
            ("OTwoHalfShareRange", inflated, lambda e: at(0.5)(e) / at(1.0)(e), lambda v: rng(v, 2)),
            ("OTwoNinfl", inflated, one, count), ("OTwoNctrl", controls, one, count),
            ("OTwoNmono", inflated, lambda e: all(b["Delta"] > a["Delta"] for a, b in zip(e["curve"], e["curve"][1:])),
             count),
            ("OTwoRandMaxAbs", controls, lambda e: max(abs(x["Delta"]) for x in e["curve"]), top(4)),
            ("OTwoRandCIenv", controls, lambda e: (min(x["Delta_CI95"][0] for x in e["curve"]),
                                                   max(x["Delta_CI95"][1] for x in e["curve"])),
             lambda v: f"[{down(min(x[0] for x in v), 4)}, {up(max(x[1] for x in v), 4)}]"),
            ("OTwoMCSEmax", curves, lambda e: max(x["MCSE_Delta"] for x in e["curve"]), top(4))):
        macro(name, group, get, form)
    for t, key in KEY.items():
        for p, word in ((0.0, "Zero"), (0.1, "Ten")):
            macro(f"OTwoAgree{word}{key}", pick("partial", task=t), at(p, "agreement_expected"), low)
        for word, name in (("Img", "n_images"), ("Pat", "n_patients"), ("Mal", "n_malignant")):
            macro(f"Meth{key}Test{word}", pick("fixed", task=t), field(name), same)
        for word, name in (("Les", "n_lesions"), ("Pat", "n_patients")):
            MACROS[f"MethCc{key}{word}"] = str(report[t][name])
    MACROS["OTwoBatchMax"] = sci(max(x["max_abs_change"] for x in batch.values()))
    MACROS["OTwoBatchOneMax"] = up(max(x["bs1_diagnostic_max_abs_vs_saved"] for x in batch.values()), 4)
    MACROS["OTwoBatchNruns"] = str(len(batch))
    MACROS["MethOrderN"] = str(len(joint))
    MACROS["MethOrderCorrRange"] = rng([x["within_class_corr"] for x in joint], 2)
    MACROS["MethOrderPmax"] = f"{math.ceil(max(x['perm_p'] for x in joint) * 1000) / 1000:.3f}"
    largest = max(x[f"max_abs_diff_{view}"] for x in single for view in ("cc", "mlo"))
    MACROS["MethRescoreMax"] = f"${math.ceil(largest * 1e6 - 1e-9)}\\times10^{{-6}}$" if largest else "0"
    macro("OOneMaxAbsDiff", late, lambda e: abs(binormal(e["A_M"], pick("partner", None, None, e["task"], e["seed"])[0][
        "us_model_on_partner_L"])[0] - e["A_L"]), top(3))

    for m, analysis, name in ((CNN, "cross", "MN"), ("concat", "busbra", "BBCc"), (LATE, "busbra", "BBLate")):
        for t, key in KEY.items():
            macro(f"EtwoRange{name}{key}AlD", pick(analysis, (m,), "aligned", t), d, rng, E2_MACROS)
            if m != LATE:
                macro(f"EtwoRange{name}{key}RnD", pick(analysis, (m,), "random", t), d, rng, E2_MACROS)
            if m == "concat":
                macro(f"EtwoRange{name}{key}RnGap", pick(analysis, (m,), "random", t), gap, rng, E2_MACROS)
    masses = {s: pick("cross", (CNN,), "random", "cbis_masses", s) for s in SEEDS}
    macro("EtwoMNRnMassDSxxvii", masses[2027], d, rng, E2_MACROS)
    macro("EtwoMNRnMassCIninetySxxvii", masses[2027], field("D_CI90"), lambda v: ci(v[0]), E2_MACROS)
    macro("EtwoMNRnMassDSxxviii", masses[2028], d, rng, E2_MACROS)
    for s, numeral in ROMAN.items():  # draft 43 prints the verdicts of seed 2026 only and says "each seed"
        E2_MACROS[f"EtwoBBVerdictConcatS{numeral}"] = verdict_busbra("concat", s)
        E2_MACROS[f"EtwoBBVerdictLateS{numeral}"] = verdict_busbra(LATE, s)
        LISTED[f"EtwoMNVerdictS{numeral}"] = verdict_cnn(s)
    # No text uses these. Each stands behind a statement in words, so it is listed.
    LISTED["DfourNprov"] = count([e["checks"]["A_L_reproduces_training_report"] for e in fixed])
    LISTED["XevNprov"] = count([e["checks"]["own_rule_reproduces_training_report"] for e in cross])
    macro("OTwoNtenAbove", inflated, lambda e: at(0.1)(e) > MARGIN, count, LISTED)
    macro("OTwoNtenCIpos", inflated, lambda e: at(0.1, "Delta_CI95")(e)[0] > 0, count, LISTED)
    macro("OTwoNrecross", inflated, lambda e: bool(e["descriptive_marker"] and e["descriptive_marker"][
        "later_recrossings_at_p"]), count, LISTED)


def say(place, group, make, old=True, uses_a_m=False):
    """A number that the text holds as typed text, with a few words around it. place: file and line in draft 43."""
    usable = bool(group) and all(e["usable"] and not (uses_a_m and marked(e)) for e in group)
    TYPED.append([place, make(group) if usable else "not in this mode, or not every run usable", old and usable])


def typed_numbers():
    word = "zero one two three four five six seven eight nine ten eleven twelve".split()
    fixed, cross, busbra, curves = pick("fixed"), pick("cross"), pick("busbra"), pick("partial")
    cnn, cnn_matched, cnn_free = (pick("cross", (CNN,), rule) for rule in (None, "aligned", "random"))
    concat, concat_free, only = pick("busbra", ("concat",)), pick("busbra", None, "random"), pick("partner_busbra")
    matched = [e for e in fixed + cross + busbra if e["rule"] == "aligned"]
    pairs = [e for pair in bank_pairs() for e in pair]

    def values(g, name):
        return [e[name] for e in g]

    def high(g):
        return sum(e["A_R_mc_se"] > MC_LIMIT for e in g)

    def changes(g):
        return [b["D"] - a["D"] for a, b in zip(g[::2], g[1::2])]

    def each(count, g):
        return "each" if count == len(g) // 2 else str(count)

    for t in TASKS:
        say("body 194", pick("fixed", task=t),
            lambda g: f"{g[0]['n_images'] / g[0]['us_bank']:.1f} for {TASKS[g[0]['task']].lower()}")
    digits = 2 if fixed[0]["folder"].label == "NEW" else 1  # 129/20 = 6.45 and 147/20 = 7.35
    say("body 194", fixed, lambda g: " and ".join(
        f"{e['n_malignant'] / round(e['us_bank'] * curves[0]['pi_U']):.{digits}f} for {TASKS[e['task']].lower()}"
        for e in (g[0], g[-1])))
    say("body 418", curves, lambda g: f"for the {len(g)} fixed-model evaluations")
    for place in ("body 590", "body 759"):
        say(place, cnn_matched, lambda g: f"{rng(values(g, 'A_R_mc_se'), 4)} for the MobileNetV3 runs")
    say("body 613", cnn, lambda g: f"own-rule test AUROC {rng(values(g, 'A_own'))}")
    say("body 613", cnn_free, lambda g: f"In {word[sum(e['D'] < 0 and e['D_CI95'][1] < 0 for e in g)]} of the "
        f"{word[len(g)]} label-independent runs, $D$ was negative")
    full = " and ".join(str(s) for s in SEEDS if verdict_cnn(s).startswith("full")) or "(none)"
    say("body 613", cnn, lambda g: f"At seeds {full} the prespecified qualitative pattern replicated")
    say("body 653", concat, lambda g: f"the lowest was {n(min(values(g, 'A_own')))}")
    say("body 653", concat_free, lambda g: "absolute values below 0.0005" if max(map(abs, values(g, "D"))) < 0.0005
        else "largest absolute value " + up(max(map(abs, values(g, "D"))), 4))
    say("body 653", busbra, lambda g: f"{sum(inside(e['A_R_minus_A_M_CI90']) for e in g) or 'None'} of the {len(g)} "
        "evaluations met the return-to-standalone criterion", uses_a_m=True)
    say("body 653", only, lambda g: f"scored {rng(values(g, 'us_model_on_partner_L'))} on the label-matched partners "
        f"and {rng(values(g, 'us_model_on_partner_R_mean'))} averaged over the label-independent re-pairings, against "
        f"{rng(values(g, 'mammo_model_on_own_image'))} for the mammography models; the difference ranged from "
        f"{rng(values(g, 'L_minus_mammo'))}, and its 95\\% interval excluded zero in "
        f"{word[sum(not e['L_minus_mammo_CI95'][0] <= 0 <= e['L_minus_mammo_CI95'][1] for e in g)]} of the "
        f"{word[len(g)]} task--seed combinations", uses_a_m=True)
    say("body 653", pairs, lambda g: f"in {each(sum(x < 0 for x in changes(g)), g)} of the {len(g) // 2} comparisons")
    say("body 653", pairs, lambda g: f"BUS-BRA minus BUSI from {rng(changes(g))};")
    say("supplement 207", pairs, lambda g: f"range {rng(changes(g))} over the {len(g) // 2} comparisons")
    say("body 661", busbra, lambda g: f"exceeded 0.002 in {high(g)} of these {len(g)} rows")
    say("body 759", matched, lambda g: "the smallest lower 95\\% bound of $D$ was " + n(min(e["D_CI95"][0] for e in g)))
    # No counterpart in draft 43: the counts of line 759 follow the old split of the analyses; the rest is new text.
    say("body 759, count", fixed + cross + busbra, lambda g: "Monte Carlo error of A_R above 0.002 in "
        f"{high(fixed)} of {len(fixed)} fixed-model, {high(cross)} of {len(cross)} BUSI and {high(busbra)} of "
        f"{len(busbra)} BUS-BRA evaluations", False)
    if all("R_mc_se" in e for e in pick("partner") + only):
        say("body 759, partner-only", pick("partner") + only, lambda g: "Monte Carlo error of the partner-only mean above 0.002 "
            f"in {sum(e['R_mc_se'] > MC_LIMIT for e in g)} of {len(g)}, largest {up(max(values(g, 'R_mc_se')), 4)}", False)
    say("new, after 522", fixed, lambda g: rng([e["auroc_other_conditions"]["both_L"] for e in g]), False)
    for name, group in (("matched Swin", pick("cross", SWIN, "aligned")), ("late averaging", pick("cross", (LATE,))),
                        ("label-independent Swin", pick("cross", SWIN, "random"))):
        say(f"new, after 590, {name}", group, lambda g: rng(values(g, "A_C")), False)
    for name in ("agreement", "L_fraction"):
        say(f"new, after 644, {name}", curves, lambda g: "at most " + up(max(
            abs(x[name + "_mean"] - x[name + "_expected"]) for e in g for x in e["curve"]), 4), False)
    say("new, after 653", busbra, lambda g: "largest own-rule difference " + sci(max(
        abs(e["checks"]["own_minus_reported"]) for e in g), 1), False)


def put_csv(name, header, rows):
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows([header, *rows])
    FILES["csv/" + name] = text.getvalue()


def make_csv():
    def keep(e, values):
        return [*(values if e["status"] != WITHHELD else [""] * len(values)), e["status"]]

    who, limits = ["model", "training", "task", "seed"], ["CI95_low", "CI95_high"]
    put_csv("results.csv", ["analysis", "task", "model", "training", "seed", "bank", "quantity", "value", *limits,
                            "CI90_low", "CI90_high", "MC_SE", "category", "status", "reason", "source"], ROWS)
    rows = []
    for e in pick("fixed"):
        points = [(x, "", e[x], *e[x + "_CI95"]) for x in ("A_L", "A_R", "A_M")]
        points += [("A_R of one re-pairing", k, x, "", "") for k, x in enumerate(e["A_R_per_k"], 1)]
        rows += [[e["task"], e["seed"], name, k, *keep(e, numbers)] for name, k, *numbers in points]
    put_csv("fig3.csv", ["task", "seed", "quantity", "k", "value", *limits, "status"], rows)
    put_csv("fig4.csv", [*who, "D", *limits, "CI90_low", "CI90_high", "category", "status"], [
        [*(e[x] for x in who), *keep(e, [e["D"], *e["D_CI95"], *e["D_CI90"], e["category"]])]
        for e in pick("fixed") + pick("cross")])
    put_csv("fig5.csv", [*who, "p", "A", *limits, "MC_SE", "status"], [
        [*(e[x] for x in who), x["p"], *keep(e, [x["A"], *x["A_CI95"], x["MCSE_A"]])]
        for e in pick("partial") for x in e["curve"]])
    rows = []
    for e in pick("cross", (CNN,)):  # Fig. S1: the first maximum of the validation AUROC is the kept epoch
        rel = f"checkpoints/p1r_cnn_{e['rule']}_s{e['seed']}/{CNN}_{e['task']}+{BUSI}/test_results.json"
        made = e["folder"].load(rel)
        history, src = made["history"], e["folder"].source(rel)
        need((made["model"], made["experiment"], made["rule"], made["args"]["seed"]) == (
            CNN, f"{e['task']}+{BUSI}", e["rule"], e["seed"]), f"{src}: this is another training")
        best = max(x["val_auroc"] for x in history)
        kept = next(x["epoch"] for x in history if x["val_auroc"] == best)
        need((kept, best) == (made["best_epoch"], made["best_val_auroc"]), f"{src}: another kept epoch was recorded")
        rows += [[e["training"], e["task"], e["seed"], x["epoch"], x["train_loss"], x["val_auroc"],
                  int(x["epoch"] == kept), src] for x in history]
    put_csv("figS1.csv", ["training", "task", "seed", "epoch", "train_loss", "val_auroc", "kept", "source"], rows)
    put_csv("macros.csv", ["file", "macro", "value"], [
        [name, k, v] for name, part in (("numbers.tex", MACROS), ("e2_numbers.tex", E2_MACROS),
                                        ("listed only", LISTED)) for k, v in part.items()])
    put_csv("typed_numbers.csv", ["place in draft 43", "text"], [x[:2] for x in TYPED])


def split(text):
    """The cells of the first tabular, without comments and without the marks of changed text."""
    text = "\n".join(x for x in text.splitlines() if not x.startswith("%"))
    mark = re.compile(r"\\chg\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")
    while mark.search(text):
        text = mark.sub(lambda found: found.group(1), text)
    text = text[max(text.find("\\begin{tabular}"), 0):].split("\\bottomrule")[0]
    return [[cell.strip() for cell in x.rstrip(" \\").split("&")] for x in text.splitlines() if x.strip()]


def compare(draft):
    """Compares every value with draft 43. Returns the number of counted differences and the unused macro names."""
    rows, cells, unused = [], 0, []
    for part, names in OLD_TABLES.items():
        for name in names:
            places = [f"{part}/generated/{name}.tex"]
            if part == "main" and name != "tab_crosseval_mnv3_rows":
                places.append(f"main/generated/highlight_tables/{name}.tex")
            for place in places:
                pairs = zip_longest(split(draft.text(place)), split(FILES[f"{part}/{name}.tex"]), fillvalue=[])
                before = len(rows)
                for i, (old, new) in enumerate(pairs, 1):
                    for j, (a, b) in enumerate(zip_longest(old, new, fillvalue="(nothing)"), 1):
                        cells += 1
                        if a != b:
                            rows.append([place, f"line {i} ({' '.join(old[:4])}), cell {j}", a, b, "DIFFERENT"])
                rows.append([place, "whole table", "", "", "same" if len(rows) == before else "see above"])
    text = {"main": "".join(draft.text(f"main/{x}.tex") for x in ("main", "abstract", "body")),
            "supplement": draft.text("supplement/Supplementary_File_1.tex")}
    shown = {part: set(re.findall(r"\\([A-Za-z]+)", x)) for part, x in text.items()}
    why = {name: source for source, names in ELSEWHERE.items() for name in names.split()}
    for place, made in (("main/generated/numbers.tex", MACROS), ("main/generated/e2_numbers.tex", E2_MACROS),
                        ("supplement/generated/numbers.tex", MACROS)):
        old = dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", draft.text(place), re.M))
        part, mine = place.split("/")[0], {**LISTED, **made}
        for name, value in old.items():
            if name in mine:
                result = ("same" if mine[name] == value else "DIFFERENT" if name in shown[part] or part == "main"
                          else "different, but no text of this part shows it")
            elif name in shown[part]:
                result = f"not made, source elsewhere: {why[name]}" if name in why else "DIFFERENT"
            else:
                unused.append(f"{place}: {name}")
                continue
            rows.append([place, name, value, mine.get(name, "(nothing)"), result])
        rows += [[place, name, "(nothing)", value, "DIFFERENT"] for name, value in made.items() if name not in old]
    rows += [["made macro", name, "", "", "DIFFERENT"] for name in {**MACROS, **E2_MACROS}
             if name not in shown["main"] | shown["supplement"] and name not in NEXT]
    typed = {"body": draft.text("main/body.tex").split("\n"), "supplement": text["supplement"].split("\n")}
    for place, words, old in TYPED:
        if old:
            file, number = place.split()
            result = "same" if words in typed[file][int(number) - 1] else "DIFFERENT"
            rows.append([place, "typed number, looked up in this line", "", words, result])
    put_csv("compare.csv", ["place", "row and cell, or macro", "draft 43", "this program", "result"], rows)
    return sum(x[-1] == "DIFFERENT" for x in rows), cells, unused


def main(args):
    need((args[0] if args else "", len(args)) in (("known", 6), ("known", 7), ("new", 4)), __doc__)
    known, out = args[0] == "known", Path(args[-1])
    need(not out.exists(), "the output folder exists already")
    need(not any(Path(a).resolve() in out.resolve().parents for a in args[1:-1]), "the output lies in an input folder")
    runs = [Run("E1", args[1], True), Run("E2", args[2])] if known else [Run("NEW", args[1])]
    read_all(runs, Control("CONTROL", args[4]) if known else runs[0], known)
    if len(args) != 6:
        add_errors(Folder("SCORES", args[-2]))
    batch, report, joint, single, shares = read_checks(runs[0])
    fill_rows()
    make_tables(batch, shares)
    make_macros(batch, report, joint, single)
    typed_numbers()
    make_csv()
    text = "% Made by pc2_tables_r1.py from the recorded summaries. Do not edit by hand.\n"
    absent = "".join(f"% Not made here. Source: {source}. {names}\n" for source, names in ELSEWHERE.items())
    for name, part in (("main/numbers", MACROS), ("supplement/numbers", MACROS), ("main/e2_numbers", E2_MACROS)):
        FILES[name + ".tex"] = text + (absent if part is MACROS else "") + "".join(
            "\\newcommand{\\" + k + "}{" + v + "}\n" for k, v in part.items())

    counts, spread = {}, {}
    for e in ALL:
        c = counts.setdefault(e["analysis"], dict.fromkeys(("planned", "reported", NOT_VALID, WITHHELD, "marked"), 0))
        c["planned"] += 1
        c[e["status"]] += 1
        a_m = e.get("A_M", e.get("mammo_model_on_own_image"))
        if a_m is not None:
            c["marked"] += (e["task"], e["seed"]) in MARK
            spread.setdefault(f"{e['task']} {e['seed']}", []).append(a_m)
    record = {"about": "Record of pc2_tables_r1.py", "mode": args[0], "python": sys.version.split()[0],
              "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper(),
              "jobs": [run.facts for run in runs], "counts": counts, "checked_models_of_the_batch_check": len(batch),
              "marks": {f"{t} {s}": why for (t, s), why in MARK.items()}, "notes": NOTED,
              "largest_difference_of_A_M_between_the_evaluations_of_a_task_and_seed":
                  {k: max(v) - min(v) for k, v in spread.items()}}
    if known:
        different, cells, unused = compare(Folder("DRAFT43", args[3]))
        held = different == 0
        record.update(counted_differences=different, compared_cells=cells, draft_43_macros_that_no_text_uses=unused)
    else:
        held = not MARK and all(c["planned"] == c["reported"] for c in counts.values())
    record.update(everything_held=held, files_read=READ)
    written = {}
    out.mkdir()
    for name, text in FILES.items():
        (out / name).parent.mkdir(exist_ok=True)
        (out / name).write_bytes(text.encode("utf-8"))
        written[name] = hashlib.sha256((out / name).read_bytes()).hexdigest().upper()
    record["files_written"] = written
    (out / "RECORD.json").write_bytes(json.dumps(record, indent=1).encode("utf-8"))
    print(f"{len(READ)} files read, {len(written) + 1} written; everything held: {held}")
    return 0 if held else 3


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Stop as stop:
        print("STOPPED:", stop)
    except Exception as error:  # its text can hold a local path, so only the kind of error and the line are shown
        at, step = "?", error.__traceback__
        while step:
            at, step = step.tb_lineno if step.tb_frame.f_code.co_filename == __file__ else at, step.tb_next
        print(f"STOPPED: {type(error).__name__} in line {at}", error if isinstance(error, KeyError) else "")
    sys.exit(1)
