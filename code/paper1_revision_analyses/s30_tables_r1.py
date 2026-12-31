"""Table S30: the main results for masses without three test images (protocol S4, 4.6). For these three images, the crop of this study
and the lesion crop of the dataset's provider do not agree, and the reason is not known (S4, 2.8).

  python -I -B s30_tables_r1.py <new output folder>

It reads the finished job with the corrected labels: saved scores, saved pairing maps, saved random numbers and recorded results. The job
and the two internal lists of the crop check, which name the images, are looked for in the folder P1_RUNS (environment variable). It
trains nothing, loads no model, scores no image and draws no map. The quantities (A_L, A_R, D, A_M) and the names of the analyses are
explained in pc2_tables_r1.py.
1. It calculates the main results for masses again on all 378 test images (154 lesions), with new code. All of them must agree with the
   recorded ones within 1e-12, and the patient draws of the partial matching must have the recorded SHA-256. Otherwise it stops.
2. It leaves out the three images of the fixed list and calculates the same results on 375 images (152 lesions). Every other case keeps
   its scores, its partners and its random numbers.
Method (S4, 4.5): patient-cluster bootstrap, 5,000 valid replicates, seed 20261007, the same draws for every condition, percentiles. The
draws come from s1_stats.py, unchanged. The mean AUROC over the re-pairings is calculated for a draw in one step, from the
number of re-pairings in which a malignant case has the higher score (a tie counts one half). This is the same number as the mean of the
50 AUROC values; for the first 20 draws of every result it is compared with the AUROC of the drawn rows.
Whether a result is valid, marked or withheld is judged on all images only (S4, 4.6, point 10), by the unchanged pc2_tables_r1.py.

It prints numbers of cases and hashes, and no result and no image name. Written are five tables, results_full_and_reduced.csv,
changed_decisions.csv and, at last, RECORD.json. Exit 0: done. 2: stopped, and nothing is written before the results are complete."""
import csv
import hashlib
import io
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# SHA-256 of the study's original programs. The public copies have other values, so the program stops when it finds them.
PINS = {"pc2_tables_r1.py": "AC2D5126C28A46ACA883D148EC4021955559929998E17A91ECAB030F9AD10E0C",
        "pc2_saved_scores_r1.py": "B09F1DF2DE9B91FA8D8E09FB025E6E623C4A9997A78BC29278C390198C6F25AA",
        "s1_stats.py": "D3B2E03C73EB2DA2014C9CA650E42E1636084AD15E169B1B76185258FA121370"}
for name in PINS:
    if hashlib.sha256((HERE / name).read_bytes()).hexdigest().upper() != PINS[name]:
        print("STOP: not the reviewed file: " + name)
        sys.exit(2)
sys.path.insert(0, str(HERE))
import pc2_saved_scores_r1 as saved  # noqa: E402  its readers
import pc2_tables_r1 as tables  # noqa: E402  its reader, its checks and its rules
import s1_stats as stats  # noqa: E402  the patient draws

RUNS = Path(os.environ.get("P1_RUNS", "runs"))
JOB, STATUS = RUNS / "paper1_route_a_1", "FF7B15B04FDA2BA49C5D3831869E22A109D9A722E44BBB6740B2898288167D5F"
# Files that mark another job on the same computer. The program does not start while one of them exists.
HOLDS = (RUNS / "HEAVY_JOB_IN_USE.txt", RUNS / "paper1_recovery" / "ARMED.json")
LISTS = ((RUNS / "paper1_crop_check_a_r1" / "internal" / "CV_A_ROWS_INTERNAL_r1.csv",
          "532654FD40B8CCE77701AD256F43D68353E213614D358BB6CFDA5CF22BE50653"),
         (RUNS / "paper1_crop_check_b_r1" / "internal" / "CV_B_ROWS_INTERNAL_r1.json",
          "C54F269BCB232E0A49DC2815FDD288B769CD20BC8F5F5B79DD0D75A1CBE05F1F"))
TASK, TABLE = "cbis_masses", "data/splits/cbis_masses_splits.csv"
TABLE_SHA256 = "1E28BA11BFD05E2D6C2BFB62717EE6CA1C2CCE914B78C6695CC9D42C10E76F27"
K, TINY, GRID, SEEDS, LATE, MAPS = tables.K, tables.TINY, tables.GRID, tables.SEEDS, tables.LATE, saved.MAPS
need = tables.need
METHODS = {  # the folders of the jointly trained CC/MLO methods, as in eval_ccmlo_context.py
    "concatenation": "baselines_ccmlo_s{}/concat_", "global cross-attention": "baselines_ccmlo_s{}/global_xattn_",
    "trusted multi-view": "baselines_ccmlo_s{}/trusted_mv_", "gated spatial cross-attention": "fusion_ccmlo_s{}/",
    "ablation: learned gate": "ablation_ccmlo_s{}/ablation_learned_gate_",
    "ablation: non-evidential": "ablation_ccmlo_s{}/ablation_non_evidential_",
    "ablation: unidirectional": "ablation_ccmlo_s{}/ablation_unidir_", "ablation: reduced": "ablation_ccmlo_s{}/ablation_reduced_"}
GAP, LEAD, MINUS, CHANGE = "A_R minus A_M", "L minus A_M", "AUROC minus late averaging", "largest score change, L against R1"
USES_A_M = ("A_M", GAP, LEAD, "binormal, equal weights", "binormal, optimal weights")  # these carry the mark of S4, 7.3
FILES = {}


def pinned(path, sha256):
    data = path.read_bytes()
    need(hashlib.sha256(data).hexdigest().upper() == sha256, "not the accepted list of the crop check")
    tables.READ["crop check/" + path.name] = sha256
    return data


def affected_images():
    """The test images in groups 2 and 3 of the crop check (S4, 2.8). Both internal lists must name the same seven images."""
    first, second = (pinned(*one).decode("utf-8") for one in LISTS)
    first = {x["file"]: x for x in csv.DictReader(io.StringIO(first, newline="")) if x["verdict"] == "differs"}
    second = {x["file"]: x for x in json.loads(second) if x["tag"].startswith("D")}
    need(len(first) == 7 and {n: x["tag"] for n, x in first.items()} == {n: x["tag"] for n, x in second.items()},
         "the two internal lists do not name the same seven images")
    found = {n for n, x in first.items() if x["split"] == "test" and second[n]["group"] in (2, 3)}
    need(len(found) == 3 and all(second[n]["group"] == 3 and first[n]["new_label"] == "0" for n in found),
         "not three benign test images of group 3")
    return found


def test_set(run):
    """The names of the mass test images, and (number, patient, label) of each, from the corrected table."""
    need(run.sha[TABLE].upper() == TABLE_SHA256, "not the corrected table")
    part = [x for x in saved.rows_of(run, TABLE, True) if x["final_split"] == "test"]
    names = [x["output_path"].replace("\\", "/").split("/")[-1] for x in part]
    need(len(set(names)) == len(names) == tables.IMAGES[TASK], "the test table does not name 378 different images")
    return names, [(i, x["patient_id"], int(x["label"])) for i, x in enumerate(part)]


def lesions(run, affected):
    """(number, patient, label) of each CC/MLO test lesion, and the numbers of those without an affected image."""
    part = saved.rows_of(run, f"results/ccmlo_ids/{TASK}_test_lesions.csv")
    who = [(int(x["row"]), x["patient_id"], int(x["label"])) for x in part]
    need([x[0] for x in who] == list(range(tables.LESIONS[TASK])), "not the 154 lesions in their order")
    hit = [[x["cc_file"], x["mlo_file"]].count(name) for name in sorted(affected) for x in part]
    kept = [i for i, x in enumerate(part) if not affected & {x["cc_file"], x["mlo_file"]}]
    need(sum(hit) == 2 and len(kept) == len(part) - 2, "not two affected lesions with one affected image each")
    return who, kept


class Sample:
    """A set of cases with its patient draws."""

    def __init__(self, who, rows):
        self.rows, self.y = np.array(rows), np.array([who[i][2] for i in rows])
        self.draws = stats.bootstrap_draws([who[i][1] for i in rows], self.y)
        self.high, self.low = self.draws.W[:, self.y == 1], self.draws.W[:, self.y == 0]
        self.pairs = self.high.sum(axis=1) * self.low.sum(axis=1)
        self.size = len(rows), len(self.draws.patients), int(self.y.sum())

    def auroc(self, scores):
        """SCORES: one row for each case of the full set, one column for each map. Gives the AUROC of each column and, for every
        draw, the mean AUROC over the columns."""
        s = np.asarray(scores, dtype=np.float64)[self.rows]
        s = s[:, None] if s.ndim == 1 else s
        won = np.zeros((self.size[2], len(self.y) - self.size[2]))
        for one in s.T:
            a, b = one[self.y == 1][:, None], one[self.y == 0][None, :]
            won += (a > b) + 0.5 * (a == b)
        drawn = ((self.high @ won) * self.low).sum(axis=1) / (s.shape[1] * self.pairs)
        for k in range(20):
            rows = self.draws.rows(k)
            need(abs(float(stats.auroc_cols(self.y[rows], s[rows]).mean()) - drawn[k]) <= TINY, "the two forms of the bootstrap differ")
        return stats.auroc_cols(self.y, s), drawn


# The results of one evaluation. Every function gives {quantity: value} with the limits under (quantity, 95) and (quantity, 90)
# and the Monte Carlo error under (quantity, "error").

def put(got, name, value, drawn, error=None):
    got[name] = float(value)
    for level in (95, 90):
        a = (1 - level / 100) / 2
        got[name, level] = [float(np.quantile(drawn, a)), float(np.quantile(drawn, 1 - a))]
    if error is not None:
        got[name, "error"] = error


def three(sample, score):
    return [sample.auroc(score[name]) for name in ("L", "R", "M")]


def re_pairing(sample, score, others):
    (own, b_own), (many, b_many), (alone, b_alone) = three(sample, score)
    got, error = {}, saved.monte_carlo(many)[1]
    put(got, "A_L", own[0], b_own)
    put(got, "A_R", many.mean(), b_many, error)
    put(got, "A_M", alone[0], b_alone)
    put(got, "D", got["A_L"] - got["A_R"], b_own - b_many, error)
    put(got, GAP, got["A_R"] - got["A_M"], b_many - b_alone, error)
    for name in others:
        got["A_" + name] = stats.auroc(sample.y, score[name][sample.rows])
    if len(others) == 6:  # the fixed-model test
        a, b = (x.astype(np.float32)[sample.rows] for x in (score["L"], score["R"][:, 0]))  # the type in the evaluation script
        got[CHANGE] = float(np.abs(a - b).max())
    return got


def partner_only(sample, score):
    (own, b_own), (many, b_many), (alone, b_alone) = three(sample, score)
    got = {}
    put(got, "US on partner, L", own[0], b_own)
    put(got, "US on partner, R", many.mean(), b_many, saved.monte_carlo(many)[1])
    put(got, "A_M", alone[0], b_alone)
    put(got, LEAD, own[0] - alone[0], b_own - b_alone)
    return got


def view(sample, score, reference):
    own, b_own = sample.auroc(score)
    got = {}
    put(got, "AUROC", own[0], b_own)
    if reference is not None:
        other, b_other = sample.auroc(reference)
        put(got, MINUS, own[0] - other[0], b_own - b_other)
    return got


def curve(sample, score, u, share_u):
    """Partial label matching. U: the saved random numbers, one row for each of the 50 replicates."""
    got, share = {}, float(sample.y.mean())
    first = None
    for p in GRID:
        each, drawn = sample.auroc(np.where(u.T < p, score["L"][:, None], score["R"]))
        first = first or (each, drawn)
        put(got, f"A({p:g})", each.mean(), drawn, saved.monte_carlo(each)[1])
        put(got, f"Delta({p:g})", (each - first[0]).mean(), drawn - first[1], saved.monte_carlo(each - first[0])[1])
        got[f"expected label agreement({p:g})"] = p + (1 - p) * (share * share_u + (1 - share) * (1 - share_u))
    return got


# The plan: for each evaluation its entry in pc2_tables_r1.py, its calculation, and the recorded values.

def part_of(e, analysis):
    return analysis, e["model"], e["rule"], e["seed"]


def fixed_scores(run, seed, names, who):
    first, parts = saved.fixed_test(run, TASK, seed)
    need(first == who and all(saved.cases(part) == who and [x["mammo_file"] for x in part] == names for part in parts.values()),
         "fixed-model test: other cases than the table")
    score = {m: np.array([float(x["p_malignant"]) for x in part]) for m, part in parts.items()}
    return score, {m: [x["us_file"] for x in parts[m]] for m in MAPS}


def wide_scores(run, e, names, who):
    folder = e["src"][len("NEW/"):-len("/summary.json")]
    score, maps = (sorted(saved.rows_of(run, folder + name), key=lambda x: int(x["case"]))
                   for name in ("/predictions_wide.csv", "/pairing_maps.csv"))
    need(saved.cases(score) == saved.cases(maps) == who and [x["mammo_file"] for x in maps] == names,
         "cross-evaluation: other cases than the table")
    return {m: np.array([float(x[m]) for x in score]) for m in ["own", "C", "M", *MAPS]}, {m: [x[m] for x in maps] for m in MAPS}


def with_matrix(score):
    return {**{m: x for m, x in score.items() if m not in MAPS[1:]}, "R": np.stack([score[m] for m in MAPS[1:]], axis=1)}


def arrays(run, rel, *names, objects=False):
    """OBJECTS: the job saved the names in this file as Python objects (pandas 3). recorded() checks the SHA-256 before it is loaded."""
    with np.load(io.BytesIO(saved.recorded(run, rel)), allow_pickle=objects) as z:
        return [z[name] for name in names]


def plan(run, names, who, who_lesion):
    work, kept = [], {}

    def add(e, sample, calculate, want):
        work.append({"e": e, "sample": sample, "calculate": calculate, "want": want})

    for e in tables.pick("fixed", task=TASK) + tables.pick("cross", task=TASK) + tables.pick("busbra", task=TASK):
        fixed = e["analysis"] == "fixed"
        score, partners = fixed_scores(run, e["seed"], names, who) if fixed else wide_scores(run, e, names, who)
        score = with_matrix(score)
        kept[part_of(e, e["analysis"])] = score, partners
        others = tuple(e["auroc_other_conditions"]) if fixed else ("own", "C")
        want = {"A_L": e["A_L"], "A_R": e["A_R"], ("A_R", "error"): e["A_R_mc_se"], "A_M": e["A_M"], "D": e["D"], ("D", 95): e["D_CI95"],
                ("D", 90): e["D_CI90"], GAP: e["A_R_minus_A_M"], (GAP, 90): e["A_R_minus_A_M_CI90"]}
        if fixed:
            want.update({(x, 95): e[x + "_CI95"] for x in ("A_L", "A_R", "A_M")})
            want.update({"A_" + m: x for m, x in e["auroc_other_conditions"].items()})
            want[CHANGE] = e["checks"]["max_abs_dp_L_vs_R1"]
            need(len(others) == 6, "fixed-model test: other conditions than planned")
        else:
            want.update(A_own=e["A_own"], A_C=e["A_C"])
        add(e, "images", lambda sample, score=score, others=others: re_pairing(sample, score, others), want)

    for e in tables.pick("partner", task=TASK) + tables.pick("partner_busbra", task=TASK):
        bra = e["analysis"] == "partner_busbra"
        score, partners = kept[("busbra", LATE, "aligned", e["seed"]) if bra else ("fixed", tables.OPINION, "aligned", e["seed"])]
        of = saved.ultrasound(run, e["bank"], e["seed"])
        own = with_matrix({"M": score["M"], **{m: np.array([of[name] for name in partners[m]]) for m in MAPS}})
        add(e, "images", lambda sample, own=own: partner_only(sample, own), {
            "US on partner, L": e["us_model_on_partner_L"], ("US on partner, L", 95): e["us_model_on_partner_L_CI95"],
            "US on partner, R": e["us_model_on_partner_R_mean"], ("US on partner, R", 95): e["us_model_on_partner_R_CI95"],
            "A_M": e["mammo_model_on_own_image"], LEAD: e["L_minus_mammo"], (LEAD, 95): e["L_minus_mammo_CI95"]})

    y = [x[2] for x in who_lesion]
    for seed in SEEDS:
        labels, cc, mlo = arrays(run, f"checkpoints/unimodal_s{seed}/{TASK}/ccmlo_singleview_preds.npz", "y_true", "probs_cc", "probs_mlo")
        need(labels.tolist() == y, "single views: other labels than the lesions")
        score = {"CC view": cc, "MLO view": mlo, tables.REFERENCE: (cc + mlo) / 2}  # in the type of the saved scores, as in the script
        for method, folder in METHODS.items():
            labels, score[method] = arrays(run, f"checkpoints/{folder.format(seed)}{TASK}_ccmlo/test_predictions.npz", "y_true", "probs_f")
            need(labels.tolist() == y and score[method].shape == labels.shape, "CC/MLO: other labels than the lesions")
        for method in tables.VIEWS:
            e, late = tables.pick("views", (method,), task=TASK, seed=seed)[0], method == tables.REFERENCE
            want = {"AUROC": e["auroc"], ("AUROC", 95): e["auroc_CI95"]}
            if not late:
                want.update({MINUS: e["minus_late averaging"], (MINUS, 95): e["minus_late averaging_CI95"]})
            add(e, "lesions", lambda sample, own=score[method], other=None if late else score[tables.REFERENCE]: view(sample, own, other),
                want)

    u, files, patients, labels = arrays(run, f"results/partial_matching/masks_{TASK}.npz", "u", "mammo_file", "patient_id", "label",
                                        objects=True)
    need(u.shape == (K, len(who)) and files.tolist() == names and list(zip(patients.tolist(), labels.tolist())) == [x[1:] for x in who],
         "partial matching: random numbers for other cases")
    for e in tables.pick("partial", task=TASK):
        score = kept[part_of(e, "fixed" if e["model"] == tables.OPINION else "cross")][0]
        want = {}
        for x in e["curve"]:
            p = f"({x['p']:g})"
            want.update({"A" + p: x["A"], ("A" + p, 95): x["A_CI95"], ("A" + p, "error"): x["MCSE_A"], "Delta" + p: x["Delta"],
                         ("Delta" + p, 95): x["Delta_CI95"], ("Delta" + p, "error"): x["MCSE_Delta"],
                         "expected label agreement" + p: x["agreement_expected"]})
        add(e, "images", lambda sample, score=score, share=e["pi_U"]: curve(sample, score, u, share), want)
    need([sum(x["e"]["analysis"] == a for x in work) for a in ("fixed", "cross", "busbra", "partner", "partner_busbra", "views", "partial")]
         == [3, 21, 9, 3, 3, 33, 24], "not the 96 planned evaluations for masses")
    return work


# Decisions (S4, section 5), in the words of pc2_tables_r1.py.

def decision(e, name, got):
    """The category, or "" if section 5 has no rule for this quantity."""
    if name == "D":
        size = ("material inflation" if got["D", 95][0] > tables.MARGIN else
                "no inflation of that size" if tables.inside(got["D", 90]) else "inconclusive")
        return f"{size}; {tables.side(got['D', 95])}"
    if name == GAP:
        return "return to standalone" if tables.inside(got[GAP, 90]) else "no return to standalone"
    if name == CHANGE:  # the unused paths are judged on all images
        uses = got[CHANGE] > tables.TOL and e["checks"]["disconnected_paths_invariant"]
        return "depends on ultrasound" if uses else "no dependence shown"
    return tables.side(got[name, 95]) if name in (LEAD, MINUS) else ""


def prove(work, full):
    """All results on all images must be the recorded ones, and so must their categories. Returns the number of compared values and
    the largest difference."""
    wrong, count, largest = [], 0, 0.0
    for item, got in zip(work, full):
        e = item["e"]
        for name, value in item["want"].items():
            a, b = np.ravel(got[name]), np.ravel(value)
            far = float(np.abs(a - b).max()) if a.shape == b.shape else np.inf
            count, largest = count + len(b), max(largest, far)
            if not far <= TINY:
                wrong.append(f"{e['analysis']}, {e['model']} {e['rule']}, {e['seed']}: {name}")
        same = (e["analysis"] not in ("fixed", "cross", "busbra")
                or (decision(e, "D", got), decision(e, GAP, got)) == (e["category"], e["gap_category"]))
        if e["analysis"] == "fixed":
            same = same and (decision(e, CHANGE, got) == "depends on ultrasound") == e["verdict"]["inference_time_dependence"]
        if not same:
            wrong.append(f"{e['analysis']}, {e['model']} {e['rule']}, {e['seed']}: the decision")
    need(not wrong, f"{len(wrong)} recorded results did not come out again (values within 1e-12, decisions): " + "; ".join(wrong[:8]))
    return count, largest


def patterns():
    """The full pattern of the convolutional check and of the BUS-BRA replication. It joins both tasks."""
    return {**{("cross", tables.CNN, "", s, tables.BUSI): tables.verdict_cnn(s) for s in SEEDS},
            **{("busbra", m, "", s, tables.BRA): tables.verdict_busbra(m, s) for m in ("concat", LATE) for s in SEEDS}}


# Columns of results_full_and_reduced.csv: "all" = all test images, "without" = without the three images.

HEAD = ["analysis", "model", "training", "seed", "bank", "quantity", *(f"{kind} {x}" for kind in ("all", "without") for x in (
    "value", "CI95_low", "CI95_high", "CI90_low", "CI90_high", "MC_SE", "category")), "change", "category_changed", "status", "reason"]


def row(e, name, one, two, want=()):
    """ONE and TWO: the results on all images and without the three. WANT names the intervals that the main analysis reports."""
    mark = tables.MARK.get((TASK, e["seed"]), "") if name in USES_A_M else ""
    closed, clean = e["status"] == tables.WITHHELD, e["usable"] and not mark
    cells, said = [], []
    for got in (one, two):
        numbers = [got[name]]
        for level in (95, 90):
            numbers += got[name, level] if (name, level) in want else ["", ""]
        said.append(decision(e, name, got))
        cells += ["" if closed else x for x in [*numbers, got.get((name, "error"), "")]]
        cells.append(said[-1] if clean or not said[-1] else "not interpreted")
    changed = "" if not said[0] else "not interpreted" if not clean else "yes" if said[0] != said[1] else "no"
    return [e["analysis"], e["model"], e["training"], e["seed"], e.get("bank", ""), name, *cells, "" if closed else two[name] - one[name],
            changed, "marked" if mark and e["usable"] else e["status"], "; ".join(x for x in (e["reason"], mark) if x)]


def more_rows(work, full, part):
    """Results that follow from two evaluations: Table S5 (binormal illustration) and Table S12, panel A (difference between the banks)."""
    held = {part_of(x["e"], x["e"]["analysis"]): (x["e"], one, two) for x, one, two in zip(work, full, part)}
    out = []

    def joined(first, second, analysis):
        worst = first if not first["usable"] else second
        return {**first, "analysis": analysis, "status": worst["status"], "reason": worst["reason"], "usable": first["usable"] and second["usable"]}

    for s in SEEDS:
        late, only = held["cross", LATE, "aligned", s], held["partner", "partner-only", "", s]
        got = [dict(zip(USES_A_M[3:], tables.binormal(late[i]["A_M"], only[i]["US on partner, L"]))) for i in (1, 2)]
        out += [row(joined(late[0], only[0], "binormal illustration"), name, *got) for name in USES_A_M[3:]]
    for m in ("concat", LATE):
        for s in SEEDS:
            busi, bra = held["cross", m, "aligned", s], held["busbra", m, "aligned", s]
            name = "D with BUS-BRA minus D with BUSI"
            out.append(row({**joined(busi[0], bra[0], "bank difference"), "bank": "both"}, name, *({name: bra[i]["D"] - busi[i]["D"]} for i in (1, 2))))
    return out


CODES = (("no inflation of that size", "N"), ("material inflation", "M"), ("inconclusive", "I"), ("95% interval includes 0", "contains 0"),
         ("95% interval ", ""), (" to standalone", ""))  # the words of Table S23


def short(text):
    for old, new in CODES:
        text = text.replace(old, new)
    return text


def table(name, cols, head, rows):
    FILES[name] = ("\\begin{tabular}{" + cols + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n"
                   + "".join(" & ".join(map(str, x)) + " \\\\\n" for x in rows) + "\\bottomrule\n\\end{tabular}\n")


def compared(e, labels, name, level, one, two):
    """LABELS, both results with their interval, the change and both decisions. A dagger or a double dagger as in the other tables."""
    if e["status"] == tables.WITHHELD:
        return [*labels, *["withheld"] * 5]
    mark = name in USES_A_M and (TASK, e["seed"]) in tables.MARK
    labels = [*labels[:-1], str(labels[-1]) + ("" if e["usable"] else tables.DAGGER) + (tables.DOUBLE_DAGGER if mark else "")]
    said = [short(decision(e, name, got)) if e["usable"] and not mark else "not interpreted" for got in (one, two)]
    return [*labels, *(tables.with_ci(got[name], got[name, level]) for got in (one, two)), tables.n(two[name] - one[name]), *said]


def make_tables(work, full, part):
    def those(*analyses):
        return [(x["e"], one, two) for x, one, two in zip(work, full, part) if x["e"]["analysis"] in analyses]

    def banks(e):
        return "BUS-BRA" if e["bank"] == tables.BRA else "BUSI"

    def heads(what, level):
        return f"{what}, all [{level}\\% CI] & {what}, without [{level}\\% CI] & Change & Decision, all & Decision, without"

    pairs = those("fixed", "cross", "busbra")
    for number, name, what, level in ((1, "D", "$D$", 95), (2, GAP, "$A_R-A_M$", 90)):
        table(f"tabS_S30a_part{number}.tex", "llllccccc", "Model & Training & Partners & Seed & " + heads(what, level), [
            compared(e, [tables.SHORT[e["model"]], e["training"], banks(e), e["seed"]], name, level, one, two) for e, one, two in pairs])
    table("tabS_S30b.tex", "llccccc", "Partners & Seed & " + heads("Difference", 95), [
        compared(e, [banks(e), e["seed"]], LEAD, 95, one, two) for e, one, two in those("partner", "partner_busbra")])
    order = sorted((x for x in those("views") if x[0]["model"] != tables.REFERENCE), key=lambda x: tables.VIEWS.index(x[0]["model"]))
    table("tabS_S30c.tex", "llccccc", "Method & Seed & " + heads("Difference", 95), [
        compared(e, [e["model"][0].upper() + e["model"][1:], e["seed"]], MINUS, 95, one, two) for e, one, two in order])
    inner = GRID[1:-1]  # Delta(0) is zero, and Delta(1) is D in panel a
    rows = []
    for e, one, two in those("partial"):
        cells = ["withheld"] * len(inner)
        if e["status"] != tables.WITHHELD:
            cells = [f"{tables.n(one[f'Delta({p:g})'])} / {tables.n(two[f'Delta({p:g})'])}" for p in inner]
        rows.append([tables.SHORT[e["model"]], e["training"], str(e["seed"]) + ("" if e["usable"] else tables.DAGGER), *cells])
    table("tabS_S30d.tex", "lll" + "c" * len(inner), "Model & Training & Seed & " + " & ".join(
        f"$\\Delta({p:g})$, all / without" for p in inner), rows)


def put_csv(name, rows):
    text = io.StringIO(newline="")
    csv.writer(text, lineterminator="\n").writerows(rows)
    FILES[name] = text.getvalue()


def main(out):
    out = Path(out)
    need(out.parent.is_dir() and not out.exists(), "the output folder exists, or the folder above it does not")
    need(not any(path.exists() for path in HOLDS), "another job holds this computer")
    run = tables.Run("NEW", JOB, True)
    need(tables.READ["NEW/queue_status.json"] == STATUS, "the corrected job does not have its accepted status file")
    tables.read_all([run], run, False)

    affected = affected_images()
    names, who = test_set(run)
    kept = [i for i, name in enumerate(names) if name not in affected]
    need(len(kept) == len(names) - 3 and all(who[i][2] == 0 for i in range(len(names)) if i not in kept), "not three benign test images")
    who_lesion, kept_lesion = lesions(run, affected)
    samples = {("images", "all"): Sample(who, range(len(who))), ("images", "without"): Sample(who, kept),
               ("lesions", "all"): Sample(who_lesion, range(len(who_lesion))), ("lesions", "without"): Sample(who_lesion, kept_lesion)}
    size = {" ".join(key): sample.size for key, sample in samples.items()}
    need((size["images all"], size["images without"]) == ((378, 201, 147), (375, 200, 147)), "other numbers than in S4, 4.6, point 8")
    report = run.load("results/ccmlo_ids/report.json")[TASK]
    need((size["lesions all"][:2], size["lesions without"][0]) == ((report["n_lesions"], report["n_patients"]), 152)
         and size["lesions without"][2] == size["lesions all"][2], "other lesions than in S4, 4.6, point 4")
    for key, x in size.items():
        print("%s the three images: %d %s, %d patients, %d malignant" % (key.split()[1].replace("all", "with"), x[0], key.split()[0], *x[1:]))

    work = plan(run, names, who, who_lesion)
    draws = samples["images", "all"].draws
    for item in work:
        if item["e"]["analysis"] == "partial":
            x = item["e"]["bootstrap"]
            need((x["draws_sha256"].upper(), x["single_class_skipped"]) == (draws.digest, draws.skipped), "other patient draws than recorded")
    full = [item["calculate"](samples[item["sample"], "all"]) for item in work]
    count, largest = prove(work, full)
    print("on all images: %d recorded values of %d evaluations came out again within 1e-12" % (count, len(work)), flush=True)

    part = [item["calculate"](samples[item["sample"], "without"]) for item in work]
    rows = [row(item["e"], name, one, two, item["want"]) for item, one, two in zip(work, full, part)
            for name in item["want"] if isinstance(name, str)]
    rows += more_rows(work, full, part)
    before, new = patterns(), {id(item["e"]): two for item, two in zip(work, part)}
    tables.ALL[:] = [{**e, "D_CI95": new[id(e)]["D", 95], "D_CI90": new[id(e)]["D", 90]} if ("D", 95) in new.get(id(e), ()) else e
                     for e in tables.ALL]
    after = patterns()
    for key in before:  # the calcification results stay as they are; the rule asks for both tasks
        rows.append([*key, "full pattern, both tasks", *[""] * 6, before[key], *[""] * 6, after[key], "",
                     "no" if before[key] == after[key] else "yes", "reported", ""])
    make_tables(work, full, part)
    put_csv("results_full_and_reduced.csv", [HEAD, *rows])
    put_csv("changed_decisions.csv", [HEAD, *(x for x in rows if x[HEAD.index("category_changed")] == "yes")])

    files = {name: text.encode("ascii") for name, text in FILES.items()}
    record = {"about": "Record of s30_tables_r1.py", "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper(),
              "programs_sha256": PINS, "python": sys.version.split()[0], "numpy": np.__version__, "job_status_sha256": STATUS,
              "cases_patients_malignant": size, "evaluations": len(work), "recorded_values_compared": count, "largest_difference": largest,
              "draws": {" ".join(key): {"sha256": x.draws.digest, "single_class_skipped": x.draws.skipped} for key, x in samples.items()},
              "rows": len(rows), "marks": {f"{t} {s}": why for (t, s), why in tables.MARK.items() if t == TASK}, "files_read": tables.READ,
              "written": {name: hashlib.sha256(content).hexdigest().upper() for name, content in files.items()}}
    out.mkdir()
    for name, content in {**files, "RECORD.json": json.dumps(record, indent=1).encode("ascii")}.items():
        with open(out / name, "xb") as f:
            f.write(content)
        print("%s  %s" % (hashlib.sha256(content).hexdigest().upper(), name))
    print("S30 OK: %d rows, %d files" % (len(rows), len(files) + 1))


if __name__ == "__main__":
    try:
        need(len(sys.argv) == 2, "usage: see the first lines of this file")
        main(sys.argv[1])
    except tables.Stop as e:
        print("STOP: " + str(e))
        sys.exit(2)
    except Exception as e:  # the text of an unexpected error could hold a result or a name, so only its type and its lines are printed
        print("STOP %s: lines %s" % (type(e).__name__, [f.lineno for f in traceback.extract_tb(e.__traceback__)]))
        sys.exit(2)
