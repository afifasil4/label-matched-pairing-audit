"""
Figs. 3 and 4 and Fig. S2 (called Fig. 5 here) from the saved summaries of one set of analyses.

It writes, into the new folder --out
  Fig. 3   fig_d4_light.pdf       fixed-model re-pairing test, 6 opinion-fusion runs
  Fig. 4   fig_forest_light.pdf   re-pairing difference D, one marker per evaluation with BUSI partners
  Fig. S2  fig_partial_light.pdf  partial label matching, one curve per evaluation
  plotted_values.json             every plotted value, the counts, the axis limits, the SHA-256 of every file read and
                                  written, and the software versions
No number is computed here except the checks.

It reads (all below --root, never changed)
  results/d4/<task>_s<seed>_K50/summary.json                        fixed-model re-pairing test
  results/crosspair/<model>_<task>_s<seed>_<rule>_K50/summary.json  cross-evaluation
  results/partial_matching/summary_all.json and results/partial_matching/<run>/summary.json

Terms: A_L is the AUROC with label-matched partners, A_R the mean AUROC over the K = 50 label-independent re-pairings, D = A_L - A_R,
A_M the AUROC of the standalone mammography model. The rule "aligned" is label-matched training, "random" label-independent training.
The bank is the set of ultrasound test images from which partners come.

It stops, and writes nothing, if
  - a file of the expected list is missing, or partial matching holds a run that is not on the list;
  - a summary belongs to another model, task, seed, rule, bank or number of re-pairings;
  - the number of malignant test images differs from the value given on the command line. This keeps results on the
    original labels (123 and 146) apart from results on the corrected labels (129 and 147);
  - D is not A_L - A_R, or the ends of a partial-matching curve are not A_R and A_L of the same evaluation;
  - a cross-evaluation is marked as not valid for interpretation, or carries no such mark (see --allow-missing-validity);
  - a fixed-model test failed the provenance check of A_L;
  - the output folder exists.
Limit: evaluations without a partial-matching curve have no check of their malignant count. plotted_values.json lists them;
the list is empty when both seed lists are equal.

Usage, corrected analyses (--root is the folder that contains results/):
  python make_final_figures.py --root . --out results/final_figures \
      --malignant-calc 129 --malignant-mass 147 \
      --mnv3-seeds-forest 2026 2027 2028 --mnv3-seeds-partial 2026 2027 2028
"""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

K = 50
TOL = 1e-12
BANK = "busi_grouped"
TASKS = ("cbis_calcs", "cbis_masses")
TASK_NAMES = {"cbis_calcs": "Calc.", "cbis_masses": "Mass"}
N_IMAGES = {"cbis_calcs": 326, "cbis_masses": 378}
SEEDS = (2026, 2027, 2028)
GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
GRAY, LIGHT, BAND = "#777777", "#999999", "#e4e4e4"

# Fig. 4: row label, model name in the result folder, training rule. "d4" is the fixed-model re-pairing test (opinion fusion).
ROWS = (
    ("Opinion fusion, matched", "d4", "aligned"),
    ("Concatenation, matched", "concat", "aligned"),
    ("Trusted multi-view, matched", "trusted_mv", "aligned"),
    ("Late averaging", "late_fusion", "aligned"),
    ("MobileNetV3, matched", "mnv3_concat_ce", "aligned"),
    ("Concatenation, independent", "concat", "random"),
    ("Trusted multi-view, independent", "trusted_mv", "random"),
    ("MobileNetV3, independent", "mnv3_concat_ce", "random"),
)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "pdf.fonttype": 42,
})


def require(condition, message):
    if not condition:
        raise SystemExit(f"stopped: {message}")


def sha256(data):
    return hashlib.sha256(data).hexdigest().upper()


class Inputs:
    """Read-only access to the result folder. The SHA-256 of every file that is read is kept."""

    def __init__(self, root):
        self.root = root
        self.sha256 = {}

    def load(self, rel):
        path = self.root / rel
        require(path.is_file(), f"missing input {rel}")
        raw = path.read_bytes()
        self.sha256[rel] = sha256(raw)
        return json.loads(raw.decode("utf-8"))


def run_name(model, task, seed, rule):
    """Name of an evaluation in results/partial_matching/."""
    return f"d4_{task}_s{seed}" if model == "d4" else f"{model}_{task}_s{seed}_{rule}_K{K}"


def check_values(rel, r):
    for key in ("A_L", "A_R", "A_M"):
        require(math.isfinite(r[key]) and 0.0 <= r[key] <= 1.0, f"{rel}: {key} = {r[key]}")
    require(abs(r["D"] - (r["A_L"] - r["A_R"])) <= TOL, f"{rel}: D is not A_L - A_R")


def load_d4(inputs, malignant):
    runs = []
    for task in TASKS:
        for seed in SEEDS:
            rel = f"results/d4/{task}_s{seed}_K{K}/summary.json"
            r = inputs.load(rel)
            require(r["experiment"] == f"{task}+{BANK}" and r["seed"] == seed and r["K"] == K, f"{rel}: other identity")
            require(r["n_images"] == N_IMAGES[task], f"{rel}: {r['n_images']} test images")
            require(r["n_malignant"] == malignant[task],
                    f"{rel}: {r['n_malignant']} malignant test images, {malignant[task]} expected")
            check_values(rel, r)
            require(len(r["A_R_per_k"]) == K and abs(math.fsum(r["A_R_per_k"]) / K - r["A_R"]) <= 1e-9,
                    f"{rel}: A_R is not the mean of its {K} re-pairings")
            require(r["checks"]["A_L_reproduces_training_report"] is True, f"{rel}: provenance check of A_L failed")
            runs.append((task, seed, r))
    return runs


def load_crosspair(inputs, model, rule, seeds, allow_missing_validity, missing_validity):
    runs = []
    for task in TASKS:
        for seed in seeds:
            rel = f"results/crosspair/{model}_{task}_s{seed}_{rule}_K{K}/summary.json"
            r = inputs.load(rel)
            identity = (r["model"], r["mammo"], r.get("us", BANK), int(r["seed"]), r["train_rule"], int(r["K"]))
            require(identity == (model, task, BANK, seed, rule, K), f"{rel}: other identity {identity}")
            require(r["n_images"] == N_IMAGES[task], f"{rel}: {r['n_images']} test images")
            check_values(rel, r)
            valid = r.get("valid_for_interpretation")
            if valid is None:
                require(allow_missing_validity, f"{rel}: no mark on validity for interpretation")
                missing_validity.append(rel)
            else:
                require(valid is True, f"{rel}: marked as not valid for interpretation")
            runs.append((task, seed, r))
    return runs


def load_partial(inputs, primary, malignant, mnv3_seeds):
    """Curves of the expected evaluations only. primary: {run name: (A_L, A_R)}."""
    expected = {}
    for _, model, rule in ROWS:
        for task in TASKS:
            for seed in (mnv3_seeds if model == "mnv3_concat_ce" else SEEDS):
                expected[run_name(model, task, seed, rule)] = (task, rule)
    found = set(inputs.load("results/partial_matching/summary_all.json")["runs"])
    require(found == set(expected), "partial matching: missing " + str(sorted(set(expected) - found))
            + ", not expected " + str(sorted(found - set(expected))))
    curves = []
    for name, (task, rule) in expected.items():
        rel = f"results/partial_matching/{name}/summary.json"
        r = inputs.load(rel)
        require(r["run"] == name and r["task"] == task and r["K"] == K, f"{rel}: other identity")
        require(r["n_images"] == N_IMAGES[task] and round(r["pi_M"] * r["n_images"]) == malignant[task],
                f"{rel}: {round(r['pi_M'] * r['n_images'])} malignant test images, {malignant[task]} expected")
        p = [row["p"] for row in r["curve"]]
        a = [row["A"] for row in r["curve"]]
        require(p == GRID, f"{rel}: other grid {p}")
        require(all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in a), f"{rel}: value outside 0 to 1")
        a_l, a_r = primary[name]
        require(abs(a[0] - a_r) <= TOL and abs(a[-1] - a_l) <= TOL, f"{rel}: ends of the curve are not A_R and A_L")
        curves.append((name, rule, a))
    return curves


def axis_limits(values, low, high, step=0.05, pad=0.005, top=None):
    """The given limits, widened in steps only if a value would be cut off."""
    while min(values) - pad < low:
        low = round(low - step, 10)
    while max(values) + pad > high and (top is None or high < top):
        high = round(high + step, 10)
    return low, high


def hide_spines(ax, sides):
    for side in sides:
        ax.spines[side].set_visible(False)


def save(fig, path):
    # No creation date in the file: the same input and versions should then give the same bytes.
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def fig_d4(runs, path):
    values = [v for _, _, r in runs for v in r["A_R_per_k"] + [r["A_L"], r["A_M"]]]
    limits = axis_limits(values, 0.40, 1.0, top=1.0)
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    for i, (_, _, r) in enumerate(runs):
        y = len(runs) - 1 - i
        ax.scatter(r["A_R_per_k"], [y + ((k % 7) - 3) * 0.05 for k in range(K)], s=4, color=LIGHT, lw=0, zorder=2)
        ax.plot([r["A_R"]] * 2, [y - 0.3, y + 0.3], color="black", lw=1.2, zorder=3)
        ax.plot(r["A_M"], y, marker="D", ms=3.6, mfc="white", mec="black", mew=0.7, lw=0, zorder=4)
        ax.plot(r["A_L"], y, marker="o", ms=4.2, color="black", lw=0, zorder=4)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([f"{TASK_NAMES[t]} {s}" for t, s, _ in runs][::-1])
    ax.set_xlim(*limits)
    ax.set_xlabel("AUROC")
    hide_spines(ax, ("top", "right", "left"))
    ax.legend(handles=[
        Line2D([], [], marker="o", color="black", lw=0, ms=4.2, label="$A_L$, label-matched"),
        Line2D([], [], color="black", lw=1.2, label="$A_R$, mean of re-pairings"),
        Line2D([], [], marker="o", color=LIGHT, lw=0, ms=2.4, label=f"{K} re-pairings"),
        Line2D([], [], marker="D", mfc="white", mec="black", mew=0.7, lw=0, ms=3.6, label="$A_M$, standalone"),
    ], loc="upper center", bbox_to_anchor=(0.46, 1.2), ncol=2, frameon=False, fontsize=7.5, handlelength=1.3,
        columnspacing=1.0, labelspacing=0.25)
    fig.subplots_adjust(left=0.17, right=0.965, top=0.85, bottom=0.17)
    save(fig, path)
    return limits


def fig_forest(rows, path):
    limits = axis_limits([r["D"] for _, runs in rows for _, _, r in runs], -0.04, 0.5)
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    ax.axvspan(-0.02, 0.02, color=BAND, lw=0, zorder=0)
    for i, (_, runs) in enumerate(rows):
        y = len(rows) - 1 - i
        for task, _, r in runs:
            if task == "cbis_calcs":
                ax.plot(r["D"], y + 0.12, marker="o", ms=3.4, mfc="white", mec="black", mew=0.6, lw=0, zorder=3)
            else:
                ax.plot(r["D"], y - 0.12, marker="s", ms=3.0, color="black", lw=0, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in rows][::-1])
    ax.set_xlim(*limits)
    ax.set_xlabel("Re-pairing difference, $D=A_L-A_R$")
    hide_spines(ax, ("top", "right", "left"))
    ax.legend(handles=[
        Line2D([], [], marker="o", mfc="white", mec="black", mew=0.6, lw=0, ms=3.4, label="Calcifications"),
        Line2D([], [], marker="s", color="black", lw=0, ms=3.0, label="Masses"),
        Rectangle((0, 0), 1, 1, color=BAND, label=r"$\pm$0.02 margin"),
    ], loc="upper center", bbox_to_anchor=(0.32, 1.13), ncol=3, frameon=False, fontsize=7.5, handlelength=1.1,
        columnspacing=1.0)
    fig.subplots_adjust(left=0.47, right=0.965, top=0.92, bottom=0.17)
    save(fig, path)
    return limits


def fig_partial(curves, path):
    limits = axis_limits([v for _, _, a in curves for v in a], 0.45, 1.0, top=1.0)
    n_matched = sum(rule == "aligned" for _, rule, _ in curves)
    n_independent = len(curves) - n_matched
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for _, rule, a in sorted(curves, key=lambda c: c[1] == "aligned"):
        if rule == "random":
            ax.plot(GRID, a, color=GRAY, lw=0.6, ls="--", zorder=2)
        else:
            ax.plot(GRID, a, color="black", lw=0.55, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(*limits)
    ax.set_xticks(GRID)
    ax.set_xticklabels(["0", "0.1", "0.25", "0.5", "0.75", "0.9", "1"])
    ax.set_xlabel("$p$, probability of the label-matched rule per test case")
    ax.set_ylabel("AUROC, $A(p)$")
    ax.tick_params(axis="y", length=2.5)
    hide_spines(ax, ("top", "right"))
    ax.legend(handles=[
        Line2D([], [], color="black", lw=0.8, label=f"Label-matched training or late averaging ({n_matched})"),
        Line2D([], [], color=GRAY, lw=0.8, ls="--", label=f"Label-independent training ({n_independent})"),
    ], loc="lower right", frameon=False, fontsize=7.5, handlelength=2.0, borderaxespad=0.1)
    fig.subplots_adjust(left=0.13, right=0.965, top=0.98, bottom=0.17)
    save(fig, path)
    return limits


def main():
    ap = argparse.ArgumentParser(description="Draw Figs. 3, 4 and S2 from saved summaries.")
    ap.add_argument("--root", type=Path, required=True, help="folder that contains results/")
    ap.add_argument("--out", type=Path, required=True, help="new folder for the figures; it must not exist")
    ap.add_argument("--malignant-calc", type=int, required=True, help="malignant calcification test images")
    ap.add_argument("--malignant-mass", type=int, required=True, help="malignant mass test images")
    ap.add_argument("--mnv3-seeds-forest", type=int, nargs="+", choices=SEEDS, required=True)
    ap.add_argument("--mnv3-seeds-partial", type=int, nargs="+", choices=SEEDS, required=True)
    ap.add_argument("--allow-missing-validity", action="store_true",
                    help="historical summaries only: accept summaries that do not record validity for interpretation")
    args = ap.parse_args()
    seeds_forest = sorted(set(args.mnv3_seeds_forest))
    seeds_partial = sorted(set(args.mnv3_seeds_partial))
    require(set(seeds_partial) <= set(seeds_forest), "partial matching uses a MobileNetV3 seed that Fig. 4 does not show")
    require(not args.out.exists(), "the output folder exists")
    malignant = {"cbis_calcs": args.malignant_calc, "cbis_masses": args.malignant_mass}

    inputs, missing_validity = Inputs(args.root), []
    d4 = load_d4(inputs, malignant)
    rows, primary = [], {}
    for label, model, rule in ROWS:
        seeds = seeds_forest if model == "mnv3_concat_ce" else SEEDS
        runs = d4 if model == "d4" else load_crosspair(inputs, model, rule, seeds, args.allow_missing_validity,
                                                      missing_validity)
        rows.append((label, runs))
        for task, seed, r in runs:
            primary[run_name(model, task, seed, rule)] = (r["A_L"], r["A_R"])
    curves = load_partial(inputs, primary, malignant, seeds_partial)
    require(len(primary) == 36 + 4 * len(seeds_forest), f"{len(primary)} evaluations")
    require(len(curves) == 36 + 4 * len(seeds_partial), f"{len(curves)} curves")

    # Every check on the inputs has passed. Only now is something written.
    args.out.mkdir(parents=True, exist_ok=False)
    limits = {
        "fig_d4_light.pdf": fig_d4(d4, args.out / "fig_d4_light.pdf"),
        "fig_forest_light.pdf": fig_forest(rows, args.out / "fig_forest_light.pdf"),
        "fig_partial_light.pdf": fig_partial(curves, args.out / "fig_partial_light.pdf"),
    }
    font = font_manager.findfont(font_manager.FontProperties(family="serif"))
    record = {
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "arguments": {"malignant": malignant, "mnv3_seeds_forest": seeds_forest, "mnv3_seeds_partial": seeds_partial},
        "summaries_without_validity_mark": missing_validity,
        # A cross-evaluation summary does not store the number of malignant images. Its labels are checked through its
        # partial-matching curve (same A_L and A_R, and the malignant count). Without a curve there is no such check.
        "evaluations_without_label_count_check": sorted(set(primary) - {name for name, _, _ in curves}),
        "software": {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
                     "font_file": Path(font).name},
        "counts": {
            "markers": len(primary), "markers_per_row": {label: len(runs) for label, runs in rows},
            "curves_matched_or_late_averaging": sum(rule == "aligned" for _, rule, _ in curves),
            "curves_independent": sum(rule == "random" for _, rule, _ in curves),
        },
        "axis_limits": limits,
        "fig_3": [{"task": t, "seed": s, **{k: r[k] for k in ("A_L", "A_R", "A_M", "A_R_per_k")}} for t, s, r in d4],
        "fig_4": {label: [{"task": t, "seed": s, "D": r["D"]} for t, s, r in runs] for label, runs in rows},
        "fig_5": {"p": GRID, "A": {name: a for name, _, a in curves}},
        "inputs_sha256": inputs.sha256,
        "outputs_sha256": {name: sha256((args.out / name).read_bytes()) for name in limits},
    }
    (args.out / "plotted_values.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"counts": record["counts"], "axis_limits": limits, "outputs_sha256": record["outputs_sha256"]},
                     indent=1))


if __name__ == "__main__":
    main()
