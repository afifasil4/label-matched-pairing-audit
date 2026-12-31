"""
Generate the result tables of the submitted version and the numbers quoted in its text from the saved summaries.
Reads only result files, split files and audit reports (no models, no images).

Outputs (Paper1/generated/):
  numbers.tex            \newcommand macros for the numbers quoted in the text
  tab_d4.tex             fixed-model re-pairing test (D4; 6 runs)
  tab_leakage.tex        partner-only control (6 runs)
  tab_crosseval.tex      cross-evaluation summary by model, training rule and task (34 runs)
  tab_ccmlo.tex          paired CC and MLO views, main methods (seed means, differences from late averaging)
  tabS_crosseval.tex     per-run cross-evaluation table (supplement S1)
  tabS_ccmlo.tex         every CC/MLO method incl. ablations, per seed (supplement S2)
  claim_sources.csv      per macro: value, JSON field, filter, number of files, extremizing file and raw value
  source_files_sha256.csv  SHA-256 of every result file read

Also tab_busbra.tex (BUS-BRA replication, O3), tabS_o2a.tex and tabS_o2b.tex (partial label matching, O2), tabS_o1.tex
(binormal illustration, O1) and tabS_sens.tex (mask scale). The checks expect exactly the runs of the submitted version.

Usage (from breast_fusion/):  python scripts/make_paper1_tables.py
"""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Paper1" / "generated"
TASKS = {"cbis_calcs": "Calcifications", "cbis_masses": "Masses"}
ABBR = {"cbis_calcs": "Calc.", "cbis_masses": "Mass"}
SEEDS = (2026, 2027, 2028)
MODELS = {"concat": "Concatenation", "trusted_mv": "Trusted multi-view", "late_fusion": "Late averaging",
          "mnv3_concat_ce": "MobileNetV3 concatenation"}
SHORT = {"concat": "Concat", "trusted_mv": "TMV", "late_fusion": "Late avg.", "mnv3_concat_ce": "MNv3"}

files_read = {}


def load(p):
    p = Path(p)
    files_read[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())


def n(x, d=3):
    """Number for LaTeX: fixed decimals, true minus sign; a value that rounds to zero is printed unsigned."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$") if s.startswith("-") else s


def up(x, d):
    """Round UP to d decimals: for maxima used in "at most / up to / did not exceed / within" statements, so a
    rounded bound is never smaller than the true value."""
    return n(math.ceil(x * 10 ** d - 1e-9) / 10 ** d, d)


def down(x, d):
    """Round DOWN to d decimals: for minima used in "at least" statements."""
    return n(math.floor(x * 10 ** d + 1e-9) / 10 ** d, d)


def se(x):
    return "$<$0.0001" if x < 0.00005 else n(x, 4)


def rng(vals, d=3, sep=" to "):
    lo, hi = n(min(vals), d), n(max(vals), d)
    return lo if lo == hi else f"{lo}{sep}{hi}"


def trng(vals, d=3):
    """Range for table cells: en dash (or ' to ' when the upper end is negative, to avoid a dash before a minus)."""
    return rng(vals, d, " to " if max(vals) < 0 or min(vals) < 0 else "--")


def ci(c, d=3):
    return f"[{n(c[0], d)}, {n(c[1], d)}]"


macros, sources = {}, {}


def _raw(v):
    if isinstance(v, float) or getattr(getattr(v, "dtype", None), "kind", "") == "f":
        return repr(float(v))  # plain number, never "np.float64(...)"
    return repr(v)


def macro(name, value, field, filt, items):
    """items: list of (source file, raw value). Records the extremizing files for traceability."""
    assert name.isalpha() and name not in macros, name
    macros[name] = value
    items = [(str(src).replace("\\", "/"), v) for src, v in items]  # one spelling per file
    lo = min(items, key=lambda kv: kv[1])
    hi = max(items, key=lambda kv: kv[1])
    # n_files counts distinct source files; n_values counts the values read (several per file when a value is
    # taken per p or per condition; such sources carry a "#..." suffix naming the element).
    sources[name] = {"value": value, "field": field, "filter": filt,
                     "n_files": len({src.split("#")[0] for src, _ in items}), "n_values": len(items),
                     "min_file": lo[0], "min_raw": _raw(lo[1]), "max_file": hi[0], "max_raw": _raw(hi[1])}


def range_macro(name, rows, getter, field, filt, d=3):
    items = [(f, getter(r)) for f, r in rows]
    macro(name, rng([v for _, v in items], d), field, filt, items)


def count_macro(name, rows, pred, field, filt):
    items = [(str(f).replace("\\", "/"), int(bool(pred(r)))) for f, r in rows]
    macro(name, str(sum(v for _, v in items)), field, filt, items)
    met = [f for f, v in items if v]
    sources[name].update({"min_file": "", "min_raw": "", "max_file": "; ".join(met) if met else "(none)",
                          "max_raw": f"{len(met)} of {len(items)} meet the condition"})


def count_value_macro(name, value, field, filt, files):
    """A count that is not a per-file value (e.g. number of runs): records the contributing files."""
    files = [str(f).replace("\\", "/") for f in files]
    macro(name, value, field, filt, [(f, 1) for f in files])
    sources[name].update({"min_file": "", "min_raw": "", "max_file": "; ".join(files) if len(files) <= 3 else
                          f"{len(files)} files (see filter)", "max_raw": value})


def sci(x):
    """Small positive number as LaTeX a x 10^b with one significant digit."""
    m, e = f"{x:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def o2_label(name):
    """Readable row label for the directory name of a partial-matching run (O2)."""
    if name.startswith("d4_"):
        t, s = name[3:].rsplit("_s", 1)
        return f"Opinion fusion & {ABBR[t]} & {s} & matched"
    model = next(m for m in MODELS if name.startswith(m + "_"))
    rest = name[len(model) + 1:]
    t = "cbis_calcs" if rest.startswith("cbis_calcs") else "cbis_masses"
    s, rule = rest[len(t) + 2:].split("_")[:2]
    rule_lab = "--" if model == "late_fusion" else ("matched" if rule == "aligned" else "random")
    return f"{SHORT[model]} & {ABBR[t]} & {s} & {rule_lab}"


def o2_section(pm):
    """Macros and Supplementary Table S3 for the partial label-matching analysis (O2)."""
    bc = load(pm / "batch_check.json")
    assert bc["all_pass"], "O2 batch check did not pass; saved-score results must not be reported"
    allj = load(pm / "summary_all.json")
    runs = [(str((pm / name / "summary.json").relative_to(ROOT)), load(pm / name / "summary.json"))
            for name in sorted(allj["runs"])]
    assert len(runs) == 40, len(runs)
    ctrl = [(f, r) for f, r in runs if "random training" in r["group"]]
    infl = [(f, r) for f, r in runs if "random training" not in r["group"]]
    assert len(ctrl) == 14 and len(infl) == 26, (len(ctrl), len(infl))

    def at(r, p, key="Delta"):
        return next(row[key] for row in r["curve"] if abs(row["p"] - p) < 1e-12)

    fi = "26 runs with label-matched training or late averaging (D4 6, Swin 12, late 6, MNv3 2)"
    fc = "14 runs with label-independent training (Swin 12, MNv3 2)"
    for p, nm in ((0.1, "Ten"), (0.25, "Quarter"), (0.5, "Half")):
        range_macro(f"OTwoDelta{nm}range", infl, lambda r, p=p: at(r, p), f"curve[p={p}].Delta", fi)
    range_macro("OTwoHalfShareRange", infl, lambda r: at(r, 0.5) / at(r, 1.0), "Delta(0.5)/Delta(1)", fi, 2)
    count_macro("OTwoNtenAbove", infl, lambda r: at(r, 0.1) > 0.02, "curve[p=0.1].Delta > 0.02 (point estimate)", fi)
    count_macro("OTwoNtenCIpos", infl, lambda r: at(r, 0.1, "Delta_CI95")[0] > 0,
                "curve[p=0.1].Delta_CI95[0] > 0 (pointwise)", fi)
    macro("OTwoNinfl", str(len(infl)), "count", fi, [(f, 1) for f, _ in infl])
    macro("OTwoNctrl", str(len(ctrl)), "count", fc, [(f, 1) for f, _ in ctrl])
    count_macro("OTwoNmono", infl, lambda r: all(b["Delta"] > a["Delta"] for a, b in zip(r["curve"], r["curve"][1:])),
                "Delta strictly increasing over the grid (point estimates)", fi)
    count_macro("OTwoNrecross", infl, lambda r: bool(r["descriptive_marker"]
                                                     and r["descriptive_marker"]["later_recrossings_at_p"]),
                "descriptive marker has a later re-crossing", fi)
    # Per-p values carry "#p=..." so the extremizing run AND p are traceable; bounds are rounded outward.
    items = [(f"{f}#p={row['p']}", abs(row["Delta"])) for f, r in ctrl for row in r["curve"]]
    macro("OTwoRandMaxAbs", up(max(v for _, v in items), 4), "max |curve[*].Delta|, rounded up", fc, items)
    lo = [(f"{f}#p={row['p']}", row["Delta_CI95"][0]) for f, r in ctrl for row in r["curve"]]
    hi = [(f"{f}#p={row['p']}", row["Delta_CI95"][1]) for f, r in ctrl for row in r["curve"]]
    macro("OTwoRandCIenv", f"[{down(min(v for _, v in lo), 4)}, {up(max(v for _, v in hi), 4)}]",
          "envelope of pointwise Delta_CI95 over p, rounded outward", fc, lo + hi)
    mc = [(f"{f}#p={row['p']}", row["MCSE_Delta"]) for f, r in runs for row in r["curve"]]
    macro("OTwoMCSEmax", up(max(v for _, v in mc), 4), "max curve[*].MCSE_Delta, rounded up", "all 40 runs", mc)
    for t in TASKS:
        f0, r0 = next((f, r) for f, r in runs if r["task"] == t)
        key = "Calc" if t == "cbis_calcs" else "Mass"
        frm = " (= p + (1-p)[pi_M pi_U + (1-pi_M)(1-pi_U)]; same for every run of the task)"
        macro(f"OTwoAgreeZero{key}", n(at(r0, 0.0, "agreement_expected"), 3), "curve[p=0].agreement_expected" + frm, t,
              [(f"{f0}#p=0.0", at(r0, 0.0, "agreement_expected"))])
        macro(f"OTwoAgreeTen{key}", n(at(r0, 0.1, "agreement_expected"), 3), "curve[p=0.1].agreement_expected" + frm, t,
              [(f"{f0}#p=0.1", at(r0, 0.1, "agreement_expected"))])
    bcf = "results/partial_matching/batch_check.json"
    vals = [(f"{bcf}#{k}", v["max_abs_change"]) for k, v in bc["runs"].items()]
    macro("OTwoBatchMax", sci(max(v for _, v in vals)), "runs.*.max_abs_change (bound: all below this value)",
          "10 checked runs", vals)
    assert max(v for _, v in vals) < float(sci(max(v for _, v in vals)).strip("$").replace("\\times10^{", "e").rstrip("}"))
    vals = [(f"{bcf}#{k}", v["bs1_diagnostic_max_abs_vs_saved"]) for k, v in bc["runs"].items()]
    macro("OTwoBatchOneMax", up(max(v for _, v in vals), 4), "runs.*.bs1_diagnostic_max_abs_vs_saved, rounded up",
          "10 checked runs", vals)
    macro("OTwoBatchNruns", str(len(bc["runs"])), "count", "10 checked runs", [(bcf, 1)])

    # Supplementary Table S3 in two parts (S3a: p = 0.1, 0.25, 0.5; S3b: p = 0.75, 0.9, 1 and the largest MCSE),
    # so that every interval fits at a readable size.
    ordered = sorted(runs, key=lambda fr: (o2_label(Path(fr[0]).parent.name).split(" & ")[0],
                                           o2_label(Path(fr[0]).parent.name).split(" & ")[3],
                                           Path(fr[0]).parent.name))
    for part, ps, tail in (("a", (0.1, 0.25, 0.5), False), ("b", (0.75, 0.9), True)):
        rows, prev = [], None
        for f, r in ordered:
            lab = o2_label(Path(f).parent.name)
            if prev is not None and lab.split(" & ")[0] != prev:
                rows.append("\\addlinespace")
            prev = lab.split(" & ")[0]
            cells = [f"{n(at(r, p))} {ci(at(r, p, 'Delta_CI95'))}" for p in ps]
            if tail:
                cells += [n(at(r, 1.0)), se(max(row["MCSE_Delta"] for row in r["curve"]))]
            rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        head = " & ".join(f"$\\Delta({p:g})$ [95\\% CI]" for p in ps)
        if tail:
            head += " & $\\Delta(1)=D$ & max MC SE$_\\Delta$"
        cols = "llll" + "c" * (len(ps) + (2 if tail else 0))
        (OUT / f"tabS_o2{part}.tex").write_text(
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
            f"Model & Task & Seed & Training & {head} \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def o1_section(lc, lf):
    """Binormal illustration for the supplement (O1; chosen after the results were known): for late
    averaging under label-matched pairing, compare the observed A_L with what a binormal model with equal weights
    predicts from the two component AUROCs, A_M (mammography model, own images) and A_U (ultrasound model on the
    partner, label-matched). Equal-weight form Phi((z_M + z_U)/sqrt 2); optimal-weight form Phi(sqrt(z_M^2 + z_U^2)).
    Not a prediction, not a bound (AUROCs do not determine score scales or calibration)."""
    from scipy.stats import norm
    rows, items = [], []
    for t in TASKS:
        for s in SEEDS:
            f = f"results/crosspair/late_fusion_{t}_s{s}_aligned_K50/summary.json"
            x = load(ROOT / f)
            a_m, a_u, a_l = x["A_M"], lc[f"{t}_s{s}"]["us_model_on_partner_L"], x["A_L"]
            zm, zu = norm.ppf(a_m), norm.ppf(a_u)
            eq, opt = norm.cdf((zm + zu) / math.sqrt(2)), norm.cdf(math.sqrt(zm ** 2 + zu ** 2))
            rows.append(f"{TASKS[t]} & {s} & {n(a_m)} & {n(a_u)} & {n(eq)} & {n(opt)} & {n(a_l)} \\\\")
            items.append((f"{f} + {lf}#{t}_s{s}", eq - a_l))
    (OUT / "tabS_o1.tex").write_text(
        "\\begin{tabular}{llccccc}\n\\toprule\n"
        "Task & Seed & $A_M$ & $A_U$ & Equal-weight binormal & Optimal binormal & Observed $A_L$ \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    macro("OOneMaxAbsDiff", up(max(abs(v) for _, v in items), 3),
          "max |equal-weight binormal - observed late A_L|, rounded up", "6 late-averaging runs", items)


def methods_section():
    """Dataset counts and data-audit numbers quoted in the Methods, from the split files and audit reports."""
    import math
    import re

    import pandas as pd

    def k(x):
        return f"{x:,}"

    def track(path):
        p = ROOT / path
        files_read[Path(path).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        return p

    for t, key in (("cbis_calcs", "Calc"), ("cbis_masses", "Mass")):
        f = f"data/splits/{t}_splits.csv"
        d = pd.read_csv(track(f))
        parts = {s: d[d["final_split"] == s] for s in ("train", "val", "test")}
        pats = {s: set(x["patient_id"]) for s, x in parts.items()}
        assert not (pats["train"] & pats["val"] or pats["train"] & pats["test"] or pats["val"] & pats["test"]), t
        for s, x in parts.items():
            S = s.capitalize()
            macro(f"Meth{key}{S}Img", k(len(x)), "rows", f"{f} [final_split={s}]", [(f, len(x))])
            macro(f"Meth{key}{S}Pat", k(x["patient_id"].nunique()), "unique patient_id", f"{f} [final_split={s}]",
                  [(f, x["patient_id"].nunique())])
        macro(f"Meth{key}TestMal", k(int(parts["test"]["label"].sum())), "sum label", f"{f} [final_split=test]",
              [(f, int(parts["test"]["label"].sum()))])
    f = "data/splits/busi_splits.csv"
    b = pd.read_csv(track(f))
    macro("MethBusiBenign", k(int((b["label"] == 0).sum())), "label == 0", f, [(f, int((b["label"] == 0).sum()))])
    macro("MethBusiMalignant", k(int((b["label"] == 1).sum())), "label == 1", f, [(f, int((b["label"] == 1).sum()))])
    macro("MethBusiTotal", k(len(b)), "rows", f, [(f, len(b))])
    f = "results/busi_duplicate_audit/summary.json"
    a = load(ROOT / f)
    macro("MethDupListedMedian", n(a["listed_pair_corr"]["median"], 2), "listed_pair_corr.median", f,
          [(f, a["listed_pair_corr"]["median"])])
    macro("MethDupRandomMedian", n(a["random_pair_corr"]["median"], 2), "random_pair_corr.median", f,
          [(f, a["random_pair_corr"]["median"])])
    macro("MethDupRandomMax", up(a["random_pair_corr"]["max"], 3), "random_pair_corr.max, rounded up", f,
          [(f, a["random_pair_corr"]["max"])])
    macro("MethOldTestCopies", str(a["union"]["test_images_with_copy_in_train_or_val"]),
          "union.test_images_with_copy_in_train_or_val", f, [(f, a["union"]["test_images_with_copy_in_train_or_val"])])
    macro("MethOldTestN", str(a["split_counts"]["test"]), "split_counts.test", f, [(f, a["split_counts"]["test"])])
    f = "data/splits/busi_grouped_splits.csv"
    g = pd.read_csv(track(f))
    for s, S in (("train", "Train"), ("val", "Val"), ("test", "Test"), ("excluded", "Excluded")):
        macro(f"MethGrp{S}", k(int((g["split"] == s).sum())), f"split == {s}", f, [(f, int((g["split"] == s).sum()))])
    te = g[g["split"] == "test"]
    macro("MethGrpTestBenign", str(int((te["label"] == 0).sum())), "test & label == 0", f, [(f, int((te["label"] == 0).sum()))])
    macro("MethGrpTestMal", str(int((te["label"] == 1).sum())), "test & label == 1", f, [(f, int((te["label"] == 1).sum()))])
    for t, key in (("cbis_calcs", "Calc"), ("cbis_masses", "Mass")):
        f = f"results/ccmlo_ids/{t}_test_lesions.csv"
        l = pd.read_csv(track(f))
        macro(f"MethCc{key}Les", str(len(l)), "rows", f, [(f, len(l))])
        macro(f"MethCc{key}Pat", str(l["patient_id"].nunique()), "unique patient_id", f, [(f, l["patient_id"].nunique())])
    f = "results/ccmlo_ids/order_report.json"
    o = load(ROOT / f)
    keep = re.compile(r"(ablation_ccmlo_s20\d\d/ablation_(learned_gate|non_evidential|reduced|unidir)"
                      r"|baselines_ccmlo_s20\d\d/(concat|global_xattn|trusted_mv)_|fusion_ccmlo_s20\d\d/cbis_)")
    runs = [r for t in o for r in o[t] if isinstance(r, dict) and "within_class_corr" in r
            and keep.search(r["run"].replace("\\", "/"))]
    assert len(runs) == 48 and all(r["labels_match"] for r in runs), len(runs)
    flt = "48 jointly trained CC/MLO runs (4 ablations, concat, global xattn, trusted MV, gated; 3 seeds x 2 tasks)"
    macro("MethOrderN", str(len(runs)), "count", flt, [(f, 1)])
    range_macro("MethOrderCorrRange", [(f"{f}#{r['run']}", r) for r in runs], lambda r: r["within_class_corr"],
                "within_class_corr", flt, 2)
    pmax = max(r["perm_p"] for r in runs)
    macro("MethOrderPmax", f"{math.ceil(pmax * 1000) / 1000:.3f}", "max perm_p, rounded up", flt,
          [(f"{f}#{r['run']}", r["perm_p"]) for r in runs])
    # Single-view re-scoring of the retained CC/MLO unimodal models.
    f = "results/ccmlo_ids/report.json"
    rep = load(ROOT / f)
    sv = [(t, s, r) for t in TASKS for s, r in rep[t]["single_view_recompute"].items()]
    assert len(sv) == 6 and all(r["labels_match"] for _, _, r in sv)
    assert all(r[f"auroc_{v}_saved_vs_recomputed"][0] == r[f"auroc_{v}_saved_vs_recomputed"][1]
               for _, _, r in sv for v in ("cc", "mlo")), "AUROCs not identical"
    diffs = [(f"{f}#{t}/{s}/{v}", r[f"max_abs_diff_{v}"]) for t, s, r in sv for v in ("cc", "mlo")]
    macro("MethRescoreMax", f"${math.ceil(max(v for _, v in diffs) * 1e6 - 1e-9)}\\times10^{{-6}}$",
          "max single_view_recompute.*.max_abs_diff_cc/mlo, rounded up to a multiple of 1e-6", "6 task/seed combos",
          diffs)


def mask_scale_section():
    """CBIS-DDSM masks with another size than the mammogram (scripts/audit_cbis_mask_scale.py) and the post hoc
    sensitivity analysis that excludes the affected mass test images (scripts/sensitivity_mass_crops.py)."""
    import pandas as pd

    af = "Paper1/generated/cbis_mask_scale_audit.csv"
    files_read[af] = hashlib.sha256((ROOT / af).read_bytes()).hexdigest()
    a = pd.read_csv(ROOT / af)
    m = a[a["task"] == "cbis_masses"]
    assert (m["mask_scale_rows"].round(3) == 0.870).all() and (m["mask_scale_cols"].round(3) == 0.870).all()
    for s, S in (("train", "Train"), ("val", "Val"), ("test", "Test")):
        macro(f"Mask{S}", str(int((m["split"] == s).sum())), f"rows, task cbis_masses, split {s}", af,
              [(af, int((m["split"] == s).sum()))])
    macro("MaskN", str(len(m)), "rows, task cbis_masses", af, [(af, len(m))])
    macro("MaskScale", n(m["mask_scale_rows"].median(), 3), "mask/mammogram size ratio (rows; cols equal to 0.001)",
          af, [(af, float(m["mask_scale_rows"].min())), (af, float(m["mask_scale_rows"].max()))])
    macro("MaskPatients", str(m["patient_id"].nunique()), "unique patient_id, task cbis_masses", af,
          [(af, m["patient_id"].nunique())])
    # Rows are image entries (CC and MLO views counted separately), not lesions.
    # The CSV's lesion_share_in_crop is a box-overlap estimate under assumed proportional alignment, not measured
    # lesion coverage, so no coverage number is reported in the text.
    t = m[m["split"] == "test"]
    assert (t["label"] == 0).all(), "the text says all affected mass test entries are benign"
    macro("MaskTestPatients", str(t["patient_id"].nunique()), "unique patient_id, cbis_masses test rows", af,
          [(af, t["patient_id"].nunique())])
    c = a[a["task"] == "cbis_calcs"]
    macro("MaskCalcN", str(len(c)), "rows, task cbis_calcs", af, [(af, len(c))])
    dev = [(af, 100 * max(abs(r["mask_scale_rows"] - 1), abs(r["mask_scale_cols"] - 1))) for _, r in c.iterrows()]
    macro("MaskCalcDevMax", up(max(v for _, v in dev), 1), "max |mask/mammogram size ratio - 1| (%), calcs, rounded up",
          af, dev)
    # Remaining test sample after the exclusion: malignant images from the split file.
    sp_f = "data/splits/cbis_masses_splits.csv"
    files_read[sp_f] = hashlib.sha256((ROOT / sp_f).read_bytes()).hexdigest()
    sp = pd.read_csv(ROOT / sp_f)
    sp = sp[sp["final_split"] == "test"]
    keep = ~sp["output_path"].map(lambda q: Path(q).name).isin(set(t["file"]))
    assert int((~keep).sum()) == len(t)
    macro("SensNmal", str(int(sp.loc[keep, "label"].sum())), "malignant test images after exclusion", sp_f,
          [(sp_f, int(sp.loc[keep, "label"].sum()))])

    sf = "results/sensitivity_mass_crops/summary.json"
    runs = {k: (sf, r) for k, r in load(ROOT / sf)["runs"].items()}
    bf = "results/sensitivity_mass_crops/summary_busbra.json"  # BUS-BRA mass cells, after the queue finished
    if (ROOT / bf).exists():
        extra = load(ROOT / bf)["runs"]
        assert not set(extra) & set(runs) and all("busbra" in k for k in extra)
        runs.update({k: (bf, r) for k, r in extra.items()})
    src = "; ".join(sorted({f for f, _ in runs.values()}))
    items_d = [(f"{f}#{k}", abs(r["excluded"]["D"] - r["full"]["D"])) for k, (f, r) in runs.items()]
    items_m = [(f"{f}#{k}", abs(r["excluded"]["A_M"] - r["full"]["A_M"])) for k, (f, r) in runs.items()]
    macro("SensN", str(len(runs)), "count of runs", src, [(f, 1) for f, _ in items_d])
    macro("SensMaxDchange", up(max(v for _, v in items_d), 3), "max |D excluded - D full|, rounded up", src, items_d)
    macro("SensMaxAMchange", up(max(v for _, v in items_m), 3), "max |A_M excluded - A_M full|, rounded up", src,
          items_m)
    same = [(f"{f}#{k}", int(r["full"]["material"] == r["excluded"]["material"]
                             and r["full"]["no_material"] == r["excluded"]["no_material"])) for k, (f, r) in runs.items()]
    macro("SensNsame", str(sum(v for _, v in same)), "runs with both verdicts unchanged", src, same)
    excl_n = {r["excluded"]["n_images"] for _, r in runs.values()}
    assert len(excl_n) == 1
    n_img = excl_n.pop()
    macro("SensNimages", str(n_img), "excluded.n_images (identical in every run)", src,
          [(f"{sf}#runs.d4_s2026.excluded.n_images", n_img)])
    excl_p = {r["excluded"]["n_patients"] for _, r in runs.values()}
    assert len(excl_p) == 1
    n_pat = excl_p.pop()
    macro("SensNpatients", str(n_pat), "excluded.n_patients (identical in every run)", src,
          [(f"{sf}#runs.d4_s2026.excluded.n_patients", n_pat)])

    def label(k):
        if k.startswith("d4_"):
            return f"Opinion fusion (nominal mammography-only) & matched & {k[-4:]}"
        model = next(m_ for m_ in ("mnv3_concat_ce", "late_fusion", "trusted_mv", "concat") if k.startswith(m_))
        seed = k.split("_s")[1][:4]
        rule = "--" if model == "late_fusion" else ("matched" if "_aligned_" in k else "random")
        name = MODELS[model] + (", BUS-BRA partners" if "busbra" in k else "")
        return f"{name} & {rule} & {seed}"

    def verdict(r):
        return "M" if r["material"] else ("N" if r["no_material"] else "I")
    rows = []
    for k, (_, r) in runs.items():
        f, e = r["full"], r["excluded"]
        rows.append(f"{label(k)} & {n(f['D'])} {ci(f['D_CI95'])} & {n(e['D'])} {ci(e['D_CI95'])} & "
                    f"{verdict(f)} / {verdict(e)} & {n(f['A_M'])} & {n(e['A_M'])} \\\\")
    (OUT / "tabS_sens.tex").write_text(
        "\\begin{tabular}{lllccccc}\n\\toprule\n"
        "Model & Training & Seed & $D$ [95\\% CI], all & $D$ [95\\% CI], excluded & Classification & $A_M$, all & "
        "$A_M$, excluded \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def busbra_section():
    """BUS-BRA replication, the second ultrasound source (O3; Paper1/BUSBRA_PROTOCOL.md, frozen 2026-10-10).
    Counts for the Methods come from the frozen split file. Results are generated only after the queue has written
    status COMPLETE: the benchmark, the six cross-evaluation cells (exact manifest), the partner-only control, a
    results table, and the replication verdicts computed with the frozen rules (0.02 margin)."""
    import pandas as pd

    f = "data/splits/busbra_splits.csv"
    p = ROOT / f
    files_read[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    d = pd.read_csv(p)
    parts = {s: d[d["split"] == s] for s in ("train", "val", "test")}
    cases = {s: set(x["Case"]) for s, x in parts.items()}
    assert not (cases["train"] & cases["val"] or cases["train"] & cases["test"] or cases["val"] & cases["test"])
    assert (d.groupby("Case")["label"].nunique() == 1).all(), "a BUS-BRA Case with both labels"
    for s, x in parts.items():
        S = s.capitalize()
        mal_cases = int(x.groupby("Case")["label"].first().sum())
        macro(f"BB{S}Img", f"{len(x):,}", "rows (images)", f"{f} [split={s}]", [(f, len(x))])
        macro(f"BB{S}Case", f"{x['Case'].nunique():,}", "unique Case", f"{f} [split={s}]", [(f, x["Case"].nunique())])
        macro(f"BB{S}Mal", f"{int(x['label'].sum()):,}", "sum label (malignant images)", f"{f} [split={s}]",
              [(f, int(x["label"].sum()))])
        macro(f"BB{S}MalCase", f"{mal_cases:,}", "Cases with label 1 (malignant Cases)", f"{f} [split={s}]",
              [(f, mal_cases)])
    macro("BBTotalImg", f"{len(d):,}", "rows", f, [(f, len(d))])
    macro("BBTotalCase", f"{d['Case'].nunique():,}", "unique Case", f, [(f, d["Case"].nunique())])

    st = ROOT / "results/busbra_queue_status.json"
    if not (st.exists() and json.loads(st.read_text()).get("status") == "COMPLETE"):
        print("BUS-BRA results not generated: the queue status is not COMPLETE")
        return False
    load(st)

    cf = "results/busbra_us_competence.json"
    c = load(ROOT / cf)
    assert c["n_images"] == len(parts["test"]) and c["bootstrap"]["replicates"] == 2000
    macro("BBUsAuc", n(c["auroc"]), "auroc", cf, [(cf, c["auroc"])])
    macro("BBUsCI", ci(c["auroc_CI95_case_clustered"]), "auroc_CI95_case_clustered", cf,
          [(cf, c["auroc_CI95_case_clustered"][0]), (cf, c["auroc_CI95_case_clustered"][1])])
    macro("BBUsBench", "met" if c["benchmark_met"] else "not met", "benchmark_met (0.80, reported only)", cf,
          [(cf, int(c["benchmark_met"]))])

    cells = {}
    for t in TASKS:
        for m, ru in (("concat", "aligned"), ("concat", "random"), ("late_fusion", "aligned")):
            fx = f"results/crosspair/{m}_{t}_s2026_{ru}_busbra_K50/summary.json"
            r = load(ROOT / fx)
            assert (r["model"], r["mammo"], r["us"], int(r["seed"]), r["train_rule"], int(r["K"])) == \
                (m, t, "busbra", 2026, ru, 50), fx
            assert isinstance(r["valid_for_interpretation"], bool) and r["provenance_tolerance"] == 1e-6, fx
            cells[(m, ru, t)] = (fx, r)
    assert len(cells) == 6

    key = {("concat", "aligned"): "CcAl", ("concat", "random"): "CcRn", ("late_fusion", "aligned"): "Late"}
    tk = {"cbis_calcs": "Calc", "cbis_masses": "Mass"}
    for (m, ru, t), (fx, r) in cells.items():
        k = f"BB{key[(m, ru)]}{tk[t]}"
        level = "D_CI90" if ru == "random" else "D_CI95"
        macro(f"{k}D", n(r["D"]), "D", fx, [(fx, r["D"])])
        macro(f"{k}CI", ci(r[level]), level, fx, [(fx, r[level][0]), (fx, r[level][1])])
        macro(f"{k}AL", n(r["A_L"]), "A_L", fx, [(fx, r["A_L"])])
        macro(f"{k}AR", n(r["A_R"]), "A_R", fx, [(fx, r["A_R"])])
        macro(f"{k}Own", n(r["A_own"]), "A_own", fx, [(fx, r["A_own"])])
        macro(f"{k}Gap", n(r["A_R_minus_A_M"]), "A_R_minus_A_M", fx, [(fx, r["A_R_minus_A_M"])])
        macro(f"{k}GapCI", ci(r["A_R_minus_A_M_CI90"]), "A_R_minus_A_M_CI90", fx,
              [(fx, r["A_R_minus_A_M_CI90"][0]), (fx, r["A_R_minus_A_M_CI90"][1])])
    for (m, ru), kk in (((("concat", "aligned"), "CcAl"), (("concat", "random"), "CcRn"), (("late_fusion", "aligned"), "Late"))):
        two = [cells[(m, ru, t)] for t in TASKS]
        macro(f"BB{kk}Drange", rng([r["D"] for _, r in two]), "D (both tasks)", f"BUS-BRA {m} {ru}",
              [(fx, r["D"]) for fx, r in two])
    valid = [(fx, r) for fx, r in cells.values()]
    count_macro("BBNreturn", valid, lambda r: -0.02 < r["A_R_minus_A_M_CI90"][0] and r["A_R_minus_A_M_CI90"][1] < 0.02,
                "A_R_minus_A_M_CI90 within (-0.02, 0.02)", "6 BUS-BRA cells")
    count_macro("BBNvalid", valid, lambda r: r["valid_for_interpretation"], "valid_for_interpretation",
                "6 BUS-BRA cells")
    concat_runs = [cells[(m, ru, t)] for (m, ru, t) in cells if m == "concat"]
    count_macro("BBNcompetent", concat_runs, lambda r: r["competent_own_rule_auroc_ge_0.65"],
                "competent_own_rule_auroc_ge_0.65", "4 BUS-BRA concat runs")
    macro("BBOwnRange", rng([r["A_own"] for _, r in concat_runs]), "A_own", "4 BUS-BRA concat runs",
          [(fx, r["A_own"]) for fx, r in concat_runs])

    # Replication verdicts, exactly as in the frozen protocol's interpretation table (0.02 audit margin).
    M = 0.02
    al = [cells[("concat", "aligned", t)][1] for t in TASKS]
    rn = [cells[("concat", "random", t)][1] for t in TASKS]
    la = [cells[("late_fusion", "aligned", t)][1] for t in TASKS]

    def within90(r):
        return -M < r["D_CI90"][0] and r["D_CI90"][1] < M

    def verdict(aligned, random=None):
        ok = all(r["valid_for_interpretation"] for r in aligned + (random or []))
        if ok and all(r["D_CI95"][0] > M for r in aligned):
            if random is not None and all(within90(r) for r in random):
                return "full pattern replicated"
            return "material label-matched inflation replicated"
        if ok and all(within90(r) for r in aligned):
            return "did not replicate (equivalence within the margin)"
        if ok and any(r["D_CI95"][1] < -M for r in aligned):
            return "reverse effect"
        return "partial or inconclusive"
    count_value_macro("BBVerdictConcat", verdict(al, rn), "frozen interpretation table, concat", "4 concat cells",
                      [cells[("concat", ru, t)][0] for t in TASKS for ru in ("aligned", "random")])
    count_value_macro("BBVerdictLate", verdict(la), "frozen interpretation table, late averaging (separate)",
                      "2 late-averaging cells", [cells[("late_fusion", "aligned", t)][0] for t in TASKS])

    lf = "results/leakage_control_busbra/summary.json"
    lc = load(ROOT / lf)
    assert lc["us"] == "busbra" and int(lc["seed"]) == 2026 and int(lc["K"]) == 50
    for t in TASKS:
        e = lc[t]
        k = f"BBLeak{tk[t]}"
        macro(f"{k}L", n(e["us_model_on_partner_L"]), "us_model_on_partner_L", f"{lf}#{t}",
              [(f"{lf}#{t}", e["us_model_on_partner_L"])])
        macro(f"{k}LCI", ci(e["us_model_on_partner_L_CI95"]), "us_model_on_partner_L_CI95", f"{lf}#{t}",
              [(f"{lf}#{t}", e["us_model_on_partner_L_CI95"][0]), (f"{lf}#{t}", e["us_model_on_partner_L_CI95"][1])])
        macro(f"{k}R", n(e["us_model_on_partner_R_mean"]), "us_model_on_partner_R_mean", f"{lf}#{t}",
              [(f"{lf}#{t}", e["us_model_on_partner_R_mean"])])
        macro(f"{k}M", n(e["mammo_model_on_own_image"]), "mammo_model_on_own_image", f"{lf}#{t}",
              [(f"{lf}#{t}", e["mammo_model_on_own_image"])])
        macro(f"{k}Diff", n(e["L_minus_mammo"]), "L_minus_mammo", f"{lf}#{t}", [(f"{lf}#{t}", e["L_minus_mammo"])])
        macro(f"{k}DiffCI", ci(e["L_minus_mammo_CI95"]), "L_minus_mammo_CI95", f"{lf}#{t}",
              [(f"{lf}#{t}", e["L_minus_mammo_CI95"][0]), (f"{lf}#{t}", e["L_minus_mammo_CI95"][1])])

    rows = []
    for m, ru in (("concat", "aligned"), ("concat", "random"), ("late_fusion", "aligned")):
        for t in TASKS:
            r = cells[(m, ru, t)][1]
            trained = "--" if m == "late_fusion" else ("matched" if ru == "aligned" else "random")
            rows.append(f"{SHORT[m]} & {trained} & {TASKS[t]} & {n(r['A_own'])} & {n(r['A_L'])} & {n(r['A_R'])} "
                        f"({se(r['A_R_mc_se'])}) & {n(r['D'])} {ci(r['D_CI95'])} & {ci(r['D_CI90'])} & "
                        f"{n(r['A_R_minus_A_M'])} {ci(r['A_R_minus_A_M_CI90'])} \\\\")
    (OUT / "tab_busbra.tex").write_text(
        "\\begin{tabular}{lllcccccc}\n\\toprule\n"
        "Model & Training & Task & $A_{own}$ & $A_L$ & $A_R$ (MC SE) & $D$ [95\\% CI] & $D$ 90\\% CI & "
        "$A_R-A_M$ [90\\% CI] \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Fixed-model re-pairing test (D4)
    d4 = []
    for t in TASKS:
        for s in SEEDS:
            f = f"results/d4/{t}_s{s}_K50/summary.json"
            r = load(ROOT / f)
            assert r["K"] == 50 and int(r["seed"]) == s and r["experiment"].startswith(t), f
            d4.append((f, r))
    rows = []
    for f, r in d4:
        t = r["experiment"].split("+")[0]
        o = r["auroc_other_conditions"]
        rows.append(f"{TASKS[t]} & {r['seed']} & {n(r['A_L'])} & {n(r['A_R'])} ({se(r['A_R_mc_se'])}) & {n(r['D'])} "
                    f"{ci(r['D_CI95'])} & {n(o['C'])} & {n(o['N'])} & {n(r['A_M'])} \\\\")
    (OUT / "tab_d4.tex").write_text(
        "\\begin{tabular}{llccccccc}\n\\toprule\n"
        "Task & Seed & $A_L$ & $A_R$ (MC SE) & $D$ [95\\% CI] & $A_C$ & $A_N$ & $A_M$ \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    flt = "all 6 D4 K50 runs"
    range_macro("DfourALrange", d4, lambda r: r["A_L"], "A_L", flt)
    range_macro("DfourARrange", d4, lambda r: r["A_R"], "A_R", flt)
    range_macro("DfourDrange", d4, lambda r: r["D"], "D", flt)
    macro("DfourLowMin", n(min(r["D_CI95"][0] for _, r in d4)), "D_CI95[0] (min)", flt,
          [(f, r["D_CI95"][0]) for f, r in d4])
    range_macro("DfourACrange", d4, lambda r: r["auroc_other_conditions"]["C"], "auroc_other_conditions.C", flt)
    range_macro("DfourANrange", d4, lambda r: r["auroc_other_conditions"]["N"], "auroc_other_conditions.N", flt)
    range_macro("DfourAZrange", d4, lambda r: r["auroc_other_conditions"]["Z"], "auroc_other_conditions.Z", flt)
    range_macro("DfourAMrange", d4, lambda r: r["A_M"], "A_M", flt)
    range_macro("DfourMCrange", d4, lambda r: r["A_R_mc_se"], "A_R_mc_se", flt, 4)
    range_macro("DfourGaprange", d4, lambda r: r["A_R_minus_A_M"], "A_R_minus_A_M", flt)
    macro("DfourGapUpperMax", n(max(r["A_R_minus_A_M_CI90"][1] for _, r in d4)), "A_R_minus_A_M_CI90[1] (max)",
          flt, [(f, r["A_R_minus_A_M_CI90"][1]) for f, r in d4])
    count_macro("DfourNmaterial", d4, lambda r: r["verdict"]["material_inflation_lower95_above_margin"],
                "verdict.material_inflation_lower95_above_margin", flt)
    # deviation 1 (standalone-model score reproduction) and deviation 2 (Monte Carlo precision), D4_DEVIATIONS.md
    range_macro("DevMaxDiffRange", d4, lambda r: r["checks"]["unimodal_max_abs_diff_vs_saved"],
                "checks.unimodal_max_abs_diff_vs_saved", flt)
    corr = [(f, r["checks"]["unimodal_score_corr_vs_saved"]) for f, r in d4]
    macro("DevCorrMin", down(min(v for _, v in corr), 5),
          "min checks.unimodal_score_corr_vs_saved, rounded down", flt, corr)
    ad = [(f, abs(r["checks"]["unimodal_auroc_minus_saved"])) for f, r in d4]
    macro("DevAucDiffMax", up(max(v for _, v in ad), 5), "max |checks.unimodal_auroc_minus_saved|, rounded up", flt, ad)
    macro("DfourDmin", n(min(r["D"] for _, r in d4)), "D (min)", flt, [(f, r["D"]) for f, r in d4])
    f_d, r_d = min(d4, key=lambda fr: fr[1]["D"])
    f_s, r_s = max(d4, key=lambda fr: fr[1]["A_R_mc_se"])
    ratio = r_d["D"] / r_s["A_R_mc_se"]
    # Cross-run quantity: the trace row records its numerator (max_file/max_raw: smallest D over the six runs) and
    # its denominator (min_file/min_raw: largest A_R_mc_se), not per-run ratios.
    macro("DevRatio", str(int(math.floor(ratio / 10) * 10)),
          f"floor10(min D / max A_R_mc_se) = floor10({ratio:.2f}); numerator in max_raw, denominator in min_raw", flt,
          [(f"{f_d}#D", r_d["D"]), (f"{f_s}#A_R_mc_se", r_s["A_R_mc_se"])])
    k20 = "results/d4/cbis_calcs_s2026_K20/summary.json"
    r20 = load(ROOT / k20)
    macro("DevMCtwenty", n(r20["A_R_mc_se"], 4), "A_R_mc_se (K=20, first run)", k20, [(k20, r20["A_R_mc_se"])])
    count_macro("DfourNdependent", d4, lambda r: r["verdict"]["inference_time_dependence"],
                "verdict.inference_time_dependence", flt)
    count_macro("DfourNinvariant", d4, lambda r: r["checks"]["disconnected_paths_invariant"],
                "checks.disconnected_paths_invariant", flt)
    count_macro("DfourNprov", d4, lambda r: r["checks"]["A_L_reproduces_training_report"],
                "checks.A_L_reproduces_training_report", flt)

    # Partner-only control
    lf = "results/leakage_control/summary.json"
    lc = load(ROOT / lf)
    assert sorted(lc) == sorted(f"{t}_s{s}" for t in TASKS for s in SEEDS)
    rows = []
    for t in TASKS:
        for s in SEEDS:
            r = lc[f"{t}_s{s}"]
            rows.append(f"{TASKS[t]} & {s} & {n(r['us_model_on_partner_L'])} {ci(r['us_model_on_partner_L_CI95'])} & "
                        f"{n(r['us_model_on_partner_R_mean'])} & {n(r['mammo_model_on_own_image'])} & "
                        f"{n(r['L_minus_mammo'])} {ci(r['L_minus_mammo_CI95'])} \\\\")
    (OUT / "tab_leakage.tex").write_text(
        "\\begin{tabular}{llcccc}\n\\toprule\n"
        "Task & Seed & US on partner, L [95\\% CI] & US on partner, $R$ & Mammography & "
        "Difference [95\\% CI] \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    L = [(f"{lf}#{k}", v) for k, v in sorted(lc.items())]
    flt = "all 6 task-seed entries"
    range_macro("LeakLrange", L, lambda r: r["us_model_on_partner_L"], "us_model_on_partner_L", flt)
    range_macro("LeakRrange", L, lambda r: r["us_model_on_partner_R_mean"], "us_model_on_partner_R_mean", flt)
    range_macro("LeakMrange", L, lambda r: r["mammo_model_on_own_image"], "mammo_model_on_own_image", flt)
    range_macro("LeakDiffrange", L, lambda r: r["L_minus_mammo"], "L_minus_mammo", flt)
    macro("LeakDiffLowMin", n(min(r["L_minus_mammo_CI95"][0] for _, r in L)), "L_minus_mammo_CI95[0] (min)", flt,
          [(f, r["L_minus_mammo_CI95"][0]) for f, r in L])

    # Cross-evaluation: exactly these runs are expected (30 Swin and 4 CNN)
    expected = set()
    for t in TASKS:
        for s in SEEDS:
            for m in ("concat", "trusted_mv"):
                for ru in ("aligned", "random"):
                    expected.add((m, t, s, ru))
            expected.add(("late_fusion", t, s, "aligned"))
        for ru in ("aligned", "random"):
            expected.add(("mnv3_concat_ce", t, 2026, ru))
    xp = {}
    for d in sorted((ROOT / "results/crosspair").iterdir()):
        if (d / "summary.json").exists():
            f = str((d / "summary.json").relative_to(ROOT))
            r = load(d / "summary.json")
            # Primary manifest only: the BUSI donor bank (summaries written before 2026-10-10 carry no "us" field).
            # Secondary sources (e.g. BUS-BRA, *_busbra_K50) are reported separately, never mixed in here.
            if r.get("us", "busi_grouped") != "busi_grouped":
                files_read.pop(f, None)
                continue
            key = (r["model"], r["mammo"], int(r["seed"]), r["train_rule"])
            assert key not in xp, f"duplicate run {key}"
            assert r["K"] == 50, f
            xp[key] = (f, r)
    assert set(xp) == expected, f"manifest mismatch: missing {expected - set(xp)}, extra {set(xp) - expected}"

    def group(model, rule, task=None):
        return [xp[k] for k in sorted(xp) if k[0] == model and k[3] == rule and (task is None or k[1] == task)]

    rows = []
    for model in MODELS:
        if rows:
            rows.append("\\addlinespace")
        for rule in ("aligned", "random"):
            if model == "late_fusion" and rule == "random":
                continue
            for t in TASKS:
                g = [r for _, r in group(model, rule, t)]
                if not g:
                    continue
                trained = "--" if model == "late_fusion" else ("matched" if rule == "aligned" else "random")
                if rule == "aligned":
                    low95, env90 = n(min(r["D_CI95"][0] for r in g)), "--"
                    verdict = f"M {sum(r['verdict']['material_inflation_lower95_above_margin'] for r in g)}/{len(g)}"
                else:
                    low95 = "--"
                    env90 = f"{n(min(r['D_CI90'][0] for r in g))}, {n(max(r['D_CI90'][1] for r in g))}"
                    verdict = f"N {sum(r['verdict']['no_material_inflation_CI90_within_margin'] for r in g)}/{len(g)}"
                rows.append(f"{SHORT[model]} & {trained} & {ABBR[t]} & {len(g)} & {trng([r['A_L'] for r in g])} & "
                            f"{trng([r['A_R'] for r in g])} & {trng([r['D'] for r in g])} & {low95} & {env90} & "
                            f"{verdict} \\\\")
    (OUT / "tab_crosseval.tex").write_text(
        "\\begin{tabular}{lllccccccc}\n\\toprule\n"
        "Model & Training & Task & $n$ & $A_L$ & $A_R$ & $D$ & Min.\\ 95\\% low & 90\\% envelope & Verdict \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    sw_al = group("concat", "aligned") + group("trusted_mv", "aligned")
    sw_rn = group("concat", "random") + group("trusted_mv", "random")
    late = group("late_fusion", "aligned")
    cnn_al, cnn_rn = group("mnv3_concat_ce", "aligned"), group("mnv3_concat_ce", "random")
    allx = [xp[k] for k in sorted(xp)]
    fa, fl, fr = ("12 Swin concat/TMV runs, aligned training", "6 late-averaging runs",
                  "12 Swin concat/TMV runs, random training")
    macro("XevAlignedN", str(len(sw_al)), "count", fa, [(f, 1) for f, _ in sw_al])
    range_macro("XevAlignedALrange", sw_al, lambda r: r["A_L"], "A_L", fa)
    range_macro("XevAlignedARrange", sw_al, lambda r: r["A_R"], "A_R", fa)
    range_macro("XevAlignedDrange", sw_al, lambda r: r["D"], "D", fa)
    macro("XevAlignedLowMin", n(min(r["D_CI95"][0] for _, r in sw_al)), "D_CI95[0] (min)", fa,
          [(f, r["D_CI95"][0]) for f, r in sw_al])
    count_macro("XevAlignedNmaterial", sw_al, lambda r: r["verdict"]["material_inflation_lower95_above_margin"],
                "verdict.material_inflation_lower95_above_margin", fa)
    range_macro("XevAlignedGaprange", sw_al, lambda r: r["A_R_minus_A_M"], "A_R_minus_A_M", fa)
    macro("XevLateN", str(len(late)), "count", fl, [(f, 1) for f, _ in late])
    range_macro("XevLateALrange", late, lambda r: r["A_L"], "A_L", fl)
    range_macro("XevLateARrange", late, lambda r: r["A_R"], "A_R", fl)
    range_macro("XevLateDrange", late, lambda r: r["D"], "D", fl)
    count_macro("XevLateNmaterial", late, lambda r: r["verdict"]["material_inflation_lower95_above_margin"],
                "verdict.material_inflation_lower95_above_margin", fl)
    macro("XevRandomN", str(len(sw_rn)), "count", fr, [(f, 1) for f, _ in sw_rn])
    range_macro("XevRandomALrange", sw_rn, lambda r: r["A_L"], "A_L", fr)
    range_macro("XevRandomDrange", sw_rn, lambda r: r["D"], "D", fr, 4)
    count_macro("XevRandomNwithin", sw_rn, lambda r: r["verdict"]["no_material_inflation_CI90_within_margin"],
                "verdict.no_material_inflation_CI90_within_margin", fr)
    range_macro("XevRandomGaprange", sw_rn, lambda r: r["A_R_minus_A_M"], "A_R_minus_A_M", fr)
    count_macro("XevRandomNbelow", sw_rn, lambda r: r["A_R_minus_A_M_CI90"][1] < 0, "A_R_minus_A_M_CI90[1] < 0", fr)
    count_macro("XevNreturn", allx, lambda r: r["verdict"]["return_to_standalone_CI90_within_margin"],
                "verdict.return_to_standalone_CI90_within_margin", "all 34 cross-evaluations")
    macro("XevNtotal", str(len(allx)), "count", "all 34 cross-evaluations", [(f, 1) for f, _ in allx])
    count_macro("XevNprov", allx, lambda r: r["checks"]["own_rule_reproduces_training_report"],
                "checks.own_rule_reproduces_training_report", "all 34 cross-evaluations")
    infl = sw_al + late + cnn_al
    range_macro("XevMCinflrange", infl, lambda r: r["A_R_mc_se"], "A_R_mc_se",
                "aligned Swin, late averaging and aligned CNN (20 runs)", 4)
    macro("XevMCrandmax", up(max(r["A_R_mc_se"] for _, r in sw_rn + cnn_rn), 4), "A_R_mc_se (max, rounded up)",
          "random Swin and random CNN (14 runs)", [(f, r["A_R_mc_se"]) for f, r in sw_rn + cnn_rn])
    for f, r in cnn_al + cnn_rn:
        key = ("Calc" if r["mammo"] == "cbis_calcs" else "Mass") + ("Al" if r["train_rule"] == "aligned" else "Rn")
        level = "D_CI95" if r["train_rule"] == "aligned" else "D_CI90"
        macro(f"Cnn{key}D", n(r["D"]), "D", f, [(f, r["D"])])
        macro(f"Cnn{key}CI", ci(r[level]), level, f, [(f, r[level][0]), (f, r[level][1])])
        macro(f"Cnn{key}Own", n(r["A_own"]), "A_own", f, [(f, r["A_own"])])

    # supplement S1: every run
    rows = []
    order = sorted(xp, key=lambda k: (list(MODELS).index(k[0]), k[3], k[1], k[2]))
    for k in order:
        m, t, s, ru = k
        r = xp[k][1]
        trained = "--" if m == "late_fusion" else ("matched" if ru == "aligned" else "random")
        rows.append(f"{MODELS[m]} & {trained} & {TASKS[t]} & {s} & {n(r['A_own'])} & {n(r['A_L'])} & {n(r['A_R'])} & "
                    f"{se(r['A_R_mc_se'])} & {n(r['D'])} {ci(r['D_CI95'])} & {ci(r['D_CI90'])} & "
                    f"{n(r['A_R_minus_A_M'])} {ci(r['A_R_minus_A_M_CI90'])} \\\\")
    (OUT / "tabS_crosseval.tex").write_text(
        "\\begin{tabular}{llllccccccc}\n\\toprule\n"
        "Model & Training & Task & Seed & $A_{own}$ & $A_L$ & $A_R$ & MC SE & $D$ [95\\% CI] & $D$ 90\\% CI & "
        "$A_R-A_M$ [90\\% CI] \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # Paired CC and MLO views (context)
    cf = "results/ccmlo_context/summary.json"
    cc = load(ROOT / cf)
    main_methods = ["CC view", "MLO view", "late averaging", "trusted multi-view", "gated spatial cross-attention",
                    "concatenation", "global cross-attention"]
    fusion = [m for m in cc["cbis_calcs"] if m not in ("CC view", "MLO view", "late averaging")]
    assert len(fusion) == 8 and all(m in fusion for m in main_methods[3:]), fusion
    rows = []
    for meth in main_methods:
        cells = []
        for t in TASKS:
            per = cc[t][meth]
            mean = sum(per[str(s)]["auroc"] for s in SEEDS) / 3
            if meth == "late averaging":
                cells += [n(mean), "reference"]
            else:
                diffs = [per[str(s)]["minus_late averaging"] for s in SEEDS]
                below = sum(per[str(s)]["minus_late averaging_CI95"][1] < 0 for s in SEEDS)
                cells += [n(mean), f"{rng(diffs)} ({below}/3)"]
        rows.append(f"{meth[0].upper() + meth[1:]} & " + " & ".join(cells) + " \\\\")
    (OUT / "tab_ccmlo.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        " & \\multicolumn{2}{c}{Calcifications} & \\multicolumn{2}{c}{Masses} \\\\\n"
        "Method & Mean AUROC & Minus late averaging (CI below 0) & Mean AUROC & Minus late averaging (CI below 0) \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = []
    for meth in ["late averaging"] + fusion:
        for t in TASKS:
            for s in SEEDS:
                e = cc[t][meth][str(s)]
                diff = "reference" if meth == "late averaging" else \
                    f"{n(e['minus_late averaging'])} {ci(e['minus_late averaging_CI95'])}"
                rows.append(f"{meth[0].upper() + meth[1:]} & {TASKS[t]} & {s} & {n(e['auroc'])} "
                            f"{ci(e['auroc_CI95'])} & {diff} \\\\")
        rows.append("\\addlinespace")
    (OUT / "tabS_ccmlo.tex").write_text(
        "\\begin{tabular}{lllcc}\n\\toprule\n"
        "Method & Task & Seed & AUROC [95\\% CI] & Minus late averaging [95\\% CI] \\\\\n\\midrule\n"
        + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    cells = [(f"{cf}#{t}/{m}/{s}", cc[t][m][str(s)]) for t in TASKS for m in fusion for s in SEEDS]
    count_macro("CcNfusionAbove", cells, lambda e: e["minus_late averaging"] > 0, "minus_late averaging > 0",
                "8 fusion methods x 2 tasks x 3 seeds")
    macro("CcNfusionCells", str(len(cells)), "count", "8 fusion methods x 2 tasks x 3 seeds", [(f, 1) for f, _ in cells])
    count_macro("CcNfusionBelowCI", cells, lambda e: e["minus_late averaging_CI95"][1] < 0,
                "minus_late averaging_CI95[1] < 0", "8 fusion methods x 2 tasks x 3 seeds")

    # Environment check
    ef = "results/env_check/july_env_rescoring.json"
    je = load(ROOT / ef)
    runs = [(f"{ef}#{k}", v) for k, v in sorted(je["runs"].items())]
    macro("EnvNexact", f"{sum(v['n_exact'] for _, v in runs):,}", "sum runs.*.n_exact", "6 runs",
          [(f, v["n_exact"]) for f, v in runs])
    macro("EnvNtotal", f"{sum(v['n'] for _, v in runs):,}", "sum runs.*.n", "6 runs", [(f, v["n"]) for f, v in runs])

    # Partial label matching (O2; secondary; Paper1/PARTIAL_MATCHING_PROTOCOL.md, frozen)
    if (ROOT / "results/partial_matching/summary_all.json").exists():
        o2_section(ROOT / "results/partial_matching")

    # Numbers of the Methods section (data descriptions)
    methods_section()

    # Binormal illustration for late averaging (O1; supplement; post hoc, explanatory only)
    o1_section(lc, lf)

    # BUS-BRA replication (O3; secondary; frozen protocol; reported separately)
    busbra_section()

    # Mask scale of CBIS-DDSM; post hoc sensitivity analysis (not prespecified)
    mask_scale_section()

    with open(OUT / "numbers.tex", "w", encoding="utf-8") as fh:
        fh.write("% Generated by scripts/make_paper1_tables.py from saved result summaries. Do not edit by hand.\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    cols = ["macro", "value", "field", "filter", "n_files", "n_values", "min_file", "min_raw", "max_file", "max_raw"]
    with open(OUT / "claim_sources.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for k in macros:
            w.writerow([k] + [sources[k][c] for c in cols[1:]])
    with open(OUT / "source_files_sha256.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "sha256"])
        for k, v in sorted(files_read.items()):
            w.writerow([k, v])
    print(f"{len(macros)} macros from {len(files_read)} files; tables written to {OUT}")


if __name__ == "__main__":
    main()
