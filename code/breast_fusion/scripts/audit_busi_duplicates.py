"""
Audit of BUSI duplicate images against the first split by image (data/splits/busi_splits.csv).

Source list: Pawlowska, Karwat, Zolek. Letter to the Editor, Data in Brief 2023;48:109247
(PMID 37383756), Appendix B, Table B1 (duplicate pairs).
Their numbering: benign k -> k, malignant k -> 437 + k, normal k -> 647 + k.

Each listed pair is checked against the raw pixels (normalized correlation of 64x64
thumbnails), so a wrong number-to-filename mapping would show up as low similarity.
A pixel scan over all 647 benign/malignant images adds pairs the letter may have missed.
Writes two lists of pairs and summary.json to results/busi_duplicate_audit/.
Usage (from breast_fusion/):
    python scripts/audit_busi_duplicates.py
"""

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAW = Path("data/raw/BUSI/Dataset_BUSI_with_GT")
SPLIT_CSV = Path("data/splits/busi_splits.csv")
OUT_DIR = Path("results/busi_duplicate_audit")
THUMB = 64
SCAN_THRESHOLD = 0.95  # thumbnail correlation for the supplementary pixel scan

# Appendix B, Table B1 of Pawlowska et al. 2023 (CC BY 4.0), reformatted; pair identifiers unchanged.
TABLE_B1 = """
{1, 318}, {2, 319}, {3, 320}, {4, 321}, {5, 322}, {6, 323}, {7, 324}, {8, 325}, {9, 326}, {10, 327},
{11, 328}, {12, 329}, {13, 330}, {14, 331}, {15, 332}, {16, 151}, {17, 425}, {18, 152}, {19, 150},
{21, 154}, {25, 153}, {30, 128}, {33, 130}, {35, 177}, {37, 127}, {38, 132}, {42, 131}, {42, 488},
{44, 129}, {50, 136}, {51, 133}, {52, 134}, {58, 135}, {60, 138}, {61, 94}, {62, 140}, {64, 141},
{65, 99}, {65, 139}, {65, 157}, {81, 197}, {85, 164}, {85, 489}, {86, 163}, {94, 108}, {96, 155},
{99, 139}, {99, 157}, {105, 156}, {108, 114}, {110, 158}, {114, 116}, {116, 119}, {119, 122},
{125, 126}, {131, 488}, {139, 157}, {164, 489}, {199, 248}, {200, 274}, {200, 290}, {201, 302},
{202, 301}, {203, 273}, {203, 289}, {204, 249}, {204, 282}, {205, 262}, {206, 303}, {207, 256},
{208, 291}, {209, 275}, {209, 297}, {210, 298}, {211, 254}, {213, 253}, {214, 260}, {214, 281},
{215, 270}, {216, 265}, {217, 268}, {218, 296}, {219, 272}, {220, 271}, {221, 246}, {222, 267},
{223, 257}, {224, 304}, {225, 292}, {225, 293}, {226, 263}, {226, 278}, {227, 250}, {228, 306},
{229, 259}, {229, 280}, {230, 252}, {231, 295}, {232, 276}, {232, 287}, {233, 299}, {234, 261},
{235, 294}, {236, 247}, {237, 264}, {238, 300}, {239, 258}, {240, 255}, {240, 277}, {241, 266},
{241, 279}, {242, 288}, {244, 251}, {245, 305}, {249, 282}, {255, 277}, {259, 280}, {260, 281},
{263, 278}, {266, 279}, {269, 648}, {273, 289}, {274, 290}, {275, 297}, {276, 287}, {284, 285},
{292, 293}, {307, 419}, {308, 424}, {309, 422}, {310, 423}, {312, 421}, {316, 426}, {333, 514},
{333, 515}, {395, 411}, {396, 413}, {399, 530}, {400, 412}, {404, 415}, {406, 531}, {433,582},
{437, 681}, {441, 442}, {441, 444}, {441, 445}, {441, 446}, {442, 444}, {442, 445}, {442, 446},
{443, 444}, {443, 445}, {443, 446}, {444, 445}, {444, 446}, {445, 446}, {447, 549}, {448, 550},
{449, 547}, {450, 546}, {451, 551}, {451, 560}, {452, 548}, {454, 525}, {455, 553}, {464, 465},
{471, 529}, {476, 479}, {502, 503}, {514, 515}, {517, 518}, {522, 523}, {532, 533}, {532, 534},
{533, 534}, {535, 536}, {543, 544}, {551, 560}, {555, 556}, {565, 566}, {652, 660}, {666, 778},
{667, 779}, {668, 710}, {668, 711}, {669, 772}, {670, 728}, {671, 775}, {672, 769}, {673, 777},
{674, 771}, {675, 773}, {676, 770}, {677, 766}, {678, 768}, {679, 774}, {680, 767}, {682, 776},
{685, 690}, {685, 697}, {685, 700}, {686, 695}, {686, 703}, {687, 693}, {687, 706}, {688, 691},
{688, 694}, {688, 708}, {689, 692}, {689, 696}, {689, 709}, {690, 697}, {690, 700}, {691, 694},
{691, 708}, {692, 696}, {692, 709}, {693, 706}, {694, 708}, {695, 703}, {696, 709}, {697, 700},
{698, 699}, {698, 701}, {699, 701}, {702, 704}, {702, 714}, {702, 715}, {704, 714}, {704, 715},
{705, 707}, {705, 716}, {707, 716}, {710, 711}, {714, 715}, {744, 745}, {751, 754}
"""


def number_to_filename(n):
    if n <= 437:
        return f"benign ({n}).png"
    if n <= 647:
        return f"malignant ({n - 437}).png"
    return f"normal ({n - 647}).png"


def class_dir(fname):
    return fname.split(" ")[0]


def thumbnail(fname):
    img = Image.open(RAW / class_dir(fname) / fname).convert("L").resize((THUMB, THUMB), Image.BILINEAR)
    v = np.asarray(img, dtype=np.float64).ravel()
    v -= v.mean()
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def components(edges):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    groups = {}
    for x in list(parent):
        groups.setdefault(find(x), set()).add(x)
    return [g for g in groups.values() if len(g) > 1]


def summarize(edges, split, label, name):
    """Split and label structure of a set of duplicate edges restricted to the 647 images."""
    edges = [(a, b) for a, b in edges if a in split and b in split]
    comps = components(edges)
    pair_kinds = {}
    for a, b in edges:
        kind = "-".join(sorted([split[a], split[b]]))
        pair_kinds[kind] = pair_kinds.get(kind, 0) + 1
    cross_comps = [c for c in comps if len({split[x] for x in c}) > 1]
    test_exposed = sorted(
        x for c in comps for x in c
        if split[x] == "test" and any(split[y] in ("train", "val") for y in c)
    )
    conflict = [sorted(c) for c in comps if len({label[x] for x in c}) > 1]
    return {
        "source": name,
        "edges_within_647": len(edges),
        "pair_split_kinds": pair_kinds,
        "components": len(comps),
        "images_in_components": sum(len(c) for c in comps),
        "components_spanning_splits": len(cross_comps),
        "test_images_with_copy_in_train_or_val": len(test_exposed),
        "test_images_with_copy_in_train_or_val_list": test_exposed,
        "label_conflict_components": conflict,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SPLIT_CSV)
    split = dict(zip(df["filename"], df["split"]))
    label = dict(zip(df["filename"], df["label"]))

    # 1. Pawlowska pairs, verified on pixels
    pairs = [tuple(map(int, m)) for m in re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*\}", TABLE_B1)]
    listed = [(number_to_filename(a), number_to_filename(b)) for a, b in pairs]
    all_files = sorted({f for p in listed for f in p} | set(split))
    thumbs = {f: thumbnail(f) for f in all_files}
    rows = []
    for (na, nb), (fa, fb) in zip(pairs, listed):
        rows.append({
            "num_a": na, "num_b": nb, "file_a": fa, "file_b": fb,
            "split_a": split.get(fa, "excluded(normal)"), "split_b": split.get(fb, "excluded(normal)"),
            "thumb_corr": float(thumbs[fa] @ thumbs[fb]),
        })
    listed_df = pd.DataFrame(rows)
    listed_df.to_csv(OUT_DIR / "pawlowska_pairs_with_split.csv", index=False)

    # Control: correlation of random non-listed pairs among the 647 images
    rng = np.random.default_rng(0)
    files647 = sorted(split)
    listed_set = {frozenset(p) for p in listed}
    ctrl = []
    while len(ctrl) < 2000:
        a, b = rng.choice(len(files647), 2, replace=False)
        if frozenset((files647[a], files647[b])) not in listed_set:
            ctrl.append(float(thumbs[files647[a]] @ thumbs[files647[b]]))
    ctrl = np.array(ctrl)

    # 2. Supplementary pixel scan over the 647 images
    mat = np.stack([thumbs[f] for f in files647])
    sim = mat @ mat.T
    scan_edges = []
    for i, j in itertools.combinations(range(len(files647)), 2):
        if sim[i, j] >= SCAN_THRESHOLD:
            scan_edges.append((files647[i], files647[j], float(sim[i, j])))
    scan_df = pd.DataFrame(scan_edges, columns=["file_a", "file_b", "thumb_corr"])
    scan_df["in_pawlowska"] = [frozenset((a, b)) in listed_set for a, b in zip(scan_df.file_a, scan_df.file_b)]
    scan_df["split_a"] = scan_df.file_a.map(split)
    scan_df["split_b"] = scan_df.file_b.map(split)
    scan_df.to_csv(OUT_DIR / "pixel_scan_pairs.csv", index=False)

    summary = {
        "split_csv": str(SPLIT_CSV),
        "n_images": len(df),
        "split_counts": df["split"].value_counts().to_dict(),
        "listed_pair_corr": {
            "median": float(listed_df.thumb_corr.median()),
            "min": float(listed_df.thumb_corr.min()),
            "n_below_0.8": int((listed_df.thumb_corr < 0.8).sum()),
        },
        "random_pair_corr": {
            "median": float(np.median(ctrl)), "p99": float(np.quantile(ctrl, 0.99)), "max": float(ctrl.max()),
        },
        "pawlowska": summarize(listed, split, label, "Pawlowska 2023 Table B1"),
        "pixel_scan": summarize([(a, b) for a, b, _ in scan_edges], split, label,
                                f"thumbnail corr >= {SCAN_THRESHOLD}"),
        "union": summarize(listed + [(a, b) for a, b, _ in scan_edges], split, label, "union"),
        "pixel_scan_pairs_not_in_pawlowska": int((~scan_df.in_pawlowska).sum()),
    }
    summary["unimodal_busi_effect"] = duplicate_effect(
        df, set(summary["union"]["test_images_with_copy_in_train_or_val_list"]))
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def duplicate_effect(df, exposed):
    """Saved BUSI unimodal test predictions, split by duplicate exposure.

    The test loader is unshuffled, so prediction i is the i-th 'test' row of the split CSV.
    The alignment is checked against the stored labels before use.
    """
    from sklearn.metrics import roc_auc_score

    test = df[df["split"] == "test"].reset_index(drop=True)
    mask = test["filename"].isin(exposed).values
    out = {"n_exposed": int(mask.sum()), "n_clean": int((~mask).sum()),
           "exposed_malignant": int(test.loc[mask, "label"].sum()),
           "clean_malignant": int(test.loc[~mask, "label"].sum()), "runs": {}}
    for run in ["unimodal", "unimodal_s2026", "unimodal_s2027", "unimodal_s2028"]:
        p = Path("checkpoints") / run / "busi" / "test_predictions.npz"
        if not p.exists():
            continue
        d = np.load(p)
        y, s = d["y_true"], d["y_score"]
        if not np.array_equal(y, test["label"].values):
            out["runs"][run] = "label order mismatch, skipped"
            continue
        err = np.abs(s - y)
        out["runs"][run] = {
            "auroc_all": float(roc_auc_score(y, s)),
            "auroc_clean": float(roc_auc_score(y[~mask], s[~mask])),
            "auroc_exposed": float(roc_auc_score(y[mask], s[mask])),
            "mean_abs_error_exposed": float(err[mask].mean()),
            "mean_abs_error_clean": float(err[~mask].mean()),
            "mean_abs_error_clean_benign": float(err[~mask & (y == 0)].mean()),
            "mean_abs_error_exposed_benign": float(err[mask & (y == 0)].mean()),
        }
    return out


if __name__ == "__main__":
    main()
