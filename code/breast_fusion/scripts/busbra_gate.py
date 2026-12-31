"""
Checks of the BUS-BRA archive (Zenodo 8231412, CC BY 4.0) before the BUS-BRA replication (O3). It reads the archive
folder, trains nothing, and writes report.json to the output folder. Case is the patient identifier of BUS-BRA.

Checks
  1. Metadata: columns, unique IDs, number of Cases, images per Case, Side values, ID suffixes, devices.
  2. Labels: Pathology (biopsy) per image and per Case; consistency within Case; BI-RADS cross-tab.
  3. Supplied folds: is each Case wholly inside one fold (5- and 10-fold files)?
  4. Duplicates: exact pixel duplicates (hash) and near-duplicates (64x64 thumbnail correlation, the method used for
     BUSI in scripts/audit_busi_duplicates.py): pairs >= 0.95 within a Case, across Cases and across labels, and
     pairs from 0.88 to 0.95 across Cases.
  5. Files: every ID has an image and a mask; image sizes.

Usage (from breast_fusion/):
    python -I scripts/busbra_gate.py data/raw/BUS-BRA/extracted/BUSBRA results/busbra_gate
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def main(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    meta = pd.read_csv(src / "bus_data.csv")
    f5 = pd.read_csv(src / "5-fold-cv.csv")
    f10 = pd.read_csv(src / "10-fold-cv.csv")

    # 1. metadata
    per_case = meta.groupby("Case")["ID"].count()
    rep["metadata"] = {
        "columns": list(meta.columns), "n_images": len(meta), "n_unique_ID": int(meta["ID"].nunique()),
        "n_cases": int(meta["Case"].nunique()), "images_per_case": {int(k): int(v) for k, v in Counter(per_case).items()},
        "side_values": {str(k): int(v) for k, v in meta["Side"].value_counts().items()},
        "id_suffixes": {str(k): int(v) for k, v in meta["ID"].str.extract(r"-(\w)$")[0].value_counts().items()},
        "devices": {str(k): int(v) for k, v in meta["Device"].value_counts().items()},
    }
    # 2. labels
    path_per_case = meta.groupby("Case")["Pathology"].nunique()
    case_label = meta.groupby("Case")["Pathology"].first()
    rep["labels"] = {
        "pathology_per_image": {str(k): int(v) for k, v in meta["Pathology"].value_counts().items()},
        "pathology_per_case": {str(k): int(v) for k, v in case_label.value_counts().items()},
        "cases_with_mixed_pathology": int((path_per_case > 1).sum()),
        "histology_or_birads_differs_within_case": int(
            (meta.groupby("Case")[["Histology", "BIRADS"]].nunique().max(axis=1) > 1).sum()),
        "birads_by_pathology": {f"{p}|{b}": int(v) for (p, b), v in
                                meta.groupby(["Pathology", "BIRADS"]).size().items()},
    }
    # 3. folds
    folds = {}
    for name, f in (("5-fold", f5), ("10-fold", f10)):
        m = meta[["ID", "Case", "Pathology"]].merge(f[["ID", "Pathology", "kFold"]], on="ID", suffixes=("", "_fold"))
        folds[name] = {
            "rows_matched": len(m), "pathology_agrees_with_bus_data": bool((m["Pathology"] == m["Pathology_fold"]).all()),
            "cases_split_across_folds": int((m.groupby("Case")["kFold"].nunique() > 1).sum()),
            "fold_sizes_images": {int(k): int(v) for k, v in m["kFold"].value_counts().sort_index().items()},
            "fold_malignant_fraction": {int(k): round(float(v), 3) for k, v in
                                        m.assign(mal=m["Pathology"] == "malignant").groupby("kFold")["mal"].mean().items()},
        }
    rep["folds"] = folds

    # 5. files, 4. duplicates
    thumbs, hashes, sizes, missing = [], [], Counter(), []
    for i in meta["ID"]:
        ip, mp = src / "Images" / f"{i}.png", src / "Masks" / f"mask_{i.replace('bus_', '')}.png"
        if not ip.exists():
            missing.append(str(ip.name))
            thumbs.append(np.zeros(64 * 64)); hashes.append(None)
            continue
        if not mp.exists():
            missing.append("mask for " + i)
        im = Image.open(ip).convert("L")
        sizes[im.size] += 1
        arr = np.asarray(im)
        hashes.append(hashlib.md5(arr.tobytes() + str(arr.shape).encode()).hexdigest())
        t = np.asarray(im.resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
        thumbs.append((t - t.mean()) / (t.std() + 1e-9))
    rep["files"] = {"missing": missing[:20], "n_missing": len(missing),
                    "n_distinct_sizes": len(sizes), "most_common_sizes": [[list(k), v] for k, v in sizes.most_common(5)]}
    ids, cases, labs = meta["ID"].values, meta["Case"].values, meta["Pathology"].values
    hc = Counter(h for h in hashes if h)
    exact = [[str(ids[a]), str(ids[b])] for h, c in hc.items() if c > 1
             for a in [i for i, x in enumerate(hashes) if x == h] for b in [i for i, x in enumerate(hashes) if x == h] if a < b]
    T = np.stack(thumbs)
    C = (T @ T.T) / T.shape[1]
    iu = np.triu_indices(len(T), 1)
    r = C[iu]
    same_case = cases[iu[0]] == cases[iu[1]]
    cross_label = labs[iu[0]] != labs[iu[1]]
    hi = r >= 0.95
    pairs = lambda mask: sorted(([str(ids[a]), str(ids[b]), round(float(c), 4)] for a, b, c in  # noqa: E731
                                 zip(iu[0][mask], iu[1][mask], r[mask])), key=lambda x: -x[2])
    rng = np.random.default_rng(2026)
    sample = rng.choice(len(r), 200000, replace=False)
    rep["duplicates"] = {
        "exact_pixel_duplicate_pairs": exact,
        "thumbnail_corr_quantiles_all_pairs": {q: round(float(np.quantile(r[sample], q)), 4)
                                               for q in (0.5, 0.99, 0.999, 0.9999)},
        "same_case_pair_corr_quantiles": {q: round(float(np.quantile(r[same_case], q)), 4) for q in (0.1, 0.5, 0.9)}
        if same_case.any() else None,
        "n_pairs_ge_0.95_same_case": int((hi & same_case).sum()),
        "n_pairs_ge_0.95_different_case": int((hi & ~same_case).sum()),
        "pairs_ge_0.95_different_case": pairs(hi & ~same_case)[:100],
        "n_pairs_ge_0.95_cross_label": int((hi & cross_label).sum()),
        "pairs_ge_0.95_cross_label": pairs(hi & cross_label)[:100],
        "n_pairs_0.88_0.95_different_case": int(((r >= 0.88) & (r < 0.95) & ~same_case).sum()),
        "pairs_0.88_0.95_different_case": pairs((r >= 0.88) & (r < 0.95) & ~same_case)[:50],
        "same_case_pairs_ge_0.95": pairs(hi & same_case)[:50],
        "max_corr_different_case": round(float(r[~same_case].max()), 4),
    }
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("metadata", "labels", "folds")}, indent=1)[:4000])
    d = rep["duplicates"]
    print("exact dup pairs:", len(d["exact_pixel_duplicate_pairs"]), "| >=0.95 diff-case:",
          d["n_pairs_ge_0.95_different_case"], "| >=0.95 cross-label:", d["n_pairs_ge_0.95_cross_label"],
          "| 0.88-0.95 diff-case:", d["n_pairs_0.88_0.95_different_case"], "| max diff-case:",
          d["max_corr_different_case"], "| quantiles:", d["thumbnail_corr_quantiles_all_pairs"],
          "| same-case:", d["same_case_pair_corr_quantiles"])
    print("files:", rep["files"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
