"""
Duplicate-grouped BUSI split (dataset name busi_grouped). Needs the outputs of src/data/preprocess_busi.py and
scripts/audit_busi_duplicates.py.

Images that are copies or the same lesion are put in one group, and a group never
crosses train/val/test. Grouping rules (conservative: more grouping can only remove
leakage):
  - every pair in Pawlowska et al. 2023, Table B1, within the 647 benign/malignant images;
  - every pair from the pixel scan (thumbnail corr >= 0.95);
  - same-class look-alikes (0.88 <= corr < 0.95);
  - cross-class look-alikes only if a reviewer marked them as the same lesion.
A reviewer's "different" answer removes an edge. Groups that contain both labels are
excluded unless a reviewer assigned one label.

Reviewer answers are read from results/busi_duplicate_audit/busi_review_decisions.csv
when present (exported from review_sheet.html); otherwise the defaults above apply.

Split: StratifiedGroupKFold, 10 folds, seed 2026; fold 0 = test, fold 1 = val, rest = train.
Writes data/splits/busi_grouped_splits.csv (with the SHA-256 of every raw image), the training-set normalization stats
(data/processed/busi_grouped/norm_stats.txt) and results/busi_duplicate_audit/grouped_split_report.json.

Usage (from breast_fusion/):
    python scripts/make_busi_grouped_split.py
"""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import audit_busi_duplicates as audit  # noqa: E402

AUDIT = Path("results/busi_duplicate_audit")
DECISIONS = AUDIT / "busi_review_decisions.csv"
OUT_CSV = Path("data/splits/busi_grouped_splits.csv")
NORM_DIR = Path("data/processed/busi_grouped")
NEAR_LOW = 0.88
SEED = 2026
SAME = {"same_image", "same_lesion"}


def load_decisions():
    """Map frozenset(files) -> choice, for every answered review item."""
    if not DECISIONS.exists():
        return {}, False
    d = pd.read_csv(DECISIONS).dropna(subset=["choice"])
    return {frozenset(f.split("|")): c for f, c in zip(d.files, d.choice)}, True


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    df = pd.read_csv("data/splits/busi_splits.csv")
    label = dict(zip(df.filename, df.label))
    files = sorted(label)
    decisions, reviewed = load_decisions()

    listed = pd.read_csv(AUDIT / "pawlowska_pairs_with_split.csv")
    scan = pd.read_csv(AUDIT / "pixel_scan_pairs.csv")
    edges = {frozenset((a, b)) for a, b in zip(listed.file_a, listed.file_b) if a in label and b in label}
    edges |= {frozenset((a, b)) for a, b in zip(scan.file_a, scan.file_b)}

    mat = np.stack([audit.thumbnail(f) for f in files])
    sim = mat @ mat.T
    for i, j in itertools.combinations(range(len(files)), 2):
        if NEAR_LOW <= sim[i, j] < audit.SCAN_THRESHOLD:
            a, b = files[i], files[j]
            pair = frozenset((a, b))
            if label[a] == label[b] or decisions.get(pair) in SAME:
                edges.add(pair)
    removed = {e for e in edges if decisions.get(e) == "different"}
    edges -= removed

    comps = audit.components([tuple(e) for e in edges])
    group = {f: f"g{k:03d}" for k, comp in enumerate(comps) for f in comp}
    for f in files:
        group.setdefault(f, f"s_{f}")

    # Label conflicts: exclude unless a reviewer chose one label for that conflict group.
    relabel, excluded = {}, set()
    for comp in comps:
        if len({label[f] for f in comp}) < 2:
            continue
        choice = next((c for k, c in decisions.items() if k <= comp and c in ("benign", "malignant")), None)
        if choice is None:
            excluded |= comp
        else:
            for f in comp:
                relabel[f] = int(choice == "malignant")

    out = df.copy()
    out["label"] = [relabel.get(f, l) for f, l in zip(out.filename, out.label)]
    out["class_name"] = np.where(out.label == 1, "malignant", "benign")
    out["group_id"] = out.filename.map(group)
    out["group_size"] = out.group_id.map(out.group_id.value_counts())
    out["sha256"] = [sha256(p) for p in out.image_path]

    keep = ~out.filename.isin(excluded)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold = pd.Series(-1, index=out.index[keep])
    sub = out[keep]
    for k, (_, test_idx) in enumerate(sgkf.split(sub, sub.label, sub.group_id)):
        fold.iloc[test_idx] = k
    out["split"] = "excluded"
    out.loc[keep, "split"] = np.select([fold == 0, fold == 1], ["test", "val"], "train")

    # Integrity checks
    spans = out[keep].groupby("group_id").split.nunique()
    assert (spans == 1).all(), "a duplicate group crosses splits"
    old_split = dict(zip(df.filename, df.split))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    # Normalization stats from the new training set (same recipe as preprocess_busi.py)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    s = s2 = n = 0.0
    for p in out.loc[out.split == "train", "output_path"]:
        x = np.asarray(Image.open(p).convert("L"), dtype=np.float64) / 255.0
        s += x.sum(); s2 += (x ** 2).sum(); n += x.size
    mean = s / n
    std = np.sqrt(s2 / n - mean ** 2)
    with open(NORM_DIR / "norm_stats.txt", "w") as f:
        f.write(f"mean={mean:.6f}\nstd={std:.6f}\nn_train={int((out.split == 'train').sum())}\nn_pixels={int(n)}\n")

    report = {
        "reviewed": reviewed,
        "n_decisions": len(decisions),
        "edges": len(edges),
        "edges_removed_by_review": len(removed),
        "groups_multi_image": len(comps),
        "images_in_groups": int(sum(len(c) for c in comps)),
        "largest_group": int(max(len(c) for c in comps)),
        "excluded_conflict_images": sorted(excluded),
        "relabelled": relabel,
        "counts": out.groupby(["split", "class_name"]).size().unstack(fill_value=0).to_dict("index"),
        "old_test_images_now_in": out[out.filename.map(old_split) == "test"].split.value_counts().to_dict(),
        "norm": {"mean": round(mean, 6), "std": round(std, 6)},
    }
    with open(AUDIT / "grouped_split_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
