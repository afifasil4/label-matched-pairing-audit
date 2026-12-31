"""
BUS-BRA preprocessing for the O3 replication (Paper1/BUSBRA_PROTOCOL.md). Same lesion-crop pipeline as BUSI
(src/data/preprocess_busi.py): tight bounding box of the lesion mask (threshold 127), padded 10% per side and clipped,
cropped, resized to 384x384 (bilinear), grayscale; normalisation statistics from the training split only.

Split (fixed before any outcome): the dataset's official outer-fold assignment in 10-fold-cv.csv, with fold 1 = test,
fold 2 = validation (our prespecified choice) and folds 3-10 = training. The dataset's valid_1..valid_10 columns are
not used. Label: Pathology (malignant = 1).

Contract (asserted; the script stops on any violation):
  - every ID in bus_data.csv has exactly one fold assignment, one image and one mask (mask_<ID without 'bus_'>.png);
  - each mask has the image's geometry and a non-empty foreground;
  - one output per input; output file names are unique;
  - Case sets of train / val / test are disjoint; pathology agrees between bus_data.csv and the fold file.

Usage (from breast_fusion/):
    python -I src/data/preprocess_busbra.py data/raw/BUS-BRA/extracted/BUSBRA
Writes data/processed/busbra/{train,val,test}/{benign,malignant}/<ID>.png, data/processed/busbra/norm_stats.txt,
data/splits/busbra_splits.csv and data/processed/busbra/preprocess_report.json.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "busbra"
SPLIT_CSV = ROOT / "data" / "splits" / "busbra_splits.csv"
FOLD_TO_SPLIT = {1: "test", 2: "val"}  # folds 3-10: train


def crop(img, mask, target=384, pad_ratio=0.10):
    binary = mask > 127
    rows, cols = np.any(binary, axis=1), np.any(binary, axis=0)
    assert rows.any() and cols.any(), "empty mask"
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    ph, pw = int((y1 - y0) * pad_ratio), int((x1 - x0) * pad_ratio)
    h, w = img.shape
    y0, y1, x0, x1 = max(0, y0 - ph), min(h - 1, y1 + ph), max(0, x0 - pw), min(w - 1, x1 + pw)
    out = Image.fromarray(img[y0:y1 + 1, x0:x1 + 1]).resize((target, target), Image.BILINEAR)
    return np.array(out), [int(y0), int(y1), int(x0), int(x1)]


def main(src):
    src = Path(src)
    meta = pd.read_csv(src / "bus_data.csv")
    folds = pd.read_csv(src / "10-fold-cv.csv")
    assert meta["ID"].is_unique and folds["ID"].is_unique, "duplicate IDs"
    assert set(meta["ID"]) == set(folds["ID"]), "fold file does not cover bus_data.csv exactly"
    df = meta.merge(folds[["ID", "Pathology", "kFold"]], on="ID", suffixes=("", "_fold"))
    assert len(df) == len(meta) and (df["Pathology"] == df["Pathology_fold"]).all(), "pathology mismatch"
    assert set(df["Pathology"]) == {"benign", "malignant"}
    df["label"] = (df["Pathology"] == "malignant").astype(int)
    df["class_name"] = df["Pathology"]
    df["split"] = df["kFold"].map(lambda k: FOLD_TO_SPLIT.get(int(k), "train"))
    cases = {s: set(df.loc[df["split"] == s, "Case"]) for s in ("train", "val", "test")}
    assert not (cases["train"] & cases["val"] or cases["train"] & cases["test"] or cases["val"] & cases["test"]), \
        "Case appears in more than one split"
    df["filename"] = df["ID"] + ".png"
    assert df["filename"].is_unique

    out_paths, boxes = [], []
    for _, row in df.iterrows():
        img = np.array(Image.open(src / "Images" / f"{row['ID']}.png").convert("L"))
        mpath = src / "Masks" / f"mask_{row['ID'].replace('bus_', '')}.png"
        assert mpath.exists(), f"missing mask {mpath.name}"
        mask = np.array(Image.open(mpath).convert("L"))
        assert mask.shape == img.shape, f"mask geometry differs for {row['ID']}"
        patch, box = crop(img, mask)
        p = OUT / row["split"] / row["class_name"] / row["filename"]
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(patch).save(p)
        out_paths.append(str(p.relative_to(ROOT)).replace("\\", "/"))
        boxes.append(box)
    df["output_path"] = out_paths
    df["bbox_padded_y0y1x0x1"] = [json.dumps(b) for b in boxes]
    assert pd.Series(out_paths).is_unique and len(out_paths) == len(meta), "one output per input violated"

    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ["ID", "Case", "filename", "label", "class_name", "split", "kFold", "Histology", "BIRADS", "Device",
            "output_path", "bbox_padded_y0y1x0x1"]
    df[cols].to_csv(SPLIT_CSV, index=False)

    s, s2, n = 0.0, 0.0, 0
    for p in df.loc[df["split"] == "train", "output_path"]:
        a = np.asarray(Image.open(ROOT / p).convert("L"), dtype=np.float64) / 255.0
        s += a.sum(); s2 += (a ** 2).sum(); n += a.size
    mean = s / n
    std = np.sqrt(s2 / n - mean ** 2)
    (OUT / "norm_stats.txt").write_text(f"mean={mean:.6f}\nstd={std:.6f}\nn_train={int((df['split'] == 'train').sum())}\n"
                                        f"n_pixels={n}\n")
    rep = {
        "split_rule": "official 10-fold-cv.csv outer folds: kFold 1 test, kFold 2 val, kFolds 3-10 train",
        "counts": {sp: {"images": int((df["split"] == sp).sum()),
                        "benign_images": int(((df["split"] == sp) & (df["label"] == 0)).sum()),
                        "malignant_images": int(((df["split"] == sp) & (df["label"] == 1)).sum()),
                        "cases": int(df.loc[df["split"] == sp, "Case"].nunique())} for sp in ("train", "val", "test")},
        "norm_stats_train_only": {"mean": round(mean, 6), "std": round(std, 6)},
        "split_csv_sha256": hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest(),
        "contract": "all assertions passed",
    }
    (OUT / "preprocess_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
