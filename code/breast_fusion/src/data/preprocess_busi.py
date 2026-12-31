"""
BUSI preprocessing: lesion crops, a first split by image, and normalisation statistics.
- Excludes 'normal' class (no lesion, no mask)
- Keeps benign (437) + malignant (210) = 647 images
- Merges multiple mask files per image (logical OR) and takes the tight bounding box of the merged mask
- Pads by 10% per side, clips to the image, crops, resizes to 384x384
- Creates a stratified train/val/test split by image (80/10/10, seed 2026); scripts/make_busi_grouped_split.py
  makes the split by duplicate group from it
- Writes <out_dir>/<split>/<class>/<name>.png, <out_dir>/norm_stats.txt (training images only) and the split CSV

Usage:
    python src/data/preprocess_busi.py \
        --raw_dir data/raw/BUSI/Dataset_BUSI_with_GT \
        --out_dir data/processed/busi \
        --split_csv data/splits/busi_splits.csv
"""

import sys
import argparse
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split


def find_mask_files(image_path):
    """Find all mask files for a given image.
    
    BUSI naming convention:
        benign (<n>).png        -> image
        benign (<n>)_mask.png   -> primary mask
        benign (<n>)_mask_1.png -> additional mask (if exists)
        benign (<n>)_mask_2.png -> additional mask (if exists)
    """
    stem = image_path.stem  # e.g., "benign (<n>)"
    parent = image_path.parent
    
    masks = sorted(parent.glob(f"{stem}_mask*.png"))
    return masks


def merge_masks(mask_paths):
    """Merge multiple masks with logical OR."""
    if len(mask_paths) == 0:
        return None
    
    merged = np.array(Image.open(mask_paths[0]).convert("L"))
    for mp in mask_paths[1:]:
        m = np.array(Image.open(mp).convert("L"))
        if m.shape == merged.shape:
            merged = np.maximum(merged, m)
        else:
            print(f"  WARNING: mask size mismatch {m.shape} vs {merged.shape}, skipping {mp}")
    
    return merged


def get_tight_bbox(mask):
    """Get tight bounding box from binary mask.
    
    Returns (y_min, y_max, x_min, x_max) or None if mask is empty.
    """
    binary = (mask > 127).astype(np.uint8)
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    
    if not rows.any() or not cols.any():
        return None
    
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    return y_min, y_max, x_min, x_max


def pad_and_clip_bbox(bbox, img_h, img_w, pad_ratio=0.10):
    """Expand bounding box by pad_ratio on each side, clip to image bounds."""
    y_min, y_max, x_min, x_max = bbox
    
    box_h = y_max - y_min
    box_w = x_max - x_min
    
    pad_h = int(box_h * pad_ratio)
    pad_w = int(box_w * pad_ratio)
    
    y_min = max(0, y_min - pad_h)
    y_max = min(img_h - 1, y_max + pad_h)
    x_min = max(0, x_min - pad_w)
    x_max = min(img_w - 1, x_max + pad_w)
    
    return y_min, y_max, x_min, x_max


def process_single_image(image_path, target_size=384):
    """Process one BUSI image: load, find mask, crop ROI, resize.
    
    Returns:
        cropped_img: numpy array (target_size x target_size), uint8
        success: bool
        info: dict with metadata
    """
    img = np.array(Image.open(image_path).convert("L"))  # grayscale
    img_h, img_w = img.shape
    
    mask_paths = find_mask_files(image_path)
    if len(mask_paths) == 0:
        return None, False, {"error": "no mask found"}
    
    mask = merge_masks(mask_paths)
    if mask is None:
        return None, False, {"error": "mask merge failed"}
    
    bbox = get_tight_bbox(mask)
    if bbox is None:
        return None, False, {"error": "empty mask"}
    
    bbox_padded = pad_and_clip_bbox(bbox, img_h, img_w, pad_ratio=0.10)
    y_min, y_max, x_min, x_max = bbox_padded
    
    crop = img[y_min:y_max+1, x_min:x_max+1]
    
    crop_pil = Image.fromarray(crop)
    crop_resized = crop_pil.resize((target_size, target_size), Image.BILINEAR)
    
    info = {
        "original_size": f"{img_w}x{img_h}",
        "bbox_tight": bbox,
        "bbox_padded": bbox_padded,
        "crop_size": f"{x_max-x_min+1}x{y_max-y_min+1}",
        "num_masks": len(mask_paths),
    }
    
    return np.array(crop_resized), True, info


def main():
    parser = argparse.ArgumentParser(description="Preprocess BUSI dataset")
    parser.add_argument("--raw_dir", type=str, 
                        default="data/raw/BUSI/Dataset_BUSI_with_GT",
                        help="Path to BUSI raw data (containing benign/, malignant/, normal/ folders)")
    parser.add_argument("--out_dir", type=str, 
                        default="data/processed/busi",
                        help="Output directory for processed patches")
    parser.add_argument("--split_csv", type=str, 
                        default="data/splits/busi_splits.csv",
                        help="Output path for split CSV")
    parser.add_argument("--target_size", type=int, default=384)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    split_csv_path = Path(args.split_csv)
    
    if not raw_dir.exists():
        print(f"ERROR: Raw directory not found: {raw_dir}")
        print(f"Expected structure: {raw_dir}/benign/, {raw_dir}/malignant/")
        sys.exit(1)
    
    print("BUSI Preprocessing")
    
    records = []
    for class_name in ["benign", "malignant"]:
        class_dir = raw_dir / class_name
        if not class_dir.exists():
            print(f"WARNING: {class_dir} not found, skipping")
            continue
        
        image_files = sorted([
            f for f in class_dir.glob("*.png")
            if "_mask" not in f.name
        ])
        
        label = 0 if class_name == "benign" else 1
        
        for img_path in image_files:
            records.append({
                "image_path": str(img_path),
                "filename": img_path.name,
                "class_name": class_name,
                "label": label,
            })
    
    print(f"Found {len(records)} images (excluding normal)")
    df = pd.DataFrame(records)
    print(f"  Benign:    {(df['label']==0).sum()}")
    print(f"  Malignant: {(df['label']==1).sum()}")
    
    print(f"\nCreating splits (seed={args.seed})...")
    
    # First split: 80% train, 20% temp
    train_idx, temp_idx = train_test_split(
        df.index, test_size=0.20, random_state=args.seed, 
        stratify=df["label"]
    )
    # Second split: 50/50 of temp -> 10% val, 10% test
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=args.seed,
        stratify=df.loc[temp_idx, "label"]
    )
    
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    
    for split in ["train", "val", "test"]:
        sub = df[df["split"] == split]
        print(f"  {split:5s}: {len(sub):4d}  (benign={int((sub['label']==0).sum())}, "
              f"malignant={int((sub['label']==1).sum())})")
    
    print(f"\nProcessing images (target size: {args.target_size}x{args.target_size})...")
    
    for split in ["train", "val", "test"]:
        for cls in ["benign", "malignant"]:
            (out_dir / split / cls).mkdir(parents=True, exist_ok=True)
    
    success_count = 0
    fail_count = 0
    output_paths = []
    
    for idx, row in df.iterrows():
        img_path = Path(row["image_path"])
        
        cropped, success, info = process_single_image(img_path, args.target_size)
        
        if not success:
            print(f"  FAILED: {row['filename']} - {info.get('error', 'unknown')}")
            fail_count += 1
            output_paths.append(None)
            continue
        
        out_name = img_path.stem + ".png"
        out_path = out_dir / row["split"] / row["class_name"] / out_name
        Image.fromarray(cropped).save(str(out_path))
        
        output_paths.append(str(out_path))
        success_count += 1
    
    df["output_path"] = output_paths
    
    print(f"\nProcessed: {success_count} success, {fail_count} failed")
    
    split_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = df[df["output_path"].notna()].copy()
    df_out.to_csv(split_csv_path, index=False)
    print(f"Split CSV saved: {split_csv_path}")
    
    print("\nComputing training set normalization statistics...")
    train_df = df_out[df_out["split"] == "train"]
    
    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    pixel_count = 0
    
    for _, row in train_df.iterrows():
        img = np.array(Image.open(row["output_path"]).convert("L")).astype(np.float64) / 255.0
        pixel_sum += img.sum()
        pixel_sq_sum += (img ** 2).sum()
        pixel_count += img.size
    
    mean = pixel_sum / pixel_count
    std = np.sqrt(pixel_sq_sum / pixel_count - mean ** 2)
    
    print(f"  Training mean: {mean:.6f}")
    print(f"  Training std:  {std:.6f}")
    
    stats_path = out_dir / "norm_stats.txt"
    with open(stats_path, "w") as f:
        f.write(f"mean={mean:.6f}\n")
        f.write(f"std={std:.6f}\n")
        f.write(f"n_train={len(train_df)}\n")
        f.write(f"n_pixels={pixel_count}\n")
    print(f"  Saved to: {stats_path}")
    
    print("BUSI preprocessing complete!")


if __name__ == "__main__":
    main()
