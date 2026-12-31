"""
CBIS-DDSM preprocessing: lesion crops, labels, and the partition into training, validation and test sets.
- Parses TCIA folder structure from NBIA Data Retriever download
- Matches full mammograms to ROI masks via folder naming convention
- Reads pathology labels from the four case description files. For 43 images, this gives the wrong binary label;
  scripts/correct_cbis_labels.py corrects the tables (REPRODUCIBILITY.md, section 2)
- Extracts lesion-centered patches: tight bbox → pad 10% → resize 384x384
- Patient-level train/val split within official training partition
- Reports masses and calcifications separately

Usage:
    python src/data/preprocess_cbis.py \
        --dicom_dir "data/raw/CBIS-DDSM/manifest-ZkhPvrLo5216730872708713142/CBIS-DDSM" \
        --csv_dir data/raw/CBIS-DDSM-csv \
        --out_dir data/processed \
        --splits_dir data/splits

The four case description files are needed: the metadata.csv of the archive holds no labels.
"""

import sys
import argparse
import re
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

try:
    import pydicom
except ImportError:
    print("ERROR: pydicom not installed. Run: pip install pydicom")
    sys.exit(1)

from sklearn.model_selection import train_test_split


def find_dcm_in_folder(folder_path):
    """Find all .dcm files recursively inside a folder.
    CBIS-DDSM has nested subfolders with hash-like names.
    """
    dcm_files = sorted(Path(folder_path).rglob("*.dcm"))
    return dcm_files


def read_dicom_image(dcm_path):
    """Read a DICOM file and return pixel array as numpy (uint16 or float)."""
    ds = pydicom.dcmread(str(dcm_path))
    arr = ds.pixel_array
    return arr


def read_dicom_largest(folder_path):
    """Read the DICOM with the largest pixel array from a folder.
    
    A CBIS-DDSM folder can hold several DICOMs. A mask folder usually also holds the provider's cropped ROI image,
    which is smaller than the mask.
    """
    dcm_files = find_dcm_in_folder(folder_path)
    if len(dcm_files) == 0:
        return None, None
    
    best_arr = None
    best_size = 0
    best_path = None
    
    for dcm_path in dcm_files:
        try:
            ds = pydicom.dcmread(str(dcm_path))
            arr = ds.pixel_array
            size = arr.shape[0] * arr.shape[1]
            if size > best_size:
                best_size = size
                best_arr = arr
                best_path = dcm_path
        except Exception as e:
            print(f"  WARNING: Could not read {dcm_path}: {e}")
            continue
    
    return best_arr, best_path


def parse_folder_name(folder_name):
    """Parse CBIS-DDSM folder name into components.
    
    Examples:
        'Calc-Training_P_00000_RIGHT_MLO'   → mammogram folder (P_00000 and P_99999 are made-up numbers)
        'Calc-Training_P_00000_RIGHT_MLO_1' → ROI mask folder
        'Mass-Test_P_99999_LEFT_CC'         → mammogram folder  
        'Mass-Test_P_99999_LEFT_CC_1'       → ROI mask folder
    
    Returns dict with: lesion_type, split, patient_id, side, view, is_mask, abnormality_num
    """
    # Pattern: {Type}-{Split}_P_{ID}_{Side}_{View}[_{AbnNum}]
    pattern = r'^(Calc|Mass)-(Training|Test)_P_(\d+)_(LEFT|RIGHT)_(CC|MLO)(?:_(\d+))?$'
    match = re.match(pattern, folder_name)
    
    if not match:
        return None
    
    lesion_type = match.group(1).lower()     # 'calc' or 'mass'
    split = match.group(2).lower()           # 'training' or 'test'
    patient_id = f"P_{match.group(3)}"       # 'P_00000' (made-up number)
    side = match.group(4)                    # 'LEFT' or 'RIGHT'
    view = match.group(5)                    # 'CC' or 'MLO'
    abnormality_num = match.group(6)         # '1' or None
    
    is_mask = abnormality_num is not None
    
    return {
        "lesion_type": lesion_type,
        "split": split,
        "patient_id": patient_id,
        "side": side,
        "view": view,
        "is_mask": is_mask,
        "abnormality_num": abnormality_num,
        "folder_name": folder_name,
    }


def build_mammogram_mask_pairs(dicom_dir):
    """Scan the CBIS-DDSM folder and pair mammograms with their ROI masks.
    
    Returns list of dicts with matched mammo_folder and mask_folder.
    """
    dicom_dir = Path(dicom_dir)
    
    all_folders = sorted([f.name for f in dicom_dir.iterdir() if f.is_dir()])
    
    parsed = {}
    for fname in all_folders:
        info = parse_folder_name(fname)
        if info is None:
            continue
        parsed[fname] = info
    
    # Group: mammogram folders are those without _N suffix
    # Mask folders are those with _N suffix
    mammo_folders = {k: v for k, v in parsed.items() if not v["is_mask"]}
    mask_folders = {k: v for k, v in parsed.items() if v["is_mask"]}
    
    pairs = []
    for mammo_name, mammo_info in mammo_folders.items():
        # The mask folder name = mammo_name + "_1" (or "_2", etc.)
        matching_masks = []
        for mask_name, mask_info in mask_folders.items():
            if mask_name.startswith(mammo_name + "_"):
                matching_masks.append(mask_name)
        
        if len(matching_masks) == 0:
            print(f"  WARNING: No mask found for {mammo_name}")
            continue
        
        for mask_name in matching_masks:
            mask_info = parsed[mask_name]
            pairs.append({
                "mammo_folder": str(dicom_dir / mammo_name),
                "mask_folder": str(dicom_dir / mask_name),
                "lesion_type": mammo_info["lesion_type"],
                "split": mammo_info["split"],
                "patient_id": mammo_info["patient_id"],
                "side": mammo_info["side"],
                "view": mammo_info["view"],
                "abnormality_num": mask_info["abnormality_num"],
                "mammo_folder_name": mammo_name,
                "mask_folder_name": mask_name,
            })
    
    return pairs


def load_case_description_csvs(csv_dir):
    """Load the 4 CBIS-DDSM case description CSVs and merge into one DataFrame."""
    csv_dir = Path(csv_dir)
    
    dfs = []
    expected_files = [
        "mass_case_description_train_set.csv",
        "mass_case_description_test_set.csv",
        "calc_case_description_train_set.csv",
        "calc_case_description_test_set.csv",
    ]
    
    found_any = False
    for fname in expected_files:
        fpath = csv_dir / fname
        if fpath.exists():
            df = pd.read_csv(fpath)
            dfs.append(df)
            print(f"  Loaded: {fname} ({len(df)} rows)")
            found_any = True
        else:
            print(f"  NOT FOUND: {fname}")
    
    if not found_any:
        return None
    
    merged = pd.concat(dfs, ignore_index=True)
    return merged


def assign_labels_from_csv(pairs, case_df):
    """Match pairs to case description CSV to get pathology labels.
    
    The CSV has columns like 'patient_id', 'left or right breast',
    'image view', 'pathology', etc. The match uses the patient number and the breast side, not the
    view or the abnormality number, and the first matching row gives the label.
    """
    if case_df is None:
        return pairs
    
    # Normalize CSV columns (they vary across files)
    cols = case_df.columns.tolist()
    col_map = {}
    for c in cols:
        cl = c.strip().lower().replace(" ", "_")
        if "pathology" in cl:
            col_map["pathology"] = c
        elif "patient_id" in cl:
            col_map["patient_id"] = c
        elif "left_or_right" in cl or "laterality" in cl:
            col_map["side"] = c
        elif "image_view" in cl or "view" in cl:
            col_map["view"] = c
        elif "abnormality_id" in cl or "abnormality_type" in cl:
            col_map["abnormality"] = c
    
    labeled_count = 0
    for pair in pairs:
        pid = pair["patient_id"]  # e.g., "P_00000" (made-up number)
        pid_numeric = pid.replace("P_", "")  # "00000"
        
        if "patient_id" in col_map:
            patient_rows = case_df[
                case_df[col_map["patient_id"]].astype(str).str.contains(pid_numeric)
            ]
        else:
            patient_rows = pd.DataFrame()
        
        if len(patient_rows) == 0:
            pair["pathology"] = "UNKNOWN"
            pair["label"] = -1
            continue
        
        # Narrow by breast side
        if "side" in col_map and len(patient_rows) > 1:
            side_match = patient_rows[
                patient_rows[col_map["side"]].astype(str).str.upper().str.contains(pair["side"])
            ]
            if len(side_match) > 0:
                patient_rows = side_match
        
        if "pathology" in col_map:
            pathology = str(patient_rows.iloc[0][col_map["pathology"]]).strip().upper()
        else:
            pathology = "UNKNOWN"
        
        # Map to binary label
        if "MALIGNANT" in pathology:
            pair["label"] = 1
            pair["pathology"] = "MALIGNANT"
        elif "BENIGN" in pathology:
            pair["label"] = 0
            pair["pathology"] = "BENIGN"
        else:
            pair["label"] = -1
            pair["pathology"] = pathology
        
        labeled_count += 1
    
    print(f"  Labels assigned: {labeled_count}/{len(pairs)}")
    return pairs


def assign_labels_from_metadata(pairs, metadata_path):
    """Prints the columns of the TCIA metadata.csv and a warning. It assigns no label: that needs the case description files."""
    if metadata_path is None or not Path(metadata_path).exists():
        return pairs
    
    print(f"  Attempting label extraction from metadata.csv...")
    meta_df = pd.read_csv(metadata_path)
    print(f"  Metadata columns: {meta_df.columns.tolist()}")
    # This is limited — metadata.csv typically doesn't have pathology labels
    # It has Series Description, which sometimes indicates the type but not pathology
    print(f"  WARNING: metadata.csv usually lacks pathology labels.")
    print(f"  You NEED the case description CSVs for labels.")
    return pairs


def get_tight_bbox(mask):
    """Get tight bounding box from binary mask."""
    binary = (mask > 0).astype(np.uint8)
    
    # The box encloses all nonzero pixels, also when the mask has several components.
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


def percentile_window(img, low=1, high=99):
    """Apply percentile windowing to reduce outlier influence."""
    p_low = np.percentile(img, low)
    p_high = np.percentile(img, high)
    
    if p_high <= p_low:
        return img.astype(np.float64)
    
    clipped = np.clip(img.astype(np.float64), p_low, p_high)
    normalized = (clipped - p_low) / (p_high - p_low)  # [0, 1]
    return normalized


def process_single_pair(mammo_folder, mask_folder, target_size=384):
    """Process one mammogram-mask pair.
    
    Returns:
        patch: numpy array (target_size x target_size), uint8
        success: bool
        info: dict
    """
    mammo_arr, mammo_path = read_dicom_largest(mammo_folder)
    if mammo_arr is None:
        return None, False, {"error": "cannot read mammogram DICOM"}
    
    mask_arr, mask_path = read_dicom_largest(mask_folder)
    if mask_arr is None:
        return None, False, {"error": "cannot read mask DICOM"}
    
    if mammo_arr.shape != mask_arr.shape:
        # A mask less than half as high as the mammogram is taken as an already cropped ROI. Any other mask of
        # another size gives its box without rescaling, so the crop can be misplaced (78 mass images; rebuilt by
        # paper1_mass_correction/v2/make_corrected_crops_v2.py).
        if mask_arr.shape[0] < mammo_arr.shape[0] // 2:
            patch = percentile_window(mask_arr.astype(np.float64))
            patch_uint8 = (patch * 255).astype(np.uint8)
            patch_resized = np.array(
                Image.fromarray(patch_uint8).resize((target_size, target_size), Image.BILINEAR)
            )
            return patch_resized, True, {"method": "direct_crop_from_small_mask", 
                                          "mammo_size": mammo_arr.shape,
                                          "mask_size": mask_arr.shape}
    
    bbox = get_tight_bbox(mask_arr)
    if bbox is None:
        return None, False, {"error": "empty mask"}
    
    bbox_padded = pad_and_clip_bbox(bbox, mammo_arr.shape[0], mammo_arr.shape[1], pad_ratio=0.10)
    y_min, y_max, x_min, x_max = bbox_padded
    
    crop = mammo_arr[y_min:y_max+1, x_min:x_max+1].astype(np.float64)
    
    crop_normed = percentile_window(crop)
    
    crop_uint8 = (crop_normed * 255).astype(np.uint8)
    
    crop_resized = np.array(
        Image.fromarray(crop_uint8).resize((target_size, target_size), Image.BILINEAR)
    )
    
    info = {
        "method": "bbox_crop",
        "mammo_size": mammo_arr.shape,
        "mask_size": mask_arr.shape,
        "bbox_padded": bbox_padded,
    }
    
    return crop_resized, True, info


def main():
    parser = argparse.ArgumentParser(description="Preprocess CBIS-DDSM dataset")
    parser.add_argument("--dicom_dir", type=str, required=True,
                        help="Path to CBIS-DDSM DICOM folder (containing Calc-Training_P_... folders)")
    parser.add_argument("--csv_dir", type=str, default="data/raw/CBIS-DDSM-csv",
                        help="Path to case description CSV files")
    parser.add_argument("--metadata_csv", type=str, default=None,
                        help="Path to TCIA metadata.csv (its columns are printed; it gives no labels)")
    parser.add_argument("--out_dir", type=str, default="data/processed",
                        help="Output base directory")
    parser.add_argument("--splits_dir", type=str, default="data/splits",
                        help="Directory for split CSV files")
    parser.add_argument("--target_size", type=int, default=384)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    
    dicom_dir = Path(args.dicom_dir)
    csv_dir = Path(args.csv_dir)
    out_dir = Path(args.out_dir)
    splits_dir = Path(args.splits_dir)
    
    if not dicom_dir.exists():
        print(f"ERROR: DICOM directory not found: {dicom_dir}")
        sys.exit(1)
    
    print("CBIS-DDSM Preprocessing")
    
    print("\nStep 1: Parsing folder structure...")
    pairs = build_mammogram_mask_pairs(dicom_dir)
    print(f"  Found {len(pairs)} mammogram-mask pairs")
    
    if len(pairs) == 0:
        print("ERROR: No valid pairs found. Check --dicom_dir points to the folder")
        print("       containing Calc-Training_P_... and Mass-Test_P_... folders.")
        sys.exit(1)
    
    df_pairs = pd.DataFrame(pairs)
    print(f"  Masses:        {(df_pairs['lesion_type']=='mass').sum()}")
    print(f"  Calcifications:{(df_pairs['lesion_type']=='calc').sum()}")
    print(f"  Training:      {(df_pairs['split']=='training').sum()}")
    print(f"  Test:          {(df_pairs['split']=='test').sum()}")
    
    print("\nStep 2: Assigning pathology labels...")
    
    case_df = load_case_description_csvs(csv_dir)
    pairs = assign_labels_from_csv(pairs, case_df)
    
    if case_df is None:
        metadata_path = args.metadata_csv
        if metadata_path is None:
            parent = dicom_dir.parent
            mp = parent / "metadata.csv"
            if mp.exists():
                metadata_path = str(mp)
        pairs = assign_labels_from_metadata(pairs, metadata_path)
    
    df_pairs = pd.DataFrame(pairs)
    
    unlabeled = df_pairs[df_pairs["label"] == -1]
    if len(unlabeled) > 0:
        print(f"  WARNING: {len(unlabeled)} pairs without labels — removing")
        df_pairs = df_pairs[df_pairs["label"] != -1].reset_index(drop=True)
    
    print(f"  Labeled pairs: {len(df_pairs)}")
    print(f"    Benign:    {(df_pairs['label']==0).sum()}")
    print(f"    Malignant: {(df_pairs['label']==1).sum()}")
    
    for lesion_type in ["mass", "calc"]:
        type_label = "cbis_masses" if lesion_type == "mass" else "cbis_calcs"
        type_df = df_pairs[df_pairs["lesion_type"] == lesion_type].copy().reset_index(drop=True)
        
        if len(type_df) == 0:
            print(f"\n  No {lesion_type} pairs found, skipping.")
            continue
        
        print(f"Processing: {lesion_type.upper()} ({len(type_df)} pairs)")
        
        # The official test set is kept; the official training set is divided by patient into train and val.
        
        train_mask = type_df["split"] == "training"
        test_mask = type_df["split"] == "test"
        
        train_full_df = type_df[train_mask].copy()
        test_df = type_df[test_mask].copy()
        
        print(f"  Official training: {len(train_full_df)}")
        print(f"  Official test:     {len(test_df)}")
        
        train_patients = train_full_df["patient_id"].unique()
        print(f"  Unique training patients: {len(train_patients)}")
        
        patient_labels = []
        for pid in train_patients:
            pid_rows = train_full_df[train_full_df["patient_id"] == pid]
            # Use majority label for stratification
            patient_labels.append(int(pid_rows["label"].mode().iloc[0]))
        
        train_pids, val_pids = train_test_split(
            train_patients, test_size=0.10, random_state=args.seed,
            stratify=patient_labels
        )
        
        train_pids_set = set(train_pids)
        val_pids_set = set(val_pids)
        
        assert len(train_pids_set & val_pids_set) == 0, "Patient overlap detected!"
        
        type_df.loc[train_mask & type_df["patient_id"].isin(train_pids_set), "final_split"] = "train"
        type_df.loc[train_mask & type_df["patient_id"].isin(val_pids_set), "final_split"] = "val"
        type_df.loc[test_mask, "final_split"] = "test"
        
        for s in ["train", "val", "test"]:
            sub = type_df[type_df["final_split"] == s]
            n_patients = sub["patient_id"].nunique()
            print(f"  {s:5s}: {len(sub):4d} patches, {n_patients:3d} patients  "
                  f"(B={int((sub['label']==0).sum())}, M={int((sub['label']==1).sum())})")
        
        print(f"\n  Processing DICOM images...")
        type_out = out_dir / type_label
        
        for s in ["train", "val", "test"]:
            for cls in ["benign", "malignant"]:
                (type_out / s / cls).mkdir(parents=True, exist_ok=True)
        
        success_count = 0
        fail_count = 0
        output_paths = []
        
        for idx, row in type_df.iterrows():
            cls_name = "benign" if row["label"] == 0 else "malignant"
            final_split = row["final_split"]
            
            if pd.isna(final_split):
                output_paths.append(None)
                fail_count += 1
                continue
            
            patch, success, info = process_single_pair(
                row["mammo_folder"], row["mask_folder"], args.target_size
            )
            
            if not success:
                print(f"    FAILED: {row['mammo_folder_name']} — {info.get('error','?')}")
                output_paths.append(None)
                fail_count += 1
                continue
            
            out_name = f"{row['patient_id']}_{row['side']}_{row['view']}_{row['abnormality_num']}.png"
            out_path = type_out / final_split / cls_name / out_name
            
            Image.fromarray(patch).save(str(out_path))
            output_paths.append(str(out_path))
            success_count += 1
            
            if success_count % 100 == 0:
                print(f"    Processed {success_count}...")
        
        type_df["output_path"] = output_paths
        
        print(f"  Done: {success_count} success, {fail_count} failed")
        
        split_csv_path = splits_dir / f"{type_label}_splits.csv"
        splits_dir.mkdir(parents=True, exist_ok=True)
        
        save_df = type_df[type_df["output_path"].notna()].copy()
        save_cols = ["patient_id", "lesion_type", "side", "view", "abnormality_num",
                     "pathology", "label", "final_split", "output_path",
                     "mammo_folder_name", "mask_folder_name"]
        save_cols = [c for c in save_cols if c in save_df.columns]
        save_df[save_cols].to_csv(split_csv_path, index=False)
        print(f"  Split CSV saved: {split_csv_path}")
        
        print(f"  Computing training set normalization statistics...")
        train_paths = save_df[save_df["final_split"] == "train"]["output_path"].tolist()
        
        pixel_sum = 0.0
        pixel_sq_sum = 0.0
        pixel_count = 0
        
        for p in train_paths:
            img = np.array(Image.open(p).convert("L")).astype(np.float64) / 255.0
            pixel_sum += img.sum()
            pixel_sq_sum += (img ** 2).sum()
            pixel_count += img.size
        
        if pixel_count > 0:
            mean = pixel_sum / pixel_count
            std = np.sqrt(pixel_sq_sum / pixel_count - mean ** 2)
            
            stats_path = type_out / "norm_stats.txt"
            with open(stats_path, "w") as f:
                f.write(f"mean={mean:.6f}\n")
                f.write(f"std={std:.6f}\n")
                f.write(f"n_train={len(train_paths)}\n")
            print(f"    mean={mean:.6f}, std={std:.6f}")
            print(f"    Saved: {stats_path}")
    
    print("CBIS-DDSM preprocessing complete!")


if __name__ == "__main__":
    main()
