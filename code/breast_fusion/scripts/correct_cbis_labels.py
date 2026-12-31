"""Corrects the labels in the CBIS-DDSM split tables that src/data/preprocess_cbis.py writes.

This script was written for this package. The study made its corrected tables with another program, which works only in the
folders of the study's own run and is not included. Both use the rule below.

Why. preprocess_cbis.py gives an image the pathology of the first record that it finds for the same patient and breast side.
That record can belong to another abnormality, view or lesion type. For 43 of the 3,568 images, the binary label was wrong.

Rule. Each image gets the pathology of its own record in the four case description files of CBIS-DDSM: same lesion type,
official part (training or test), patient, side, view and abnormality number. MALIGNANT = 1; BENIGN and
BENIGN_WITHOUT_CALLBACK = 0.

What changes. Only the columns `pathology` and `label`. The partition stays the same; it was balanced with the old labels.
The images stay in the folder that is named after the old label. The data loaders of this package read the label from the
table, not from the folder name.

When. After the correction of the mass crops: make_corrected_crops_v2.py compares the folder names with the old labels.

Usage, from code/breast_fusion/:
    python scripts/correct_cbis_labels.py --csv_dir data/raw/CBIS-DDSM-csv --splits_dir data/splits --out_dir data/splits_corrected
The output folder must not exist. It gets two tables with the usual names, and label_changes.csv, which lists every changed
row. Keep the original tables in another folder, then copy the two new tables into data/splits/. The tables and the list hold
patient numbers and image names of the dataset. They are for your own computer; do not publish them.
"""
import argparse
import csv
import sys
from pathlib import Path

RECORDS = {("mass", "training"): "mass_case_description_train_set.csv", ("mass", "test"): "mass_case_description_test_set.csv",
           ("calc", "training"): "calc_case_description_train_set.csv", ("calc", "test"): "calc_case_description_test_set.csv"}
TABLES = {"calc": "cbis_calcs_splits.csv", "mass": "cbis_masses_splits.csv"}
CLASSES = {"MALIGNANT": ("MALIGNANT", "1"), "BENIGN": ("BENIGN", "0"), "BENIGN_WITHOUT_CALLBACK": ("BENIGN", "0")}
STUDY = {("calc", "train"): 20, ("calc", "val"): 6, ("calc", "test"): 6,
         ("mass", "train"): 8, ("mass", "val"): 0, ("mass", "test"): 3}  # changed rows in the study


def load_records(csv_dir):
    """{(lesion type, part, patient, side, view, abnormality number): (pathology, label)}; every key must be unique."""
    found = {}
    for (kind, part), name in RECORDS.items():
        with open(Path(csv_dir) / name, encoding="utf-8", newline="") as f:
            for number, r in enumerate(csv.DictReader(f), 2):
                key = (kind, part, r["patient_id"].strip(), r["left or right breast"].strip().upper(),
                       r["image view"].strip().upper(), r["abnormality id"].strip())
                pathology = r["pathology"].strip().upper()
                if key in found or pathology not in CLASSES:
                    sys.exit(f"STOP: {name}, record {number}: a second record with the same key, or an unknown pathology")
                found[key] = CLASSES[pathology]
    return found


def correct_table(path, kind, records):
    """The corrected table as text, and the list of changes. Every other character of the table stays as it is."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines(keepends=True)
    if any('"' in line for line in lines):
        sys.exit(f"STOP: {path.name}: quoted cells are not expected")
    head = lines[0].rstrip("\r\n").split(",")
    at = {name: i for i, name in enumerate(head)}
    out, changes = [lines[0]], []
    for number, line in enumerate(lines[1:], 2):
        body = line.rstrip("\r\n")
        cells = body.split(",")
        if len(cells) != len(head):
            sys.exit(f"STOP: {path.name}, line {number}: another number of cells")
        split, patient, side, view, abnormality = (cells[at[c]] for c in
                                                   ("final_split", "patient_id", "side", "view", "abnormality_num"))
        if split not in ("train", "val", "test"):
            sys.exit(f"STOP: {path.name}, line {number}: final_split is not train, val or test")
        new = records.get((kind, "test" if split == "test" else "training", patient, side, view, abnormality))
        if new is None:
            sys.exit(f"STOP: {path.name}, line {number}: this image has no record of its own")
        old = (cells[at["pathology"]], cells[at["label"]])
        if new != old:
            changes.append((kind, split, cells[at["mask_folder_name"]], old[1], new[1]))
            cells[at["pathology"]], cells[at["label"]] = new
            line = ",".join(cells) + line[len(body):]
        out.append(line)
    return "".join(out), changes


def run(csv_dir, splits_dir, out_dir):
    """Computes everything first, then writes. Returns the number of changed rows for each lesion type and split."""
    records = load_records(csv_dir)
    tables, changes = {}, []
    for kind, name in TABLES.items():
        tables[name], found = correct_table(Path(splits_dir) / name, kind, records)
        changes += found
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True)  # stops if the folder exists
    for name, text in tables.items():
        with open(out_dir / name, "x", encoding="utf-8", newline="") as f:
            f.write(text)
    with open(out_dir / "label_changes.csv", "x", encoding="utf-8", newline="") as f:
        table = csv.writer(f)
        table.writerow(["lesion_type", "split", "image", "old_label", "new_label"])
        table.writerows(changes)
    return {key: sum(c[:2] == key for c in changes) for key in STUDY}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_dir", required=True)
    ap.add_argument("--splits_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    counts = run(args.csv_dir, args.splits_dir, args.out_dir)
    for (kind, split), n in counts.items():
        print(f"{kind} {split}: {n} labels changed (study: {STUDY[(kind, split)]})")
    if counts != STUDY:
        print("NOTE: these numbers differ from the study. The input files or the split tables are not the same.")
