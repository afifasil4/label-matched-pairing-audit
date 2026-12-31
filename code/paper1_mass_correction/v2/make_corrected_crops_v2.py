"""Mass-crop correction tool. It rebuilds the 78 mass crops of CBIS-DDSM whose ROI mask has other dimensions than the mammogram. The new
crop is the box of the provider's ROI image in the mammogram, scaled by k about its center (k = 1.0758 in the study). The other crops are
copied unchanged, and norm_stats.txt is computed again from the training crops.

Needs the folder P1_PROJECT_ROOT, which holds breast_fusion/ (raw CBIS-DDSM data, split table, original crops) and
paper1_mask_diagnostic/results_v3/entries.csv (written by diagnostic_v3.py); see REPRODUCIBILITY.md, "Crop tool layout".

BOX CONVENTIONS, used everywhere in this file:
  - Saved tables give INCLUSIVE boxes (y0, y1, x0, x1): the pipeline crops mam[y0:y1+1, x0:x1+1].
  - Inside this tool every box is HALF-OPEN (top, bottom, left, right): the crop is mam[top:bottom, left:right].
  - Scaling works on edges: center = (top + bottom) / 2, size = (bottom - top) * k, new edges = center -/+ size / 2,
    rounded half up (floor(v + 0.5)), then clipped to the image. At k = 1 this is exactly the identity.

MODES (run with: python -I -B make_corrected_crops_v2.py <mode>)
  --preflight --k K --report FILE   Reads the tables, raw mammograms and existing crops. Checks every join, checks each provider box
                                    against its provider ROI image, rebuilds the 30 controls and the current statistics in memory, and
                                    makes the 78 corrected crops in memory. Writes only the report. Writes no crop.
  --template --k K --report FILE --out FOLDER --protocol FILE
                                    Prints an UNSIGNED approval file naming the hashes the build will check. "approved" is false.
  --build --approval FILE           Needs a signed approval file. Writes a NEW folder, never into breast_fusion.

THE APPROVAL FILE is a JSON record in which a person confirms one build with exactly these inputs: it holds k, the output folder and the
SHA-256 of this file, the two tables, the source crops, the preflight report and a protocol file (a text of your own that describes the build).
To make one, run --preflight and read its report, save the output of --template as a JSON file (UTF-8 without a byte-order mark), check it,
set "approved" to true and fill in "approved_by" and "approved_at". The build stops if one of these files changed afterwards; then make a
new record.

This tool opens no model output and no unrelated dataset. It trains nothing.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

PHD = Path(os.environ["P1_PROJECT_ROOT"]) if os.environ.get("P1_PROJECT_ROOT") else None  # required configuration; no default (see REPRODUCIBILITY.md, "Crop tool layout")
ENTRIES_REL = "paper1_mask_diagnostic/results_v3/entries.csv"
RAW_REL = "breast_fusion/data/raw/CBIS-DDSM/manifest-ZkhPvrLo5216730872708713142/CBIS-DDSM"
SPLITS_REL = "data/splits/cbis_masses_splits.csv"
MASSES_REL = "data/processed/cbis_masses"
JOB = "paper1_mass_crop_correction_build"
SIZE = 384
N_TOTAL, N_AFFECTED, N_CONTROLS = 1696, 78, 30
PROVIDER_MIN_CORRELATION = 0.999


def round_half_up(v):
    return math.floor(v + 0.5)


def inclusive_to_half_open(box):
    """Inclusive (y0, y1, x0, x1) to half-open (top, bottom, left, right). Refuses anything that is not a real box."""
    if len(box) != 4:
        raise ValueError(f"a box needs 4 values: {box}")
    for v in box:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"box values must be integers: {box}")
    y0, y1, x0, x1 = (int(v) for v in box)
    if y0 < 0 or x0 < 0 or y1 < y0 or x1 < x0:
        raise ValueError(f"not a valid inclusive box: {box}")
    return y0, y1 + 1, x0, x1 + 1


def scaled_edges(half_open, k):
    """Scale about the center by k and round the edges half up. Not clipped."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, float, np.floating)) or not math.isfinite(k) or k <= 0:
        raise ValueError(f"k must be a positive finite number: {k}")
    top, bottom, left, right = half_open
    if top >= bottom or left >= right:
        raise ValueError(f"empty box: {half_open}")
    cy, cx = (top + bottom) / 2, (left + right) / 2
    half_h, half_w = (bottom - top) * k / 2, (right - left) * k / 2
    return round_half_up(cy - half_h), round_half_up(cy + half_h), round_half_up(cx - half_w), round_half_up(cx + half_w)


def scale_box(half_open, k, height, width):
    """scaled_edges, clipped to the image. Refuses an input box that is not fully inside the image. Returns a half-open box."""
    if height <= 0 or width <= 0:
        raise ValueError(f"bad image size: {height} x {width}")
    top, bottom, left, right = half_open
    if not (0 <= top < bottom <= height and 0 <= left < right <= width):
        raise ValueError(f"box {half_open} is not inside an image of {height} x {width}")
    e = scaled_edges(half_open, k)
    new = (max(0, e[0]), min(height, e[1]), max(0, e[2]), min(width, e[3]))
    if new[0] >= new[1] or new[2] >= new[3]:
        raise ValueError(f"box vanished after scaling: {half_open} k={k}")
    return new


def box_size(b):
    return b[1] - b[0], b[3] - b[2]


def iou_half_open(a, b):
    h, w = min(a[1], b[1]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[2], b[2])
    if h <= 0 or w <= 0:
        return 0.0
    inter = h * w
    return inter / ((a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - inter)


# The image steps below repeat those of src/data/preprocess_cbis.py.
def percentile_window(img, low=1, high=99):
    p_low, p_high = np.percentile(img, low), np.percentile(img, high)
    if p_high <= p_low:
        return img.astype(np.float64)
    return (np.clip(img.astype(np.float64), p_low, p_high) - p_low) / (p_high - p_low)


def crop_like_pipeline(mam, half_open, size=SIZE):
    """The crop, window, uint8 and resize steps of process_single_pair, on a half-open box."""
    top, bottom, left, right = half_open
    if not (0 <= top < bottom <= mam.shape[0] and 0 <= left < right <= mam.shape[1]):
        raise ValueError(f"box {half_open} is not inside the mammogram {mam.shape}")
    crop = mam[top:bottom, left:right].astype(np.float64)
    u8 = (percentile_window(crop) * 255).astype(np.uint8)
    return np.array(Image.fromarray(u8).resize((size, size), Image.BILINEAR))


def pixels_sha256(arr):
    return hashlib.sha256(np.asarray(arr).tobytes()).hexdigest()


def read_largest_dicom(folder):
    """Same choice as read_dicom_largest in the pipeline: the largest array, first in sorted order among equals.
    It differs in one way on purpose: a file that cannot be read stops the tool, where the pipeline skipped it."""
    import pydicom

    files = sorted(Path(folder).rglob("*.dcm"))
    if not files:
        raise ValueError(f"no DICOM in {folder}")
    best, best_size, best_path = None, 0, None
    for p in files:
        a = pydicom.dcmread(str(p)).pixel_array
        if a.shape[0] * a.shape[1] > best_size:
            best, best_size, best_path = a, a.shape[0] * a.shape[1], p
    return best, best_path, len(files)


def read_provider_roi(mask_folder):
    """The provider's ROI image: the one DICOM in the mask folder that is not the largest (as in diagnostic_v3.py). Two or more others stop the tool."""
    import pydicom

    _, largest, _ = read_largest_dicom(mask_folder)
    others = [p for p in sorted(Path(mask_folder).rglob("*.dcm")) if p != largest]
    if len(others) != 1:
        raise ValueError(f"expected exactly one provider ROI in {mask_folder}, found {len(others)}")
    return pydicom.dcmread(str(others[0])).pixel_array


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def read_csv_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_inclusive(text):
    return tuple(int(x) for x in ast.literal_eval(text))


def contained_relpath(rel, prefix=MASSES_REL):
    """The split table's output_path as a clean relative path that must stay inside the masses folder. Refuses anything else."""
    p = PurePosixPath(str(rel).replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or ":" in str(p):
        raise ValueError(f"output path is not a safe relative path: {rel}")
    pre = PurePosixPath(prefix)
    if p.parts[: len(pre.parts)] != pre.parts or len(p.parts) != len(pre.parts) + 3 or p.suffix != ".png":
        raise ValueError(f"output path is outside {prefix}: {rel}")
    return str(p)


def safe_target(out, rel):
    out = Path(out).resolve()
    target = (out / contained_relpath(rel)).resolve()
    if out not in target.parents:
        raise ValueError(f"output path escapes the output folder: {rel}")
    return target


def load_affected(entries_rows, split_rows, n_total=N_TOTAL, n_affected=N_AFFECTED):
    """Returns one verified record per affected entry. Every join must be exact and unique; stops at the first thing that does not fit."""
    if len(split_rows) != n_total:
        raise ValueError(f"expected {n_total} split rows, found {len(split_rows)}")
    by_file = {}
    for r in split_rows:
        name = PurePosixPath(contained_relpath(r["output_path"])).name
        if name in by_file:
            raise ValueError(f"two split rows share the file name {name}")
        by_file[name] = r
    aff = [e for e in entries_rows if e["group"] == "affected_mass"]
    if len(aff) != n_affected or len({e["file"] for e in aff}) != n_affected:
        raise ValueError(f"expected {n_affected} different affected entries, found {len(aff)}")
    out = []
    for e in aff:
        if e["match"] != "native":
            raise ValueError(f"{e['file']}: provider box is not a native match")
        if float(e["other_peak"]) >= float(e["peak"]):
            raise ValueError(f"{e['file']}: provider match is not unique")
        s = by_file.get(e["file"])
        if s is None:
            raise ValueError(f"{e['file']}: not in the split table")
        if f"{s['patient_id']}_{s['side']}_{s['view']}_{s['abnormality_num']}.png" != e["file"]:
            raise ValueError(f"{e['file']}: the split row describes another image")
        if s["final_split"] != e["split"] or s["view"] != e["view"]:
            raise ValueError(f"{e['file']}: split or view disagrees between the tables")
        stem = f"{s['patient_id']}_{s['side']}_{s['view']}"
        if not s["mammo_folder_name"].startswith("Mass-") or not s["mammo_folder_name"].endswith(stem):
            raise ValueError(f"{e['file']}: mammogram folder {s['mammo_folder_name']} does not match")
        if s["mask_folder_name"] != f"{s['mammo_folder_name']}_{s['abnormality_num']}":
            raise ValueError(f"{e['file']}: mask folder {s['mask_folder_name']} does not match")
        rel = contained_relpath(s["output_path"])
        parts = PurePosixPath(rel).parts
        if parts[-3] != s["final_split"] or parts[-2] != ("malignant" if int(s["label"]) == 1 else "benign"):
            raise ValueError(f"{e['file']}: output folder disagrees with the split or the label")
        box = inclusive_to_half_open(parse_inclusive(e["t"]))
        if box_size(box) != (int(float(e["roi_h"])), int(float(e["roi_w"]))):
            raise ValueError(f"{e['file']}: provider box size {box_size(box)} is not the ROI size {e['roi_h']} x {e['roi_w']}")
        out.append(dict(file=e["file"], split=s["final_split"], folder=s["mammo_folder_name"], mask_folder=s["mask_folder_name"], rel=rel, provider_box=box, mam_h=int(float(e["mam_h"])), mam_w=int(float(e["mam_w"]))))
    return out


def inventory(masses_dir, split_rows, root):
    """SHA-256 of every crop named by the split table. The folder must hold exactly those files plus norm_stats.txt."""
    want = {contained_relpath(r["output_path"]) for r in split_rows}
    found = {p.relative_to(root).as_posix() for p in Path(masses_dir).rglob("*") if p.is_file()}
    extra, missing = sorted(found - want - {f"{MASSES_REL}/norm_stats.txt"}), sorted(want - found)
    if extra or missing:
        raise ValueError(f"crop folder does not match the split table: extra {extra[:5]}, missing {missing[:5]}")
    return {rel: sha256_file(Path(root) / rel) for rel in sorted(want)}


def inventory_digest(inv):
    return hashlib.sha256("".join(f"{k}\t{inv[k]}\n" for k in sorted(inv)).encode()).hexdigest().upper()


def norm_stats_text(split_rows, root):
    """Same formula, order and format as the pipeline: training crops only, pixel values / 255."""
    train = [r for r in split_rows if r["final_split"] == "train"]
    pixel_sum, pixel_sq_sum, pixel_count = 0.0, 0.0, 0
    for r in train:
        img = np.array(Image.open(Path(root) / contained_relpath(r["output_path"])).convert("L")).astype(np.float64) / 255.0
        pixel_sum += img.sum()
        pixel_sq_sum += (img ** 2).sum()
        pixel_count += img.size
    mean = pixel_sum / pixel_count
    std = np.sqrt(pixel_sq_sum / pixel_count - mean ** 2)
    return f"mean={mean:.6f}\nstd={std:.6f}\nn_train={len(train)}\n"


def read_stats_text(path):
    return Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")


def preflight(report_path, k, phd=PHD, reader=read_largest_dicom, roi_reader=read_provider_roi, n_total=N_TOTAL, n_affected=N_AFFECTED, n_controls=N_CONTROLS):
    if Path(report_path).exists():
        raise SystemExit(f"STOP: {report_path} exists; reports are never overwritten")
    if phd is None:
        raise SystemExit("REFUSED: set P1_PROJECT_ROOT to the folder that holds breast_fusion/ and paper1_mask_diagnostic/ (see REPRODUCIBILITY.md)")
    bf, raw, entries_path = phd / "breast_fusion", phd / RAW_REL, phd / ENTRIES_REL
    entries, splits = read_csv_rows(entries_path), read_csv_rows(bf / SPLITS_REL)
    aff = load_affected(entries, splits, n_total, n_affected)
    inv = inventory(bf / MASSES_REL, splits, bf)
    rep = {"tool_sha256": sha256_file(__file__), "entries_sha256": sha256_file(entries_path), "splits_sha256": sha256_file(bf / SPLITS_REL), "k": float(k),
           "source_inventory_sha256": inventory_digest(inv), "n_crops": len(inv), "started": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    print(f"tables verified: {len(aff)} affected entries, {len(inv)} crops in the folder, all joins exact and unique")

    by_file = {PurePosixPath(contained_relpath(r["output_path"])).name: r for r in splits}
    ctl = [e for e in entries if e["group"] == "control"]
    if len(ctl) != n_controls:
        raise ValueError(f"expected {n_controls} controls, found {len(ctl)}")
    same = 0
    for e in ctl:
        r = by_file[e["file"]]
        mam, _, _ = reader(raw / r["mammo_folder_name"])
        mine = crop_like_pipeline(mam, inclusive_to_half_open(parse_inclusive(e["crop_used"])))
        same += int(np.array_equal(mine, np.array(Image.open(bf / contained_relpath(r["output_path"])).convert("L"))))
    rep["controls_rebuilt_pixel_identical"] = same
    print(f"controls rebuilt from raw data with the half-open crop step: {same} of {len(ctl)} pixel-identical to the saved crops")
    if same != len(ctl):
        raise SystemExit("STOP: the crop step does not reproduce the pipeline")

    saved_stats, mine_stats = read_stats_text(bf / MASSES_REL / "norm_stats.txt"), norm_stats_text(splits, bf)
    rep["norm_stats_reproduced"] = saved_stats == mine_stats
    print("statistics of the CURRENT crops reproduced exactly:", saved_stats == mine_stats, "|", saved_stats.split())
    if saved_stats != mine_stats:
        raise SystemExit("STOP: the statistics step does not reproduce the pipeline")

    rows = []
    for a in aff:
        mam, path, n_dcm = reader(raw / a["folder"])
        if tuple(mam.shape) != (a["mam_h"], a["mam_w"]):
            raise ValueError(f"{a['file']}: mammogram {mam.shape} is not the size in the table")
        pb = a["provider_box"]
        if pb[1] > mam.shape[0] or pb[3] > mam.shape[1]:
            raise ValueError(f"{a['file']}: provider box is outside the mammogram")
        roi = roi_reader(raw / a["mask_folder"])
        if tuple(roi.shape) != box_size(pb):
            raise ValueError(f"{a['file']}: provider ROI {roi.shape} is not the size of its box {box_size(pb)}")
        at = mam[pb[0]:pb[1], pb[2]:pb[3]].astype(np.float64).ravel()
        corr = float(np.corrcoef(at, roi.astype(np.float64).ravel())[0, 1])
        if not corr >= PROVIDER_MIN_CORRELATION:
            raise SystemExit(f"STOP: {a['file']}: provider ROI correlates {corr} with the mammogram at its box")
        box = scale_box(pb, k, mam.shape[0], mam.shape[1])
        pix = crop_like_pipeline(mam, box)
        if pix.shape != (SIZE, SIZE) or pix.dtype != np.uint8:
            raise ValueError(f"{a['file']}: bad crop {pix.shape} {pix.dtype}")
        old = np.array(Image.open(bf / a["rel"]).convert("L"))
        rows.append(dict(file=a["file"], split=a["split"], provider_box_half_open=pb, provider_correlation=round(corr, 6), box_half_open=box, clipped=scaled_edges(pb, k) != box, dicom_rel=path.relative_to(raw).as_posix(), dicom_sha256=sha256_file(path),
                         dicoms_in_folder=n_dcm, old_png_sha256=inv[a["rel"]], new_pixels_sha256=pixels_sha256(pix), pixels_same_as_old=bool(np.array_equal(pix, old))))
    rep["entries"] = rows
    rep["clipped_by_image_edge"] = sum(r["clipped"] for r in rows)
    rep["pixels_same_as_old_among_affected"] = sum(r["pixels_same_as_old"] for r in rows)
    rep["provider_correlation_min"] = min(r["provider_correlation"] for r in rows)
    rep["splits_of_affected"] = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    rep["finished"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"provider ROI against the mammogram at its box: lowest correlation {rep['provider_correlation_min']} over {len(rows)} entries")
    print(f"corrected crops made in memory: {len(rows)}; clipped by the image edge {rep['clipped_by_image_edge']}; same pixels as the old crop {rep['pixels_same_as_old_among_affected']}; by split {rep['splits_of_affected']}")
    if rep["pixels_same_as_old_among_affected"]:
        raise SystemExit("STOP: a corrected crop equals the misplaced crop")
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print("report:", report_path, "sha256", sha256_file(report_path))
    return rep


def approval_template(report_path, out, protocol, k):
    rep = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if float(rep["k"]) != float(k):
        raise SystemExit(f"STOP: the preflight used k = {rep['k']}, not {k}")
    return {"job": JOB, "approved": False, "approved_by": "", "approved_at": "",
            "statement": "I approve building corrected mass crops once, with exactly these files and this k, into this new folder. This does not approve any training.",
            "k": float(k), "tool_sha256": sha256_file(__file__), "entries_sha256": rep["entries_sha256"], "splits_sha256": rep["splits_sha256"],
            "source_inventory_sha256": rep["source_inventory_sha256"], "preflight_report": str(Path(report_path)), "preflight_report_sha256": sha256_file(report_path),
            "protocol": str(Path(protocol)), "protocol_sha256": sha256_file(protocol), "output_folder": str(Path(out))}


def check_approval(a, phd):
    """Every field must match the files as they are now. Any change after the signature stops the build."""
    bf = phd / "breast_fusion"
    if a.get("job") != JOB:
        raise SystemExit(f"REFUSED: approval is for another job: {a.get('job')}")
    if a.get("approved") is not True or not a.get("approved_by") or not a.get("approved_at"):
        raise SystemExit("REFUSED: the approval is not signed by the author")
    k = a.get("k")
    if isinstance(k, bool) or not isinstance(k, (int, float)) or not math.isfinite(k) or k <= 0:
        raise SystemExit(f"REFUSED: bad k in the approval: {k}")
    checks = {"tool_sha256": __file__, "entries_sha256": phd / ENTRIES_REL, "splits_sha256": bf / SPLITS_REL, "preflight_report_sha256": a.get("preflight_report", ""), "protocol_sha256": a.get("protocol", "")}
    for field, path in checks.items():
        if not path or not Path(path).is_file():
            raise SystemExit(f"REFUSED: {field}: file not found: {path}")
        if sha256_file(path) != a.get(field):
            raise SystemExit(f"REFUSED: {field} changed after signing")
    rep = json.loads(Path(a["preflight_report"]).read_text(encoding="utf-8"))
    if float(rep["k"]) != float(k):
        raise SystemExit("REFUSED: the preflight used another k")
    if rep["source_inventory_sha256"] != a.get("source_inventory_sha256"):
        raise SystemExit("REFUSED: the inventory in the approval is not the preflight's")
    if not a.get("output_folder"):
        raise SystemExit("REFUSED: no output folder in the approval")
    out = Path(a["output_folder"]).resolve()
    if out.exists() or Path(str(out) + ".partial").exists():
        raise SystemExit(f"REFUSED: the output folder must be new: {out}")
    if bf.resolve() == out or bf.resolve() in out.parents:
        raise SystemExit("REFUSED: the output folder is inside breast_fusion")
    return rep, out


def build(approval_path, phd=PHD, reader=read_largest_dicom, n_total=N_TOTAL, n_affected=N_AFFECTED):
    if phd is None:
        raise SystemExit("REFUSED: set P1_PROJECT_ROOT to the folder that holds breast_fusion/ and paper1_mask_diagnostic/ (see REPRODUCIBILITY.md)")
    a = json.loads(Path(approval_path).read_text(encoding="utf-8"))
    rep, out = check_approval(a, phd)
    k = float(a["k"])
    bf, raw = phd / "breast_fusion", phd / RAW_REL
    entries, splits = read_csv_rows(phd / ENTRIES_REL), read_csv_rows(bf / SPLITS_REL)
    aff = load_affected(entries, splits, n_total, n_affected)
    old_inv = inventory(bf / MASSES_REL, splits, bf)
    if inventory_digest(old_inv) != rep["source_inventory_sha256"]:
        raise SystemExit("REFUSED: the source crops changed after the preflight")
    expected = {r["file"]: r for r in rep["entries"]}
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = Path(str(out) + ".partial")
    tmp.mkdir(parents=True)  # a failed build stays here for inspection and is never reused
    shutil.copytree(bf / MASSES_REL, tmp / MASSES_REL)
    (tmp / "data/splits").mkdir(parents=True)
    shutil.copy2(bf / SPLITS_REL, tmp / SPLITS_REL)
    rows = []
    for e in aff:
        mam, path, _ = reader(raw / e["folder"])
        ex = expected[e["file"]]
        if sha256_file(path) != ex["dicom_sha256"]:
            raise SystemExit(f"STOP: {e['file']}: mammogram file is not the one in the preflight")
        box = scale_box(e["provider_box"], k, mam.shape[0], mam.shape[1])
        if list(box) != list(ex["box_half_open"]):
            raise SystemExit(f"STOP: {e['file']}: box differs from the preflight")
        pix = crop_like_pipeline(mam, box)
        if pixels_sha256(pix) != ex["new_pixels_sha256"]:
            raise SystemExit(f"STOP: {e['file']}: pixels differ from the preflight")
        target = safe_target(tmp, e["rel"])
        Image.fromarray(pix).save(target)
        rows.append(dict(file=e["file"], rel=e["rel"], split=e["split"], provider_box_half_open=str(tuple(e["provider_box"])), box_half_open=str(box), clipped=ex["clipped"], dicom_sha256=ex["dicom_sha256"], old_png_sha256=old_inv[e["rel"]], new_png_sha256=sha256_file(target)))

    new_inv = inventory(tmp / MASSES_REL, splits, tmp)
    changed = sorted(r for r in old_inv if old_inv[r] != new_inv[r])
    if changed != sorted(e["rel"] for e in aff):
        raise SystemExit(f"STOP: changed files are not exactly the affected ones: {len(changed)} changed")
    identical = sum(old_inv[r] == new_inv[r] for r in old_inv)
    if identical != len(old_inv) - len(aff):
        raise SystemExit(f"STOP: {identical} unchanged crops, expected {len(old_inv) - len(aff)}")

    old_stats, new_stats = read_stats_text(bf / MASSES_REL / "norm_stats.txt"), norm_stats_text(splits, tmp)
    (tmp / MASSES_REL / "norm_stats.txt").write_text(new_stats, encoding="utf-8")
    with open(tmp / "corrected_entries.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(tmp / "unchanged_inventory.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rel", "sha256"])
        w.writerows((r, new_inv[r]) for r in sorted(new_inv) if r not in set(changed))
    (tmp / "approval_used.json").write_text(json.dumps(a, indent=1), encoding="utf-8", newline="\n")
    manifest = {"job": JOB, "started": started, "finished": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "k": k, "tool_sha256": sha256_file(__file__), "approval_sha256": sha256_file(approval_path), "n_changed": len(changed), "n_identical_to_source": identical,
                "old_inventory_sha256": inventory_digest(old_inv), "new_inventory_sha256": inventory_digest(new_inv), "corrected_entries_sha256": sha256_file(tmp / "corrected_entries.csv"), "unchanged_inventory_sha256": sha256_file(tmp / "unchanged_inventory.csv"),
                "norm_stats_old": old_stats, "norm_stats_new": new_stats, "norm_stats_sha256": sha256_file(tmp / MASSES_REL / "norm_stats.txt"), "note": "New statistics change the numbers fed to every mass model, including the unchanged images."}
    (tmp / "completion_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, out)
    print(f"built: {len(changed)} corrected crops, {identical} identical to the source, in {out}")
    print("completion manifest sha256", sha256_file(out / "completion_manifest.json"))
    return manifest


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--report")
    ap.add_argument("--approval")
    ap.add_argument("--out")
    ap.add_argument("--protocol")
    ap.add_argument("--k", type=float)
    args = ap.parse_args()
    if args.preflight:
        preflight(args.report, args.k)
    elif args.template:
        print(json.dumps(approval_template(args.report, args.out, args.protocol, args.k), indent=1))
    elif args.build:
        build(args.approval)
    else:
        ap.print_help()
