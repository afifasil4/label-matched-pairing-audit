"""
Audit of CBIS-DDSM ROI masks whose DICOM size differs from the mammogram. It changes no image.

src/data/preprocess_cbis.py takes the lesion crop box from the mask's pixel coordinates and applies it to the
mammogram without rescaling. When a mask is stored at a different resolution, the crop may be displaced. For every
image entry (one row per lesion and view, so CC and MLO count separately) in the CBIS-DDSM split files this script
compares the mask and mammogram dimensions (DICOM Rows/Columns), and for the mismatched ones estimates the share of the
rescaled mask box (mask box scaled by the dimension ratio, i.e. ASSUMING proportional alignment) that lies inside the
crop actually taken (mask box padded by 10%, clipped). Parses uncompressed DICOM headers and pixel data directly.

Limits:
  - lesion_share_in_crop is a box-overlap estimate under an assumed proportional alignment, not measured lesion-pixel
    coverage and not a verified registration, so it is not a coverage result;
  - pad_clip pads by int((max - min + 1) * 0.10), whereas preprocess_cbis.pad_and_clip_bbox uses int((max - min) *
    0.10): up to one pixel of padding difference.
  The dimension counts and ratios do not depend on either point.

Outputs (in Paper1/generated/, which must exist): cbis_mask_scale_audit.csv (one row per mismatched image entry: task,
split, label, patient, file, size ratios, estimated share) and affected_mass_test_images.csv (file names of the
mismatched mass test images, used by scripts/sensitivity_mass_crops.py).

Usage (from breast_fusion/):
  python scripts/audit_cbis_mask_scale.py data/raw/CBIS-DDSM/manifest-ZkhPvrLo5216730872708713142/CBIS-DDSM
"""

import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def tag_u16(data, tag):
    i = data.find(tag + b"US")
    if i < 0:
        i = data.find(tag + b"\x02\x00\x00\x00")
    return struct.unpack("<H", data[i + 8:i + 10])[0]


def dims(path):
    data = path.read_bytes()[:200000]
    return tag_u16(data, b"\x28\x00\x10\x00"), tag_u16(data, b"\x28\x00\x11\x00")


def read_mask(path):
    data = path.read_bytes()
    rows, cols = tag_u16(data, b"\x28\x00\x10\x00"), tag_u16(data, b"\x28\x00\x11\x00")
    bits = tag_u16(data, b"\x28\x00\x00\x01")
    i = data.rfind(b"\xe0\x7f\x10\x00")
    if data[i + 4:i + 6] in (b"OW", b"OB"):
        length, start = struct.unpack("<I", data[i + 8:i + 12])[0], i + 12
    else:
        length, start = struct.unpack("<I", data[i + 4:i + 8])[0], i + 8
    if length == 0xFFFFFFFF:
        raise ValueError(f"compressed pixel data: {path}")
    dtype = np.uint8 if bits == 8 else np.uint16
    return np.frombuffer(data[start:start + rows * cols * (bits // 8)], dtype=dtype).reshape(rows, cols)


def largest(folder):  # by file size; for these uncompressed folders this equals the pipeline's largest pixel array
    return max(folder.rglob("*.dcm"), key=lambda p: p.stat().st_size)


def pad_clip(b, h, w, r=0.10):  # approximates pad_and_clip_bbox in src/data/preprocess_cbis.py (box size +1; see docstring)
    y0, y1, x0, x1 = b
    ph, pw = int((y1 - y0 + 1) * r), int((x1 - x0 + 1) * r)
    return max(0, y0 - ph), min(h - 1, y1 + ph), max(0, x0 - pw), min(w - 1, x1 + pw)


def area(b):
    return max(0, b[1] - b[0] + 1) * max(0, b[3] - b[2] + 1)


def main():
    root = Path(sys.argv[1])
    rows = []
    for task in ("cbis_calcs", "cbis_masses"):
        d = pd.read_csv(f"data/splits/{task}_splits.csv")
        for _, r in d.iterrows():
            mp, kp = largest(root / r["mammo_folder_name"]), largest(root / r["mask_folder_name"])
            (mh, mw), (kh, kw) = dims(mp), dims(kp)
            if (mh, mw) == (kh, kw):
                continue
            ys, xs = np.nonzero(read_mask(kp))
            b = (ys.min(), ys.max(), xs.min(), xs.max())
            used = pad_clip(b, mh, mw)
            true = (int(b[0] * mh / kh), int(b[1] * mh / kh), int(b[2] * mw / kw), int(b[3] * mw / kw))
            inter = (max(true[0], used[0]), min(true[1], used[1]), max(true[2], used[2]), min(true[3], used[3]))
            rows.append({"task": task, "split": r["final_split"], "label": int(r["label"]),
                         "patient_id": r["patient_id"], "file": Path(r["output_path"]).name,
                         "mask_scale_rows": kh / mh, "mask_scale_cols": kw / mw,
                         "lesion_share_in_crop": area(inter) / area(true)})
    x = pd.DataFrame(rows)
    out = Path("Paper1/generated")
    x.to_csv(out / "cbis_mask_scale_audit.csv", index=False)
    x.query("task == 'cbis_masses' and split == 'test'")[["file"]].to_csv(out / "affected_mass_test_images.csv",
                                                                         index=False)
    for (task, split), g in x.groupby(["task", "split"]):
        print(f"{task} {split}: {len(g)} mismatched (scale {g.mask_scale_rows.min():.3f}-{g.mask_scale_rows.max():.3f}); "
              f"lesion share in crop median {g.lesion_share_in_crop.median():.2f}, <0.5: "
              f"{int((g.lesion_share_in_crop < 0.5).sum())}, 0: {int((g.lesion_share_in_crop == 0).sum())}")


if __name__ == "__main__":
    main()
