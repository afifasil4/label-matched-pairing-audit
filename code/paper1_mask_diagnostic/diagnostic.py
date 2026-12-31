"""Crop-placement diagnostic, version 1 (protocols/DIAGNOSTIC_PROTOCOL.md): for CBIS-DDSM entries whose ROI mask and mammogram differ in dimensions, and for 30 mass controls, it locates the
provider's ROI image in the mammogram and compares that place with the crop that the pipeline used.

Needs the raw CBIS-DDSM download, the split tables and the saved crops under the breast_fusion folder (P1_BREAST_FUSION; default ../breast_fusion). Only reads there; opens no model, prediction or result file.
Writes entries.csv, summary.json and overlays/ to a new folder (P1_MASK_DIAG_OUT; default results/ beside this file). The list, summary.json and the overlay names hold dataset identifiers.
Run from this folder (-B: no bytecode is written into breast_fusion):
Usage: python -I -B diagnostic.py --selftest | python -I -B diagnostic.py --run"""
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

BF = Path(os.environ.get("P1_BREAST_FUSION", Path(__file__).resolve().parents[1] / "breast_fusion"))
ROOT = BF / "data/raw/CBIS-DDSM/manifest-ZkhPvrLo5216730872708713142/CBIS-DDSM"
OUT = Path(os.environ.get("P1_MASK_DIAG_OUT", Path(__file__).resolve().parent / "results"))
sys.path.insert(0, str(BF))
from src.data.preprocess_cbis import get_tight_bbox, pad_and_clip_bbox, process_single_pair, read_dicom_largest  # noqa: E402

NATIVE_MIN, RESCALED_MIN, PEAK_MARGIN, CENTER_TOL, BOUNDARY_TOL, CONTROL_MIN = 0.95, 0.90, 0.05, 5.0, 1, 27


def header_dims(path):
    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    return int(ds.Rows), int(ds.Columns)


def selected(folder):
    """The pipeline's selection from headers: the largest pixel array over sorted paths (the first one on a tie)."""
    best, size = None, 0
    for p in sorted(Path(folder).rglob("*.dcm")):
        h, w = header_dims(p)
        if h * w > size:
            best, size = p, h * w
    return best


def locate(full, tmpl):
    """Normalized cross-correlation. Returns (peak, y, x, best other peak), or None if the template cannot be matched."""
    th, tw = tmpl.shape
    if th > full.shape[0] or tw > full.shape[1] or th < 3 or tw < 3 or float(tmpl.std()) == 0.0:
        return None
    res = cv2.matchTemplate(full.astype(np.float32), tmpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    y, x = np.unravel_index(int(np.argmax(res)), res.shape)
    peak = float(res[y, x])
    other = res.copy()
    other[max(0, y - th // 2):y + th // 2 + 1, max(0, x - tw // 2):x + tw // 2 + 1] = -1.0
    return peak, int(y), int(x), float(other.max())


def center(b):
    return (b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0


def close(a, b, tol=CENTER_TOL):
    ca, cb = center(a), center(b)
    return abs(ca[0] - cb[0]) <= tol and abs(ca[1] - cb[1]) <= tol


def mapping_verdict(t, u, s):
    if t is None:
        return "unresolved"
    near_u, near_s = close(t, u), close(t, s)
    return "both" if near_u and near_s else "identity" if near_u else "proportional" if near_s else "neither"


def boundary_diff(a, b):
    return max(abs(int(x) - int(y)) for x, y in zip(a, b))


def confirmed(mapping, padded_u, padded_s):
    return mapping in ("proportional", "both") and boundary_diff(padded_u, padded_s) > BOUNDARY_TOL


def retention(mask, shape, crop):
    """c: the share of nonzero mask pixels, resized to the mammogram by nearest neighbor, inside the crop."""
    m = cv2.resize((mask > 0).astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    y0, y1, x0, x1 = crop
    total = int(m.sum())
    return float(m[y0:y1 + 1, x0:x1 + 1].sum()) / total if total else math.nan


def cbin(c):
    if c is None or (isinstance(c, float) and math.isnan(c)):
        return "not computed"
    return "c=0" if c == 0 else "0<c<0.50" if c < 0.5 else "0.50<=c<0.95" if c < 0.95 else "c>=0.95"


def global_outcome(control_ok, n_control, statuses):
    """statuses: the (mapping, is_confirmed) pairs of the affected mass entries."""
    if control_ok < CONTROL_MIN:
        return "UNRESOLVED (method check failed)"
    if any(c for _, c in statuses):
        return "DEFECT CONFIRMED"
    if statuses and all(m == "identity" for m, _ in statuses):
        return "DEFECT NOT CONFIRMED"
    return "UNRESOLVED"


def boxes(mask_bbox, mh, mw, kh, kw):
    y0, y1, x0, x1 = [int(v) for v in mask_bbox]
    u = (y0, y1, x0, x1)
    s = (y0 * mh / kh, y1 * mh / kh, x0 * mw / kw, x1 * mw / kw)
    return u, s


def selftest():
    rng = np.random.default_rng(1)
    full = cv2.GaussianBlur(rng.integers(0, 65000, (900, 700)).astype(np.float32), (9, 9), 0)
    tm = full[300:420, 200:360].copy()
    r = locate(full, tm)
    ok1 = r is not None and r[0] > 0.999 and (r[1], r[2]) == (300, 200) and r[3] < 0.95
    flat = np.ones((50, 50), np.float32)
    ok2 = locate(full, flat) is None and locate(full[:10, :10], tm) is None
    u, s = boxes((100, 200, 100, 200), 1000, 1000, 870, 870)
    t = (round(s[0]), round(s[1]), round(s[2]), round(s[3]))
    ok3 = mapping_verdict(t, u, s) == "proportional" and mapping_verdict(u, u, s) == "identity" and mapping_verdict((600, 700, 600, 700), u, s) == "neither" and mapping_verdict(None, u, s) == "unresolved"
    u2, s2 = boxes((2, 6, 2, 6), 1000, 1000, 870, 870)
    ok4 = mapping_verdict(u2, u2, s2) == "both"
    pu = pad_and_clip_bbox(u, 1000, 1000)
    ps = pad_and_clip_bbox(tuple(round(v) for v in s), 1000, 1000)
    ok5 = confirmed("proportional", pu, ps) and not confirmed("identity", pu, ps) and not confirmed("neither", pu, ps) and not confirmed("both", pu, pu)
    m = np.zeros((870, 870), np.uint8)
    m[100:201, 100:201] = 255
    ok6 = retention(m, (1000, 1000), (0, 999, 0, 999)) == 1.0 and retention(m, (1000, 1000), (0, 10, 0, 10)) == 0.0
    ok7 = [cbin(0.0), cbin(0.2), cbin(0.6), cbin(0.99), cbin(float("nan"))] == ["c=0", "0<c<0.50", "0.50<=c<0.95", "c>=0.95", "not computed"]
    ok8 = global_outcome(26, 30, [("proportional", True)]).startswith("UNRESOLVED") and global_outcome(30, 30, [("proportional", True), ("identity", False)]) == "DEFECT CONFIRMED" \
        and global_outcome(30, 30, [("identity", False)]) == "DEFECT NOT CONFIRMED" and global_outcome(30, 30, [("neither", False)]) == "UNRESOLVED"
    results = [ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8]
    print("selftest:", results)
    return all(results)


def draw(full, crop, t, mapped, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    f = max(full.shape) / 1000.0
    small = cv2.resize(full.astype(np.float32), (int(full.shape[1] / f), int(full.shape[0] / f)), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(small, [1, 99])
    fig, ax = plt.subplots(figsize=(4, 5), dpi=110)
    ax.imshow(np.clip((small - lo) / max(hi - lo, 1e-6), 0, 1), cmap="gray")
    for b, col, ls in ((crop, "red", "-"), (t, "lime", "-"), (mapped, "deepskyblue", "--")):
        if b is not None:
            ax.add_patch(Rectangle((b[2] / f, b[0] / f), (b[3] - b[2]) / f, (b[1] - b[0]) / f, fill=False, ec=col, ls=ls, lw=1.2))
    ax.set_axis_off()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def process(row, group, ov_dir):
    mf, kf = ROOT / row["mammo_folder_name"], ROOT / row["mask_folder_name"]
    rec = dict(group=group, split=row["final_split"], file=Path(str(row["output_path"]).replace("\\", "/")).name, view=row["view"], mapping="unresolved", confirmed=False, note="")
    mam, mp = read_dicom_largest(mf)
    mask, kp = read_dicom_largest(kf)
    mh, mw, kh, kw = *mam.shape, *mask.shape
    size_choice = max(Path(kf).rglob("*.dcm"), key=lambda p: p.stat().st_size)
    size_choice_m = max(Path(mf).rglob("*.dcm"), key=lambda p: p.stat().st_size)
    n_values = int(np.unique(mask).size)
    others = [p for p in sorted(Path(kf).rglob("*.dcm")) if p != kp]
    rec.update(mam_h=mh, mam_w=mw, mask_h=kh, mask_w=kw, scale_rows=kh / mh, scale_cols=kw / mw, mask_values=n_values, mask_binary=n_values <= 2,
               selection_equals_filesize=(size_choice == kp and size_choice_m == mp), n_other_dicom=len(others))
    patch, ok, info = process_single_pair(str(mf), str(kf), 384)
    saved = np.array(cv2.imread(str(BF / str(row["output_path"]).replace("\\", "/")), cv2.IMREAD_UNCHANGED))
    rec["method"] = info.get("method")
    rec["png_reproduced"] = bool(ok and saved.size and patch.shape == saved.shape and np.array_equal(patch, saved))
    rec["png_diff_pixels"] = int((patch != saved).sum()) if ok and saved.size and patch.shape == saved.shape else -1
    bbox = get_tight_bbox(mask)
    if bbox is None:
        rec["note"] = "empty mask"
        return rec
    u, s = boxes(bbox, mh, mw, kh, kw)
    padded_u = tuple(int(v) for v in pad_and_clip_bbox(u, mh, mw))
    padded_s = tuple(int(v) for v in pad_and_clip_bbox(tuple(round(v) for v in s), mh, mw))
    rec.update(u=str(u), s=str(tuple(round(v, 1) for v in s)), crop_used=str(padded_u), crop_mapped=str(padded_s), boundary_diff=boundary_diff(padded_u, padded_s),
               crop_equals_pipeline=tuple(int(v) for v in info.get("bbox_padded", ())) == padded_u)
    t = None
    if n_values > 2:
        rec["note"] = "the selected mask is not binary"
    elif not others:
        rec["note"] = "no provider ROI image"
    else:
        roi = pydicom.dcmread(str(others[0])).pixel_array
        rec.update(roi_h=int(roi.shape[0]), roi_w=int(roi.shape[1]), roi_values=int(np.unique(roi).size))
        found = locate(mam, roi)
        scale_used = 1.0
        valid = bool(found and found[0] >= NATIVE_MIN and found[0] - found[3] >= PEAK_MARGIN)
        if not valid and (kh, kw) != (mh, mw):
            rs = cv2.resize(roi.astype(np.float32), (max(3, round(roi.shape[1] * mw / kw)), max(3, round(roi.shape[0] * mh / kh))), interpolation=cv2.INTER_LINEAR)
            alt = locate(mam, rs)
            if alt and alt[0] >= RESCALED_MIN and alt[0] - alt[3] >= PEAK_MARGIN:
                found, roi, scale_used, valid = alt, rs, kh / mh, True
        if found:
            rec.update(peak=round(found[0], 4), other_peak=round(found[3], 4), roi_scale=round(scale_used, 4))
        if valid:
            t = (found[1], found[1] + roi.shape[0] - 1, found[2], found[2] + roi.shape[1] - 1)
            rec["t"] = str(t)
        else:
            rec["note"] = "no valid match"
    if t is not None and rec["mask_binary"]:
        cu, cs, ct = center(u), center(s), center(t)
        rec.update(center_off_u=round(max(abs(ct[0] - cu[0]), abs(ct[1] - cu[1])), 1), center_off_s=round(max(abs(ct[0] - cs[0]), abs(ct[1] - cs[1])), 1))
        rec["mapping"] = mapping_verdict(t, u, s)
        rec["confirmed"] = confirmed(rec["mapping"], padded_u, padded_s)
        if rec["mapping"] == "proportional":
            rec["c"] = round(retention(mask, mam.shape, padded_u), 4)
        elif rec["mapping"] == "identity":
            rec["c"] = 1.0
    rec["c_bin"] = cbin(rec.get("c"))
    draw(mam, padded_u, t, padded_s if rec["mapping"] in ("proportional", "both") else None, ov_dir / f"{group}_{rec['file']}")
    return rec


def choose_controls(df):
    rng = np.random.default_rng(2026)
    picks = []
    for split in ("train", "val", "test"):
        sub = df[df.final_split == split].sort_values("output_path")
        idx = rng.permutation(len(sub))
        strata = {}
        for i in idx:
            r = sub.iloc[int(i)]
            strata.setdefault((r["view"], int(r["label"])), []).append(r)
        keys, n = sorted(strata), 0
        while n < 10 and any(strata[k] for k in keys):
            for k in keys:
                if strata[k] and n < 10:
                    picks.append(strata[k].pop(0))
                    n += 1
    return picks


def run():
    OUT.mkdir(parents=True, exist_ok=False)
    ov = OUT / "overlays"
    ov.mkdir()
    t0 = datetime.now()
    tasks = {}
    for task in ("cbis_masses", "cbis_calcs"):
        d = pd.read_csv(BF / f"data/splits/{task}_splits.csv", dtype={"abnormality_num": str})
        same = []
        for _, r in d.iterrows():
            same.append(header_dims(selected(ROOT / r["mammo_folder_name"])) == header_dims(selected(ROOT / r["mask_folder_name"])))
        d["same_dims"] = same
        tasks[task] = d
        print(task, "entries", len(d), "| mismatched", int((~d["same_dims"]).sum()), datetime.now().strftime("%H:%M:%S"), flush=True)
    mass, calc = tasks["cbis_masses"], tasks["cbis_calcs"]
    plan = [(r, "affected_mass") for _, r in mass[~mass.same_dims].iterrows()] + [(r, "calc") for _, r in calc[~calc.same_dims].iterrows()] + [(r, "control") for r in choose_controls(mass[mass.same_dims])]
    rows = []
    for i, (r, g) in enumerate(plan, 1):
        try:
            rows.append(process(r, g, ov))
        except Exception as e:  # noqa: BLE001 - an entry that cannot be processed stays unresolved and is reported
            rows.append(dict(group=g, split=r["final_split"], file=Path(str(r["output_path"]).replace("\\", "/")).name, mapping="unresolved", confirmed=False, note=f"error: {type(e).__name__}", c_bin="not computed"))
        if i % 10 == 0:
            print(i, "of", len(plan), datetime.now().strftime("%H:%M:%S"), flush=True)
    x = pd.DataFrame(rows)
    x.to_csv(OUT / "entries.csv", index=False)
    aff, ctl, cal = x[x.group == "affected_mass"], x[x.group == "control"], x[x.group == "calc"]
    control_ok = int(ctl.mapping.isin(["identity", "both"]).sum())
    outcome = global_outcome(control_ok, len(ctl), list(zip(aff.mapping, aff.confirmed)))
    summary = dict(started=t0.isoformat(timespec="seconds"), finished=datetime.now().isoformat(timespec="seconds"), outcome=outcome, method_check=dict(passing=control_ok, of=len(ctl), required=CONTROL_MIN),
                   affected_mass=dict(entries=len(aff), by_split=aff.split.value_counts().to_dict(), mapping=aff.mapping.value_counts().to_dict(), confirmed=int(aff.confirmed.sum()),
                                      confirmed_by_split=aff[aff.confirmed].split.value_counts().to_dict(), c_bins=aff.c_bin.value_counts().to_dict(),
                                      c_median=float(aff.c.median()) if "c" in aff and aff.c.notna().any() else None, c_min=float(aff.c.min()) if "c" in aff and aff.c.notna().any() else None,
                                      c_max=float(aff.c.max()) if "c" in aff and aff.c.notna().any() else None, unresolved_notes=aff[aff.mapping == "unresolved"].note.value_counts().to_dict()),
                   calcifications=x[x.group == "calc"][["file", "mapping", "confirmed", "scale_rows", "scale_cols", "boundary_diff", "note"]].to_dict("records") if len(cal) else [],
                   controls=dict(entries=len(ctl), by_split=ctl.split.value_counts().to_dict(), mapping=ctl.mapping.value_counts().to_dict(), center_off_u_max=float(ctl.center_off_u.max()) if "center_off_u" in ctl and ctl.center_off_u.notna().any() else None),
                   reproduction=dict(png_reproduced=int(x.png_reproduced.fillna(False).sum()), of=len(x), selection_equals_filesize=int(x.selection_equals_filesize.fillna(False).sum())),
                   all_masks_binary=bool(x.mask_binary.fillna(False).all()), method_values=x.method.value_counts().to_dict() if "method" in x else {})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    if "--run" in sys.argv:
        run()
