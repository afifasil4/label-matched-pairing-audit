"""Crop-placement diagnostic, version 2 (protocols/DIAGNOSTIC_PROTOCOL_v2_amendment.md). Same entries, boxes and rules as diagnostic.py; only the test of a valid match changes: at native scale, the
provider's ROI image must equal the mammogram pixel for pixel.

Needs the same data as diagnostic.py, only reads there, and also reads entries.csv and summary.json of version 1 from the folder results/ that lies beside its own output folder.
Writes entries.csv, summary.json and overlays/ to a new folder (P1_MASK_DIAG_OUT_V2; default results_v2/ beside this file). Run from this folder:
Usage: python -I -B diagnostic_v2.py --selftest | python -I -B diagnostic_v2.py --run"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostic as D  # noqa: E402

OUT = Path(os.environ.get("P1_MASK_DIAG_OUT_V2", Path(__file__).resolve().parent / "results_v2"))


def locate_exact(full, tmpl, k=50):
    """Returns (y, x) if the template equals the image exactly at one of the k lowest squared-difference positions, else None."""
    h, w = tmpl.shape
    if h > full.shape[0] or w > full.shape[1] or h < 3 or w < 3 or int(tmpl.max()) == int(tmpl.min()):
        return None
    res = cv2.matchTemplate(full.astype(np.float32), tmpl.astype(np.float32), cv2.TM_SQDIFF)
    flat = res.ravel()
    k = min(k, flat.size)
    for i in np.argpartition(flat, k - 1)[:k][np.argsort(flat[np.argpartition(flat, k - 1)[:k]])]:
        y, x = np.unravel_index(int(i), res.shape)
        if np.array_equal(full[y:y + h, x:x + w], tmpl):
            return int(y), int(x)
    return None


def locate_rescaled(full, tmpl):
    """v1's rescaled search, on the correlation map with flat positions removed. Returns (peak, y, x, best other) or None."""
    h, w = tmpl.shape
    if h > full.shape[0] or w > full.shape[1] or float(tmpl.std()) == 0.0:
        return None
    f, t = full.astype(np.float32), tmpl.astype(np.float32)
    res = np.nan_to_num(cv2.matchTemplate(f, t, cv2.TM_CCOEFF_NORMED), nan=-1.0, posinf=-1.0, neginf=-1.0)
    mean = cv2.boxFilter(f, cv2.CV_64F, (w, h), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    sq = cv2.boxFilter(f.astype(np.float64) ** 2, cv2.CV_64F, (w, h), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    var = (sq - mean ** 2)[:res.shape[0], :res.shape[1]]
    res[var < 0.001 * float(t.var())] = -1.0
    y, x = np.unravel_index(int(np.argmax(res)), res.shape)
    peak = float(res[y, x])
    other = res.copy()
    other[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = -1.0
    return peak, int(y), int(x), float(other.max())


def box_share(t, crop):
    y0, y1 = max(t[0], crop[0]), min(t[1], crop[1])
    x0, x1 = max(t[2], crop[2]), min(t[3], crop[3])
    inter = max(0, y1 - y0 + 1) * max(0, x1 - x0 + 1)
    return inter / ((t[1] - t[0] + 1) * (t[3] - t[2] + 1))


def selftest():
    rng = np.random.default_rng(3)
    full = rng.integers(0, 60000, (800, 600), dtype=np.uint16)
    full[:300, :] = 0
    tm = full[500:620, 200:330].copy()
    ok1 = locate_exact(full, tm) == (500, 200)
    other = tm.copy()
    other[0, 0] = (int(other[0, 0]) + 1) % 60000
    ok2 = locate_exact(full, other) is None
    ok3 = locate_exact(full, np.zeros((50, 50), np.uint16)) is None
    smooth = cv2.GaussianBlur(rng.integers(0, 60000, (800, 600)).astype(np.float32), (9, 9), 0)
    smooth[:300, :] = 0
    r = locate_rescaled(smooth, smooth[500:620, 200:330].copy())
    ok4 = r is not None and (r[1], r[2]) == (500, 200) and r[0] > 0.99 and r[3] < 0.99
    ok5 = box_share((10, 19, 10, 19), (0, 100, 0, 100)) == 1.0 and box_share((10, 19, 10, 19), (200, 300, 0, 100)) == 0.0 and box_share((0, 9, 0, 9), (0, 4, 0, 9)) == 0.5
    print("selftest v2:", [ok1, ok2, ok3, ok4, ok5])
    return all((ok1, ok2, ok3, ok4, ok5))


def process(row, group, ov_dir):
    mf, kf = D.ROOT / row["mammo_folder_name"], D.ROOT / row["mask_folder_name"]
    rec = dict(group=group, split=row["final_split"], file=Path(str(row["output_path"]).replace("\\", "/")).name, view=row["view"], label_hidden_in_overlay=True, mapping="unresolved", confirmed=False, note="", match="none")
    mam, _ = D.read_dicom_largest(mf)
    mask, kp = D.read_dicom_largest(kf)
    mh, mw, kh, kw = *mam.shape, *mask.shape
    others = [p for p in sorted(Path(kf).rglob("*.dcm")) if p != kp]
    n_values = int(np.unique(mask).size)
    rec.update(mam_h=mh, mam_w=mw, mask_h=kh, mask_w=kw, scale_rows=kh / mh, scale_cols=kw / mw, mask_binary=n_values <= 2)
    bbox = D.get_tight_bbox(mask)
    u, s = D.boxes(bbox, mh, mw, kh, kw)
    padded_u = tuple(int(v) for v in D.pad_and_clip_bbox(u, mh, mw))
    padded_s = tuple(int(v) for v in D.pad_and_clip_bbox(tuple(round(v) for v in s), mh, mw))
    rec.update(u=str(u), s=str(tuple(round(v, 1) for v in s)), crop_used=str(padded_u), crop_mapped=str(padded_s), boundary_diff=D.boundary_diff(padded_u, padded_s))
    t = None
    if n_values > 2:
        rec["note"] = "the selected mask is not binary"
    elif not others:
        rec["note"] = "no provider ROI image"
    else:
        roi = pydicom.dcmread(str(others[0])).pixel_array
        rec.update(roi_h=int(roi.shape[0]), roi_w=int(roi.shape[1]))
        hit = locate_exact(mam, roi)
        if hit is not None:
            rec["match"] = "exact"
            t = (hit[0], hit[0] + roi.shape[0] - 1, hit[1], hit[1] + roi.shape[1] - 1)
        elif (kh, kw) != (mh, mw):
            rs = cv2.resize(roi.astype(np.float32), (max(3, round(roi.shape[1] * mw / kw)), max(3, round(roi.shape[0] * mh / kh))), interpolation=cv2.INTER_LINEAR)
            alt = locate_rescaled(mam, rs)
            if alt:
                rec.update(peak=round(alt[0], 4), other_peak=round(alt[3], 4))
            if alt and alt[0] >= D.RESCALED_MIN and alt[0] - alt[3] >= D.PEAK_MARGIN:
                rec["match"] = "rescaled approximate"
                t = (alt[1], alt[1] + rs.shape[0] - 1, alt[2], alt[2] + rs.shape[1] - 1)
        if t is None:
            rec["note"] = "no valid match"
    if t is not None and rec["mask_binary"]:
        cu, cs, ct = D.center(u), D.center(s), D.center(t)
        rec.update(t=str(t), center_off_u=round(max(abs(ct[0] - cu[0]), abs(ct[1] - cu[1])), 1), center_off_s=round(max(abs(ct[0] - cs[0]), abs(ct[1] - cs[1])), 1), roi_share=round(box_share(t, padded_u), 4),
                   roi_center_in_crop=bool(padded_u[0] <= ct[0] <= padded_u[1] and padded_u[2] <= ct[1] <= padded_u[3]), roi_vs_u_h=round((t[1] - t[0] + 1) / (u[1] - u[0] + 1), 3), roi_vs_u_w=round((t[3] - t[2] + 1) / (u[3] - u[2] + 1), 3))
        rec["mapping"] = D.mapping_verdict(t, u, s)
        rec["confirmed"] = D.confirmed(rec["mapping"], padded_u, padded_s)
        if rec["mapping"] == "proportional":
            rec["c"] = round(D.retention(mask, mam.shape, padded_u), 4)
        elif rec["mapping"] == "identity":
            rec["c"] = 1.0
    rec["c_bin"] = D.cbin(rec.get("c"))
    D.draw(mam, padded_u, t, padded_s if rec["mapping"] in ("proportional", "both") else None, ov_dir / f"{group}_{rec['file']}")
    return rec


def run():
    OUT.mkdir(parents=True, exist_ok=False)
    ov = OUT / "overlays"
    ov.mkdir()
    t0 = datetime.now()
    tasks = {}
    for task in ("cbis_masses", "cbis_calcs"):
        d = pd.read_csv(D.BF / f"data/splits/{task}_splits.csv", dtype={"abnormality_num": str})
        d["same_dims"] = [D.header_dims(D.selected(D.ROOT / r["mammo_folder_name"])) == D.header_dims(D.selected(D.ROOT / r["mask_folder_name"])) for _, r in d.iterrows()]
        tasks[task] = d
    mass, calc = tasks["cbis_masses"], tasks["cbis_calcs"]
    plan = [(r, "affected_mass") for _, r in mass[~mass.same_dims].iterrows()] + [(r, "calc") for _, r in calc[~calc.same_dims].iterrows()] + [(r, "control") for r in D.choose_controls(mass[mass.same_dims])]
    rows = []
    for i, (r, g) in enumerate(plan, 1):
        try:
            rows.append(process(r, g, ov))
        except Exception as e:  # noqa: BLE001 - reported as unresolved
            rows.append(dict(group=g, split=r["final_split"], file=Path(str(r["output_path"]).replace("\\", "/")).name, mapping="unresolved", confirmed=False, note=f"error: {type(e).__name__}", c_bin="not computed", match="none"))
        if i % 20 == 0:
            print(i, "of", len(plan), datetime.now().strftime("%H:%M:%S"), flush=True)
    x = pd.DataFrame(rows)
    x.to_csv(OUT / "entries.csv", index=False)
    aff, ctl = x[x.group == "affected_mass"], x[x.group == "control"]
    control_ok = int(ctl.mapping.isin(["identity", "both"]).sum())
    v1 = json.loads((OUT.parent / "results" / "summary.json").read_text(encoding="utf-8"))
    v1_controls = pd.read_csv(OUT.parent / "results" / "entries.csv").query("group == 'control'").file.tolist()
    q = aff.roi_share.dropna()
    summary = dict(started=t0.isoformat(timespec="seconds"), finished=datetime.now().isoformat(timespec="seconds"), outcome_v1=v1["outcome"], outcome_v2=D.global_outcome(control_ok, len(ctl), list(zip(aff.mapping, aff.confirmed))),
                   same_controls_as_v1=sorted(v1_controls) == sorted(ctl.file.tolist()), method_check=dict(passing=control_ok, of=len(ctl), required=D.CONTROL_MIN),
                   controls=dict(match=ctl.match.value_counts().to_dict(), mapping=ctl.mapping.value_counts().to_dict(), center_off_u=ctl.center_off_u.describe().round(1).to_dict(), roi_share=ctl.roi_share.describe().round(3).to_dict(), roi_vs_u_h=ctl.roi_vs_u_h.describe().round(3).to_dict(), roi_vs_u_w=ctl.roi_vs_u_w.describe().round(3).to_dict(), center_in_crop=int(ctl.roi_center_in_crop.fillna(False).astype(bool).sum())),
                   affected_mass=dict(entries=len(aff), by_split=aff.split.value_counts().to_dict(), match=aff.match.value_counts().to_dict(), mapping=aff.mapping.value_counts().to_dict(), confirmed=int(aff.confirmed.sum()), confirmed_by_split=aff[aff.confirmed].split.value_counts().to_dict(),
                                      center_off_u=aff.center_off_u.describe().round(1).to_dict(), center_off_s=aff.center_off_s.describe().round(1).to_dict(), roi_vs_u_h=aff.roi_vs_u_h.describe().round(3).to_dict(), roi_vs_u_w=aff.roi_vs_u_w.describe().round(3).to_dict(),
                                      roi_share=q.describe().round(3).to_dict(), roi_share_bins=dict(zero=int((q == 0).sum()), under_half=int(((q > 0) & (q < 0.5)).sum()), half_to_95=int(((q >= 0.5) & (q < 0.95)).sum()), at_least_95=int((q >= 0.95).sum())), center_in_crop=int(aff.roi_center_in_crop.fillna(False).astype(bool).sum()),
                                      by_split_roi_share_median=aff.groupby("split").roi_share.median().round(3).to_dict(), notes=aff[aff.mapping == "unresolved"].note.value_counts().to_dict()),
                   calcifications=x[x.group == "calc"][["file", "match", "mapping", "confirmed", "center_off_u", "center_off_s", "roi_share", "boundary_diff", "note"]].to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    if "--run" in sys.argv:
        run()
