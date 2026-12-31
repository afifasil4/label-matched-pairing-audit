"""Crop-placement diagnostic, version 3, the last one (protocols/DIAGNOSTIC_PROTOCOL_v3_amendment.md). Rules and thresholds of version 1; only flat positions are removed from the correlation map.

Needs the same data as diagnostic.py and only reads there. Writes entries.csv, summary.json and overlays/ to a new folder (P1_MASK_DIAG_OUT_V3; default results_v3/ beside this file).
make_corrected_crops_v2.py reads this entries.csv. In summary.json, outcome_v1 and outcome_v2 are the outcomes of the study, written as fixed text; they are not read from a new run. Run from this folder:
Usage: python -I -B diagnostic_v3.py --selftest | python -I -B diagnostic_v3.py --run"""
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
import diagnostic_v2 as V2  # noqa: E402

OUT = Path(os.environ.get("P1_MASK_DIAG_OUT_V3", Path(__file__).resolve().parent / "results_v3"))


def valid(hit, minimum):
    return bool(hit and hit[0] >= minimum and hit[0] - hit[3] >= D.PEAK_MARGIN)


def selftest():
    rng = np.random.default_rng(7)
    full = cv2.GaussianBlur(rng.integers(0, 60000, (800, 600)).astype(np.float32), (9, 9), 0)
    full[:300, :] = 0
    roi = 0.5 * full[500:620, 200:330] + 1000.0  # another brightness scale, a straight-line relation
    r = V2.locate_rescaled(full, roi)
    ok1 = r is not None and (r[1], r[2]) == (500, 200) and r[0] > 0.999 and valid(r, D.NATIVE_MIN)
    fit = np.polyfit(full[500:620, 200:330].ravel(), roi.ravel(), 1)
    ok2 = abs(fit[0] - 0.5) < 1e-3 and abs(fit[1] - 1000.0) < 1.0
    ok3 = not valid((0.94, 0, 0, 0.1), D.NATIVE_MIN) and not valid((0.99, 0, 0, 0.96), D.NATIVE_MIN) and valid((0.99, 0, 0, 0.5), D.NATIVE_MIN) and not valid(None, D.NATIVE_MIN)
    print("selftest v3:", [ok1, ok2, ok3])
    return ok1 and ok2 and ok3


def process(row, group, ov_dir):
    mf, kf = D.ROOT / row["mammo_folder_name"], D.ROOT / row["mask_folder_name"]
    rec = dict(group=group, split=row["final_split"], file=Path(str(row["output_path"]).replace("\\", "/")).name, view=row["view"], mapping="unresolved", confirmed=False, note="", match="none")
    mam, _ = D.read_dicom_largest(mf)
    mask, kp = D.read_dicom_largest(kf)
    mh, mw, kh, kw = *mam.shape, *mask.shape
    others = [p for p in sorted(Path(kf).rglob("*.dcm")) if p != kp]
    n_values = int(np.unique(mask).size)
    rec.update(mam_h=mh, mam_w=mw, mask_h=kh, mask_w=kw, scale_rows=kh / mh, scale_cols=kw / mw, mask_binary=n_values <= 2)
    u, s = D.boxes(D.get_tight_bbox(mask), mh, mw, kh, kw)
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
        hit = V2.locate_rescaled(mam, roi)
        tm = roi
        rec["match"] = "native" if valid(hit, D.NATIVE_MIN) else "none"
        if hit:
            rec.update(peak=round(hit[0], 4), other_peak=round(hit[3], 4))
        if rec["match"] == "none" and (kh, kw) != (mh, mw):
            rs = cv2.resize(roi.astype(np.float32), (max(3, round(roi.shape[1] * mw / kw)), max(3, round(roi.shape[0] * mh / kh))), interpolation=cv2.INTER_LINEAR)
            alt = V2.locate_rescaled(mam, rs)
            if valid(alt, D.RESCALED_MIN):
                hit, tm = alt, rs
                rec.update(match="rescaled", peak=round(alt[0], 4), other_peak=round(alt[3], 4))
        if rec["match"] != "none":
            t = (hit[1], hit[1] + tm.shape[0] - 1, hit[2], hit[2] + tm.shape[1] - 1)
            at = mam[t[0]:t[1] + 1, t[2]:t[3] + 1].astype(np.float64).ravel()
            slope, icpt = np.polyfit(at, tm.astype(np.float64).ravel(), 1)
            rec.update(line_slope=round(float(slope), 4), line_intercept=round(float(icpt), 1))
        else:
            rec["note"] = "no valid match"
    if t is not None and rec["mask_binary"]:
        cu, cs, ct = D.center(u), D.center(s), D.center(t)
        rec.update(t=str(t), center_off_u=round(max(abs(ct[0] - cu[0]), abs(ct[1] - cu[1])), 1), center_off_s=round(max(abs(ct[0] - cs[0]), abs(ct[1] - cs[1])), 1), roi_share=round(V2.box_share(t, padded_u), 4),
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
    q = aff.roi_share.dropna()
    summary = dict(started=t0.isoformat(timespec="seconds"), finished=datetime.now().isoformat(timespec="seconds"), outcome_v1="UNRESOLVED (method check 25 of 30)", outcome_v2="UNRESOLVED (method check 0 of 30)",
                   outcome_v3=D.global_outcome(control_ok, len(ctl), list(zip(aff.mapping, aff.confirmed))), method_check=dict(passing=control_ok, of=len(ctl), required=D.CONTROL_MIN),
                   controls=dict(match=ctl.match.value_counts().to_dict(), mapping=ctl.mapping.value_counts().to_dict(), center_off_u=ctl.center_off_u.describe().round(1).to_dict(), roi_share=ctl.roi_share.describe().round(3).to_dict(), roi_vs_u_h=ctl.roi_vs_u_h.describe().round(3).to_dict(), roi_vs_u_w=ctl.roi_vs_u_w.describe().round(3).to_dict(), center_in_crop=int(ctl.roi_center_in_crop.fillna(False).astype(bool).sum()), line_slope=ctl.line_slope.describe().round(4).to_dict()),
                   affected_mass=dict(entries=len(aff), by_split=aff.split.value_counts().to_dict(), match=aff.match.value_counts().to_dict(), mapping=aff.mapping.value_counts().to_dict(), mapping_by_split=pd.crosstab(aff.split, aff.mapping).to_dict(), confirmed=int(aff.confirmed.sum()), confirmed_by_split=aff[aff.confirmed].split.value_counts().to_dict(),
                                      center_off_u=aff.center_off_u.describe().round(1).to_dict(), center_off_s=aff.center_off_s.describe().round(1).to_dict(), roi_vs_u_h=aff.roi_vs_u_h.describe().round(3).to_dict(), roi_vs_u_w=aff.roi_vs_u_w.describe().round(3).to_dict(), line_slope=aff.line_slope.describe().round(4).to_dict(),
                                      roi_share=q.describe().round(3).to_dict(), roi_share_bins=dict(zero=int((q == 0).sum()), under_half=int(((q > 0) & (q < 0.5)).sum()), half_to_95=int(((q >= 0.5) & (q < 0.95)).sum()), at_least_95=int((q >= 0.95).sum())), center_in_crop=int(aff.roi_center_in_crop.fillna(False).astype(bool).sum()),
                                      by_split_roi_share_median=aff.groupby("split").roi_share.median().round(3).to_dict(), notes=aff[aff.mapping == "unresolved"].note.value_counts().to_dict(), c=aff.c.describe().round(3).to_dict() if "c" in aff else {}),
                   calcifications=x[x.group == "calc"][["file", "match", "mapping", "confirmed", "center_off_u", "center_off_s", "roi_share", "boundary_diff", "note"]].to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    if "--run" in sys.argv:
        run()
