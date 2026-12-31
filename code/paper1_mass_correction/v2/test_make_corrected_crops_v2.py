"""Tests for make_corrected_crops_v2.py. Synthetic data in a temporary folder only: opens no real image and writes nothing in the project.
Covered: identity at k = 1, one-pixel boxes, odd and even sizes, borders, invalid and nonfinite inputs, clipped boxes, unique joins, output containment, an approval
bound to hashes, the unchanged-file inventory, the completion manifest. The crop step is compared with src/data/preprocess_cbis.py of the breast_fusion folder.
Run with: python -I -B test_make_corrected_crops_v2.py
Expected last line: "101 of 101 tests passed"; exit code 0 only if every check passes."""
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("P1_BREAST_FUSION", str(HERE.parents[1] / "breast_fusion")))  # read only, for the pipeline's own functions; default = code/breast_fusion of this release

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import make_corrected_crops_v2 as T  # noqa: E402

results = []


def check(name, ok):
    results.append((name, bool(ok)))
    if not ok:
        print("FAIL:", name)


def raises(fn, *a, kinds=(ValueError, SystemExit), **kw):
    try:
        fn(*a, **kw)
    except kinds:
        return True
    return False


def refusal(fn, *a, **kw):
    """The call must stop with a SystemExit message containing REFUSED or STOP. Returns the message or ''."""
    try:
        fn(*a, **kw)
    except SystemExit as e:
        return str(e) if ("REFUSED" in str(e) or "STOP" in str(e)) else ""
    return ""


# geometry
ho = T.inclusive_to_half_open
check("a 100 x 200 box is the identity at k = 1", T.scale_box(ho((100, 199, 200, 399)), 1.0, 1000, 1000) == (100, 200, 200, 400) and T.box_size(ho((100, 199, 200, 399))) == (100, 200))
check("the same box keeps 100 x 200 pixels", T.box_size(T.scale_box(ho((100, 199, 200, 399)), 1.0, 1000, 1000)) == (100, 200))
rng = random.Random(7)
ok = True
for _ in range(20000):
    y0, x0 = rng.randrange(0, 900), rng.randrange(0, 900)
    b = ho((y0, y0 + rng.randrange(0, 99), x0, x0 + rng.randrange(0, 99)))
    ok &= T.scale_box(b, 1.0, 1000, 1000) == b
check("identity at k = 1 on 20,000 random boxes, odd and even sizes", ok)
check("one-pixel box stays itself at k = 1", T.scale_box(ho((5, 5, 7, 7)), 1.0, 20, 20) == (5, 6, 7, 8))
check("one-pixel box survives a small k", T.scale_box(ho((5, 5, 7, 7)), 1.0615, 20, 20) == (5, 6, 7, 8))
check("one-pixel box grows at k = 3", T.scale_box(ho((5, 5, 7, 7)), 3.0, 20, 20) == (4, 7, 6, 9))
check("rounding is half up, not to even", [T.round_half_up(v) for v in (0.5, 1.5, 2.5, 3.5, -0.5)] == [1, 2, 3, 4, 0])
ok = True
for size in (100, 101, 7, 8, 333, 334):
    for k in (1.0615, 1.1, 1.5, 0.9):
        n = T.box_size(T.scale_box((500, 500 + size, 500, 500 + size), k, 2000, 2000))
        ok &= abs(n[0] - size * k) <= 1 and n[0] == n[1]
check("size after scaling is within 1 pixel of size x k, odd and even", ok)
ok = True
for _ in range(5000):
    y0, h, x0, w = rng.randrange(300, 400), rng.randrange(1, 200), rng.randrange(300, 400), rng.randrange(1, 200)
    k = rng.uniform(0.8, 1.6)
    b = (y0, y0 + h, x0, x0 + w)
    n = T.scale_box(b, k, 2000, 2000)
    ok &= abs((n[0] + n[1]) / 2 - (b[0] + b[1]) / 2) <= 0.5 and abs((n[2] + n[3]) / 2 - (b[2] + b[3]) / 2) <= 0.5
check("center moves by at most half a pixel", ok)
check("clipped at the top left, far edges not shifted", T.scale_box(ho((0, 99, 0, 99)), 1.2, 1000, 1000) == (0, 110, 0, 110))
check("clipped at the bottom right, near edges not shifted", T.scale_box(ho((900, 999, 900, 999)), 1.2, 1000, 1000) == (890, 1000, 890, 1000))
check("a box filling the image stays inside it", T.scale_box(ho((0, 9, 0, 19)), 2.0, 10, 20) == (0, 10, 0, 20))
check("scaled_edges reports the unclipped box, so clipping is detected", T.scaled_edges(ho((0, 99, 0, 99)), 1.2) == (-10, 110, -10, 110))
for bad_k in (0, -1, float("nan"), float("inf"), True, "1"):
    check(f"k = {bad_k!r} refused", raises(T.scale_box, ho((1, 5, 1, 5)), bad_k, 20, 20))
for bad in ((5, 1, 1, 5), (1, 5, 5, 1), (-1, 5, 1, 5), (1.0, 5, 1, 5), (1, 5, 1), (1, 5, 1, 5, 9), (True, 5, 1, 5)):
    check(f"inclusive box {bad} refused", raises(ho, bad))
check("box outside the image refused", raises(T.scale_box, (0, 21, 0, 5), 1.0, 20, 20))
check("zero image refused", raises(T.scale_box, (0, 1, 0, 1), 1.0, 0, 20))
check("iou of a box with itself is 1", T.iou_half_open((1, 5, 1, 5), (1, 5, 1, 5)) == 1.0)
check("iou of touching half-open boxes is 0", T.iou_half_open((1, 5, 1, 5), (5, 9, 1, 5)) == 0.0)
check("iou on a known overlap", math.isclose(T.iou_half_open((0, 10, 0, 10), (5, 15, 0, 10)), 50 / 150))

# the crop step equals the pipeline's own code
from src.data import preprocess_cbis as PC  # noqa: E402

mam = np.random.default_rng(3).integers(0, 60000, (700, 500)).astype(np.uint16)
y0, y1, x0, x1 = 50, 301, 20, 250
pipe = PC.percentile_window(mam[y0:y1 + 1, x0:x1 + 1].astype(np.float64))
pipe = np.array(Image.fromarray((pipe * 255).astype(np.uint8)).resize((384, 384), Image.BILINEAR))
check("crop step is pixel-identical to the pipeline on an inclusive box", np.array_equal(T.crop_like_pipeline(mam, ho((y0, y1, x0, x1))), pipe))
check("a flat crop does not crash", T.crop_like_pipeline(np.zeros((50, 50), np.uint16), (0, 50, 0, 50)).shape == (384, 384))
check("crop outside the mammogram refused", raises(T.crop_like_pipeline, mam, (0, 701, 0, 10)))

# output paths must stay inside the masses folder
R = "data\\processed\\cbis_masses\\test\\malignant\\P_1_LEFT_CC_1.png"
check("a normal output path is accepted", T.contained_relpath(R) == "data/processed/cbis_masses/test/malignant/P_1_LEFT_CC_1.png")
for bad in ("..\\..\\x.png", "C:\\Users\\x\\y.png", "/abs/x.png", "data/processed/cbis_calcs/test/benign/a.png", "data/processed/cbis_masses/a.png", "data/processed/cbis_masses/test/benign/../../../../../x.png", "data/processed/cbis_masses/test/benign/a.jpg"):
    check(f"output path {bad} refused", raises(T.contained_relpath, bad))


def png(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


class FakeProject:
    """2 affected entries (one train, one test), 1 control, 3 other crops, stub DICOM readers."""

    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crop_test_"))
        self.phd = self.tmp / "PhD"
        self.bf = self.phd / "breast_fusion"
        self.raw = self.phd / T.RAW_REL
        self.mams, self.dcm = {}, {}
        g = np.random.default_rng(11)
        rows = []
        spec = [("P_1", "LEFT", "CC", "1", "train", 1), ("P_2", "RIGHT", "MLO", "1", "test", 0), ("P_3", "LEFT", "CC", "1", "val", 0), ("P_4", "LEFT", "MLO", "1", "train", 0), ("P_5", "RIGHT", "CC", "1", "train", 1), ("P_6", "LEFT", "CC", "1", "test", 1)]
        for pid, side, view, ab, split, label in spec:
            cls = "malignant" if label else "benign"
            name = f"{pid}_{side}_{view}_{ab}.png"
            rel = f"data\\processed\\cbis_masses\\{split}\\{cls}\\{name}"
            folder = f"Mass-Training_{pid}_{side}_{view}"
            rows.append(dict(patient_id=pid, lesion_type="mass", side=side, view=view, abnormality_num=ab, pathology="X", label=label, final_split=split, output_path=rel, mammo_folder_name=folder, mask_folder_name=f"{folder}_{ab}"))
            m = g.integers(0, 60000, (300, 240)).astype(np.uint16)
            self.mams[folder] = m
            p = self.raw / folder / "1.dcm"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(hashlib.sha256(m.tobytes()).digest())
            self.dcm[folder] = p
            png(self.bf / rel.replace("\\", "/"), g.integers(0, 255, (384, 384)))
        self.rows = rows
        self.write_splits(rows)
        self.write_stats()
        self.boxes = {"P_1_LEFT_CC_1.png": (40, 119, 30, 99), "P_2_RIGHT_MLO_1.png": (10, 60, 20, 90)}
        ctl_box = (50, 100, 60, 130)
        folder = "Mass-Training_P_3_LEFT_CC"
        png(self.bf / rows[2]["output_path"].replace("\\", "/"), T.crop_like_pipeline(self.mams[folder], ho(ctl_box)))
        self.write_stats()
        self.entries = []
        for f, b in self.boxes.items():
            r = next(x for x in rows if x["output_path"].endswith(f))
            self.entries.append(dict(group="affected_mass", split=r["final_split"], file=f, view=r["view"], match="native", peak="1.0", other_peak="0.5", t=str(b), roi_h=b[1] - b[0] + 1, roi_w=b[3] - b[2] + 1, mam_h=300, mam_w=240, crop_used="(0, 10, 0, 10)"))
        self.entries.append(dict(group="control", split="val", file="P_3_LEFT_CC_1.png", view="CC", match="native", peak="1.0", other_peak="0.5", t="(50, 100, 60, 130)", roi_h=51, roi_w=71, mam_h=300, mam_w=240, crop_used=str(ctl_box)))
        self.write_entries(self.entries)
        self.protocol = self.phd / "protocol.md"
        self.protocol.write_text("protocol", encoding="utf-8")
        self.report = self.phd / "report.json"
        self.out = self.phd / "built"

    def write_splits(self, rows):
        p = self.bf / T.SPLITS_REL
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def write_entries(self, rows):
        p = self.phd / T.ENTRIES_REL
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def write_stats(self):
        (self.bf / T.MASSES_REL / "norm_stats.txt").write_text(T.norm_stats_text(self.rows, self.bf), encoding="utf-8")

    def reader(self, folder):
        name = Path(folder).name
        return self.mams[name], self.dcm[name], 1

    def roi_reader(self, mask_folder):
        name = Path(mask_folder).name
        folder = name.rsplit("_", 1)[0]
        f = name.split("Mass-Training_")[1] + ".png"
        b = T.inclusive_to_half_open(self.boxes[f])
        return self.mams[folder][b[0]:b[1], b[2]:b[3]]

    def preflight(self, k=1.1):
        return T.preflight(self.report, k, phd=self.phd, reader=self.reader, roi_reader=self.roi_reader, n_total=6, n_affected=2, n_controls=1)

    def signed(self, **change):
        a = T.approval_template(self.report, self.out, self.protocol, 1.1)
        a.update(approved=True, approved_by="author", approved_at="2026-11-05")
        a.update(change)
        p = self.phd / "approval.json"
        p.write_text(json.dumps(a), encoding="utf-8")
        return p

    def build(self, approval):
        return T.build(approval, phd=self.phd, reader=self.reader, n_total=6, n_affected=2)

    def tree_hash(self):
        return {p.relative_to(self.bf).as_posix(): T.sha256_file(p) for p in sorted(self.bf.rglob("*")) if p.is_file()}

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


import io  # noqa: E402
import contextlib  # noqa: E402


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


# joins of the entry list and the split table
P = FakeProject()
E, S = P.entries, P.rows


def joins(entries=None, splits=None):
    return T.load_affected(entries if entries is not None else E, splits if splits is not None else S, 6, 2)


check("clean tables pass", len(joins()) == 2)
check("duplicate file name in the split table refused", raises(joins, None, S + [dict(S[0])]))
check("wrong count of affected entries refused", raises(joins, [E[0], E[2]]))
check("same affected file twice refused", raises(joins, [E[0], dict(E[0]), E[2]]))
check("non-native match refused", raises(joins, [dict(E[0], match="rescaled"), E[1], E[2]]))
check("a competing peak refused", raises(joins, [dict(E[0], other_peak="1.0"), E[1], E[2]]))
check("file missing from the split table refused", raises(joins, [dict(E[0], file="P_9_LEFT_CC_1.png"), E[1], E[2]]))
check("split disagreement refused", raises(joins, [dict(E[0], split="val"), E[1], E[2]]))
check("view disagreement refused", raises(joins, [dict(E[0], view="MLO"), E[1], E[2]]))
check("provider box of the wrong size refused", raises(joins, [dict(E[0], roi_h=999), E[1], E[2]]))
check("invalid provider box refused", raises(joins, [dict(E[0], t="(9, 1, 1, 9)"), E[1], E[2]]))
check("wrong mammogram folder refused", raises(joins, None, [dict(S[0], mammo_folder_name="Mass-Training_P_9_LEFT_CC")] + S[1:]))
check("calcification folder refused", raises(joins, None, [dict(S[0], mammo_folder_name="Calc-Training_P_1_LEFT_CC", mask_folder_name="Calc-Training_P_1_LEFT_CC_1")] + S[1:]))
check("wrong mask folder refused", raises(joins, None, [dict(S[0], mask_folder_name="Mass-Training_P_9_LEFT_CC_1")] + S[1:]))
check("output folder disagreeing with the label refused", raises(joins, None, [dict(S[0], label=0)] + S[1:]))
check("escaping output path refused", raises(joins, None, [dict(S[0], output_path="..\\..\\evil.png")] + S[1:]))

# normalization statistics
imgs = [np.array(Image.open(P.bf / r["output_path"].replace("\\", "/")).convert("L")).astype(np.float64) / 255 for r in S if r["final_split"] == "train"]
all_px = np.concatenate([i.ravel() for i in imgs])
txt = T.norm_stats_text(S, P.bf)
check("statistics use training crops only and match a direct calculation", txt == f"mean={all_px.mean():.6f}\nstd={all_px.std():.6f}\nn_train={len(imgs)}\n")

# inventory of the crop folder
extra = P.bf / T.MASSES_REL / "train/benign/extra.png"
png(extra, np.zeros((4, 4)))
check("an extra file in the crop folder refused", raises(T.inventory, P.bf / T.MASSES_REL, S, P.bf))
extra.unlink()
miss = P.bf / S[5]["output_path"].replace("\\", "/")
keep = miss.read_bytes()
miss.unlink()
check("a missing crop refused", raises(T.inventory, P.bf / T.MASSES_REL, S, P.bf))
miss.write_bytes(keep)

# preflight, approval and build, end to end
before = P.tree_hash()
rep = quiet(P.preflight)
check("preflight passes on clean data", rep["controls_rebuilt_pixel_identical"] == 1 and rep["norm_stats_reproduced"] and rep["pixels_same_as_old_among_affected"] == 0 and rep["provider_correlation_min"] >= 0.999)
check("preflight writes no crop and changes nothing in the source", P.tree_hash() == before and not P.out.exists())
check("preflight refuses to overwrite its report", refusal(P.preflight) != "")
tmpl = T.approval_template(P.report, P.out, P.protocol, 1.1)
check("the template is unsigned", tmpl["approved"] is False and tmpl["approved_by"] == "")
check("template refuses a k other than the preflight's", refusal(T.approval_template, P.report, P.out, P.protocol, 1.2) != "")

# refusals: none of these may create anything
check("unsigned approval refused", refusal(P.build, P.signed(approved=False)) != "")
check("approval with no name refused", refusal(P.build, P.signed(approved_by="")) != "")
check("approved given as the text true refused", refusal(P.build, P.signed(approved="true")) != "")
check("approval for another job refused", refusal(P.build, P.signed(job="paper1_mass_crop_correction")) != "")
check("wrong tool hash refused", refusal(P.build, P.signed(tool_sha256="0" * 64)) != "")
check("wrong entries hash refused", refusal(P.build, P.signed(entries_sha256="0" * 64)) != "")
check("wrong splits hash refused", refusal(P.build, P.signed(splits_sha256="0" * 64)) != "")
check("wrong report hash refused", refusal(P.build, P.signed(preflight_report_sha256="0" * 64)) != "")
check("wrong protocol hash refused", refusal(P.build, P.signed(protocol_sha256="0" * 64)) != "")
check("wrong inventory refused", refusal(P.build, P.signed(source_inventory_sha256="0" * 64)) != "")
check("k other than the preflight's refused", refusal(P.build, P.signed(k=1.2)) != "")
check("nonfinite k refused", refusal(P.build, P.signed(k=float("inf"))) != "")
check("output inside breast_fusion refused", refusal(P.build, P.signed(output_folder=str(P.bf / "new"))) != "")
check("missing output folder refused", refusal(P.build, P.signed(output_folder="")) != "")
P.out.mkdir()
check("an existing output folder refused", refusal(P.build, P.signed()) != "")
P.out.rmdir()
check("nothing was created by the refused builds", not P.out.exists() and not Path(str(P.out) + ".partial").exists())

# changes after signing
sig = P.signed()
orig = P.protocol.read_text(encoding="utf-8")
P.protocol.write_text(orig + " changed", encoding="utf-8")
check("protocol changed after signing refused", refusal(P.build, sig) != "")
P.protocol.write_text(orig, encoding="utf-8")
crop = P.bf / S[4]["output_path"].replace("\\", "/")
keep = crop.read_bytes()
png(crop, np.ones((384, 384)))
check("a source crop changed after the preflight refused", refusal(P.build, sig) != "")
crop.write_bytes(keep)
check("still nothing created", not P.out.exists() and not Path(str(P.out) + ".partial").exists())

# a real mismatch during the build stops it, keeps the partial folder and never produces the output folder
folder = "Mass-Training_P_2_RIGHT_MLO"
keep_mam = P.mams[folder]
P.mams[folder] = np.flipud(keep_mam)  # a real change: adding a constant would not count, because the percentile window cancels it
check("pixels differing from the preflight stop the build", refusal(P.build, sig) != "")
check("the failed build leaves only a .partial folder", not P.out.exists() and Path(str(P.out) + ".partial").exists())
check("a leftover .partial folder blocks a rerun until a person looks", refusal(P.build, sig) != "")
P.mams[folder] = keep_mam
shutil.rmtree(str(P.out) + ".partial")
dcm_keep = P.dcm[folder].read_bytes()
P.dcm[folder].write_bytes(b"different")
check("a mammogram file changed after the preflight stops the build", refusal(P.build, sig) != "")
P.dcm[folder].write_bytes(dcm_keep)
shutil.rmtree(str(P.out) + ".partial")

# the good build
man = quiet(P.build, sig)
check("source untouched by the build", P.tree_hash() == before)
check("output folder exists and no .partial is left", P.out.exists() and not Path(str(P.out) + ".partial").exists())
check("exactly 2 changed and 4 identical", man["n_changed"] == 2 and man["n_identical_to_source"] == 4)
new = {r["file"]: r for r in T.read_csv_rows(P.out / "corrected_entries.csv")}
ok = True
for f, b in P.boxes.items():
    r = next(x for x in S if x["output_path"].endswith(f))
    want = T.crop_like_pipeline(P.mams[r["mammo_folder_name"]], T.scale_box(ho(b), 1.1, 300, 240))
    got = np.array(Image.open(P.out / r["output_path"].replace("\\", "/")).convert("L"))
    ok &= np.array_equal(want, got) and T.sha256_file(P.out / r["output_path"].replace("\\", "/")) == new[f]["new_png_sha256"]
check("each written crop is the expected crop, and the manifest hash is right", ok)
check("statistics in the output are recomputed from the corrected training crops", T.read_stats_text(P.out / T.MASSES_REL / "norm_stats.txt") == T.norm_stats_text(S, P.out))
check("statistics really changed, because a training crop changed", man["norm_stats_new"] != man["norm_stats_old"])
un = T.read_csv_rows(P.out / "unchanged_inventory.csv")
check("unchanged inventory lists 4 crops, each identical to the source", len(un) == 4 and all(T.sha256_file(P.bf / u["rel"]) == u["sha256"] for u in un))
check("completion manifest binds the tool and the approval", man["tool_sha256"] == T.sha256_file(T.__file__) and man["approval_sha256"] == T.sha256_file(sig))
check("the split table is copied byte for byte", T.sha256_file(P.out / T.SPLITS_REL) == T.sha256_file(P.bf / T.SPLITS_REL))
check("the approval used is stored with the output", json.loads((P.out / "approval_used.json").read_text(encoding="utf-8"))["approved_by"] == "author")
check("a second build with the same approval is refused", refusal(P.build, sig) != "")
P.close()

check("the tool hashes itself, not a copy", Path(T.__file__).resolve().parent == HERE)

fails = [n for n, ok in results if not ok]
print(f"{len(results) - len(fails)} of {len(results)} tests passed")
sys.exit(1 if fails else 0)
