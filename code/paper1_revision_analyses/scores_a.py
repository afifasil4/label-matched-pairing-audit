"""Path A: the stored scores of one model for one table, behind Supplementary Tables S24 to S29. Every model run holds exactly
eight items.

An item is one pair of a mammogram ("row") and an ultrasound image ("donor"), or one of the two alone. Needed: the trained
weights, the study folder with its code, split files and image crops, and the plan of the job (made with s6_build.py). Of
these, only the study's code is in this package. The model calls, the strict loading, the settings and the check of a finished table are the
files of the first job of these analyses (S1): s1_common, s1_contract, s1_models, s1_cache.

The layout differs from S1 (protocol of the corrected analyses, S4, section 7.1). If the number of items is not a multiple
of eight, the last run is filled with the first items of the same table or map. The outputs of these added items are
recorded and compared with the first outputs of the same items. They are never used as scores.

  scores_a.py <plan> <SHA-256 of the plan> <table> <output folder>            scores the table
  scores_a.py <plan> <SHA-256 of the plan> <table> <output folder> sample     scores only the runs that are repeated (V4)

V4 is the repeat check of the score-cache protocol (section 8). One process scores one table.

The plan is a JSON file. It names the study folder ("root"), every file that may be read there with its SHA-256 ("files"), and
the tables. A table has mode, task, bank, family, training_rule, seed and training_era; its model and settings (path and
SHA-256); and:
  maps             nothing for the whole table; or a file of whole numbers (maps x rows), in which row r gets donor maps[m, r]
  short_last_run   true only for the report on the old layout, in which the last run was not filled
New files: <table>.npy (scores; not with "sample"), <table>.runs.npz (every output, in the order of the runs), and at last
<table>.json (what was read, and the settings at both ends). Exit codes: 0 done, 2 stopped."""
import importlib
import io
import json
import os
import sys
import time
import traceback
from importlib.metadata import version

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this folder out
import s1_cache as cache  # noqa: E402
import s1_common as common  # noqa: E402
import s1_contract as contract  # noqa: E402
import s1_models as models  # noqa: E402

EIGHT = 8
LAST_RUN = {False: "filled to 8 with the first items of the table or map", True: "short"}
PATH = "S1, eight items in every run"  # stands in the metadata where S1 wrote "S1"
STUDY = {"build_model": "src.models.baselines.ablations", "MobileNetConcatCE": "src.models.baselines.cnn_concat",
         "FusionModelV2": "src.models.fusion_model_v2", "UnimodalModel": "src.models.unimodal_model",
         "build_dataset": "src.data.datasets"}
READ = {}  # path: SHA-256 of every file that was read. All are compared once more at the end


def read(path, sha256):
    """The content of a file, after its SHA-256 was compared."""
    with open(path, "rb") as f:
        data = f.read()
    got = contract.sha256_bytes(data)
    if got != sha256:
        raise common.Refused("%s has the SHA-256 %s, not %s" % (path, got, sha256))
    READ[path] = sha256
    return data


def read_in_root(plan, rel):
    if rel not in plan["files"]:
        raise common.Refused("the plan does not name " + rel)
    return read(os.path.join(plan["root"], *rel.split("/")), plan["files"][rel])


def begin(torch, plan_path, plan_sha256):
    """The plan, the study's own classes from the run folder, and the settings, which are set before any model is built."""
    plan = json.loads(read(plan_path, plan_sha256).decode("utf-8"))
    os.chdir(plan["root"])  # the study opens its tables and images from here
    common.apply_settings(torch)
    start = common.check_settings(common.read_settings(torch))
    sys.path.insert(0, plan["root"])
    return plan, {what: getattr(importlib.import_module(module), what) for what, module in STUDY.items()}, start


def finish(torch, plan, model):
    """The settings again, the study's code that Python loaded, and every file that was read, compared a second time."""
    end = common.check_settings(common.read_settings(torch, model))
    if end["recorded"]["module_training"] != [False]:
        raise common.Refused("a part of the model is in training mode")
    root, code = os.path.normcase(plan["root"]) + os.sep, {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        # torch.ops and torch.classes give only a bare name ("_ops.py"), which is no file
        if path and os.path.isabs(path) and os.path.normcase(os.path.abspath(path)).startswith(root):
            rel = os.path.relpath(path, plan["root"]).replace(os.sep, "/")
            read_in_root(plan, rel)  # stops for a file that the plan does not name
            code[rel] = plan["files"][rel]
    for path, sha256 in list(READ.items()):
        read(path, sha256)
    return end, code


class Images:
    """The test images of one table of the study, each read once, through the study's unchanged dataset class."""

    def __init__(self, plan, name, build_dataset):
        table, norm = "data/splits/%s_splits.csv" % name, "data/processed/%s/norm_stats.txt" % name
        read_in_root(plan, table)
        read_in_root(plan, norm)
        ds = build_dataset(name, "test", "data")
        self.name, self.keys = name, common.dataset_keys(ds, name)
        rels = common.image_rels(ds, range(len(ds)), plan["root"], plan["files"], name)
        self.tensors = []
        for i, key in enumerate(self.keys):
            read_in_root(plan, rels[i])
            tensor, label = ds[i]
            if label != key[2] or rels[i].split("/")[-1] != key[1]:
                raise common.Refused("%s: item %d is not the image and the label of its row" % (name, i))
            self.tensors.append(tensor)
        self.files = {rels[i]: plan["files"][rels[i]] for i in range(len(ds))}
        self.sha256 = [plan["files"][rels[i]] for i in range(len(ds))]  # by number of the image
        self.transform = contract.transform_sha256(common.transform_record(ds, plan["files"]["src/data/datasets.py"]))
        self.norm = {norm: plan["files"][norm]}


def load_model(t, study):
    """The model of a table with its weights, on the graphics card and in evaluation mode, and the values it was built with."""
    args = source = None
    if t["settings"]:
        args = json.loads(read(t["settings"]["path"], t["settings"]["sha256"]).decode("utf-8"))["args"]
        source = {"rel": t["settings"]["path"], "sha256": t["settings"]["sha256"]}
    config = models.constructor_config(t["family"], args, source)
    weights = read(t["model"]["path"], t["model"]["sha256"])
    return models.load_state(models.build(config, study), weights, "cuda", family=t["family"], targs=args), config


def load_maps(t, n, B):
    """The donor numbers of the maps, or None. The maps are made and checked in s6_build.py."""
    if not t["maps"]:
        return None
    maps = np.load(io.BytesIO(read(t["maps"]["path"], t["maps"]["sha256"])), allow_pickle=False)
    if maps.dtype != np.int64 or maps.ndim != 2 or n not in (None, maps.shape[1]) or maps.min() < 0 or maps.max() >= B:
        raise common.Refused("the maps do not fit this table")
    return maps


def streams_of(mode, n, B, maps):
    """The items in their order, as lists of (row, donor); None stands for an image that the model does not get. A whole table
    is one stream. Each map is a stream of its own."""
    kind = cache.MODES[mode][0]
    if maps is not None:
        return [[(None if kind == "bank" else r, d) for r, d in enumerate(one)] for one in maps.tolist()]
    if kind == "pair":
        return [[(r, d) for r in range(n) for d in range(B)]]
    if kind == "row":
        return [[(r, None) for r in range(n)]]
    if kind == "bank":
        return [[(None, d) for d in range(B)]]
    raise common.Refused("the mode %s needs a map" % mode)


def runs_of(items, short_last_run=False):
    """The positions 0 to items - 1 in runs of eight. The last run is filled with the first positions, or stays short."""
    order = list(range(items))
    runs = [order[i:i + EIGHT] for i in range(0, items, EIGHT)]
    if not short_last_run:
        runs[-1] = runs[-1] + order[:EIGHT - len(runs[-1])]
    return runs


def sampled(kind, n, B, runs):
    """The runs that are repeated, by rule V4: in a table of pairs all runs that hold a cell of the first, the middle or
    the last row; otherwise the first, the middle and the last run."""
    if kind == "pair":
        return sorted({(r * B + d) // EIGHT for r in (0, n // 2, n - 1) for d in range(B)})
    return sorted({0, runs // 2, runs - 1})


def score(torch, model, mode, items, left, right):
    """One model run: the scores of class 1 of these items, in float32."""
    rows, donors = zip(*items)
    x_m = None if rows[0] is None else torch.stack([left.tensors[r] for r in rows]).to("cuda")
    x_u = None if donors[0] is None else torch.stack([right.tensors[d] for d in donors]).to("cuda")
    with common.forward_context(torch):
        return models.score_batch(model, mode, x_m, x_u).numpy()


def expected(t, row_keys, donor_keys, matched=None):
    """What s1_cache.validate must find in a finished table: the rule of S1, with the filled last run and the name PATH."""
    e = cache.Expect(t["mode"], t["task"], t["bank"], t["family"], t["training_rule"], t["seed"], t["training_era"],
                     t["model"]["sha256"], row_keys, donor_keys, matched)
    e.layout = dict(e.layout, last_batch=LAST_RUN[False])
    e.identity["computation_path"] = PATH
    return e


def main(plan_path, plan_sha256, name, out, part="whole"):
    import torch
    began = time.time()
    plan, study, start = begin(torch, plan_path, plan_sha256)
    t = plan["tables"][name]
    mode, kind = t["mode"], cache.MODES[t["mode"]][0]
    left = Images(plan, t["task"], study["build_dataset"]) if kind != "bank" else None
    right = Images(plan, t["bank"], study["build_dataset"]) if kind != "row" else None
    n, B = (len(side.keys) if side else None for side in (left, right))
    maps = load_maps(t, n, B)
    model, config = load_model(t, study)

    streams = streams_of(mode, n, B, maps)
    values = np.full((len(streams), len(streams[0])), np.nan, np.float32)  # every map has one item for each row
    lines = []
    for s, items in enumerate(streams):
        runs = runs_of(len(items), t["short_last_run"])
        for k in range(len(runs)) if part == "whole" else sampled(kind, n, B, len(runs)):
            got = score(torch, model, mode, [items[p] for p in runs[k]], left, right)
            for place, p in enumerate(runs[k]):
                added = k * EIGHT + place >= len(items)
                lines.append((s, k, p) + tuple(-1 if x is None else x for x in items[p]) + (added, got[place]))
                if not added:
                    values[s, p] = got[place]
    end, code = finish(torch, plan, model)

    names = ("stream", "run", "position", "row", "donor", "added", "score")
    kinds = (np.int64,) * 5 + (np.bool_, np.float32)
    columns = {c: np.array(v, dtype) for c, dtype, v in zip(names, kinds, zip(*lines))}
    again = columns["added"]
    first = values[columns["stream"][again], columns["position"][again]].astype(np.float64)
    largest = float(np.abs(columns["score"][again].astype(np.float64) - first).max()) if again.any() else None
    info = {"table": name, "part": part, "plan_sha256": plan_sha256, "maps": t["maps"], "device": "cuda",
            "program_sha256": contract.sha256_bytes(open(os.path.abspath(__file__), "rb").read()),
            "mode": mode, "task": t["task"], "bank": t["bank"], "family": t["family"], "training_rule": t["training_rule"],
            "seed": t["seed"], "training_era": t["training_era"], "checkpoint_sha256": t["model"]["sha256"],
            "checkpoint_path": t["model"]["path"], "constructor_config": config, "code_sha256": code,
            "dependency_versions": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                                    "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                                    "gpu": torch.cuda.get_device_name(0),
                                    **{p: version(p) for p in ("torchvision", "timm", "numpy", "Pillow")}},
            "transform_sha256": {side.name: side.transform for side in (left, right) if side},
            "normalization_sha256": {side.name: side.norm for side in (left, right) if side},
            "image_sha256": {rel: sha256 for side in (left, right) if side for rel, sha256 in side.files.items()},
            "settings_readback": {"start": start, "end": end},
            "row_keys": left.keys if left else None, "donor_keys": right.keys if right else None,
            "row_images": left.sha256 if left else None, "donor_images": right.sha256 if right else None,
            "added_items": int(again.sum()), "largest_difference_of_an_added_item": largest}

    stem = os.path.join(out, name)
    if part == "whole":
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise common.Refused("a score is missing or not within 0 to 1")
        # s1_cache.validate knows a whole table, and the bypass path with its one map. Everything else is scores of maps
        whole = maps is None or (kind == "row_matched" and len(maps) == 1)
        table = values.reshape((n, B)) if whole and kind == "pair" else values[0] if whole else values
        info.update(shape=list(table.shape), dtype="<f4", array_sha256=common.write_npy(stem + ".npy", table))
        if whole:
            matched = maps[0].tolist() if kind == "row_matched" else None
            expect = expected(t, info["row_keys"], info["donor_keys"], matched)
            info.update(expect.identity, layout=expect.layout, **({"matched_donors": matched} if matched else {}))
            with open(stem + ".npy", "rb") as f:
                cache.validate(np.load(f, allow_pickle=False), info, expect)
        else:
            info["layout"] = {"order": "map", "batch_size": EIGHT, "last_batch": LAST_RUN[t["short_last_run"]]}
    buffer = io.BytesIO()
    np.savez(buffer, **columns)
    contract.write_exclusive(stem + ".runs.npz", buffer.getvalue())
    info["runs_sha256"] = contract.sha256_bytes(buffer.getvalue())
    common.write_json(stem + ".json", info)
    print("SCORED %s, %s: %d outputs, %d of them of added items, largest difference of an added item %s, %.0f s" % (
        name, part, len(lines), info["added_items"], largest, time.time() - began))


if __name__ == "__main__":
    try:
        if len(sys.argv) not in (5, 6) or sys.argv[5:] not in ([], ["sample"]):
            raise common.Refused("usage: see the first lines of this file")
        main(*sys.argv[1:])
    except Exception as e:
        traceback.print_exc()
        print(("STOP %s: %s" % (type(e).__name__, e)).encode("ascii", "backslashreplace").decode("ascii"))
        sys.exit(2)
