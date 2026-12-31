"""Path B: a table of scores a second time, by a program that was written separately from path A (scores_a.py). The
comparison serves Supplementary Table S29.

In the job of the corrected analyses it scores the tables with one score for each image, for the seed-2026 standalone
models (protocol S4, section 7.1). It needs what scores_a.py needs: the trained weights, the study folder and the plan.

It imports nothing of path A and no s1_ file. Its own are: the reading of the tables, the order of the items, the loading of
the weights, the runs, the calls of the models, and the lookup for partner-only and late averaging. Shared with path A are
the study's model and dataset classes, the plan with its SHA-256 values, the libraries and the graphics card. An error in
these is not found by comparing A with B.

  scores_b.py <plan> <SHA-256 of the plan> <table> <output folder>      scores a whole table, in runs of eight
  scores_b.py <plan> <SHA-256 of the plan> lookup <output folder>       partner-only and late averaging, from its own scores

Four fields of a table serve only the test of the scoring design with injected faults (D0): only_runs, swap, opinion and
column. The plan of the job does not set them.
New files: <table>.runs.npz and <table>.json, or lookup.npz. Exit codes: 0 done, 2 stopped."""
import csv
import hashlib
import json
import os
import sys
import traceback

import numpy as np
import torch

CALLS = {  # what the model is asked. The answer is a row of opinions, and the first one gives the score
    "fused_evid": lambda net, m, u: net(m, u),
    "fused_softmax": lambda net, m, u: [{"probs": torch.softmax(net(m, u).float(), dim=1)}],
    "fv2_both": lambda net, m, u: net(m, u, regime="both"),
    "fv2_nominal_mammo": lambda net, m, u: net(m, u, regime="mammo", bypass_xattn=False),
    "fv2_absent": lambda net, m, u: net(m, None, regime="mammo"),
    "fv2_bypass": lambda net, m, u: net(m, u, regime="mammo", bypass_xattn=True),
    "standalone_m": lambda net, m, u: net(m),
    "standalone_u": lambda net, m, u: net(u),
}
WANTED = {"TF32 for products": False, "TF32 in cuDNN": False, "precision of products": "highest", "deterministic cuDNN": True,
          "benchmark of cuDNN": False, "autocast": False}
CHECKED = {}


class Stop(Exception):
    pass


def checked(path, sha256):
    """The path, after the whole file was compared with its SHA-256."""
    with open(path, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest().upper()
    if found != sha256:
        raise Stop("%s has another SHA-256 than the plan says: %s" % (path, found))
    CHECKED[path] = sha256
    return path


def in_plan(plan, rel):
    """The same for a file of the run folder. A file that the plan does not name is an error."""
    return checked(plan["root"] + "\\" + rel.replace("/", "\\"), plan["files"][rel])


def settings():
    return {"TF32 for products": torch.backends.cuda.matmul.allow_tf32, "TF32 in cuDNN": torch.backends.cudnn.allow_tf32,
            "precision of products": torch.get_float32_matmul_precision(),
            "deterministic cuDNN": torch.backends.cudnn.deterministic, "benchmark of cuDNN": torch.backends.cudnn.benchmark,
            "autocast": torch.is_autocast_enabled()}


def test_rows(plan, name):
    """The test rows of a table of the study, in the order of the file: [(path of the image, key)]. The key is the number, the
    file name, the label and, for a mammogram, the patient."""
    mammograms = name.startswith("cbis_")
    with open(in_plan(plan, "data/splits/%s_splits.csv" % name), newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["final_split" if mammograms else "split"] == "test"]
    found = []
    for number, row in enumerate(rows):
        path = row["output_path"].replace("\\", "/")
        key = [number, path.split("/")[-1] if mammograms else row["filename"], int(row["label"])]
        found.append((path, key + [row["patient_id"]] if mammograms else key))
    if len({path for path, _ in found}) != len(found):
        raise Stop("an image stands twice in the table " + name)
    return found


def pictures(plan, name, rows):
    """All images of a table on the graphics card, in the order of ROWS. The study's dataset is asked by path, not by number."""
    from src.data.datasets import build_dataset
    in_plan(plan, "data/processed/%s/norm_stats.txt" % name)
    data = build_dataset(name, "test", "data")
    place = {path.replace("\\", "/"): number for number, path in enumerate(data.df["output_path"])}
    tensors = []
    for path, key in rows:
        in_plan(plan, path)
        tensor, label = data[place[path]]
        if label != key[2]:
            raise Stop("the dataset gives another label than the table: %s, row %d" % (name, key[0]))
        tensors.append(tensor)
    if len(place) != len(rows):
        raise Stop("the dataset %s has %d images, the table %d" % (name, len(place), len(rows)))
    return torch.stack(tensors).cuda()


def network(t):
    """The model of a table, built and filled here, on the graphics card and in evaluation mode."""
    stored = torch.load(checked(t["model"]["path"], t["model"]["sha256"]), map_location="cpu", weights_only=False)
    if t["family"] in ("concat", "trusted_mv"):
        from src.models.baselines.ablations import build_model
        net = build_model(t["family"], pretrained=False)
    elif t["family"] == "mnv3_concat_ce":
        from src.models.baselines.cnn_concat import MobileNetConcatCE
        net = MobileNetConcatCE(pretrained=False)
    elif t["family"] == "fusion_v2":
        from src.models.fusion_model_v2 import FusionModelV2
        with open(checked(t["settings"]["path"], t["settings"]["sha256"]), encoding="utf-8") as f:
            a = json.load(f)["args"]
        net = FusionModelV2(pretrained=False, modality_dropout_p=a["modality_dropout_p"], conflict_k0=a["conflict_k0"],
                            conflict_temp=a["conflict_temp"], learn_reliability=not a.get("no_reliability", False),
                            conflict_aware=not a.get("no_conflict", False), no_xattn=a.get("no_xattn", False))
    elif t["family"] in ("standalone_m", "standalone_u"):
        from src.models.unimodal_model import UnimodalModel
        net = UnimodalModel(pretrained=False, dropout=0.2)
    else:
        raise Stop("no such family: %s" % t["family"])
    net.load_state_dict(stored["model_state_dict"], strict=True)
    return net.cuda().eval()


def whole_table(plan, name, out):
    t = plan["tables"][name]
    if t["maps"] or t["short_last_run"]:
        raise Stop("path B scores whole tables only, in runs of eight")
    mammograms = test_rows(plan, t["task"]) if t["mode"] != "standalone_u" else None
    ultrasound = test_rows(plan, t["bank"]) if t["mode"] not in ("standalone_m", "fv2_absent") else None
    left = pictures(plan, t["task"], mammograms) if mammograms else None
    right = pictures(plan, t["bank"], ultrasound) if ultrasound else None
    net = network(t)

    wide = len(ultrasound) if ultrasound else 1  # scores in one row of the table
    count = (len(mammograms) if mammograms else 1) * wide
    order = np.arange(count, dtype=np.int64)
    order = np.concatenate([order, order[:-count % 8]]).reshape(-1, 8)  # the first items once more, until the last run is full
    row = order // wide if mammograms else np.full_like(order, -1)
    donor = order % wide if ultrasound else np.full_like(order, -1)
    added = np.arange(order.size).reshape(order.shape) >= count
    if t.get("swap"):  # an injected fault: another row or donor at one place of one run
        run, place, row[run, place], donor[run, place] = t["swap"]
    chosen = t.get("only_runs", range(len(order)))

    score = np.zeros(order.shape, np.float32)
    for k in chosen:
        m = left[torch.from_numpy(row[k]).cuda()] if mammograms else None
        u = right[torch.from_numpy(donor[k]).cuda()] if ultrasound else None
        with torch.no_grad():
            value = CALLS[t["mode"]](net, m, u)[t.get("opinion", 0)]["probs"][:, t.get("column", 1)]
        if value.dtype != torch.float32 or value.shape != (8,):
            raise Stop("a run gave %s %s" % (tuple(value.shape), value.dtype))
        score[k] = value.cpu().numpy()

    if any(part.training for part in net.modules()):
        raise Stop("a part of the model is in training mode")
    keep = np.array(sorted(chosen))
    lines = {"stream": np.zeros_like(order), "run": np.repeat(np.arange(len(order)), 8).reshape(order.shape), "position": order,
             "row": row, "donor": donor, "added": added, "score": score}
    with open(os.path.join(out, name + ".runs.npz"), "xb") as f:
        np.savez(f, **{column: values[keep].ravel() for column, values in lines.items()})
    return {"table": name, "row_keys": [key for _, key in mammograms] if mammograms else None,
            "donor_keys": [key for _, key in ultrasound] if ultrasound else None,
            "row_images": [plan["files"][path] for path, _ in mammograms] if mammograms else None,
            "donor_images": [plan["files"][path] for path, _ in ultrasound] if ultrasound else None}


def one_score_per_image(file):
    """{number of the image: its score}, from one of this program's own files, without the added items."""
    with np.load(file, allow_pickle=False) as z:
        own = ~z["added"]
        numbers, scores = z["position"][own].tolist(), z["score"][own]
    if sorted(numbers) != list(range(len(numbers))):
        raise Stop("an image has no score, or two: " + file)
    return dict(zip(numbers, scores))


def lookup(plan, out):
    """For each map, row by row: the score of the partner image, and the mean of the two single-image scores."""
    half, result = np.float32(0.5), {}
    for name, item in plan["lookups"].items():
        mammogram = one_score_per_image(os.path.join(out, item["row"] + ".runs.npz"))
        ultrasound = one_score_per_image(os.path.join(out, item["bank"] + ".runs.npz"))
        maps = np.load(checked(item["maps"]["path"], item["maps"]["sha256"]), allow_pickle=False).tolist()
        if any(len(one) != len(mammogram) for one in maps):
            raise Stop("a map does not have one donor for each row: " + name)
        result[name + ".partner_only"] = np.array([[ultrasound[d] for d in one] for one in maps], np.float32)
        result[name + ".late_averaging"] = np.array(
            [[half * mammogram[r] + half * ultrasound[d] for r, d in enumerate(one)] for one in maps], np.float32)
    with open(os.path.join(out, "lookup.npz"), "xb") as f:
        np.savez(f, **result)


def main(plan_path, plan_sha256, name, out):
    with open(checked(plan_path, plan_sha256), encoding="utf-8") as f:
        plan = json.load(f)
    if name == "lookup":
        lookup(plan, out)
        print("LOOKUP DONE: %d pairs of a task and a bank" % len(plan["lookups"]))
        return
    os.chdir(plan["root"])
    sys.path.insert(0, plan["root"])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    before = settings()
    info = whole_table(plan, name, out)
    after = settings()
    if before != WANTED or after != WANTED:
        raise Stop("the settings are not the required ones: %s, %s" % (before, after))
    for module in list(sys.modules.values()):  # every file that Python loaded from the run folder is one of the plan
        file = getattr(module, "__file__", None) or ""
        if file.lower().startswith(plan["root"].lower() + "\\"):
            in_plan(plan, file[len(plan["root"]) + 1:].replace("\\", "/"))
    for path, sha256 in list(CHECKED.items()):
        checked(path, sha256)
    info.update(settings_start=before, settings_end=after, plan_sha256=plan_sha256,
                model=plan["tables"][name]["model"]["sha256"])
    with open(os.path.join(out, name + ".json"), "x", encoding="ascii") as f:
        json.dump(info, f, indent=1)
    print("SCORED %s by path B" % name)


if __name__ == "__main__":
    try:
        if len(sys.argv) != 5:
            raise Stop("usage: see the first lines of this file")
        main(*sys.argv[1:])
    except Exception as error:
        traceback.print_exc()
        print(("STOP %s: %s" % (type(error).__name__, error)).encode("ascii", "backslashreplace").decode("ascii"))
        sys.exit(2)
