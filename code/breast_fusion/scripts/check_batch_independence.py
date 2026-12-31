"""
Batch check for partial label matching (O2; Paper1/PARTIAL_MATCHING_PROTOCOL.md, section "Batch check"): does the score
of an image pair depend on the other pairs in its batch?

It covers 10 prespecified models: concatenation and trusted multi-view (label-matched training, seed 2028), opinion
fusion (fusion_v2, seed 2026), MobileNetV3 (label-matched training, seed 2026) and late averaging (seed 2026), each on
calcifications and masses. It needs their weights, their saved scores and maps, and a CUDA GPU. For each of the 32
archived probe cases per task (Paper1/generated/o2_probe_cases.json) and each condition c in {L, R1} (label-matched
pairs, first label-independent map):
  - neighbour test (criterion): the probe pair is held at batch position 0 at the run's recorded batch size B;
    positions 1..B-1 hold the next B-1 probe cases cyclically in archived probe order; scored once with those
    neighbours' L pairs and once with their R1 pairs; each probe score is compared with the other and with the saved
    score of (i, c);
  - batch-size-1 diagnostic (reported, not a criterion).
Criterion per run: max absolute change <= 1e-3 AND zero changed pairwise relations (<, =, >) among the 64 probe entries
(within and across L/R1) between the saved, L-neighbour and R1-neighbour vectors. Scoring code and inference settings
are those of the original evaluations (scripts/eval_crosspair.py, scripts/eval_d4_repairing.py). Late averaging is
scored in float32; the "precision" entry of the report (bfloat16 autocast) holds for the other four model classes.
The "40 runs" in its entry "branch" is the number of the first analysis; the corrected analyses have 48.

Writes results/partial_matching/batch_check.json (atomic; refuses to overwrite).
Usage (from breast_fusion/):  python scripts/check_batch_independence.py
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)
from src.data.datasets import build_dataset  # noqa: E402
from src.models.baselines.ablations import build_model  # noqa: E402
from src.models.baselines.late_fusion import LateFusionBaseline  # noqa: E402
from src.models.fusion_model_v2 import FusionModelV2  # noqa: E402
from train_baselines import collect_predictions  # noqa: E402

OUT = ROOT / "results/partial_matching/batch_check.json"
SCREEN = 1e-3
TASKS = ("cbis_calcs", "cbis_masses")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class ItemList(Dataset):
    def __init__(self, ds_m, ds_u, items):
        self.ds_m, self.ds_u, self.items = ds_m, ds_u, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        m, u = self.items[i]
        img_m, label = self.ds_m[m]
        return img_m, self.ds_u[u][0], label


def saved_and_maps(kind, name):
    """Saved per-case scores and donor file names for conditions L and R1, indexed by case."""
    if kind == "d4":
        pr = pd.read_csv(ROOT / f"results/d4/{name}/predictions.csv")
        pr = pr[pr["condition"].isin(["L", "R1"])]
        sc = pr.pivot(index="case", columns="condition", values="p_malignant")
        mp = pr.pivot(index="case", columns="condition", values="us_file")
        files = pr[pr["condition"] == "L"].set_index("case")["mammo_file"]
        return sc, mp, files
    d = ROOT / f"results/crosspair/{name}"
    pw = pd.read_csv(d / "predictions_wide.csv").set_index("case")
    maps_f = d / "pairing_maps.csv" if (d / "pairing_maps.csv").exists() else d / "pairing_maps_reconstructed.csv"
    mp = pd.read_csv(maps_f).set_index("case")
    assert (mp["label"] == pw["label"]).all() and (mp["patient_id"] == pw["patient_id"]).all()
    return pw[["L", "R1"]], mp[["L", "R1"]], mp["mammo_file"]


def build_scorer(cls, task, device):
    """Returns (score(items, bs) -> np.array, batch size, checkpoint paths). cuDNN flags are set per class to those
    of the original evaluation: deterministic only for the MobileNet check (eval_crosspair.py), defaults otherwise."""
    torch.backends.cudnn.deterministic = cls == "mnv3_concat_ce"
    torch.backends.cudnn.benchmark = False
    if cls == "fusion_v2":
        run = ROOT / f"checkpoints/p1r_fusion_v2_s2026/{task}+busi_grouped"
        targs = json.loads((run / "test_results.json").read_text())["args"]
        model = FusionModelV2(pretrained=False, modality_dropout_p=targs["modality_dropout_p"],
                              conflict_k0=targs["conflict_k0"], conflict_temp=targs["conflict_temp"],
                              learn_reliability=not targs.get("no_reliability", False),
                              conflict_aware=not targs.get("no_conflict", False),
                              no_xattn=targs.get("no_xattn", False)).to(device)
        model.load_state_dict(torch.load(run / "best_model.pt", map_location=device, weights_only=False)["model_state_dict"])
        model.eval()

        @torch.no_grad()
        def score(ds_m, ds_u, items, bs):  # as eval_d4_repairing.fusion_probs, regime "mammo"
            out = []
            for s in range(0, len(items), bs):
                chunk = items[s:s + bs]
                x_m = torch.stack([ds_m[m][0] for m, _ in chunk]).to(device)
                x_u = torch.stack([ds_u[u][0] for _, u in chunk]).to(device)
                with autocast(device_type="cuda", dtype=torch.bfloat16):
                    evid_f = model(x_m, x_u, regime="mammo", bypass_xattn=False)[0]
                out.append(evid_f["probs"][:, 1].float().cpu().numpy())
            return np.concatenate(out)
        return score, int(targs["batch_size"]), [run / "best_model.pt"]

    if cls == "late_fusion":
        run = ROOT / f"checkpoints/p1r_aligned_s2026/late_fusion_{task}+busi_grouped"
        tr = json.loads((run / "test_results.json").read_text())
        lf = LateFusionBaseline(tr["mammo_ckpt"], tr["us_ckpt"], device)
        bs = int(tr["args"]["batch_size"])

        def score(ds_m, ds_u, items, b):
            return lf.predict(DataLoader(ItemList(ds_m, ds_u, items), batch_size=b, shuffle=False))["probs_f"]
        return score, bs, [Path(tr["mammo_ckpt"]), Path(tr["us_ckpt"])]

    if cls == "mnv3_concat_ce":
        from src.models.baselines.cnn_concat import MobileNetConcatCE
        from train_cnn_check import predict as cnn_predict
        run = ROOT / f"checkpoints/p1r_cnn_aligned_s2026/mnv3_concat_ce_{task}+busi_grouped"
        bs = int(json.loads((run / "test_results.json").read_text())["args"]["batch_size"])
        model = MobileNetConcatCE(pretrained=False).to(device)
        model.load_state_dict(torch.load(run / "best_model.pt", map_location=device, weights_only=False)["model_state_dict"])

        def score(ds_m, ds_u, items, b):
            return cnn_predict(model, DataLoader(ItemList(ds_m, ds_u, items), batch_size=b, shuffle=False), device)[1]
        return score, bs, [run / "best_model.pt"]

    run = ROOT / f"checkpoints/p1r_aligned_s2028/{cls}_{task}+busi_grouped"  # concat / trusted_mv
    bs = int(json.loads((run / "test_results.json").read_text())["args"]["batch_size"])
    model = build_model(cls, pretrained=False).to(device)
    model.load_state_dict(torch.load(run / "best_model.pt", map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    def score(ds_m, ds_u, items, b):
        return collect_predictions(model, DataLoader(ItemList(ds_m, ds_u, items), batch_size=b, shuffle=False),
                                   device)["probs_f"]
    return score, bs, [run / "best_model.pt"]


def relations(v):
    d = v[:, None] - v[None, :]
    return np.sign(d)


def main():
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    device = torch.device("cuda")
    probes = json.loads((ROOT / "Paper1/generated/o2_probe_cases.json").read_text())["tasks"]
    ds_u = build_dataset("busi_grouped", "test")
    u_index = {f: i for i, f in enumerate(ds_u.df["filename"].values)}
    plan = [("concat", "crosspair", "concat_{t}_s2028_aligned_K50"),
            ("trusted_mv", "crosspair", "trusted_mv_{t}_s2028_aligned_K50"),
            ("fusion_v2", "d4", "{t}_s2026_K50"),
            ("mnv3_concat_ce", "crosspair", "mnv3_concat_ce_{t}_s2026_aligned_K50"),
            ("late_fusion", "crosspair", "late_fusion_{t}_s2026_aligned_K50")]
    report = {"protocol": "Paper1/PARTIAL_MATCHING_PROTOCOL.md (frozen 2026-10-10)",
              "protocol_sha256": sha(ROOT / "Paper1/PARTIAL_MATCHING_PROTOCOL.md"),
              "probe_file_sha256": sha(ROOT / "Paper1/generated/o2_probe_cases.json"),
              "code_sha256": {f: sha(ROOT / f) for f in ("scripts/check_batch_independence.py", "train_baselines.py",
                                                         "scripts/train_cnn_check.py", "src/models/fusion_model_v2.py",
                                                         "src/models/baselines/late_fusion.py",
                                                         "src/models/baselines/ablations.py")},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                      "gpu": torch.cuda.get_device_name(0), "precision": "bfloat16 autocast", "mode": "eval"},
              "screen": SCREEN, "runs": {}}
    for cls, kind, pattern in plan:
        for t in TASKS:
            name = pattern.format(t=t)
            ds_m = build_dataset(t, "test")
            sc, mp, files = saved_and_maps(kind, name)
            pr = probes[t]
            cases = [p["case"] for p in pr]
            # identity: archived probe keys must match the dataset row and the saved files
            for p in pr:
                assert Path(ds_m.df["output_path"].values[p["case"]]).name == p["mammo_file"] == files.loc[p["case"]]
                assert int(ds_m.labels[p["case"]]) == p["label"]
            y = np.array([p["label"] for p in pr])
            donor = {c: [u_index[mp.loc[i, c]] for i in cases] for c in ("L", "R1")}
            score, B, ckpts = build_scorer(cls, t, device)
            n = len(cases)
            items, order = [], []
            for c in ("L", "R1"):
                for nb in ("L", "R1"):
                    for j in range(n):
                        items.append((cases[j], donor[c][j]))
                        items += [(cases[(j + q) % n], donor[nb][(j + q) % n]) for q in range(1, B)]
                        order.append((c, nb, j))
            out = score(ds_m, ds_u, items, B)
            assert len(out) == len(items)
            probe_out = out[0::B]
            vec = {"L": np.zeros(2 * n), "R1": np.zeros(2 * n)}
            for (c, nb, j), v in zip(order, probe_out):
                vec[nb][(0 if c == "L" else n) + j] = v
            saved = np.array([sc.loc[i, "L"] for i in cases] + [sc.loc[i, "R1"] for i in cases], dtype=np.float64)
            single = score(ds_m, ds_u, [(cases[j], donor[c][j]) for c in ("L", "R1") for j in range(n)], 1)
            vL, vR = vec["L"], vec["R1"]
            diffs = np.concatenate([np.abs(vL - vR), np.abs(vL - saved), np.abs(vR - saved)])
            rel = {"saved_vs_Lnb": int((relations(saved) != relations(vL)).sum() // 2),
                   "saved_vs_R1nb": int((relations(saved) != relations(vR)).sum() // 2),
                   "Lnb_vs_R1nb": int((relations(vL) != relations(vR)).sum() // 2)}
            auc_change = max(abs(roc_auc_score(y, v[:n]) - roc_auc_score(y, saved[:n])) for v in (vL, vR))
            auc_change = max(auc_change, *(abs(roc_auc_score(y, v[n:]) - roc_auc_score(y, saved[n:])) for v in (vL, vR)))
            passed = bool(diffs.max() <= SCREEN and sum(rel.values()) == 0)
            report["runs"][f"{cls}/{t}"] = {
                "source": name, "batch_size": B, "n_probe_entries": int(2 * n),
                "max_abs_change": float(diffs.max()), "median_abs_change": float(np.median(diffs)),
                "changed_relations": rel, "max_probe_auroc_change": float(auc_change),
                "bs1_diagnostic_max_abs_vs_saved": float(np.abs(single - saved).max()),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "checkpoint_sha256": {str(p): sha(ROOT / p if not Path(p).is_absolute() else p) for p in ckpts},
                "pass": passed}
            print(f"{cls:15s} {t:12s} B={B} max|d|={diffs.max():.2e} rel={rel} pass={passed}", flush=True)
            del score
            torch.cuda.empty_cache()
    fails = sorted({k.split('/')[0] for k, v in report["runs"].items() if not v["pass"]})
    report["all_pass"] = not fails
    report["failing_classes"] = fails
    report["branch"] = "saved-score assembly for all 40 runs" if not fails else \
        "direct inference for retained-weight runs of failing classes; no intermediate p for their runs without weights"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2))
    os.replace(tmp, OUT)
    print("ALL PASS" if not fails else f"FAILING CLASSES: {fails}")


if __name__ == "__main__":
    main()
