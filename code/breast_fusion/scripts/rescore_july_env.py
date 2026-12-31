"""
Check for deviation 1 of the fixed-model re-pairing test D4 (Paper1/D4_DEVIATIONS.md): scores the standalone
CBIS-DDSM models again in the July 2026 software environment and compares with the test predictions saved in July.
It concerns the submitted analyses.

Run with an interpreter of that environment (Python 3.11, torch 2.5.1+cu121, timm 0.9.16, numpy 1.26.4), with
VIRTUAL_ENV unset, from breast_fusion/; needs a CUDA GPU and the July checkpoints:
    <July-environment python3.11 interpreter> scripts/rescore_july_env.py
Inference matches train_unimodal.collect_predictions: bfloat16 autocast, batch 16, unshuffled test loader.
In the later environment, the largest score differences were 0.007-0.015 per model. Agreement here points to the
environment change as their cause; the result is in D4_DEVIATIONS.md.
Writes results/env_check/july_env_rescoring.json.
"""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.datasets import build_dataset  # noqa: E402
from src.models.unimodal_model import UnimodalModel  # noqa: E402


def main():
    device = torch.device("cuda")
    import timm
    out = {"env": {"python": platform.python_version(), "executable": sys.executable,
                   "torch": torch.__version__, "cuda": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "timm": timm.__version__,
                   "numpy": np.__version__}, "runs": {}}
    for task in ("cbis_calcs", "cbis_masses"):
        ds = build_dataset(task, "test")
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
        for seed in (2026, 2027, 2028):
            d = Path("checkpoints/unimodal_s%d/%s" % (seed, task))
            model = UnimodalModel(pretrained=False, dropout=0.2).to(device)
            model.load_state_dict(torch.load(d / "best_model.pt", map_location=device,
                                             weights_only=False)["model_state_dict"])
            model.eval()
            probs = []
            with torch.no_grad():
                for x, _ in loader:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        evid, _ = model(x.to(device))
                    probs.append(evid["probs"][:, 1].float().cpu().numpy())
            p = np.concatenate(probs)
            saved = np.load(d / "test_predictions.npz")
            diff = np.abs(saved["y_score"] - p)
            out["runs"]["%s_s%d" % (task, seed)] = {
                "labels_match": bool(np.array_equal(saved["y_true"], ds.labels)),
                "max_abs_diff": float(diff.max()), "n_exact": int((diff == 0).sum()), "n": int(len(p))}
            print(task, seed, out["runs"]["%s_s%d" % (task, seed)], flush=True)
    Path("results/env_check").mkdir(parents=True, exist_ok=True)
    with open("results/env_check/july_env_rescoring.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["env"], indent=2))


if __name__ == "__main__":
    main()
