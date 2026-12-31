"""
Late averaging ("late_fusion"): the mean of the malignancy probabilities (Dirichlet means) of two unimodal models.
No joint training: it loads the two checkpoints written by train_unimodal.py. For the paired CC and MLO views,
train_baselines.py passes the same mammography checkpoint twice.
"""

import torch
import numpy as np
from src.models.unimodal_model import UnimodalModel


class LateFusionBaseline:
    """Combines two pretrained unimodal models by averaging predictions."""

    def __init__(self, mammo_ckpt_path, us_ckpt_path, device="cuda"):
        self.device = device

        self.model_m = UnimodalModel(pretrained=False).to(device)
        self.model_u = UnimodalModel(pretrained=False).to(device)

        ckpt_m = torch.load(mammo_ckpt_path, map_location=device, weights_only=False)
        ckpt_u = torch.load(us_ckpt_path, map_location=device, weights_only=False)

        self.model_m.load_state_dict(ckpt_m["model_state_dict"])
        self.model_u.load_state_dict(ckpt_u["model_state_dict"])

        self.model_m.eval()
        self.model_u.eval()

    @torch.no_grad()
    def predict(self, loader):
        all_labels, all_probs, all_vac = [], [], []

        for img_m, img_u, labels in loader:
            img_m, img_u = img_m.to(self.device), img_u.to(self.device)

            evid_m, _ = self.model_m(img_m)
            evid_u, _ = self.model_u(img_u)

            # Average Dirichlet mean predictions
            probs_avg = (evid_m["probs"][:, 1] + evid_u["probs"][:, 1]) / 2.0

            # Average vacuity
            vac_avg = (evid_m["vacuity"] + evid_u["vacuity"]) / 2.0

            all_labels.append(labels.numpy())
            all_probs.append(probs_avg.float().cpu().numpy())
            all_vac.append(vac_avg.float().cpu().numpy())

        return {
            "y_true": np.concatenate(all_labels),
            "probs_f": np.concatenate(all_probs),
            "vac_f": np.concatenate(all_vac),
        }
