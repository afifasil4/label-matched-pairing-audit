"""
Binary cross-entropy (BCE) loss of the ablation without evidential learning (ablation_non_evidential).
"""

import torch
import torch.nn.functional as F


def _safe_bce(probs, labels, class_weights=None):
    with torch.amp.autocast(device_type="cuda", enabled=False):
        probs_f32 = probs.float().clamp(1e-7, 1.0 - 1e-7)
        labels_f32 = labels.float()
        if class_weights is not None:
            cw = class_weights.to(probs.device)
            weight = cw[1] * labels_f32 + cw[0] * (1.0 - labels_f32)
            bce = F.binary_cross_entropy(probs_f32, labels_f32, reduction="none")
            return (bce * weight).mean()
        return F.binary_cross_entropy(probs_f32, labels_f32)


def bce_only_composite_loss(evid_f, evid_m, evid_u, labels, epoch,
                             beta_m=0.3, beta_u=0.3, gamma=0.5,
                             class_weights=None, **kwargs):
    """BCE of the fused and the two branch outputs. epoch and gamma are accepted for the common call and not used."""
    l_f = _safe_bce(evid_f["probs"][:, 1], labels, class_weights)
    l_m = _safe_bce(evid_m["probs"][:, 1], labels, class_weights)
    l_u = _safe_bce(evid_u["probs"][:, 1], labels, class_weights)

    total = l_f + beta_m * l_m + beta_u * l_u
    return total, {
        "bce_f": l_f.item(), "bce_m": l_m.item(), "bce_u": l_u.item(),
        "evid_f": 0.0, "evid_m": 0.0, "evid_u": 0.0, "total": total.item(),
    }
