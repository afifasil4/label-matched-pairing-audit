"""
Training loss of the opinion-fusion model: evidential losses (fused and per modality), auxiliary BCE and a calibration
penalty.

The calibration penalty is the absolute gap between the mean confidence and the mean accuracy of a batch, a coarse
relative of the expected calibration error (ECE). MMCE (Kumar et al., 2018) is a related penalty that is not used here.
The ECE that train_fusion_v2.py writes comes from the model's probabilities, without post-hoc calibration.
"""

import torch

from src.losses.evidential_loss import evidential_loss, _safe_bce


def calibration_reg(probs, labels):
    """Batch confidence-accuracy gap. probs: (B, K); labels: (B,).

    Differentiable through the confidence term (accuracy is detached).
    Returns a non-negative scalar; 0 when mean confidence == empirical accuracy.
    """
    conf, pred = probs.max(dim=-1)                      # (B,)
    acc = (pred == labels).float()                      # (B,) non-differentiable
    return (conf.mean() - acc.mean()).abs()


def opinion_fusion_loss(evid_f, evid_m, evid_u, labels, epoch, extras=None,
                beta_m=0.3, beta_u=0.3, gamma=0.5, delta=0.1, t_anneal=10,
                class_weights=None, label_smoothing=0.05):
    """Composite loss of the opinion-fusion model.

    L = L_evid^f + beta_m L_evid^m + beta_u L_evid^u + gamma BCE^f + delta Cal^f

    The per-modality evidential terms are computed only on samples where that
    modality is present, so a dropped modality is not penalised for its (masked)
    opinion. extras["drop_m"] and extras["drop_u"] are 1 for present, 0 for dropped.
    """
    kw = dict(class_weights=class_weights, label_smoothing=label_smoothing, t_anneal=t_anneal)

    l_f = evidential_loss(evid_f["alpha"], labels, epoch, **kw)

    # Per-modality terms, masked to present samples if drop masks are available.
    def masked_evid(evid, present):
        if present is None:
            return evidential_loss(evid["alpha"], labels, epoch, **kw)
        m = present.bool()
        if m.sum() == 0:
            return torch.zeros((), device=evid["alpha"].device)
        return evidential_loss(evid["alpha"][m], labels[m], epoch, **kw)

    present_m = extras.get("drop_m") if extras else None
    present_u = extras.get("drop_u") if extras else None
    l_m = masked_evid(evid_m, present_m)
    l_u = masked_evid(evid_u, present_u)

    l_bce = _safe_bce(evid_f["probs"][:, 1], labels, class_weights=class_weights)
    l_cal = calibration_reg(evid_f["probs"], labels)

    total = l_f + beta_m * l_m + beta_u * l_u + gamma * l_bce + delta * l_cal
    logs = {
        "evid_f": float(l_f), "evid_m": float(l_m), "evid_u": float(l_u),
        "bce_f": float(l_bce), "cal_f": float(l_cal), "total": float(total),
    }
    return total, logs
