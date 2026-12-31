"""
Evidential loss with class weighting, label smoothing, and autocast-safe BCE.
"""

import torch
import torch.nn.functional as F


def evidential_loss(alpha, labels, epoch, num_classes=2, t_anneal=10,
                    class_weights=None, label_smoothing=0.05):
    """Class-weighted evidential loss with optional label smoothing.
    
    Args:
        alpha: (B, K) Dirichlet concentration parameters
        labels: (B,) integer class labels
        epoch: current epoch
        class_weights: (K,) tensor or None — inverse-frequency weights
        label_smoothing: smoothing factor (0 = none)
    """
    alpha = alpha.float()
    K = num_classes

    # Soft one-hot with label smoothing
    y = F.one_hot(labels, K).float().to(alpha.device)
    if label_smoothing > 0:
        y = y * (1.0 - label_smoothing) + label_smoothing / K

    S = alpha.sum(dim=-1, keepdim=True)

    # Expected cross-entropy under the Dirichlet distribution (digamma form)
    nll = (y * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1)  # (B,)

    # Class weights apply to this term only, not to the KL term
    if class_weights is not None:
        cw = class_weights.to(alpha.device)
        sample_weight = cw[labels]  # (B,)
        nll = nll * sample_weight

    # KL divergence from the uniform Dirichlet distribution; its weight rises linearly to 1 over t_anneal epochs
    alpha_tilde = y + (1.0 - y) * alpha
    S_t = alpha_tilde.sum(dim=-1, keepdim=True)
    ones = torch.ones_like(alpha_tilde)
    S_o = ones.sum(dim=-1, keepdim=True)

    kl = (
        torch.lgamma(S_t) - torch.lgamma(S_o)
        - (torch.lgamma(alpha_tilde) - torch.lgamma(ones)).sum(dim=-1, keepdim=True)
        + ((alpha_tilde - ones) * (torch.digamma(alpha_tilde) - torch.digamma(S_t))).sum(dim=-1, keepdim=True)
    ).squeeze(-1)

    lam = min(1.0, epoch / t_anneal) if t_anneal > 0 else 1.0
    return (nll + lam * kl).mean()


def _safe_bce(probs, labels, class_weights=None):
    """BCE in float32 with autocast disabled + optional class weighting."""
    with torch.amp.autocast(device_type="cuda", enabled=False):
        probs_f32 = probs.float().clamp(1e-7, 1.0 - 1e-7)
        labels_f32 = labels.float()

        if class_weights is not None:
            cw = class_weights.to(probs.device)
            # Per-sample weight based on true class
            weight = cw[1] * labels_f32 + cw[0] * (1.0 - labels_f32)
            bce = F.binary_cross_entropy(probs_f32, labels_f32, reduction="none")
            return (bce * weight).mean()
        else:
            return F.binary_cross_entropy(probs_f32, labels_f32)


def unimodal_loss(evid_out, labels, epoch, gamma=0.5, t_anneal=10,
                  class_weights=None, label_smoothing=0.05):
    """Unimodal loss: class-weighted evidential + class-weighted BCE."""
    l_evid = evidential_loss(evid_out["alpha"], labels, epoch, t_anneal=t_anneal,
                             class_weights=class_weights, label_smoothing=label_smoothing)
    l_bce = _safe_bce(evid_out["probs"][:, 1], labels, class_weights=class_weights)
    total = l_evid + gamma * l_bce
    return total, {"evid": l_evid.item(), "bce": l_bce.item(), "total": total.item()}


def composite_loss(evid_f, evid_m, evid_u, labels, epoch,
                   beta_m=0.3, beta_u=0.3, gamma=0.5, t_anneal=10,
                   class_weights=None, label_smoothing=0.05):
    """Composite fusion loss with class weighting."""
    kw = dict(class_weights=class_weights, label_smoothing=label_smoothing)
    l_f = evidential_loss(evid_f["alpha"], labels, epoch, t_anneal=t_anneal, **kw)
    l_m = evidential_loss(evid_m["alpha"], labels, epoch, t_anneal=t_anneal, **kw)
    l_u = evidential_loss(evid_u["alpha"], labels, epoch, t_anneal=t_anneal, **kw)
    l_bce = _safe_bce(evid_f["probs"][:, 1], labels, class_weights=class_weights)
    total = l_f + beta_m * l_m + beta_u * l_u + gamma * l_bce
    return total, {"evid_f": l_f.item(), "evid_m": l_m.item(), "evid_u": l_u.item(),
                   "bce_f": l_bce.item(), "total": total.item()}
