"""
Fusion rule of the opinion-fusion model ("fusion_v2"; used by fusion_model_v2.py): conflict-aware evidential
fusion with learned reliability discounting and support for a missing modality.

This replaces the embedding-level reliability gate (reliability_gate.py) with
fusion at the Dempster-Shafer *opinion* level:

    1. Each modality's Dirichlet alpha -> DS mass over frame {benign, malignant}
       with focal elements {0}, {1}, Theta(=uncertainty).
    2. A small learned net produces a per-sample reliability coefficient beta in
       (0,1) per modality; the mass is discounted toward Theta (Shafer
       discounting) -> a modality with a low beta contributes less evidence.
    3. The two discounted masses are combined with a *conflict-aware* rule that
       smoothly blends Dempster's rule (low conflict) with averaging (high
       conflict), because Dempster's rule can give counter-intuitive results
       when the two opinions disagree strongly.
    4. A missing modality is represented as full-vacuity mass (b=0, u=1), which
       is the identity element of Dempster's rule -> the same forward pass
       serves mammo-only, US-only, and both.

Adapted from:
  - Sensoy et al. (2018) evidential DL; Han et al. (2023) trusted multi-view.
  - Huang & Denoeux et al. (MICCAI 2022; Information Fusion 2025) contextual
    discounting (there: segmentation, raw Dempster's rule). Differences here:
    classification, conflict-aware combination, missing-modality, calibration.
"""

import torch
import torch.nn as nn

_EPS = 1e-8


def alpha_to_mass(alpha):
    """Dirichlet alpha (B, 2) -> (belief b (B,2) over singletons, vacuity u (B,)).

    b_k = e_k / S = (alpha_k - 1) / S,   u = K / S,   with K = 2 classes.
    Guarantees b0 + b1 + u = 1.
    """
    alpha = alpha.float()
    S = alpha.sum(dim=-1, keepdim=True)                 # (B,1)
    b = (alpha - 1.0) / S.clamp(min=_EPS)               # (B,2)
    u = (alpha.shape[-1] / S.squeeze(-1)).clamp(0.0, 1.0)  # (B,)
    return b, u


def mass_to_alpha(b, u, num_classes=2):
    """Inverse map: (b (B,2), u (B,)) -> Dirichlet alpha (B,2).

    S = K / u,   e_k = b_k * S,   alpha_k = e_k + 1.
    """
    u = u.clamp(min=_EPS)
    S = (num_classes / u).unsqueeze(-1)                 # (B,1)
    evidence = b.clamp(min=0.0) * S                     # (B,2)
    return evidence + 1.0


def discount_mass(b, u, beta):
    """Shafer discounting of a mass function toward the frame Theta by reliability beta in (0,1).

    m'(A) = beta * m(A) for singleton A,   m'(Theta) = beta*m(Theta) + (1-beta).
    beta=1 keeps the opinion; beta->0 collapses it to full vacuity (ignored).
    """
    beta = beta.view(-1, 1)                              # (B,1)
    b_d = beta * b                                       # (B,2)
    u_d = (beta.squeeze(-1) * u) + (1.0 - beta.squeeze(-1))
    return b_d, u_d


def _dempster(b1, u1, b2, u2):
    """Dempster's rule for the focal elements {0}, {1}, Theta. Returns (b (B,2), u (B,), conflict K (B,))."""
    b1_0, b1_1 = b1[:, 0], b1[:, 1]
    b2_0, b2_1 = b2[:, 0], b2[:, 1]

    # Conflict mass: singletons that disagree
    K = b1_0 * b2_1 + b1_1 * b2_0                        # (B,)

    c0 = b1_0 * b2_0 + b1_0 * u2 + u1 * b2_0
    c1 = b1_1 * b2_1 + b1_1 * u2 + u1 * b2_1
    cu = u1 * u2

    denom = (1.0 - K).clamp(min=_EPS)
    b_out = torch.stack([c0, c1], dim=-1) / denom.unsqueeze(-1)
    u_out = cu / denom
    return b_out, u_out, K


def _average(b1, u1, b2, u2):
    """Average of the two masses, following Murphy (2000)."""
    return 0.5 * (b1 + b2), 0.5 * (u1 + u2)


def conflict_aware_combine(b1, u1, b2, u2, k0=0.5, temp=0.1):
    """Blend Dempster (low conflict) with averaging (high conflict).

    w(K) = sigmoid((K - k0) / temp) rises with conflict; the combined opinion
    is (1-w)*Dempster + w*Average, then renormalised to a valid mass function.
    Returns (b (B,2), u (B,), diagnostics dict).
    """
    b_d, u_d, K = _dempster(b1, u1, b2, u2)
    b_a, u_a = _average(b1, u1, b2, u2)

    w = torch.sigmoid((K - k0) / temp)                  # (B,)
    w_ = w.unsqueeze(-1)
    b = (1.0 - w_) * b_d + w_ * b_a
    u = (1.0 - w) * u_d + w * u_a

    # Renormalise to guard against numerical drift near high conflict.
    total = (b.sum(dim=-1) + u).clamp(min=_EPS)         # (B,)
    b = b / total.unsqueeze(-1)
    u = u / total
    return b, u, {"conflict": K, "blend_w": w}


class ReliabilityDiscountNet(nn.Module):
    """Maps a modality embedding -> reliability coefficient beta in (0,1).

    A learned, per-sample discount. Its input is the modality embedding, whereas
    the parameter-free gate (reliability_gate.py) uses only the vacuity.
    """

    def __init__(self, in_dim, hidden=64, dropout=0.1, init_bias=2.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # Bias init so beta starts near 1 (trust both modalities early on).
        nn.init.constant_(self.net[-1].bias, init_bias)

    def forward(self, g):
        return torch.sigmoid(self.net(g)).squeeze(-1)   # (B,)


class EvidentialOpinionFusion(nn.Module):
    """Conflict-aware evidential fusion of two modality opinions.

    Consumes per-modality Dirichlet alphas + embeddings; produces a fused
    evidential opinion (same dict schema as EvidentialHead) plus diagnostics
    (per-modality reliability beta, conflict K, blend weight w).
    """

    def __init__(self, embed_dim, num_classes=2, k0=0.5, temp=0.1,
                 learn_reliability=True, conflict_aware=True, hidden=64, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.k0 = k0
        self.temp = temp
        self.learn_reliability = learn_reliability
        self.conflict_aware = conflict_aware
        if learn_reliability:
            self.beta_m = ReliabilityDiscountNet(embed_dim, hidden, dropout)
            self.beta_u = ReliabilityDiscountNet(embed_dim, hidden, dropout)

    def forward(self, alpha_m, alpha_u, g_m, g_u, drop_m=None, drop_u=None):
        """
        Args:
            alpha_m, alpha_u: (B, 2) per-modality Dirichlet parameters
            g_m, g_u:         (B, d) per-modality embeddings (for reliability net)
            drop_m, drop_u:   (B,) bool/float masks; 1 = modality PRESENT, 0 = missing.
                              None = present for all. A missing modality is set to
                              full-vacuity mass (identity for Dempster's rule).
        Returns:
            fused: dict {evidence, alpha, probs, vacuity, strength}
            diag:  dict {beta_m, beta_u, conflict, blend_w}
        """
        b_m, u_m = alpha_to_mass(alpha_m)
        b_u, u_u = alpha_to_mass(alpha_u)

        # Learned reliability discounting
        if self.learn_reliability:
            beta_m = self.beta_m(g_m)
            beta_u = self.beta_u(g_u)
            b_m, u_m = discount_mass(b_m, u_m, beta_m)
            b_u, u_u = discount_mass(b_u, u_u, beta_u)
        else:
            beta_m = torch.ones(b_m.shape[0], device=b_m.device)
            beta_u = torch.ones(b_u.shape[0], device=b_u.device)

        # Missing-modality masking -> full vacuity (b=0, u=1)
        if drop_m is not None:
            m = drop_m.float().view(-1, 1)
            b_m = b_m * m
            u_m = u_m * m.squeeze(-1) + (1.0 - m.squeeze(-1))
        if drop_u is not None:
            m = drop_u.float().view(-1, 1)
            b_u = b_u * m
            u_u = u_u * m.squeeze(-1) + (1.0 - m.squeeze(-1))

        if self.conflict_aware:
            b_f, u_f, diag = conflict_aware_combine(
                b_m, u_m, b_u, u_u, k0=self.k0, temp=self.temp
            )
        else:
            # Ablation: raw Dempster's rule (no conflict-aware blending).
            b_f, u_f, K = _dempster(b_m, u_m, b_u, u_u)
            total = (b_f.sum(dim=-1) + u_f).clamp(min=_EPS)
            b_f = b_f / total.unsqueeze(-1)
            u_f = u_f / total
            diag = {"conflict": K, "blend_w": torch.zeros_like(K)}

        alpha_f = mass_to_alpha(b_f, u_f, self.num_classes)
        S = alpha_f.sum(dim=-1)
        fused = {
            "evidence": alpha_f - 1.0,
            "alpha": alpha_f,
            "probs": alpha_f / S.unsqueeze(-1),
            "vacuity": u_f,                 # DS vacuity of the fused opinion
            "strength": S,
        }
        diag.update({"beta_m": beta_m, "beta_u": beta_u})
        return fused, diag


# Self-test of the mass conversions, the combination rule and the module.
if __name__ == "__main__":
    torch.manual_seed(0)
    B, d = 8, 256

    def rand_alpha(hi=20.0):
        return 1.0 + torch.rand(B, 2) * hi

    a_m, a_u = rand_alpha(), rand_alpha()
    g_m, g_u = torch.randn(B, d), torch.randn(B, d)

    print("=== 1. Round-trip alpha -> mass -> alpha ===")
    b, u = alpha_to_mass(a_m)
    a_back = mass_to_alpha(b, u)
    print(f"  max reconstruction error: {(a_m - a_back).abs().max().item():.2e}  (want ~0)")
    print(f"  mass sums to 1?  max|b0+b1+u - 1| = {((b.sum(-1) + u) - 1).abs().max().item():.2e}")

    print("\n=== 2. Full-vacuity is the identity element of Dempster's rule ===")
    b1, u1 = alpha_to_mass(a_m)
    b0 = torch.zeros_like(b1); uall = torch.ones(B)          # full vacuity
    b_out, u_out, K = _dempster(b1, u1, b0, uall)
    print(f"  combine(m, vacuous) == m ?  max err = {(b_out - b1).abs().max().item():.2e}, K max = {K.max().item():.2e}")

    print("\n=== 3. Conflict-aware combine stays a valid mass function ===")
    # Force high conflict: modality m certain-benign, u certain-malignant
    a_conf_m = torch.tensor([[40.0, 1.0]]).repeat(B, 1)
    a_conf_u = torch.tensor([[1.0, 40.0]]).repeat(B, 1)
    bm, um = alpha_to_mass(a_conf_m); bu, uu = alpha_to_mass(a_conf_u)
    bf, uf, diag = conflict_aware_combine(bm, um, bu, uu)
    print(f"  conflict K = {diag['conflict'][0].item():.3f}, blend_w = {diag['blend_w'][0].item():.3f}")
    print(f"  fused mass sums to 1?  {((bf.sum(-1)+uf)-1).abs().max().item():.2e}")
    print(f"  fused probs (should be ~0.5/0.5 under symmetric conflict): {bf[0].tolist()}, u={uf[0].item():.3f}")

    print("\n=== 4. Module forward + gradient flow through reliability net ===")
    fusion = EvidentialOpinionFusion(embed_dim=d)
    a_m.requires_grad_(False)
    fused, diag = fusion(a_m, a_u, g_m, g_u)
    loss = fused["probs"][:, 1].mean()
    loss.backward()
    grad_ok = fusion.beta_m.net[0].weight.grad is not None
    print(f"  fused vacuity range: [{fused['vacuity'].min():.3f}, {fused['vacuity'].max():.3f}]")
    print(f"  beta_m range: [{diag['beta_m'].min():.3f}, {diag['beta_m'].max():.3f}]")
    print(f"  gradient reaches reliability net? {grad_ok}")

    print("\n=== 5. Missing modality raises fused uncertainty ===")
    fused_both, _ = fusion(a_m, a_u, g_m, g_u)
    drop = torch.zeros(B)  # ultrasound missing for all
    fused_miss, _ = fusion(a_m, a_u, g_m, g_u, drop_u=drop)
    print(f"  mean vacuity both = {fused_both['vacuity'].mean():.3f}")
    print(f"  mean vacuity US-missing = {fused_miss['vacuity'].mean():.3f}  (should be higher)")
