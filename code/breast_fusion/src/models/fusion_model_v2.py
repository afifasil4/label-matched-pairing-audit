"""
Opinion-fusion model (FusionModelV2, "fusion_v2"): conflict-aware evidential fusion of opinions, with modality
dropout. Uses the same encoders / cross-attention / pooling / modality
evidential heads as fusion_model.py, but replaces its embedding-level
reliability gate + fused head with EvidentialOpinionFusion.

One model covers three input regimes:
    - "both"  : mammography + ultrasound
    - "mammo" : mammography only (ultrasound set to full-vacuity mass)
    - "us"    : ultrasound only  (mammography set to full-vacuity mass)

During training, one modality of a sample is dropped with probability
`modality_dropout_p` (never both), so one set of weights is trained for all regimes.
"""

import torch
import torch.nn as nn

from src.models.swin_encoder import SwinEncoderSpatial
from src.models.spatial_xattn import BidirectionalSpatialCrossAttention
from src.models.evidential_head import EvidentialHead
from src.models.fusion_model import AttentivePool
from src.models.evidential_fusion import EvidentialOpinionFusion


class FusionModelV2(nn.Module):
    def __init__(self, pretrained=True, proj_dim=256, n_heads=4, n_layers=2,
                 hidden_dim=128, dropout=0.1, learn_reliability=True,
                 conflict_aware=True, conflict_k0=0.5, conflict_temp=0.1,
                 modality_dropout_p=0.3, no_xattn=False):
        super().__init__()
        self.no_xattn = no_xattn
        self.encoder_m = SwinEncoderSpatial(pretrained=pretrained)
        self.encoder_u = SwinEncoderSpatial(pretrained=pretrained)
        d_e = self.encoder_m.embed_dim

        self.proj_m = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))
        self.proj_u = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))

        self.cross_attn = BidirectionalSpatialCrossAttention(
            d_model=proj_dim, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )
        self.pool_m = AttentivePool(proj_dim)
        self.pool_u = AttentivePool(proj_dim)

        self.head_m = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)
        self.head_u = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)

        self.fusion = EvidentialOpinionFusion(
            embed_dim=proj_dim, k0=conflict_k0, temp=conflict_temp,
            learn_reliability=learn_reliability, conflict_aware=conflict_aware,
            dropout=dropout,
        )
        self.modality_dropout_p = modality_dropout_p
        self.proj_dim = proj_dim

    def _dropout_masks(self, B, device):
        """Return (drop_m, drop_u) present-masks. Drop exactly one modality with
        prob p; never drop both."""
        drop_m = torch.ones(B, device=device)
        drop_u = torch.ones(B, device=device)
        if self.modality_dropout_p <= 0:
            return drop_m, drop_u
        do_drop = torch.rand(B, device=device) < self.modality_dropout_p
        drop_us = torch.rand(B, device=device) < 0.5   # which one to drop
        drop_m[do_drop & ~drop_us] = 0.0
        drop_u[do_drop & drop_us] = 0.0
        return drop_m, drop_u

    def forward(self, x_m, x_u=None, regime="both", bypass_xattn=False):
        """
        regime: "both" | "mammo" | "us". At train time with modality_dropout_p>0
        and regime="both", per-sample random dropout is applied instead.

        NOTE: with both inputs, regime="mammo" and regime="us" still run cross-attention, so the mammography opinion
        depends on x_u and the ultrasound opinion on x_m. Two inference controls remove that:
          x_u=None          true ultrasound absence (regime="mammo" only): the
                            ultrasound encoder and every cross-modal route are skipped.
          bypass_xattn=True each stream sees only its own tokens (mechanism test).
        """
        B = x_m.shape[0]
        device = x_m.device
        if x_u is None and regime != "mammo":
            raise ValueError("x_u=None (ultrasound absent) requires regime='mammo'")

        tokens_m = self.encoder_m(x_m)
        z_m = self.proj_m(tokens_m)
        if x_u is None:
            z_m_ref, z_u_ref, attn_maps = z_m, None, None
        else:
            tokens_u = self.encoder_u(x_u)
            z_u = self.proj_u(tokens_u)
            if self.no_xattn or bypass_xattn:
                z_m_ref, z_u_ref, attn_maps = z_m, z_u, None   # no cross-modal interaction
            else:
                z_m_ref, z_u_ref, attn_maps = self.cross_attn(z_m, z_u)
        g_m, pool_w_m = self.pool_m(z_m_ref)
        evid_m = self.head_m(g_m)

        if z_u_ref is None:
            # Placeholder ultrasound opinion (zero evidence); masked to full vacuity below.
            g_u, pool_w_u = torch.zeros_like(g_m), None
            alpha_u = torch.ones_like(evid_m["alpha"])
            evid_u = {"evidence": alpha_u - 1.0, "alpha": alpha_u,
                      "probs": alpha_u / alpha_u.sum(-1, keepdim=True),
                      "vacuity": torch.ones(B, device=device), "strength": alpha_u.sum(-1)}
        else:
            g_u, pool_w_u = self.pool_u(z_u_ref)
            evid_u = self.head_u(g_u)

        # Determine present-masks
        if regime == "mammo":
            drop_m = torch.ones(B, device=device); drop_u = torch.zeros(B, device=device)
        elif regime == "us":
            drop_m = torch.zeros(B, device=device); drop_u = torch.ones(B, device=device)
        elif self.training:
            drop_m, drop_u = self._dropout_masks(B, device)
        else:
            drop_m = torch.ones(B, device=device); drop_u = torch.ones(B, device=device)

        evid_f, diag = self.fusion(
            evid_m["alpha"], evid_u["alpha"], g_m, g_u, drop_m=drop_m, drop_u=drop_u
        )

        extras = {
            "beta_m": diag["beta_m"], "beta_u": diag["beta_u"],
            "conflict": diag["conflict"], "blend_w": diag["blend_w"],
            "drop_m": drop_m, "drop_u": drop_u,
            "attn_maps": attn_maps,
            "pool_weights_m": pool_w_m, "pool_weights_u": pool_w_u,
            "g_m": g_m, "g_u": g_u,
        }
        return evid_f, evid_m, evid_u, extras


if __name__ == "__main__":
    model = FusionModelV2(pretrained=False, modality_dropout_p=0.5)
    x_m = torch.randn(4, 3, 384, 384)
    x_u = torch.randn(4, 3, 384, 384)

    model.train()
    evid_f, evid_m, evid_u, extras = model(x_m, x_u)
    print("=== FusionModelV2 (train, random modality dropout) ===")
    print(f"  params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print(f"  drop_m present-mask: {extras['drop_m'].tolist()}")
    print(f"  drop_u present-mask: {extras['drop_u'].tolist()}")
    print(f"  fused probs shape: {evid_f['probs'].shape}, vacuity: {evid_f['vacuity'].tolist()}")

    model.eval()
    with torch.no_grad():
        for regime in ("both", "mammo", "us"):
            out, _, _, _ = model(x_m, x_u, regime=regime)
            print(f"  regime={regime:6s} mean vacuity = {out['vacuity'].mean():.3f}")

    print("\n=== Ultrasound isolation of the mammography-only output ===")
    x_u2 = torch.randn(4, 3, 384, 384)
    with torch.no_grad():
        p_none = model(x_m, None, regime="mammo")[0]["probs"]
        p_a = model(x_m, x_u, regime="mammo")[0]["probs"]
        p_b = model(x_m, x_u2, regime="mammo")[0]["probs"]
        p_bypass_a = model(x_m, x_u, regime="mammo", bypass_xattn=True)[0]["probs"]
        p_bypass_b = model(x_m, x_u2, regime="mammo", bypass_xattn=True)[0]["probs"]
    leak = (p_a - p_b).abs().max().item()
    inv = (p_bypass_a - p_bypass_b).abs().max().item()
    same = (p_none - p_bypass_a).abs().max().item()
    print(f"  default path, two ultrasound inputs: max |dp| = {leak:.2e}  (nonzero: x_u reaches the output)")
    print(f"  bypass_xattn, two ultrasound inputs: max |dp| = {inv:.2e}  (want 0)")
    print(f"  x_u=None vs bypass_xattn:            max |dp| = {same:.2e}  (want 0)")
    assert leak > 1e-6, "expected the default mammo path to depend on x_u"
    assert inv < 1e-6 and same < 1e-6, "mammo output still depends on x_u"
    try:
        model(x_m, None, regime="both")
        raise AssertionError("x_u=None with regime='both' should raise")
    except ValueError:
        pass
    print("  isolation checks passed")
