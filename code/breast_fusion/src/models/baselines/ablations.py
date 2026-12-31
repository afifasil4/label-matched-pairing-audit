"""
Ablation variants A2 to A5 of FusionModel (gated spatial cross-attention, "proposed" in build_model), and
build_model(), which returns a fusion model by its name. train_baselines.py, scripts/eval_crosspair.py and
scripts/check_batch_independence.py use it.
"""

import torch
import torch.nn as nn
from src.models.swin_encoder import SwinEncoderSpatial
from src.models.spatial_xattn import BidirectionalSpatialCrossAttention, CrossAttentionLayer
from src.models.evidential_head import EvidentialHead
from src.models.reliability_gate import EvidentialReliabilityGate
from src.models.fusion_model import AttentivePool, FusionModel


class LearnedSoftmaxGate(nn.Module):
    """Parametric gate learned from features. Replaces EvidentialReliabilityGate."""

    def __init__(self, d_model=256):
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, g_m, g_u, vac_m=None, vac_u=None):
        gate_input = torch.cat([g_m, g_u], dim=-1)
        gate_logits = self.gate_mlp(gate_input)
        gate_weights = torch.softmax(gate_logits, dim=-1)
        gate_m = gate_weights[:, 0]
        gate_u = gate_weights[:, 1]
        g_f = gate_m.unsqueeze(-1) * g_m + gate_u.unsqueeze(-1) * g_u
        return g_f, gate_m, gate_u


class FusionAblationLearnedGate(FusionModel):
    """A2: Replace evidential gate with learned softmax gate."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gate = LearnedSoftmaxGate(kwargs.get("proj_dim", 256))


class SigmoidHead(nn.Module):
    """Standard sigmoid classification head (no evidential)."""

    def __init__(self, in_dim, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        logit = self.mlp(x).squeeze(-1)  # (B,)
        prob = torch.sigmoid(logit)
        # Return dict matching EvidentialHead interface
        probs = torch.stack([1 - prob, prob], dim=-1)  # (B, 2)
        return {
            "evidence": torch.zeros_like(probs),
            "alpha": torch.ones_like(probs),
            "probs": probs,
            "vacuity": torch.full_like(prob, 0.5),  # constant, no uncertainty info
            "strength": torch.full_like(prob, 4.0),
            "logit": logit,
        }


class FusionAblationNonEvidential(nn.Module):
    """A3: full spatial cross-attention, but with sigmoid heads, BCE loss only, the learned softmax gate, and dropout 0.2
    (FusionModel: 0.1)."""

    def __init__(self, pretrained=True, proj_dim=256, n_heads=4, n_layers=2,
                 hidden_dim=128, dropout=0.2):
        super().__init__()
        self.encoder_m = SwinEncoderSpatial(pretrained=pretrained)
        self.encoder_u = SwinEncoderSpatial(pretrained=pretrained)
        d_e = self.encoder_m.embed_dim

        self.proj_m = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))
        self.proj_u = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))

        self.cross_attn = BidirectionalSpatialCrossAttention(
            d_model=proj_dim, n_heads=n_heads, n_layers=n_layers, dropout=dropout)

        self.pool_m = AttentivePool(proj_dim)
        self.pool_u = AttentivePool(proj_dim)

        # Learned gate (since no evidential uncertainty available)
        self.gate = LearnedSoftmaxGate(proj_dim)

        # Sigmoid heads instead of evidential
        self.head_m = SigmoidHead(proj_dim, hidden_dim, dropout)
        self.head_u = SigmoidHead(proj_dim, hidden_dim, dropout)
        self.head_f = SigmoidHead(proj_dim, hidden_dim, dropout)

    def forward(self, x_m, x_u):
        tokens_m = self.encoder_m(x_m)
        tokens_u = self.encoder_u(x_u)

        z_m = self.proj_m(tokens_m)
        z_u = self.proj_u(tokens_u)

        z_m_ref, z_u_ref, attn_maps = self.cross_attn(z_m, z_u)

        g_m, pw_m = self.pool_m(z_m_ref)
        g_u, pw_u = self.pool_u(z_u_ref)

        evid_m = self.head_m(g_m)
        evid_u = self.head_u(g_u)

        g_f, gate_m, gate_u = self.gate(g_m, g_u)
        evid_f = self.head_f(g_f)

        extras = {"gate_m": gate_m.detach(), "gate_u": gate_u.detach(),
                  "attn_maps": attn_maps, "g_m": g_m, "g_u": g_u, "g_f": g_f,
                  "pool_weights_m": pw_m, "pool_weights_u": pw_u}

        return evid_f, evid_m, evid_u, extras


class UnidirectionalSpatialCrossAttention(nn.Module):
    """Only mammography queries ultrasound. No reverse direction."""

    def __init__(self, d_model=256, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.layers_m2u = nn.ModuleList([
            CrossAttentionLayer(d_model, n_heads, dropout) for _ in range(n_layers)
        ])

    def forward(self, z_m, z_u):
        attn = None
        for layer in self.layers_m2u:
            z_m, attn = layer(z_m, z_u)
        # z_u is NOT refined (no u←m direction)
        return z_m, z_u, {"m2u": attn, "u2m": None}


class FusionAblationUnidirectional(FusionModel):
    """A4: Only m←u cross-attention, no u←m."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        proj_dim = kwargs.get("proj_dim", 256)
        n_heads = kwargs.get("n_heads", 4)
        n_layers = kwargs.get("n_layers", 2)
        dropout = kwargs.get("dropout", 0.1)
        self.cross_attn = UnidirectionalSpatialCrossAttention(
            proj_dim, n_heads, n_layers, dropout)


def build_reduced_fusion(**kwargs):
    """A5: FusionModel with one layer and two heads (L=1, h=2) instead of L=2, h=4."""
    kwargs["n_layers"] = 1
    kwargs["n_heads"] = 2
    return FusionModel(**kwargs)


def build_model(model_name, pretrained=True, **kwargs):
    """Build a model by name.

    Args:
        model_name: one of 'proposed', 'concat', 'global_xattn', 'trusted_mv',
                    'ablation_learned_gate', 'ablation_non_evidential',
                    'ablation_unidir', 'ablation_reduced'
    """
    from src.models.baselines.fusion_baselines import (
        ConcatFusion, GlobalXAttnFusion, TrustedMultiView)

    builders = {
        "proposed": lambda: FusionModel(pretrained=pretrained, **kwargs),
        "concat": lambda: ConcatFusion(pretrained=pretrained),
        "global_xattn": lambda: GlobalXAttnFusion(pretrained=pretrained),
        "trusted_mv": lambda: TrustedMultiView(pretrained=pretrained),
        "ablation_learned_gate": lambda: FusionAblationLearnedGate(pretrained=pretrained, **kwargs),
        "ablation_non_evidential": lambda: FusionAblationNonEvidential(pretrained=pretrained),
        "ablation_unidir": lambda: FusionAblationUnidirectional(pretrained=pretrained, **kwargs),
        "ablation_reduced": lambda: build_reduced_fusion(pretrained=pretrained, **kwargs),
    }

    if model_name not in builders:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(builders.keys())}")

    model = builders[model_name]()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Built '{model_name}' with {n_params:.1f}M parameters")
    return model
