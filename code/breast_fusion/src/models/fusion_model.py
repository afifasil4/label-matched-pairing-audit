"""
Gated spatial cross-attention model ("proposed" in build_model): dual Swin-T encoders → projection →
spatial cross-attention → attentive pooling → modality evidential heads → evidential reliability gate →
fused evidential head.
"""

import torch
import torch.nn as nn
from src.models.swin_encoder import SwinEncoderSpatial
from src.models.spatial_xattn import BidirectionalSpatialCrossAttention
from src.models.evidential_head import EvidentialHead
from src.models.reliability_gate import EvidentialReliabilityGate


class AttentivePool(nn.Module):
    """Learned weighted pooling: (B, N_s, d) → (B, d)."""

    def __init__(self, d_model):
        super().__init__()
        self.attn_vec = nn.Parameter(torch.randn(d_model))

    def forward(self, tokens):
        """
        Args:
            tokens: (B, N_s, d)
        Returns:
            pooled: (B, d)
            weights: (B, N_s) pooling attention weights
        """
        scores = torch.tanh(tokens @ self.attn_vec)    # (B, N_s)
        weights = scores.softmax(dim=-1)                # (B, N_s)
        pooled = (weights.unsqueeze(-1) * tokens).sum(dim=1)  # (B, d)
        return pooled, weights


class FusionModel(nn.Module):
    """Gated spatial cross-attention fusion model with evidential heads.

    Architecture:
        1. Dual Swin-T encoders (separate params) → spatial tokens (B, 144, 768)
        2. Linear projection (768 → 256) per modality
        3. Bidirectional spatial cross-attention (L layers)
        4. Attentive pooling → global embeddings per modality
        5. Modality-specific evidential heads → vacuity per modality
        6. Evidential reliability gate → gated fusion
        7. Fused evidential head → final prediction + uncertainty
    """

    def __init__(self, pretrained=True, proj_dim=256, n_heads=4, n_layers=2,
                 hidden_dim=128, dropout=0.1, gate_tau=0.5):
        super().__init__()

        # 1. Dual encoders
        self.encoder_m = SwinEncoderSpatial(pretrained=pretrained)
        self.encoder_u = SwinEncoderSpatial(pretrained=pretrained)
        d_e = self.encoder_m.embed_dim  # 768

        # 2. Projection
        self.proj_m = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))
        self.proj_u = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))

        # 3. Spatial cross-attention
        self.cross_attn = BidirectionalSpatialCrossAttention(
            d_model=proj_dim, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )

        # 4. Attentive pooling
        self.pool_m = AttentivePool(proj_dim)
        self.pool_u = AttentivePool(proj_dim)

        # 5. Modality-specific evidential heads
        self.head_m = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)
        self.head_u = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)

        # 6. Evidential reliability gate
        self.gate = EvidentialReliabilityGate(tau=gate_tau)

        # 7. Fused evidential head
        self.head_f = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)

        self.proj_dim = proj_dim

    def forward(self, x_m, x_u):
        """
        Args:
            x_m: (B, 3, 384, 384) mammography patches
            x_u: (B, 3, 384, 384) ultrasound patches
        Returns:
            evid_f: dict — fused evidential output (probs, vacuity, alpha, ...)
            evid_m: dict — mammography evidential output
            evid_u: dict — ultrasound evidential output
            extras: dict — gate weights, attention maps, pooling weights
        """
        # 1. Encode
        tokens_m = self.encoder_m(x_m)  # (B, 144, 768)
        tokens_u = self.encoder_u(x_u)  # (B, 144, 768)

        # 2. Project
        z_m = self.proj_m(tokens_m)  # (B, 144, 256)
        z_u = self.proj_u(tokens_u)  # (B, 144, 256)

        # 3. Spatial cross-attention
        z_m_ref, z_u_ref, attn_maps = self.cross_attn(z_m, z_u)

        # 4. Attentive pooling
        g_m, pool_w_m = self.pool_m(z_m_ref)  # (B, 256), (B, 144)
        g_u, pool_w_u = self.pool_u(z_u_ref)  # (B, 256), (B, 144)

        # 5. Modality evidential heads
        evid_m = self.head_m(g_m)
        evid_u = self.head_u(g_u)

        # 6. Evidential reliability gate
        g_f, gate_m, gate_u = self.gate(g_m, g_u, evid_m["vacuity"], evid_u["vacuity"])

        # 7. Fused evidential head
        evid_f = self.head_f(g_f)

        extras = {
            "gate_m": gate_m,           # (B,)
            "gate_u": gate_u,           # (B,)
            "attn_maps": attn_maps,     # dict with m2u, u2m attention matrices
            "pool_weights_m": pool_w_m, # (B, 144)
            "pool_weights_u": pool_w_u, # (B, 144)
            "g_m": g_m,                 # (B, 256)
            "g_u": g_u,                 # (B, 256)
            "g_f": g_f,                 # (B, 256)
        }

        return evid_f, evid_m, evid_u, extras


if __name__ == "__main__":
    model = FusionModel(pretrained=False)
    x_m = torch.randn(2, 3, 384, 384)
    x_u = torch.randn(2, 3, 384, 384)
    evid_f, evid_m, evid_u, extras = model(x_m, x_u)

    print("=== Fusion Model ===")
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print(f"\nFused output:")
    for k, v in evid_f.items():
        print(f"  {k}: {v.shape}")
    print(f"\nGate weights: m={extras['gate_m'].tolist()}, u={extras['gate_u'].tolist()}")
    print(f"Attn map m2u: {extras['attn_maps']['m2u'].shape}")
