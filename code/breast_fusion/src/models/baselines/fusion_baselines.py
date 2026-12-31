"""
Trainable fusion baselines, with their names in build_model (ablations.py):
  - ConcatFusion ("concat"): concatenate global embeddings + evidential head
  - GlobalXAttnFusion ("global_xattn"): cross-attention on 1 global token per modality + learned softmax gate
  - TrustedMultiView ("trusted_mv"): independent Dirichlet per modality + Dempster-Shafer combination
"""

import torch
import torch.nn as nn
from src.models.swin_encoder import SwinEncoderSpatial
from src.models.evidential_head import EvidentialHead


class ConcatFusion(nn.Module):
    """Dual encoders → global avg pool → concatenate → evidential head."""

    def __init__(self, pretrained=True, proj_dim=256, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.encoder_m = SwinEncoderSpatial(pretrained=pretrained)
        self.encoder_u = SwinEncoderSpatial(pretrained=pretrained)
        d_e = self.encoder_m.embed_dim

        self.proj_m = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))
        self.proj_u = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))

        # Head takes concatenated embeddings (2 * proj_dim)
        self.head_f = EvidentialHead(proj_dim * 2, hidden_dim, dropout=dropout)
        # Modality heads for auxiliary losses
        self.head_m = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)
        self.head_u = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)

    def forward(self, x_m, x_u):
        tokens_m = self.encoder_m(x_m)  # (B, 144, 768)
        tokens_u = self.encoder_u(x_u)

        g_m = self.proj_m(tokens_m).mean(dim=1)  # (B, 256)
        g_u = self.proj_u(tokens_u).mean(dim=1)

        g_concat = torch.cat([g_m, g_u], dim=-1)  # (B, 512)

        evid_f = self.head_f(g_concat)
        evid_m = self.head_m(g_m)
        evid_u = self.head_u(g_u)

        extras = {"g_m": g_m, "g_u": g_u, "gate_m": torch.full((x_m.shape[0],), 0.5, device=x_m.device),
                  "gate_u": torch.full((x_m.shape[0],), 0.5, device=x_m.device), "attn_maps": {}}

        return evid_f, evid_m, evid_u, extras


class GlobalXAttnFusion(nn.Module):
    """Dual encoders → global pool → cross-attention on 1 token → learned softmax gate."""

    def __init__(self, pretrained=True, proj_dim=256, n_heads=4, n_layers=2,
                 hidden_dim=128, dropout=0.2):
        super().__init__()
        self.encoder_m = SwinEncoderSpatial(pretrained=pretrained)
        self.encoder_u = SwinEncoderSpatial(pretrained=pretrained)
        d_e = self.encoder_m.embed_dim

        self.proj_m = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))
        self.proj_u = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))

        # Cross-attention on global tokens (1 token per modality)
        self.xattn_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.xattn_layers.append(nn.MultiheadAttention(proj_dim, n_heads, dropout=dropout, batch_first=True))

        # Learned softmax gate (parametric, unlike evidential gate)
        self.gate_mlp = nn.Sequential(
            nn.Linear(proj_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

        self.head_f = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)
        self.head_m = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)
        self.head_u = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)

    def forward(self, x_m, x_u):
        tokens_m = self.encoder_m(x_m)
        tokens_u = self.encoder_u(x_u)

        g_m = self.proj_m(tokens_m).mean(dim=1)  # (B, 256)
        g_u = self.proj_u(tokens_u).mean(dim=1)

        # Cross-attention on single global tokens (unsqueeze to add seq dim)
        g_m_seq = g_m.unsqueeze(1)  # (B, 1, 256)
        g_u_seq = g_u.unsqueeze(1)

        for layer in self.xattn_layers:
            g_m_refined, _ = layer(g_m_seq, g_u_seq, g_u_seq)
            g_u_refined, _ = layer(g_u_seq, g_m_seq, g_m_seq)
            g_m_seq = g_m_seq + g_m_refined
            g_u_seq = g_u_seq + g_u_refined

        g_m_final = g_m_seq.squeeze(1)  # (B, 256)
        g_u_final = g_u_seq.squeeze(1)

        # Learned softmax gate
        gate_input = torch.cat([g_m_final, g_u_final], dim=-1)  # (B, 512)
        gate_logits = self.gate_mlp(gate_input)  # (B, 2)
        gate_weights = torch.softmax(gate_logits, dim=-1)  # (B, 2)
        gate_m = gate_weights[:, 0]
        gate_u = gate_weights[:, 1]

        g_f = gate_m.unsqueeze(-1) * g_m_final + gate_u.unsqueeze(-1) * g_u_final

        evid_f = self.head_f(g_f)
        evid_m = self.head_m(g_m_final)
        evid_u = self.head_u(g_u_final)

        extras = {"gate_m": gate_m.detach(), "gate_u": gate_u.detach(),
                  "g_m": g_m_final, "g_u": g_u_final, "attn_maps": {}}

        return evid_f, evid_m, evid_u, extras


class TrustedMultiView(nn.Module):
    """Independent encoders + Dempster-Shafer combination of Dirichlet predictions.
    No cross-modal interaction. Based on Han et al. (2023)."""

    def __init__(self, pretrained=True, proj_dim=256, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.encoder_m = SwinEncoderSpatial(pretrained=pretrained)
        self.encoder_u = SwinEncoderSpatial(pretrained=pretrained)
        d_e = self.encoder_m.embed_dim

        self.proj_m = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))
        self.proj_u = nn.Sequential(nn.Linear(d_e, proj_dim), nn.LayerNorm(proj_dim))

        self.head_m = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)
        self.head_u = EvidentialHead(proj_dim, hidden_dim, dropout=dropout)

    def forward(self, x_m, x_u):
        tokens_m = self.encoder_m(x_m)
        tokens_u = self.encoder_u(x_u)

        g_m = self.proj_m(tokens_m).mean(dim=1)
        g_u = self.proj_u(tokens_u).mean(dim=1)

        evid_m = self.head_m(g_m)
        evid_u = self.head_u(g_u)

        # Dempster-Shafer combination of two Dirichlet distributions
        evid_f = self._ds_combine(evid_m, evid_u)

        gate_m = (evid_m["strength"] / (evid_m["strength"] + evid_u["strength"])).detach()
        gate_u = 1.0 - gate_m

        extras = {"gate_m": gate_m, "gate_u": gate_u, "g_m": g_m, "g_u": g_u, "attn_maps": {}}

        return evid_f, evid_m, evid_u, extras

    def _ds_combine(self, evid_1, evid_2):
        """Dempster-Shafer combination of two Dirichlet-based opinions."""
        alpha_1 = evid_1["alpha"]  # (B, K)
        alpha_2 = evid_2["alpha"]
        K = alpha_1.shape[-1]

        # Convert to belief masses
        S_1 = alpha_1.sum(dim=-1, keepdim=True)
        S_2 = alpha_2.sum(dim=-1, keepdim=True)
        b_1 = (alpha_1 - 1) / S_1  # belief per class
        b_2 = (alpha_2 - 1) / S_2
        u_1 = K / S_1  # uncertainty mass
        u_2 = K / S_2

        # Combine beliefs
        b_combined = (b_1 * b_2 + b_1 * u_2 + b_2 * u_1)
        u_combined = u_1 * u_2

        # Normalize
        normalization = b_combined.sum(dim=-1, keepdim=True) + u_combined
        b_combined = b_combined / (normalization + 1e-8)
        u_combined = u_combined / (normalization + 1e-8)

        # Back to Dirichlet parameters
        S_combined = K / (u_combined + 1e-8)
        alpha_combined = b_combined * S_combined + 1

        evidence_combined = alpha_combined - 1
        strength_combined = alpha_combined.sum(dim=-1)
        probs_combined = alpha_combined / strength_combined.unsqueeze(-1)
        vacuity_combined = K / strength_combined

        return {
            "evidence": evidence_combined,
            "alpha": alpha_combined,
            "probs": probs_combined,
            "vacuity": vacuity_combined,
            "strength": strength_combined,
        }
