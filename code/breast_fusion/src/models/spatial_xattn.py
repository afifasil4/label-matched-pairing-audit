"""
Bidirectional Spatial Cross-Attention.
Each layer: mammo queries US tokens + US queries mammo tokens, with FFN.
"""

import torch
import torch.nn as nn


class CrossAttentionLayer(nn.Module):
    """One direction of cross-attention: query_tokens attend to context_tokens."""

    def __init__(self, d_model=256, n_heads=4, dropout=0.1, ffn_ratio=4):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d_model // n_heads

        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_ratio, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, query, context):
        """
        Args:
            query:   (B, N_s, d) tokens that do the querying
            context: (B, N_s, d) tokens that provide K and V
        Returns:
            refined: (B, N_s, d) refined query tokens
            attn_weights: (B, n_heads, N_s, N_s) attention maps
        """
        B, N, d = query.shape

        # Pre-norm cross-attention
        q = self.W_q(self.ln_q(query))    # (B, N, d)
        k = self.W_k(self.ln_kv(context)) # (B, N, d)
        v = self.W_v(self.ln_kv(context)) # (B, N, d)

        # Reshape for multi-head: (B, n_heads, N, d_h)
        q = q.view(B, N, self.n_heads, self.d_h).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_h).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_h).transpose(1, 2)

        # Scaled dot-product attention
        scale = self.d_h ** 0.5
        attn = (q @ k.transpose(-2, -1)) / scale  # (B, h, N, N)
        attn_weights = attn.softmax(dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        # Apply attention to values
        out = (attn_weights @ v)  # (B, h, N, d_h)
        out = out.transpose(1, 2).reshape(B, N, d)  # (B, N, d)
        out = self.W_o(out)

        # Residual
        query = query + out

        # Pre-norm FFN + residual
        query = query + self.ffn(self.ln_ffn(query))

        return query, attn_weights.detach()


class BidirectionalSpatialCrossAttention(nn.Module):
    """Stack of L bidirectional spatial cross-attention layers."""

    def __init__(self, d_model=256, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.layers_m2u = nn.ModuleList([
            CrossAttentionLayer(d_model, n_heads, dropout) for _ in range(n_layers)
        ])
        self.layers_u2m = nn.ModuleList([
            CrossAttentionLayer(d_model, n_heads, dropout) for _ in range(n_layers)
        ])

    def forward(self, z_m, z_u):
        """
        Args:
            z_m: (B, N_s, d) mammography spatial tokens
            z_u: (B, N_s, d) ultrasound spatial tokens
        Returns:
            z_m_refined: (B, N_s, d)
            z_u_refined: (B, N_s, d)
            attn_maps: dict with attention weights from last layer
        """
        attn_m2u, attn_u2m = None, None
        for layer_m2u, layer_u2m in zip(self.layers_m2u, self.layers_u2m):
            z_m, attn_m2u = layer_m2u(z_m, z_u)   # mammo queries US
            z_u, attn_u2m = layer_u2m(z_u, z_m)   # US queries mammo

        return z_m, z_u, {"m2u": attn_m2u, "u2m": attn_u2m}


if __name__ == "__main__":
    xattn = BidirectionalSpatialCrossAttention(d_model=256, n_heads=4, n_layers=2)
    z_m = torch.randn(2, 144, 256)
    z_u = torch.randn(2, 144, 256)
    out_m, out_u, attn = xattn(z_m, z_u)
    print(f"Input:  z_m={z_m.shape}, z_u={z_u.shape}")
    print(f"Output: out_m={out_m.shape}, out_u={out_u.shape}")
    print(f"Attn:   m2u={attn['m2u'].shape}, u2m={attn['u2m'].shape}")
    print(f"Params: {sum(p.numel() for p in xattn.parameters()) / 1e6:.2f}M")
