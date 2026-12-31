"""
Unimodal (standalone) model: Swin-T encoder, projection with dropout, mean pooling and an evidential head.
train_unimodal.py freezes the encoder for the first epochs.
"""

import torch
import torch.nn as nn
from src.models.swin_encoder import SwinEncoderSpatial
from src.models.evidential_head import EvidentialHead


class UnimodalModel(nn.Module):
    def __init__(self, pretrained=True, proj_dim=256, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.encoder = SwinEncoderSpatial(pretrained=pretrained)
        self.proj = nn.Sequential(
            nn.Linear(self.encoder.embed_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.Dropout(dropout),
        )
        self.head = EvidentialHead(in_dim=proj_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.proj_dim = proj_dim

    def forward(self, x):
        spatial = self.encoder(x)          # (B, 144, 768)
        projected = self.proj(spatial)      # (B, 144, 256)
        pooled = projected.mean(dim=1)      # (B, 256)
        evid_out = self.head(pooled)
        return evid_out, pooled

    def freeze_encoder(self):
        """Freeze Swin-T backbone parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("  Encoder FROZEN")

    def unfreeze_encoder(self):
        """Unfreeze Swin-T backbone for fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        print("  Encoder UNFROZEN")

    def count_params(self):
        total = sum(p.numel() for p in self.parameters()) / 1e6
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        return total, trainable
