"""
Swin-T encoder returning Stage-4 spatial feature maps (B, 144, 768).
"""

import torch
import torch.nn as nn
import timm


class SwinEncoderSpatial(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            img_size=384,
        )
        self.d_e = 768

    def forward(self, x):
        features = self.backbone(x)          # (B, 12, 12, 768)
        B = features.shape[0]
        return features.reshape(B, -1, self.d_e)  # (B, 144, 768)

    @property
    def spatial_dim(self):
        return 144

    @property
    def embed_dim(self):
        return self.d_e