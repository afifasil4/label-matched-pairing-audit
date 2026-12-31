"""
Model of the convolutional check ("mnv3_concat_ce"; Paper1/CNN_CHECK_PROTOCOL.md), trained by scripts/train_cnn_check.py.

Two MobileNetV3-Large encoders (torchvision, pinned IMAGENET1K_V2 weights), global-average-pooled
features concatenated, and a plain two-logit softmax head. No evidential head, gate or auxiliary loss.
"""

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

WEIGHTS = MobileNet_V3_Large_Weights.IMAGENET1K_V2


class MobileNetConcatCE(nn.Module):
    def __init__(self, pretrained=True, dropout=0.2):
        super().__init__()
        weights = WEIGHTS if pretrained else None
        # Parameter names contain "encoder" so build_optimizer puts them in the backbone group.
        self.encoder_m = mobilenet_v3_large(weights=weights).features
        self.encoder_u = mobilenet_v3_large(weights=weights).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * 960, 2))

    def forward(self, x_m, x_u):
        g_m = self.pool(self.encoder_m(x_m)).flatten(1)
        g_u = self.pool(self.encoder_u(x_u)).flatten(1)
        return self.head(torch.cat([g_m, g_u], dim=1))


if __name__ == "__main__":
    model = MobileNetConcatCE(pretrained=True).eval()
    x = torch.randn(2, 3, 384, 384)
    with torch.no_grad():
        out = model(x, x)
    print(f"weights {WEIGHTS}; params {sum(p.numel() for p in model.parameters())/1e6:.1f}M; logits {tuple(out.shape)}")
