"""
Evidential classification head: two hidden layers with dropout and a softplus output (evidence); alpha = evidence + 1.
"""

import torch
import torch.nn as nn


class EvidentialHead(nn.Module):
    """Maps embedding → Dirichlet parameters for K=2 classes."""

    def __init__(self, in_dim, hidden_dim=128, num_classes=2, dropout=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
            nn.Softplus(),
        )

    def forward(self, x):
        evidence = self.mlp(x)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=-1)
        probs = alpha / strength.unsqueeze(-1)
        vacuity = self.num_classes / strength
        return {
            "evidence": evidence, "alpha": alpha,
            "probs": probs, "vacuity": vacuity, "strength": strength,
        }
