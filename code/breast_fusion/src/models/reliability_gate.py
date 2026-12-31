"""
Evidential Reliability Gate.
Maps modality-specific vacuity to gate weights via exponential kernel.
Zero additional learnable parameters.
"""

import torch
import torch.nn as nn


class EvidentialReliabilityGate(nn.Module):
    """Gate modality contributions based on evidential uncertainty.
    
    r_mu = exp(-vacuity_mu / tau)
    alpha_mu = r_mu / (r_m + r_u + eps)
    g_f = alpha_m * g_m + alpha_u * g_u
    """

    def __init__(self, tau=0.5, eps=1e-8):
        super().__init__()
        self.tau = tau
        self.eps = eps

    def forward(self, g_m, g_u, vac_m, vac_u):
        """
        Args:
            g_m:   (B, d) mammography global embedding
            g_u:   (B, d) ultrasound global embedding
            vac_m: (B,)   mammography vacuity
            vac_u: (B,)   ultrasound vacuity
        Returns:
            g_f:        (B, d) gated fused embedding
            gate_m:     (B,) mammography gate weight
            gate_u:     (B,) ultrasound gate weight
        """
        r_m = torch.exp(-vac_m / self.tau)  # (B,)
        r_u = torch.exp(-vac_u / self.tau)  # (B,)

        denom = r_m + r_u + self.eps
        gate_m = r_m / denom  # (B,)
        gate_u = r_u / denom  # (B,)

        g_f = gate_m.unsqueeze(-1) * g_m + gate_u.unsqueeze(-1) * g_u  # (B, d)

        return g_f, gate_m, gate_u


if __name__ == "__main__":
    gate = EvidentialReliabilityGate(tau=0.5)
    g_m = torch.randn(4, 256)
    g_u = torch.randn(4, 256)
    vac_m = torch.tensor([0.1, 0.3, 0.8, 0.5])
    vac_u = torch.tensor([0.6, 0.2, 0.1, 0.5])
    g_f, w_m, w_u = gate(g_m, g_u, vac_m, vac_u)
    print(f"Fused: {g_f.shape}")
    print(f"Gate weights (mammo): {w_m.tolist()}")
    print(f"Gate weights (US):    {w_u.tolist()}")
    print(f"Sum:                  {(w_m + w_u).tolist()}")
    print(f"Learnable params: {sum(p.numel() for p in gate.parameters())}")
