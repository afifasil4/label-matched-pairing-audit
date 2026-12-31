"""
Synthetic image corruptions by modality, for train_fusion_v2.py (options --corrupt_p and --degrade_us;
both are 0 in the commands of REPRODUCIBILITY.md).

  - mammography: low contrast, as in dense tissue (compress dynamic range)
  - ultrasound:  speckle noise (multiplicative) and acoustic shadowing (band)
  - shared:      Gaussian blur

They operate on already-normalised image tensors (C,H,W) or batches (B,C,H,W).
Severity in {1..5}; severity 0 means no corruption.
"""

import torch


def _levels(severity, scale):
    return 0.0 if severity <= 0 else scale[min(severity, len(scale)) - 1]


def reduce_contrast(img, severity):
    """Dense-tissue-like contrast loss: pull pixels toward the image mean."""
    s = _levels(severity, [0.2, 0.4, 0.6, 0.75, 0.9])
    mean = img.mean(dim=(-2, -1), keepdim=True)
    return mean + (img - mean) * (1.0 - s)


def speckle_noise(img, severity, generator=None):
    """Multiplicative speckle typical of ultrasound."""
    s = _levels(severity, [0.15, 0.3, 0.5, 0.7, 1.0])
    noise = torch.randn(img.shape, generator=generator, device=img.device, dtype=img.dtype)
    return img + s * img.abs() * noise


def acoustic_shadow(img, severity):
    """Pull a vertical band toward 0, the mean gray level of a normalised image (a simple stand-in for acoustic shadowing)."""
    s = _levels(severity, [0.2, 0.35, 0.5, 0.7, 0.85])
    if s == 0:
        return img
    C, H, W = img.shape[-3:]
    bw = int(W * (0.15 + 0.15 * severity / 5))
    start = (W - bw) // 2
    out = img.clone()
    out[..., :, start:start + bw] = out[..., :, start:start + bw] * (1.0 - s)
    return out


def gaussian_blur(img, severity):
    """Separable Gaussian blur via depthwise conv."""
    import torch.nn.functional as F
    sigma = _levels(severity, [0.5, 1.0, 1.5, 2.0, 3.0])
    if sigma == 0:
        return img
    k = max(3, int(2 * round(3 * sigma) + 1))
    ax = torch.arange(k, dtype=torch.float32, device=img.device) - (k - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2)); g = (g / g.sum())
    kernel = (g[:, None] * g[None, :])[None, None]
    x = img if img.dim() == 4 else img.unsqueeze(0)
    C = x.shape[1]
    kernel = kernel.expand(C, 1, k, k).to(x.dtype)
    x = F.pad(x, [k // 2] * 4, mode="reflect")
    out = F.conv2d(x, kernel, groups=C)
    return out if img.dim() == 4 else out.squeeze(0)


CORRUPTIONS = {
    "mammo_contrast": reduce_contrast,
    "us_speckle": speckle_noise,
    "us_shadow": acoustic_shadow,
    "blur": gaussian_blur,
}


def apply_corruption(img, name, severity):
    return CORRUPTIONS[name](img, severity)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 64, 64)
    print("=== corruption suite self-test ===")
    for name in CORRUPTIONS:
        prev = 0.0
        mono = True
        for sev in range(0, 6):
            out = apply_corruption(x, name, sev)
            delta = (out - x).abs().mean().item()
            if sev > 0 and delta < prev - 1e-6:
                mono = False
            prev = delta
            assert out.shape == x.shape, f"{name} changed shape"
        print(f"  {name:16s} shape OK, perturbation increases with severity: {mono}")
