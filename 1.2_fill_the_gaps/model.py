"""Probabilistic inpainting U-Net: pretrained encoder, outputs mean + std per pixel."""
import os

ROOT = "work"
os.environ.setdefault("TORCH_HOME", f"{ROOT}/weights/torch")   # pretrained-weights cache under work/
os.environ.setdefault("HF_HOME", f"{ROOT}/weights/hf")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def push_pull_fill(x, obs, levels=8):
    """Fast hole filling on GPU. x, obs: (B,1,H,W); obs=1 where observed."""
    xs, os_ = [x * obs], [obs]
    for _ in range(levels):
        xs.append(F.avg_pool2d(xs[-1], 2, ceil_mode=True))
        os_.append(F.avg_pool2d(os_[-1], 2, ceil_mode=True))
    est = xs[-1] / os_[-1].clamp_min(1e-6)
    for lvl in range(levels - 1, -1, -1):
        up = F.interpolate(est, size=xs[lvl].shape[-2:], mode="bilinear", align_corners=False)
        w = os_[lvl].clamp(0, 1)
        own = xs[lvl] / os_[lvl].clamp_min(1e-6)
        est = torch.where(os_[lvl] > 1e-6, w * own + (1 - w) * up, up)
    return torch.where(obs > 0, x, est)


def normalize(img, obs):
    """Per-image robust normalisation from observed pixels. Returns normed img, (center, scale)."""
    v = img[obs]
    lo, hi = np.percentile(v, [1, 99])
    s = max(hi - lo, 0.05 * (v.max() - v.min()), 1e-12)   # guard against near-flat percentiles
    c = float(np.median(v))
    return (img - c) / float(s), (c, float(s))


def gaussian_crps_t(y, mu, sd):
    z = (y - mu) / sd
    pdf = torch.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    cdf = 0.5 * (1 + torch.erf(z / np.sqrt(2)))
    return sd * (z * (2 * cdf - 1) + 2 * pdf - 1 / np.sqrt(np.pi))


def harmonic_fill(x, obs, iters=300):
    """Push-pull init, then Jacobi relaxation of the Laplace equation inside the holes
    (observed pixels fixed). Smooth, edge-continuous fill, close to biharmonic quality."""
    f = push_pull_fill(x, obs)
    k = torch.tensor([[0, .25, 0], [.25, 0, .25], [0, .25, 0]], device=x.device, dtype=x.dtype)[None, None]
    for _ in range(iters):
        nb = F.conv2d(F.pad(f, (1, 1, 1, 1), mode="replicate"), k)
        f = torch.where(obs > 0, x, nb)
    return f


class InpaintNet(nn.Module):
    def __init__(self, encoder="resnet34", weights="imagenet", prefill="pushpull"):
        super().__init__()
        self.prefill = prefill
        self.net = smp.Unet(encoder, encoder_weights=weights, in_channels=3, classes=2)

    def forward(self, x, obs):
        """x: normalised image with anything at missing pixels; obs: 1 = observed."""
        x = torch.where(obs > 0, x, torch.zeros_like(x)).float()
        obs = obs.float()
        with torch.autocast("cuda", enabled=False):        # relaxation needs fp32 precision
            fill = harmonic_fill(x, obs) if self.prefill == "harmonic" else push_pull_fill(x, obs)
        out = self.net(torch.cat([fill, obs, x], 1))
        mu = fill + out[:, :1]
        sd = F.softplus(out[:, 1:2]) + 1e-3
        return mu, sd
