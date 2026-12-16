"""Latent diffusion inpainting with a frozen pretrained FLUX VAE (16-channel latents, 8x down)
and an LDM-style U-Net denoiser trained with rectified flow (flow matching).

Conditioning (concatenated to the noisy latent, like Stable-Diffusion inpainting, but in pixel
space so it is exact and costs no VAE pass): the harmonically pre-filled observed image and the
observation mask, rearranged losslessly to latent resolution with pixel-unshuffle (2 x 64 = 128 ch).
Images are mapped to [-1, 1] with per-image robust percentiles of the observed pixels and
replicated to 3 channels for the VAE; decoded images are averaged back to one channel.
"""
import numpy as np
import torch
import torch.nn.functional as F

from model import harmonic_fill   # also sets HF_HOME / TORCH_HOME to D

VAE_REPO, VAE_SUB = "ostris/Flex.1-alpha", "vae"   # FLUX.1 VAE weights, Apache-2.0 repo, not gated


def load_vae(device="cuda"):
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(VAE_REPO, subfolder=VAE_SUB, torch_dtype=torch.float32)
    vae = vae.to(device).eval().requires_grad_(False)
    return vae


def to_unit(img, obs):
    """Per-image affine map to roughly [-1, 1] from observed pixels. Returns tensor and (lo, hi)."""
    v = img[obs]
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi - lo < 1e-12:
        hi = lo + 1e-12
    return (img - lo) / (hi - lo) * 2 - 1, (float(lo), float(hi))


def from_unit(x, lohi):
    lo, hi = lohi
    return (x + 1) / 2 * (hi - lo) + lo


class LatentCodec:
    """Encode/decode single-channel images in [-1, 1] with the FLUX VAE."""

    def __init__(self, vae):
        self.vae = vae
        self.sf = vae.config.scaling_factor
        self.sh = vae.config.shift_factor or 0.0

    @torch.no_grad()
    def encode(self, x):                      # x: (B,1,H,W) in [-1,1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.vae.encode(x.clamp(-1.5, 1.5).repeat(1, 3, 1, 1)).latent_dist.mean
        return ((z.float() - self.sh) * self.sf)

    @torch.no_grad()
    def decode(self, z):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.vae.decode(z / self.sf + self.sh).sample
        return x.float().mean(1, keepdim=True)


COND_CH = 128


def condition(x_unit, obs):
    """x_unit: (B,1,H,W) observed image in [-1,1] (anything at holes); obs: (B,1,H,W) 1=observed.
    -> conditioning tensor (B,128,H/8,W/8)."""
    fill = harmonic_fill(torch.where(obs > 0, x_unit, torch.zeros_like(x_unit)), obs)
    return F.pixel_unshuffle(torch.cat([fill, obs * 2 - 1], 1), 8)


def make_denoiser(latent_ch=16, cond_ch=COND_CH, width=(192, 384, 576), attn_levels=(False, True, True)):
    from diffusers import UNet2DModel
    down = tuple("AttnDownBlock2D" if a else "DownBlock2D" for a in attn_levels)
    up = tuple("AttnUpBlock2D" if a else "UpBlock2D" for a in reversed(attn_levels))
    return UNet2DModel(in_channels=latent_ch + cond_ch, out_channels=latent_ch,
                       block_out_channels=width, down_block_types=down, up_block_types=up,
                       layers_per_block=2, attention_head_dim=64, norm_num_groups=32)


def velocity(net, z_t, t, cond):
    """Rectified flow: z_t = (1-t) z0 + t eps, network predicts v = eps - z0."""
    return net(torch.cat([z_t, cond], 1), t * 1000).sample


@torch.no_grad()
def sample(net, cond, n_steps=30, generator=None):
    """Euler ODE from noise (t=1) to data (t=0). cond: (B,128,h,w). Returns z0 (B,16,h,w)."""
    B, _, h, w = cond.shape
    z = torch.randn(B, 16, h, w, device=cond.device, generator=generator)
    ts = torch.linspace(1, 0, n_steps + 1, device=cond.device)
    for i in range(n_steps):
        t, tn = ts[i], ts[i + 1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = velocity(net, z, t.expand(B), cond).float()
        z = z + (tn - t) * v
    return z
