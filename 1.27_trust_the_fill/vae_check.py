"""Can a pretrained natural-image VAE represent our microscopy images? Encode/decode every 1.27
image (holes pre-filled harmonically) and measure the reconstruction error on OBSERVED pixels,
normalised by image range like the server. If this error is larger than our current inpainting
error, latent diffusion with that VAE cannot beat us."""
import os, sys, json
import numpy as np, torch
from model import harmonic_fill   # also sets HF_HOME/TORCH_HOME to D
from data import load_127, DATASETS
from diffusers import AutoencoderKL

VAES = {"sd-vae-ft-mse (4ch)": ("stabilityai/sd-vae-ft-mse", None),
        "sdxl-vae (4ch)": ("madebyollin/sdxl-vae-fp16-fix", None),
        "flux-vae via Flex.1-alpha (16ch)": ("ostris/Flex.1-alpha", "vae")}


@torch.no_grad()
def run(name):
    repo, sub = VAES[name]
    vae = AutoencoderKL.from_pretrained(repo, subfolder=sub, torch_dtype=torch.float32).cuda().eval()
    out = {}
    for ds in DATASETS:
        for sid, s in load_127(ds).items():
            obs = ~s["mask"]; v = s["masked"][obs]
            lo, hi = np.percentile(v, [0.5, 99.5]); rng = v.max() - v.min()
            x = torch.from_numpy(np.where(obs, s["masked"], 0)).float()[None, None].cuda()
            o = torch.from_numpy(obs.astype(np.float32))[None, None].cuda()
            f = harmonic_fill(x, o)
            z = ((f - lo) / (hi - lo)).clamp(-0.2, 1.2) * 2 - 1          # to [-1, 1]
            rec = vae.decode(vae.encode(z.repeat(1, 3, 1, 1)).latent_dist.mean).sample.mean(1, keepdim=True)
            rec = ((rec + 1) / 2 * (hi - lo) + lo)[0, 0].cpu().numpy()
            err = rec[obs] - s["masked"][obs]
            out.setdefault(ds, {}).setdefault(s["kind"], []).append(np.sqrt(np.mean(err ** 2)) / rng)
    return {ds: {k: float(np.mean(v)) for k, v in d.items()} for ds, d in out.items()}


if __name__ == "__main__":
    res = {}
    for n in VAES:
        try:
            res[n] = run(n)
        except Exception as e:
            print("SKIP", n, type(e).__name__, str(e)[:120])
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/vae_check.json", "w"), indent=1)
    for n, r in res.items():
        print(n, {ds: round(float(np.mean(list(d.values()))), 4) for ds, d in r.items()})
