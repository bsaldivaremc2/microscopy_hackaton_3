"""Sample the latent-diffusion inpainter: N posterior samples per image -> per-pixel mean and std,
observed pixels pasted back, std calibrated per mask kind on the held-out self-supervised tasks.

    python predict_ldm.py RUN [--samples 16] [--steps 30] [--noise] [--submit TAG]

--noise adds the image's white-noise variance (estimated from row differences) to the sample
variance: decoded VAE samples are smooth, while the true pixels carry unpredictable noise.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F

from data import load_127, DATASETS
from ldm import load_vae, LatentCodec, condition, make_denoiser, sample, to_unit, from_unit
from selfsup import make_tasks
from baseline import fit_std_scales
from predict import table

RUNS = "work/runs/ldm"


def load(run):
    net = make_denoiser().cuda().eval()
    net.load_state_dict(torch.load(f"{RUNS}/{run}/ema.pt", map_location="cuda"))
    return net, LatentCodec(load_vae())


def white_noise(masked, mask):
    d = np.diff(np.where(mask, np.nan, masked), axis=1)
    s = np.nanstd(d) / np.sqrt(2)
    return float(s) if np.isfinite(s) else 0.0


@torch.no_grad()
def predict(net, codec, masked, mask, n=16, steps=30, noise=False, seed=0, return_samples=False):
    obs = ~mask
    u, lohi = to_unit(np.where(obs, masked, 0).astype(np.float32), obs)
    u = np.where(obs, u, 0).astype(np.float32)
    H, W = u.shape
    ph, pw = (-H) % 8, (-W) % 8
    up = np.pad(u, ((0, ph), (0, pw)), mode="reflect"); op = np.pad(obs, ((0, ph), (0, pw)), mode="reflect")
    ut = torch.from_numpy(up)[None, None].cuda(); ot = torch.from_numpy(op.astype(np.float32))[None, None].cuda()
    cond = condition(ut, ot).repeat(n, 1, 1, 1)
    g = torch.Generator(device="cuda").manual_seed(seed)
    z = sample(net, cond, n_steps=steps, generator=g)
    xs = torch.cat([codec.decode(z[i:i + 8]) for i in range(0, n, 8)])[:, 0, :H, :W]
    xs = from_unit(xs.cpu().numpy(), lohi)
    xs = np.where(mask[None], xs, masked[None])
    mu, sd = xs.mean(0), xs.std(0)
    if noise:
        sd = np.sqrt(sd ** 2 + white_noise(masked, mask) ** 2)
    mu = np.where(mask, mu, masked).astype(np.float32)
    return (mu, sd.astype(np.float32), xs) if return_samples else (mu, sd.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--submit", default=None)
    a = ap.parse_args()
    net, codec = load(a.run)
    val_ids = set(json.load(open(f"{RUNS}/{a.run}/config.json"))["val_ids"])
    tasks = [dict(t, id=f'{t["id"]}#{sd}') for sd in (123, 124, 125)
             for t in make_tasks(seed=sd) if t["id"] in val_ids]
    pm = {t["id"]: predict(net, codec, t["masked"], t["mask"], a.samples, a.steps, a.noise) for t in tasks}
    sm = fit_std_scales(tasks, pm)
    for name, s in (("LDM (raw std)", {k: 1.0 for k in sm}), ("LDM (calibrated)", sm)):
        k, m = table(tasks, pm, s)
        print(f"\n== {name}\n{k.round(4)}\nmean: " + "  ".join(f"{i}={v:.4f}" for i, v in m.items()))
    print("std scales", {k: round(v, 2) for k, v in sm.items()})
    tag = f"{a.run}_n{a.samples}_s{a.steps}{'_noise' if a.noise else ''}"
    os.makedirs("results", exist_ok=True)
    json.dump(sm, open(f"results/scales_ldm_{tag}.json", "w"))
    if a.submit:
        from score import check
        tot = []
        for ds in DATASETS:
            preds = {}
            for sid, s in load_127(ds).items():
                mu, sd = predict(net, codec, s["masked"], s["mask"], a.samples, a.steps, a.noise)
                preds[sid] = {"mean": mu, "std": sd * sm[s["kind"]]}
            tot.append(check(preds, ds, tag=a.submit, maps=True)["overall"]["crps"])
        print("mean CRPS over datasets:", np.mean(tot))


if __name__ == "__main__":
    main()
