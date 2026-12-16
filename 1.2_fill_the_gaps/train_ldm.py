"""Train the latent-diffusion inpainter (frozen FLUX VAE + LDM U-Net, rectified flow).

* Every image (1.27 masked images and SICM frames) is normalised once to [-1, 1] from its observed
  pixels; its holes are filled harmonically and the result is VAE-encoded once per flip
  (the training targets, precomputed).
* A training sample is a random 8-aligned section (128/192 px) of an image, with an extra
  synthetic mask on top of the real holes. The model sees the remaining pixels (pixel-unshuffle
  conditioning) and must generate the full latent.
* "Predict everything, learn only from what we know": each latent cell's loss is weighted by
  the fraction of truly observed pixels under it (ambient-diffusion style), so real holes that
  were only harmonically filled do not teach the model.
The 1.27 hold-out split is the same as for the regression U-Net.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

import train as T
from data import load_127, load_12_frames, is_sicm_test, DATASETS
from masks import KINDS, make
from ldm import load_vae, LatentCodec, condition, make_denoiser, velocity, to_unit
from model import harmonic_fill

RUNS = "work/runs/ldm"
FLIPS = [(), (3,), (2,), (2, 3)]


class LatentPool:
    def __init__(self, codec, train_ids, sicm_holdout=False, p_sicm=0.4, p_scar=0.3, seed=0):
        self.rng = np.random.default_rng(seed)
        self.p_sicm, self.p_scar = p_sicm, p_scar
        if p_scar > 0:
            from eval12 import KIT
            sys.path.insert(0, KIT)
            import scar
            self.scar = scar
            self.scar_methods = [m for m in scar.SAMPLERS if m != "from_file"]
        chal = [(s["masked"], ~s["mask"]) for ds in DATASETS for sid, s in load_127(ds).items() if sid in train_ids]
        sicm = [(f["img"], np.ones_like(f["img"], bool)) for f in load_12_frames()
                if not (sicm_holdout and is_sicm_test(f))]
        self.groups = {"chal": self._prep(chal, codec), "sicm": self._prep(sicm, codec)}
        print(f"latent pool: {len(self.groups['chal'])} challenge + {len(self.groups['sicm'])} SICM images", flush=True)

    @torch.no_grad()
    def _prep(self, items, codec):
        out = []
        for img, obs in items:
            H, W = (img.shape[0] // 8) * 8, (img.shape[1] // 8) * 8
            img, obs = img[:H, :W], obs[:H, :W]
            if obs.mean() < 0.3 or img[obs].std() == 0:
                continue
            u, _ = to_unit(np.where(obs, img, 0).astype(np.float32), obs)
            u = np.where(obs, u, 0).astype(np.float32)
            ut = torch.from_numpy(u)[None, None].cuda(); ot = torch.from_numpy(obs.astype(np.float32))[None, None].cuda()
            fill = harmonic_fill(ut, ot)
            Z = [codec.encode(fill.flip(f) if f else fill)[0] for f in FLIPS]
            out.append(dict(u=u, obs=obs, Z=Z))
        return out

    def one(self, crop):
        r = self.rng
        g = self.groups["sicm" if r.random() < self.p_sicm else "chal"]
        it = g[r.integers(len(g))]
        fi = r.integers(4); f = FLIPS[fi]
        u, obs0 = it["u"], it["obs"]
        if 3 in f: u, obs0 = u[:, ::-1], obs0[:, ::-1]
        if 2 in f: u, obs0 = u[::-1], obs0[::-1]
        H, W = u.shape
        if H < crop or W < crop:
            return None
        y0 = 8 * r.integers(0, (H - crop) // 8 + 1); x0 = 8 * r.integers(0, (W - crop) // 8 + 1)
        u = u[y0:y0 + crop, x0:x0 + crop]; obs0 = obs0[y0:y0 + crop, x0:x0 + crop]
        Z = it["Z"][fi][:, y0 // 8:(y0 + crop) // 8, x0 // 8:(x0 + crop) // 8]
        if obs0.mean() < 0.3:
            return None
        if self.p_scar > 0 and r.random() < self.p_scar:
            meth = self.scar_methods[r.integers(len(self.scar_methods))]
            m2 = self.scar.METHODS[meth]((crop, crop), r, **self.scar.SAMPLERS[meth](r))
        else:
            kind = KINDS[r.integers(len(KINDS))]
            if kind == "cutoff":
                last = np.where(obs0.any(1))[0].max(); n = int(round(0.3 * crop))
                m2 = np.zeros_like(obs0); m2[max(0, last - n + 1):] = True
            else:
                m2 = make(kind, r, crop, crop)
        obs = obs0 & ~m2
        if (obs0 & m2).sum() < 20 or obs.sum() < 100:
            return None
        return np.ascontiguousarray(u), obs, np.ascontiguousarray(obs0), Z

    def batch(self, n, crop):
        out = []
        while len(out) < n:
            s = self.one(crop)
            if s is not None:
                out.append(s)
        u = torch.from_numpy(np.stack([o[0] for o in out]))[:, None].cuda()
        obs = torch.from_numpy(np.stack([o[1] for o in out]))[:, None].float().cuda()
        known = torch.from_numpy(np.stack([o[2] for o in out]))[:, None].float().cuda()
        Z = torch.stack([o[3] for o in out])
        return u, obs, known, Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--crops", type=int, nargs="+", default=[128, 192])
    ap.add_argument("--p_scar", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sicm_holdout", action="store_true")
    ap.add_argument("--out", default=f"{RUNS}/ldm_s0")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    train_ids, val_ids = T.split_ids()
    if a.all:
        train_ids = train_ids + val_ids
    json.dump(dict(vars(a), val_ids=val_ids), open(f"{a.out}/config.json", "w"), indent=1)

    codec = LatentCodec(load_vae())
    pool = LatentPool(codec, set(train_ids), a.sicm_holdout, p_scar=a.p_scar, seed=a.seed)
    del codec; torch.cuda.empty_cache()                 # VAE not needed during training
    net = make_denoiser().cuda()
    print(f"denoiser params: {sum(p.numel() for p in net.parameters())/1e6:.1f} M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))

    t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        u, obs, known, z0 = pool.batch(a.bs, int(rng.choice(a.crops)))
        cond = condition(u, obs)
        w = F.avg_pool2d(known, 8)                       # fraction truly known per latent cell
        eps = torch.randn_like(z0)
        t = torch.sigmoid(torch.randn(z0.shape[0], device="cuda"))     # logit-normal timesteps
        zt = (1 - t)[:, None, None, None] * z0 + t[:, None, None, None] * eps
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = velocity(net, zt, t, cond)
        loss = ((v.float() - (eps - z0)) ** 2 * w).sum() / (w.sum() * z0.shape[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); ema.update_parameters(net)
        run.append(loss.item())
        if step % 250 == 0:
            print(f"step {step} loss {np.mean(run[-250:]):.4f}  {time.time()-t0:.0f}s", flush=True)
        if step % 5000 == 0 or step == a.steps:
            torch.save(ema.module.state_dict(), f"{a.out}/ema.pt")


if __name__ == "__main__":
    main()
