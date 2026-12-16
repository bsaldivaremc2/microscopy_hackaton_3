"""Train the probabilistic inpainting U-Net.

Training data (no ground truth of the challenge is used):
  * clean SICM images from challenge 1.2 (random crops, synthetic masks), and
  * the 1.27 masked images themselves: a second synthetic mask hides visible pixels,
    the loss is computed on those pixels only (self-supervised, transductive).
A fraction of the 1.27 images is held out (by image) for calibration/validation.
"""
import argparse, json, os, time
import numpy as np
import torch

from data import load_127, load_12_frames, is_sicm_test, DATASETS
from masks import KINDS, make
from model import InpaintNet, normalize, gaussian_crps_t

CROP = 192


def split_ids(seed=0, val_frac=0.2):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for ds in DATASETS:
        ids = sorted(load_127(ds))
        rng.shuffle(ids)
        nv = max(1, int(round(val_frac * len(ids))))
        val += ids[:nv]; train += ids[nv:]
    return train, val


class Sampler:
    def __init__(self, train_ids, p_sicm=0.4, seed=0, cut_rows=None, sicm_holdout=False, p_scar=0.0):
        self.rng = np.random.default_rng(seed)
        self.sicm = [f["img"] for f in load_12_frames() if not (sicm_holdout and is_sicm_test(f))]
        self.chal = []
        for ds in DATASETS:
            for sid, s in load_127(ds).items():
                if sid in train_ids:
                    self.chal.append((s["masked"], ~s["mask"]))
        self.p_sicm = p_sicm
        self.cut_rows = cut_rows      # None: 30 % of the crop; int: absolute rows (real masks: 77)
        self.p_scar = p_scar          # share of masks drawn from the organisers' scar.py (1.2 types)
        if p_scar > 0:
            import sys
            from eval12 import KIT
            sys.path.insert(0, KIT)
            import scar
            self.scar = scar
            self.scar_methods = [m for m in scar.SAMPLERS if m != "from_file"]

    def one(self, crop=None):
        CROP_ = crop or CROP
        r = self.rng
        if r.random() < self.p_sicm:
            img = self.sicm[r.integers(len(self.sicm))]
            obs0 = np.ones_like(img, bool)
        else:
            img, obs0 = self.chal[r.integers(len(self.chal))]
        H, W = img.shape
        y0, x0 = r.integers(0, H - CROP_ + 1), r.integers(0, W - CROP_ + 1)
        img = img[y0:y0 + CROP_, x0:x0 + CROP_]; obs0 = obs0[y0:y0 + CROP_, x0:x0 + CROP_]
        if r.random() < 0.5: img, obs0 = img[:, ::-1], obs0[:, ::-1]
        if r.random() < 0.5: img, obs0 = img[::-1], obs0[::-1]
        if obs0.mean() < 0.3:
            return None
        kind = KINDS[r.integers(len(KINDS))]
        if self.p_scar > 0 and r.random() < self.p_scar:
            meth = self.scar_methods[r.integers(len(self.scar_methods))]
            m2 = self.scar.METHODS[meth]((CROP_, CROP_), r, **self.scar.SAMPLERS[meth](r))
        elif kind == "cutoff":   # cut 30 % above the lowest observed row
            rows = np.where(obs0.any(1))[0]
            last = rows.max(); n = self.cut_rows or int(round(0.3 * CROP_))
            m2 = np.zeros_like(obs0); m2[max(0, last - n + 1):] = True
        else:
            m2 = make(kind, r, CROP_, CROP_)
        obs = obs0 & ~m2
        tgt = obs0 & m2
        if tgt.sum() < 20 or obs.sum() < 100:
            return None
        x, _ = normalize(np.where(obs0, img, 0).astype(np.float32), obs)
        if np.abs(x[obs0]).max() > 50:   # extreme outliers: skip sample
            return None
        return x.astype(np.float32), obs, tgt

    def batch(self, n, crop=None):
        out = []
        while len(out) < n:
            s = self.one(crop)
            if s is not None:
                out.append(s)
        x = torch.from_numpy(np.stack([o[0] for o in out]))[:, None]
        obs = torch.from_numpy(np.stack([o[1] for o in out]))[:, None].float()
        tgt = torch.from_numpy(np.stack([o[2] for o in out]))[:, None].float()
        return x, obs, tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--prefill", default="harmonic", choices=["pushpull", "harmonic"])
    ap.add_argument("--cut_rows", type=int, default=None)
    ap.add_argument("--sicm_holdout", action="store_true", help="exclude 1.2 test sessions")
    ap.add_argument("--p_scar", type=float, default=0.0, help="share of scar.py masks")
    ap.add_argument("--all", action="store_true", help="train on all 1.27 images (no hold-out)")
    ap.add_argument("--out", default="work/runs/1.27/r34")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    train_ids, val_ids = split_ids()
    if a.all:
        train_ids = train_ids + val_ids
    json.dump(dict(vars(a), val_ids=val_ids), open(f"{a.out}/config.json", "w"), indent=1)
    samp = Sampler(set(train_ids), seed=a.seed, cut_rows=a.cut_rows, sicm_holdout=a.sicm_holdout, p_scar=a.p_scar)
    dev = "cuda"
    net = InpaintNet(a.encoder, prefill=a.prefill).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        x, obs, tgt = (t.to(dev) for t in samp.batch(a.bs))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu, sd = net(x, obs)
        crps = gaussian_crps_t(x, mu.float(), sd.float())
        loss = (crps * tgt).sum() / tgt.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        run.append(loss.item())
        if step % 200 == 0:
            print(f"step {step} crps {np.mean(run[-200:]):.4f}  {time.time()-t0:.0f}s", flush=True)
    torch.save(net.state_dict(), f"{a.out}/model.pt")


if __name__ == "__main__":
    main()
