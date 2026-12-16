"""Learned sub-pixel refiner: fast dense initial flow (DIS) -> U-Net predicts the residual flow at
full resolution from [I0, I1 warped back by the current flow, their difference]; applied
iteratively (re-warp, predict residual again).  Trained on synthetic pairs from the 'tif'
reference only (exact ground truth); benchmarked cross-specimen on 'bmp'.

    python refine.py train --steps 6000
    python refine.py bench --weights RUN/refiner.pt
"""
import argparse, json, os, sys, time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
import synth as S
from methods import dis_flow

ROOT = "work"
os.environ.setdefault("TORCH_HOME", f"{ROOT}/weights/torch")
RUNS = f"{ROOT}/runs/1.23"


def norm(I):
    I = I.astype(np.float32)
    return (I - I.mean()) / (I.std() + 1e-6)


class Refiner(nn.Module):
    def __init__(self, encoder="resnet18"):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.net = smp.Unet(encoder, encoder_weights="imagenet", in_channels=3, classes=2)

    def forward(self, a, bw):
        """a, bw: (B,1,H,W) normalised reference and back-warped current image. Returns residual flow (px)."""
        x = torch.cat([a, bw, bw - a], 1)
        H, W = x.shape[-2:]
        ph, pw = (-H) % 32, (-W) % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return self.net(x)[..., :H, :W]


def backwarp_t(b, flow):
    """b: (B,1,H,W), flow (B,2,H,W) in px: sample b at x + flow(x)."""
    B, _, H, W = b.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=b.device), torch.arange(W, device=b.device), indexing="ij")
    gx = (xx[None] + flow[:, 0]) / (W - 1) * 2 - 1; gy = (yy[None] + flow[:, 1]) / (H - 1) * 2 - 1
    return F.grid_sample(b, torch.stack([gx, gy], -1), mode="bicubic", padding_mode="border", align_corners=True)


def refine(net, a, b, flow, n_iter=2):
    for _ in range(n_iter):
        flow = flow + net(a, backwarp_t(b, flow))
    return flow


class Pairs(IterableDataset):
    def __init__(self, ref_key, size, seed, appearance=0.0):
        self.ref_key, self.size, self.seed, self.appearance = ref_key, size, seed, appearance

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 7919)
        ref = S.load_ref(self.ref_key)
        while True:
            smooth = rng.random() < 0.4          # also train on the smooth regime
            kw = dict(small_scale=0.0, p_band=0.0, p_crack=0.0, smooth_amp=0.5) if smooth else {}
            I0, I1, u, v, cr = S.make_pair(rng, ref, self.size, appearance=self.appearance,
                                           max_shift=float(rng.choice([2.0, 8.0, 16.0])),
                                           max_strain=float(rng.choice([0.005, 0.02, 0.05])), **kw)
            du, dv = dis_flow(I0, I1)
            yield (torch.from_numpy(norm(I0))[None], torch.from_numpy(norm(I1))[None],
                   torch.from_numpy(np.stack([du, dv])), torch.from_numpy(np.stack([u, v])))


def train(a):
    os.makedirs(a.out, exist_ok=True)
    net = Refiner(a.encoder).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    dl = iter(DataLoader(Pairs("tif", a.size, 0, a.appearance), batch_size=a.bs, num_workers=8))
    t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        A, B, init, gt = (t.cuda(non_blocking=True) for t in next(dl))
        flow = init; loss = 0
        for k in range(2):                       # unrolled 2 refinement iterations
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = net(A, backwarp_t(B, flow))
            flow = flow + r.float()
            m = 8
            loss = loss + (flow - gt)[..., m:-m, m:-m].abs().mean() * (0.5 if k == 0 else 1.0)
            flow = flow.detach() if k == 0 else flow
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            run.append(((flow - gt)[..., 8:-8, 8:-8].norm(dim=1).mean().item(), (init - gt)[..., 8:-8, 8:-8].norm(dim=1).mean().item()))
        if step % 200 == 0:
            r_ = np.mean(run[-200:], 0)
            print(f"step {step} EPE refined {r_[0]:.4f} (DIS init {r_[1]:.4f})  {time.time()-t0:.0f}s", flush=True)
        if step % 1000 == 0 or step == a.steps:
            torch.save(net.state_dict(), f"{a.out}/refiner.pt")


class DisRefine:
    """Callable for bench/pipeline: DIS init + learned refinement (tiled for large images)."""
    def __init__(self, weights, encoder="resnet18", n_iter=2, tile=1024):
        self.net = Refiner(encoder).cuda().eval()
        self.net.load_state_dict(torch.load(weights, map_location="cuda"))
        self.n_iter, self.tile = n_iter, tile

    @torch.no_grad()
    def __call__(self, I0, I1):
        du, dv = dis_flow(I0, I1)
        a = torch.from_numpy(norm(I0))[None, None].cuda(); b = torch.from_numpy(norm(I1))[None, None].cuda()
        flow = torch.from_numpy(np.stack([du, dv]))[None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(self.n_iter):
                flow = flow + self.net(a, backwarp_t(b, flow)).float()
        torch.cuda.synchronize()
        f = flow[0].float().cpu().numpy()
        return f[0], f[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--encoder", default="resnet18"); ap.add_argument("--out", default=f"{RUNS}/refiner")
    ap.add_argument("--appearance", type=float, default=0.0, help="prob. of synthetic appearance change in I1")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
