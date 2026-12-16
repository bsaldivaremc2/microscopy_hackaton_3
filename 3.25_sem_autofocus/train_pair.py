"""Pair CNN for SEM autofocus/autostigmation: two micrographs of the same region taken at a known
relative lattice offset delta = b - a  ->  per-axis class distribution of a's offset from the optimum.

Pretrained ImageNet backbone (timm), 2-channel input [a, b], delta concatenated to the pooled
features. Trained per CV fold on that fold's training volumes only.

    python train_pair.py --fold 0 [--steps 6000] [--arch resnet34]
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = "work"
CACHE = f"{ROOT}/data/3.25_sem_fastgym/cache"
FOLDS = f"{ROOT}/repos/SEM-FASTGym/configs/folds_cv5.json"
RUNS = f"{ROOT}/runs/3.25"
os.environ.setdefault("HF_HOME", f"{ROOT}/weights/hf")
os.environ.setdefault("TORCH_HOME", f"{ROOT}/weights/torch")
K = 6                      # offsets -K..K per axis (largest volume has h = 5)
NC = 2 * K + 1


def fold_split(k):
    f = next(f for f in json.load(open(FOLDS))["folds"] if f["fold"] == k)
    return f["train"], f["val"]


def load_vols(vids):
    return {v: np.load(f"{CACHE}/{v}.npz")["vol"] for v in vids}


class PairNet(nn.Module):
    def __init__(self, arch="resnet34", pretrained=True):
        super().__init__()
        import timm
        self.body = timm.create_model(arch, pretrained=pretrained, in_chans=3, num_classes=0)
        d = self.body.num_features
        self.head = nn.Sequential(nn.Linear(d + 3, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 3 * NC))

    def forward(self, a, b, delta):
        # a, b: (B,1,H,W) float normalised; channels [a, b, b-a]
        x = torch.cat([a, b, b - a], 1)
        f = self.body(x)
        return self.head(torch.cat([f, delta / 4.0], 1)).view(-1, 3, NC)


def norm_pair(a, b):
    """Both images normalised with a's statistics (keeps the relative contrast change)."""
    m = a.mean(dim=(-2, -1), keepdim=True); s = a.std(dim=(-2, -1), keepdim=True) + 1.0
    return (a - m) / s, (b - m) / s


PROBES = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 0, 0), (-1, 0, 0)]


class PairSampler:
    def __init__(self, vols, seed=0, crop=288, p_probe=0.4):
        self.vols, self.ids = vols, list(vols)
        self.rng = np.random.default_rng(seed); self.crop, self.p_probe = crop, p_probe

    def one(self):
        r = self.rng
        v = self.vols[self.ids[r.integers(len(self.ids))]]
        h = v.shape[0] // 2
        a = r.integers(-h, h + 1, size=3)
        while True:
            if r.random() < self.p_probe:
                d = np.array(PROBES[r.integers(len(PROBES))])
            else:
                d = r.integers(-4, 5, size=3)
            b = a + d
            if np.all(np.abs(b) <= h) and np.any(d != 0):
                break
        ia, ib = v[tuple(a + h)], v[tuple(b + h)]
        c = self.crop
        y, x = r.integers(0, 388 - c + 1, size=2)
        ia, ib = ia[y:y + c, x:x + c], ib[y:y + c, x:x + c]
        if r.random() < 0.5:                       # 180 deg rotation keeps astigmatism axes
            ia, ib = ia[::-1, ::-1], ib[::-1, ::-1]
        return ia, ib, d, a

    def batch(self, n, dev="cuda"):
        s = [self.one() for _ in range(n)]
        A = torch.from_numpy(np.stack([np.ascontiguousarray(o[0]) for o in s])).to(dev)[:, None].float()
        B = torch.from_numpy(np.stack([np.ascontiguousarray(o[1]) for o in s])).to(dev)[:, None].float()
        D = torch.tensor(np.stack([o[2] for o in s]), dtype=torch.float32, device=dev)
        Y = torch.tensor(np.stack([o[3] for o in s]) + K, dtype=torch.long, device=dev)
        # photometric augmentation, same for both images of a pair
        g = torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.2)
        A = 255 * (A / 255).clamp(0, 1) ** g; B = 255 * (B / 255).clamp(0, 1) ** g
        sc = torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.2); off = torch.randn(n, 1, 1, 1, device=dev) * 15
        A = A * sc + off; B = B * sc + off
        nz = torch.rand(n, 1, 1, 1, device=dev) * 6
        A = A + torch.randn_like(A) * nz; B = B + torch.randn_like(B) * nz
        A, B = norm_pair(A, B)
        return A, B, D, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="train on all 40 volumes (deployment)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--arch", default="resnet34")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tr, va = fold_split(a.fold)
    if a.all:
        tr = tr + va
    out = a.out or f"{RUNS}/pair_{a.arch}_f{a.fold}{'_all' if a.all else ''}"
    os.makedirs(out, exist_ok=True)
    json.dump(dict(vars(a), train=tr, val=va), open(f"{out}/config.json", "w"), indent=1)
    t0 = time.time()
    samp = PairSampler(load_vols(tr), seed=a.seed)
    vsamp = PairSampler(load_vols(va), seed=123, p_probe=1.0) if not a.all else None
    print(f"loaded {len(tr)} train vols in {time.time()-t0:.0f}s", flush=True)
    net = PairNet(a.arch).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    run = []
    for step in range(1, a.steps + 1):
        net.train()
        A, B, D, Y = samp.batch(a.bs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(A, B, D)
        loss = F.cross_entropy(lg.float().reshape(-1, NC), Y.reshape(-1), label_smoothing=0.05)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        run.append(loss.item())
        if step % 500 == 0:
            msg = f"step {step} loss {np.mean(run[-500:]):.3f}"
            if vsamp is not None:
                net.eval(); acc = []
                with torch.no_grad():
                    for _ in range(8):
                        A, B, D, Y = vsamp.batch(32)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            p = net(A, B, D).argmax(-1)
                        acc.append(torch.cat([(p == Y).float().mean(0), (p == Y).all(1).float().mean()[None]]).cpu().numpy())
                acc = np.mean(acc, 0)
                msg += f" | val acc z {acc[0]:.2f} x {acc[1]:.2f} y {acc[2]:.2f} all {acc[3]:.2f}"
            print(msg + f"  {time.time()-t0:.0f}s", flush=True)
    torch.save(net.state_dict(), f"{out}/net.pt")


if __name__ == "__main__":
    main()
