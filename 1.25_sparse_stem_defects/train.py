"""Three U-Nets (ResNet34 encoder, ImageNet weights), trained on random 256-px crops of the 75 training images:
  direct : (observed values zero-filled, mask) -> defect heatmap      [reconstruction-free]
  recon  : (observed values zero-filled, mask) -> full image (L1)      [baseline step 1]
  det    : (full image, ones)                   -> defect heatmap      [baseline step 2, and the 100 % reference]
Sampling fraction per crop is log-uniform in [0.005, 0.7] (plus 15 % full images for direct)."""
import argparse, os, sys, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../1.2_fill_the_gaps")
import numpy as np, torch, torch.nn.functional as F
import segmentation_models_pytorch as smp
import common as C

SIG = 1.5


def heat(pts, shape):
    H = np.zeros(shape, np.float32); yy, xx = np.indices((9, 9)) - 4
    g = np.exp(-(yy ** 2 + xx ** 2) / (2 * SIG ** 2))
    for y, x in np.round(pts).astype(int):
        y0, x0 = y - 4, x - 4; ys, xs = slice(max(y0, 0), min(y0 + 9, shape[0])), slice(max(x0, 0), min(x0 + 9, shape[1]))
        H[ys, xs] = np.maximum(H[ys, xs], g[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0])
    return H


def net():
    return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=2, classes=1)


def focal(logit, t):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4); pos = t > 0.99
    lp = -((1 - p) ** 2 * torch.log(p))[pos].sum(); ln = -((1 - t) ** 4 * p ** 2 * torch.log(1 - p))[~pos].sum()
    return (lp + ln) / pos.sum().clamp_min(1)


def batch(ims, hms, rng, n, mode, size=256):
    X, Y, M = [], [], []
    for _ in range(n):
        k = rng.integers(len(ims)); im, hm = ims[k], hms[k]; y, x = rng.integers(0, 1024 - size, 2)
        a, h = im[y:y + size, x:x + size], hm[y:y + size, x:x + size]
        r = rng.integers(4); a, h = np.rot90(a, r), np.rot90(h, r)
        if rng.random() < 0.5: a, h = a[:, ::-1], h[:, ::-1]
        if mode == "det": m = np.ones_like(a, bool)
        else:
            f = 1.0 if (mode == "direct" and rng.random() < 0.15) else float(np.exp(rng.uniform(np.log(0.005), np.log(0.7))))
            m = rng.random(a.shape) < f
        X.append(np.stack([np.where(m, a, 0) * 2 - m, m.astype(np.float32)])); Y.append(a if mode == "recon" else h); M.append(h)
    batch.heat = torch.tensor(np.array(M, np.float32))[:, None].cuda()
    return torch.tensor(np.array(X, np.float32)).cuda(), torch.tensor(np.array(Y, np.float32))[:, None].cuda()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["direct", "recon", "det", "directpp", "detft"]); ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args(); rng = np.random.default_rng(0); torch.manual_seed(0)
    data = [C.load(i) for i in C.SPLIT["train"]]; ims = [d[0] for d in data]; hms = [heat(d[1], d[0].shape) for d in data]
    from model import push_pull_fill
    m = net().cuda()
    if a.mode == "detft": m.load_state_dict(torch.load(f"{C.RUNS}/det.pt"))
    rec = None
    if a.mode == "detft":
        rec = net().cuda(); rec.load_state_dict(torch.load(f"{C.RUNS}/recon.pt")); rec.eval()
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.steps, pct_start=0.05); t0 = time.time()
    for s in range(a.steps):
        X, Y = batch(ims, hms, rng, 16, {"directpp": "direct", "detft": "recon"}.get(a.mode, a.mode))
        if a.mode == "detft":            # detector input = learned reconstruction (observed pixels kept), targets = heatmap
            Y = batch.heat
        if a.mode in ("directpp", "detft"):
            mk = X[:, 1:2]; x01 = (X[:, 0:1] + mk) / 2
            if a.mode == "directpp":     # fixed interpolation channel (push-pull), no learned reconstruction
                X = torch.cat([push_pull_fill(x01, mk) * 2 - 1, mk], 1)
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    r = torch.where(mk > 0, x01, rec(X).float())
                X = torch.cat([r * 2 - 1, torch.ones_like(mk)], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(X).float()
        loss = F.l1_loss(out, Y) if a.mode == "recon" else focal(out, Y)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 500 == 0: print(a.mode, s, round(loss.item(), 4), f"{time.time()-t0:.0f}s", flush=True)
    os.makedirs(C.RUNS, exist_ok=True); torch.save(m.state_dict(), f"{C.RUNS}/{a.mode}.pt")


if __name__ == "__main__":
    main()
