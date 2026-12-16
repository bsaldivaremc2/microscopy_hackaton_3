"""Deep-learning column finder: U-Net (ResNet34, ImageNet) on the 256^2 normalised image -> 3 class heatmaps
(In, Se_outer, Se_center; Gaussian sigma 2 px) + 2 sub-pixel offset maps (dx, dy from each pixel to the nearest
column centre, supervised within 3 px). Peaks on the max-class heatmap (NMS 7 px), position = peak pixel +
predicted offset averaged over the 3x3 neighbourhood weighted by the heatmap. 8-fold flip/rot TTA with offsets
rotated back. Trained on the 800 training images with dose re-sampling (Poisson at a random electron count) and
read noise."""
import os, sys, json, time
os.environ.setdefault("TORCH_HOME", "work/weights/torch")
import numpy as np, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
from scipy.ndimage import maximum_filter
import common as C

SIG, R_OFF = 2.0, 3.0


def norm(a):
    lo, hi = np.percentile(a, [1, 99]); return ((a - lo) / max(hi - lo, 1e-9)).astype(np.float32)


def targets(i):
    lab = C.labels(i); H = np.zeros((3, 256, 256), np.float32); O = np.zeros((2, 256, 256), np.float32); M = np.zeros((256, 256), np.float32)
    yy, xx = np.indices((256, 256)); best = np.full((256, 256), 1e9)
    for x, y, s, _ in lab:
        c = C.TYPES.index(s); x0, y0 = int(round(x)), int(round(y)); ys, xs = slice(max(y0 - 8, 0), min(y0 + 9, 256)), slice(max(x0 - 8, 0), min(x0 + 9, 256))
        if ys.start >= ys.stop or xs.start >= xs.stop: continue
        d2 = (xx[ys, xs] - x) ** 2 + (yy[ys, xs] - y) ** 2
        H[c, ys, xs] = np.maximum(H[c, ys, xs], np.exp(-d2 / (2 * SIG ** 2)))
        upd = d2 < best[ys, xs]; best[ys, xs] = np.where(upd, d2, best[ys, xs])
        O[0, ys, xs] = np.where(upd, x - xx[ys, xs], O[0, ys, xs]); O[1, ys, xs] = np.where(upd, y - yy[ys, xs], O[1, ys, xs])
    M = (best <= R_OFF ** 2).astype(np.float32)
    return H, O, M


def net(): return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=1, classes=5)


def augment_img(raw, meta, rng):
    """Re-sample shot noise: the stored image is already noisy; add a random extra Poisson/readout degradation."""
    x = norm(raw)
    if rng.random() < 0.5:
        ne = np.exp(rng.uniform(np.log(80), np.log(3000))); x = rng.poisson(np.clip(x, 0, None) * ne) / ne
        x = x + rng.normal(0, rng.uniform(0, 0.03), x.shape)
    return norm(np.asarray(x, np.float32))


def rot_targets(x, H, O, M, k, fl):
    """Rotate/flip image and targets consistently (offset vectors rotate too). Arrays are (C,H,W) with x=col, y=row."""
    for _ in range(k):                      # rot90 counter-clockwise: (row, col) -> (W-1-col, row); vector (dx,dy) -> (dy, -dx)
        x = np.rot90(x, 1, (-2, -1)); H = np.rot90(H, 1, (-2, -1)); M = np.rot90(M, 1, (-2, -1)); O = np.rot90(O, 1, (-2, -1)); O = np.stack([O[1], -O[0]])
    if fl:
        x = x[..., ::-1]; H = H[..., ::-1]; M = M[..., ::-1]; O = O[..., ::-1]; O = np.stack([-O[0], O[1]])
    return [np.ascontiguousarray(a) for a in (x, H, O, M)]


def train(steps=10000, bs=12):
    rng = np.random.default_rng(0); torch.manual_seed(0)
    ids = C.SPLIT["train"]; raw = {i: C.image(i) for i in ids}; T = {i: targets(i) for i in ids}; print("data ready", flush=True)
    m = net().cuda(); opt = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05); t0 = time.time()
    for s in range(steps):
        X, Hs, Os, Ms = [], [], [], []
        for i in rng.choice(ids, bs):
            x = augment_img(raw[i], C.META[i], rng); H, O, M = T[i]
            x, H, O, M = rot_targets(x, H, O, M, int(rng.integers(4)), bool(rng.random() < 0.5)); X.append(x); Hs.append(H); Os.append(O); Ms.append(M)
        X = torch.tensor(np.array(X))[:, None].cuda(); H = torch.tensor(np.array(Hs)).cuda(); O = torch.tensor(np.array(Os)).cuda(); M = torch.tensor(np.array(Ms))[:, None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(X).float()
        lh = F.mse_loss(torch.sigmoid(out[:, :3]), H) * 20 + F.binary_cross_entropy_with_logits(out[:, :3], H)
        lo = (torch.abs(out[:, 3:] - O) * M).sum() / M.sum().clamp_min(1) / 2
        loss = lh + lo; opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 1000 == 0: print(s, round(lh.item(), 4), round(lo.item(), 4), f"{time.time()-t0:.0f}s", flush=True)
    torch.save(m.state_dict(), f"{C.RUNS}/unet.pt")


@torch.no_grad()
def infer(m, img):
    x = torch.tensor(norm(img))[None, None].cuda(); Hs, Os = [], []
    for k in range(4):
        for fl in (False, True):
            xx = torch.rot90(x, k, (2, 3)); xx = torch.flip(xx, (3,)) if fl else xx
            o = m(xx).float(); h = torch.sigmoid(o[:, :3]); dx, dy = o[:, 3], o[:, 4]
            if fl: h = torch.flip(h, (3,)); dx, dy = -torch.flip(dx, (2,)), torch.flip(dy, (2,))
            for _ in range(k):              # undo one ccw rotation: vector (dx,dy) -> (-dy, dx)
                h = torch.rot90(h, -1, (2, 3)); dx, dy = torch.rot90(dx, -1, (1, 2)), torch.rot90(dy, -1, (1, 2)); dx, dy = -dy, dx
            Hs.append(h); Os.append(torch.stack([dx, dy], 1))
    return torch.stack(Hs).mean(0)[0].cpu().numpy(), torch.stack(Os).mean(0)[0].cpu().numpy()


def peaks(H, O, thr=0.3, nms=7):
    h = H.max(0); cls = H.argmax(0); mk = (h == maximum_filter(h, nms)) & (h > thr); ys, xs = np.nonzero(mk); P, T = [], []
    for y, x in zip(ys, xs):
        y0, y1, x0, x1 = max(y - 1, 0), min(y + 2, 256), max(x - 1, 0), min(x + 2, 256); w = h[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y1, x0:x1]
        px = ((gx + O[0, y0:y1, x0:x1]) * w).sum() / w.sum(); py = ((gy + O[1, y0:y1, x0:x1]) * w).sum() / w.sum()
        P.append((float(px), float(py))); T.append(C.TYPES[cls[y, x]])
    return P, T


def run(split, thr=0.3):
    m = net().cuda(); m.load_state_dict(torch.load(f"{C.RUNS}/unet.pt")); m.eval(); out = {}; t0 = time.time()
    for i in C.SPLIT[split]:
        H, O = infer(m, C.image(i)); P, T = peaks(H, O, thr); out[i] = P
    json.dump(out, open(f"results/unet_{split}.json", "w")); print(split, "%.3f s/img" % ((time.time() - t0) / len(out)))


if __name__ == "__main__":
    if sys.argv[1] == "train": train()
    else: run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.3)
