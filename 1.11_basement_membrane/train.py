"""U-Net (ImageNet ResNet34 encoder) for basal-lamina segmentation. All images are resampled to 7 nm/px.
3-fold CV over the 9 labelled TEM images (folds balanced by pixel size); the SBF-SEM slice is a cross-modality test.
python train.py FOLD (0,1,2) | all  -> RUNS/unet_f{FOLD}.pt and RUNS/pred_f{FOLD}.npz (probabilities for the held-out images)"""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
import segmentation_models_pytorch as smp
from skimage.transform import rescale
from common import labelled, RUNS

NM = float(os.environ.get("GRID_NM", "7")); TILE = 384
SBF_HALF = os.environ.get("SBF_HALF", "0") == "1"   # add the top half of the labelled SBF-SEM slice to training
LOWRES = os.environ.get("LOWRES", "0") == "1"   # v2: resolution augmentation; files tagged with VER
VER = ("v2" if LOWRES else "") + ("" if os.environ.get("NXS_IMAGE", "0") == "1" else "raw") + ("" if NM == 7 else "g%g" % NM) + ("sbf" if SBF_HALF else "")
FOLDS = [["Os80_IIb_05", "Os80_IIb_11", "Os80_IIb_17"], ["Os80_IIb_26", "Os80_IIb_28", "Os80_IIb_38"], ["Os80_IIb_39", "Os80_IIb_44", "Os80_IIb_46"]]
SBF = "03_Image_sequence_sorted_Hackathon0031"


def grid(px):
    """Working pixel size: 7 nm, but never upsample (upsampling a low-mag image blurs the membrane; see README)."""
    return max(NM, px)


def prep(im, m, px, nm=None):
    s = px / (nm or NM); im = rescale(im.astype(np.float32) / 255, s, order=1, anti_aliasing=s < 1, preserve_range=True)
    m = rescale(m.astype(np.float32), s, order=1, anti_aliasing=False, preserve_range=True) > .5 if m is not None else None
    im = (im - np.median(im)) / (np.percentile(im, 99) - np.percentile(im, 1) + 1e-6)   # contrast normalisation per image
    return im.astype(np.float32), m


def net():
    return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=1, classes=1)


def predict(model, im, dev="cuda"):
    """Sliding window with 8x test-time flips/rotations, 50 % overlap, cosine blending."""
    H, W = im.shape; P = TILE; st = P // 2; ph, pw = max(0, P - H), max(0, P - W)
    x = np.pad(im, ((0, ph + (-(H + ph - P)) % st), (0, pw + (-(W + pw - P)) % st)), mode="reflect")
    out = np.zeros_like(x); wsum = np.zeros_like(x); w1 = np.sin(np.linspace(0, np.pi, P + 2)[1:-1]) ** 2; w = np.outer(w1, w1) + 1e-3
    model.eval()
    with torch.no_grad():
        for i in range(0, x.shape[0] - P + 1, st):
            for j in range(0, x.shape[1] - P + 1, st):
                t = torch.from_numpy(x[i:i + P, j:j + P])[None, None].to(dev); acc = 0
                for k in range(4):
                    for fl in (False, True):
                        u = torch.rot90(t, k, (2, 3)); u = u.flip(3) if fl else u
                        p = torch.sigmoid(model(u)); p = p.flip(3) if fl else p; acc = acc + torch.rot90(p, -k, (2, 3))
                out[i:i + P, j:j + P] += (acc / 8)[0, 0].cpu().numpy() * w; wsum[i:i + P, j:j + P] += w
    return (out / wsum)[:H, :W]


def batches(data, rng, bs=12):
    while True:
        X, Y = [], []
        for _ in range(bs):
            im, m = data[rng.integers(len(data))]; H, W = im.shape
            if rng.random() < .7:   # centre on the membrane most of the time
                ys, xs = np.nonzero(m); k = rng.integers(len(ys)); i, j = ys[k] - rng.integers(TILE), xs[k] - rng.integers(TILE)
            else: i, j = rng.integers(0, H - TILE), rng.integers(0, W - TILE)
            i, j = int(np.clip(i, 0, H - TILE)), int(np.clip(j, 0, W - TILE)); x, y = im[i:i + TILE, j:j + TILE], m[i:i + TILE, j:j + TILE]
            k = rng.integers(4); x, y = np.rot90(x, k), np.rot90(y, k)
            if rng.random() < .5: x, y = x[:, ::-1], y[:, ::-1]
            x = x * rng.uniform(.8, 1.25) + rng.uniform(-.15, .15)                     # contrast / brightness
            x = x + rng.normal(0, rng.uniform(0, .05), x.shape)                         # noise
            X.append(x.copy()); Y.append(y.copy())
        yield torch.from_numpy(np.stack(X))[:, None].float(), torch.from_numpy(np.stack(Y))[:, None].float()


def train(train_names, tag, steps=int(os.environ.get("STEPS", "3000")), seed=0):
    L = {n: prep(im, m, px, grid(px)) for n, im, m, px in labelled() if n in train_names}
    if SBF_HALF:
        n, im, m, px = [l for l in labelled() if l[0] == SBF][0]; h = im.shape[0] // 2; L["sbf_top"] = prep(im[:h], m[:h], px, grid(px))
    data = list(L.values()); rng = np.random.default_rng(seed); torch.manual_seed(seed)
    model = net().cuda(); opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.1); scaler = torch.amp.GradScaler()
    g = batches(data, rng); t0 = time.time()
    for s in range(steps):
        x, y = next(g); x, y = x.cuda(), y.cuda()
        if LOWRES and rng.random() < .5:     # simulate a coarser pixel size (up to 26 nm): downsample, then back to 7 nm/px
            f = rng.uniform(1.0, 3.7); x = F.interpolate(F.interpolate(x, scale_factor=1 / f, mode="area"), size=x.shape[-2:], mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(x)
        lo = lo.float(); p = torch.sigmoid(lo)
        loss = F.binary_cross_entropy_with_logits(lo, y, pos_weight=torch.tensor(3.0, device="cuda")) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 500 == 0: print(tag, s, round(loss.item(), 4), "%.0fs" % (time.time() - t0), flush=True)
    torch.save(model.state_dict(), f"{RUNS}/unet_{tag}{VER}.pt"); return model


if __name__ == "__main__":
    f = sys.argv[1]; allL = labelled(); tem = [n for n, *_ in allL if n != SBF]
    if f == "all":
        model = train(tem, "all")
    else:
        f = int(f); model = train([n for n in tem if n not in FOLDS[f]], f"f{f}")
        out = {}
        for n, im, m, px in allL:
            if n in FOLDS[f] or n == SBF:
                x, mm = prep(im, m, px, grid(px)); out[n] = predict(model, x).astype(np.float16); out[n + "__gt"] = mm
        np.savez_compressed(f"{RUNS}/pred_f{f}{VER}.npz", **out)
