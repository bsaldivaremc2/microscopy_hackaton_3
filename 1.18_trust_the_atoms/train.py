"""U-Net (ResNet18, ImageNet) image -> column heatmap, trained on the 10 000 ParticleLocSeg training images
(declared external training data, CC BY 4.0) with extra noise augmentation; model selection on the ladder
validation split only."""
import time
import numpy as np, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
import common as C


def net(): return smp.Unet("resnet18", encoder_weights="imagenet", in_channels=1, classes=1)


def load_all():
    rs = C.rows("training"); X = np.zeros((len(rs), 128, 128), np.float32); H = np.zeros_like(X)
    for i, r in enumerate(rs):
        im, xy = C.sample("training", r); X[i] = im; H[i] = C.heat(xy, im.shape)
    return X, H


def augment(x, rng):
    s = rng.uniform()
    if s < 0.4:                                    # shot noise at a random dose
        lam = np.exp(rng.uniform(np.log(2), np.log(200))); x = rng.poisson(np.clip(x - x.min(), 0, None) / (x.max() - x.min() + 1e-9) * lam) / lam
    elif s < 0.7:
        x = x + rng.normal(0, rng.uniform(0, 0.3) * (x.std() + 1e-9), x.shape)
    return C.norm(np.asarray(x, np.float32))


def main(steps=8000, bs=64):
    rng = np.random.default_rng(0); torch.manual_seed(0); X, H = load_all(); print("loaded", X.shape, flush=True)
    m = net().cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05); t0 = time.time()
    for s in range(steps):
        idx = rng.integers(0, len(X), bs); xb, hb = [], []
        for i in idx:
            x, h = X[i], H[i]; r = rng.integers(4); x, h = np.rot90(x, r), np.rot90(h, r)
            if rng.random() < 0.5: x, h = x[:, ::-1], h[:, ::-1]
            xb.append(augment(x.copy(), rng)); hb.append(h.copy())
        xb = torch.tensor(np.array(xb))[:, None].cuda(); hb = torch.tensor(np.array(hb))[:, None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(xb).float()
        loss = F.mse_loss(torch.sigmoid(out), hb) * 10 + F.binary_cross_entropy_with_logits(out, hb)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 1000 == 0: print(s, round(loss.item(), 4), f"{time.time()-t0:.0f}s", flush=True)
    torch.save(m.state_dict(), f"{C.RUNS}/unet_heat.pt")


if __name__ == "__main__":
    main()
