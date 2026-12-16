"""Survey detector (U-Net, ResNet18 encoder, centre-line heatmap) and zoom diameter regressor (ResNet18 ->
mean and log-variance of log outer diameter, Gaussian NLL). Trained on train samples S1-S27; S28-S33 are kept
out for calibrating the agent. Frames are normalised by their own mean/std (dose-independent)."""
import os, sys, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
os.environ.setdefault("TORCH_HOME", "work/weights/torch")
import segmentation_models_pytorch as smp, timm
import common as C

CAL = {f"S{i}" for i in range(28, 34)}


def nz(x): x = x.astype(np.float32); return (x - x.mean()) / (x.std() + 1e-6)


def load(kind):
    X, Y, Y2 = [], [], []
    for f in sorted(glob.glob(f"{C.RUNS}/gen_S*.npz")):
        s = f.split("gen_")[1][:-4]
        if s in CAL: continue
        z = np.load(f)
        if kind == "surv": X += list(z["sx"]); Y += list(z["sm"])
        else: X += list(z["zx"]); Y += list(z["zd"]); Y2 += list(z["zo"])
    return X, Y, Y2


def surv_net(): return smp.Unet("resnet18", encoder_weights="imagenet", in_channels=1, classes=1)


class Diam(nn.Module):
    def __init__(s, pretrained=True):
        super().__init__(); s.b = timm.create_model("resnet18", pretrained=pretrained, in_chans=1, num_classes=2)
    def forward(s, x): o = s.b(x); return o[:, 0], o[:, 1].clamp(-8, 4)


def train_surv(steps=4000, bs=8):
    X, Y, _ = load("surv"); X = [nz(x) for x in X]; print("survey frames", len(X), "pos frac %.4f" % np.mean([y.mean() for y in Y]), flush=True)
    m = surv_net().cuda(); opt = torch.optim.AdamW(m.parameters(), 3e-4); rng = np.random.default_rng(0)
    for s in range(steps):
        idx = rng.integers(len(X), size=bs); k = rng.integers(4); fl = rng.random() < .5
        xb = np.stack([np.rot90(X[i], k) for i in idx]); yb = np.stack([np.rot90(Y[i], k) for i in idx]).astype(np.float32)
        if fl: xb, yb = xb[..., ::-1], yb[..., ::-1]
        xb = torch.tensor(xb.copy())[:, None].cuda(); yb = torch.tensor(yb.copy())[:, None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16): o = m(xb).float()
        loss = F.binary_cross_entropy_with_logits(o, yb, pos_weight=torch.tensor(20.0).cuda()); opt.zero_grad(); loss.backward(); opt.step()
        if s % 500 == 0: print("surv", s, round(loss.item(), 4), flush=True)
    torch.save(m.state_dict(), f"{C.RUNS}/surv.pt")


def train_diam(steps=6000, bs=32):
    X, Y, O = load("zoom"); keep = [i for i in range(len(X)) if O[i] < 6]; X = [nz(X[i]) for i in keep]; Y = np.log(np.array(Y)[keep])
    print("zoom frames", len(X), flush=True)
    m = Diam().cuda(); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); rng = np.random.default_rng(0)
    for s in range(steps):
        idx = rng.integers(len(X), size=bs); k = rng.integers(4)
        xb = np.stack([np.rot90(X[i], k) for i in idx]); xb = xb[..., ::-1] if rng.random() < .5 else xb
        xb = torch.tensor(xb.copy())[:, None].cuda(); yb = torch.tensor(Y[idx], dtype=torch.float32).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16): mu, lv = m(xb)
        mu, lv = mu.float(), lv.float(); loss = (0.5 * (lv + (yb - mu) ** 2 / lv.exp())).mean() if s > 500 else F.smooth_l1_loss(mu, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 500 == 0: print("diam", s, round(loss.item(), 4), flush=True)
    torch.save(m.state_dict(), f"{C.RUNS}/diam.pt")


def eval_cal():
    """Diameter regressor on the calibration samples (never trained on)."""
    m = Diam(False).cuda(); m.load_state_dict(torch.load(f"{C.RUNS}/diam.pt")); m.eval(); P, T, S = [], [], []
    for s in sorted(CAL):
        z = np.load(f"{C.RUNS}/gen_{s}.npz")
        for x, d, o in zip(z["zx"], z["zd"], z["zo"]):
            if o >= 6: continue
            with torch.no_grad(): mu, lv = m(torch.tensor(nz(x))[None, None].cuda())
            P.append(np.exp(mu.item())); T.append(d); S.append(np.exp(0.5 * lv.item()))
    P, T, S = map(np.array, (P, T, S)); e = P - T; r = np.abs(np.log(P / T))
    print("cal n %d | MAE %.2f nm | median |rel| %.3f | within 1 nm %.2f | within 20%% %.2f" % (len(P), np.abs(e).mean(), np.median(r), (np.abs(e) < 1).mean(), (r < 0.2).mean()))
    for q in (0.25, 0.5, 1.0):
        k = S <= np.quantile(S, q); print("  most-confident %d%%: within 20%% %.2f, MAE %.2f" % (q * 100, (r[k] < 0.2).mean(), np.abs(e[k]).mean()))


if __name__ == "__main__":
    if sys.argv[1] in ("surv", "diam", "cal"): {"surv": train_surv, "diam": train_diam, "cal": eval_cal}[sys.argv[1]]()


class Diam2(nn.Module):
    """mean, log-variance of log diameter, and tube-present logit."""
    def __init__(s, pretrained=True):
        super().__init__(); s.b = timm.create_model("resnet18", pretrained=pretrained, in_chans=1, num_classes=3)
    def forward(s, x): o = s.b(x); return o[:, 0], o[:, 1].clamp(-8, 4), o[:, 2]


def train_diam2(steps=8000, bs=32):
    X, Y, O = load("zoom"); keep = [i for i in range(len(X)) if O[i] < 4]
    X = [nz(X[i]) for i in keep]; Y = list(np.log(np.array(Y)[keep])); Pp = [1] * len(X)
    for f in sorted(glob.glob(f"{C.RUNS}/hard_S*.npz")):
        z = np.load(f)
        for x, p, d in zip(z["x"], z["p"], z["d"]): X.append(nz(x)); Pp.append(int(p)); Y.append(np.log(d) if p else 0.0)
    Y, Pp = np.array(Y, np.float32), np.array(Pp, np.float32); print("frames", len(X), "present frac %.2f" % Pp.mean(), flush=True)
    neg = np.nonzero(Pp == 0)[0]; pos = np.nonzero(Pp == 1)[0]
    m = Diam2().cuda(); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); rng = np.random.default_rng(0)
    for s in range(steps):
        idx = np.concatenate([rng.choice(pos, bs // 2), rng.choice(neg, bs // 2)]); k = rng.integers(4)
        xb = np.stack([np.rot90(X[i], k) for i in idx]); xb = xb[..., ::-1] if rng.random() < .5 else xb
        xb = torch.tensor(xb.copy())[:, None].cuda(); yb = torch.tensor(Y[idx]).cuda(); pb = torch.tensor(Pp[idx]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16): mu, lv, pl = m(xb)
        mu, lv, pl = mu.float(), lv.float(), pl.float()
        reg = (0.5 * (lv + (yb - mu) ** 2 / lv.exp())) if s > 500 else F.smooth_l1_loss(mu, yb, reduction="none")
        loss = (reg * pb).sum() / pb.sum().clamp_min(1) + F.binary_cross_entropy_with_logits(pl, pb)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 1000 == 0: print("diam2", s, round(loss.item(), 4), flush=True)
    torch.save(m.state_dict(), f"{C.RUNS}/diam2.pt")


if __name__ == "__main__" and sys.argv[1] == "diam2": train_diam2()
