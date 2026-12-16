"""CNN regressor: log power spectrum (+ radially normalised copy) -> defocus, A*cos(2 theta), A*sin(2 theta).
Trained on 7600 simulated images with fresh Poisson noise at a random dose per draw; validated with the official
case score on 400 held-out simulations (100 per dose)."""
import argparse, json, collections, os
import numpy as np, torch, torch.nn as nn, timm
import common as C

RUNS = "work/runs/1.9"
MU = np.array([-85.0, 0.0, 0.0]); SD = np.array([37.5, 16.0, 16.0])


def spectrum(im):
    x = im - im.mean(); x = x / (x.std() + 1e-6)
    w = np.hanning(im.shape[0])[:, None] * np.hanning(im.shape[1])[None]
    P = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x * w))) ** 2)
    yy, xx = np.indices(P.shape); r = np.hypot(yy - P.shape[0] // 2, xx - P.shape[1] // 2).astype(int)
    rad = np.bincount(r.ravel(), P.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    Q = P - rad[r]                                   # remove the radial background: rings / ellipses stand out
    return np.stack([(P - P.mean()) / (P.std() + 1e-6), Q / (Q.std() + 1e-6)]).astype(np.float32)


def target(t):
    a, th = t["astigmatism_nm"], np.radians(t["astigmatism_deg"])
    return (np.array([t["defocus_nm"], a * np.cos(2 * th), a * np.sin(2 * th)]) - MU) / SD


def decode(y):
    y = y * SD + MU; a = float(np.hypot(y[1], y[2])); ang = float(np.degrees(0.5 * np.arctan2(y[2], y[1])) % 180)
    return dict(defocus_nm=float(y[0]), astigmatism_nm=a, astigmatism_deg=ang)


class DS(torch.utils.data.Dataset):
    def __init__(self, fs): self.fs = fs
    def __len__(self): return len(self.fs)
    def __getitem__(self, i):
        rng = np.random.default_rng()
        im, t = C.load(self.fs[i]); im = C.noisy(im, C.DOSES[rng.integers(4)], rng)
        return torch.from_numpy(spectrum(im)), torch.tensor(target(t), dtype=torch.float32)


@torch.no_grad()
def predict(nets, ims):
    X = torch.tensor(np.stack([spectrum(im) for im in ims])).cuda(); out = 0
    for n in nets:
        n.eval(); out = out + n(X).float().cpu().numpy()
    return [decode(y) for y in out / len(nets)]


def evaluate(nets, V):
    P = predict(nets, [v[0] for v in V]); by = collections.defaultdict(list)
    for p, (_, t, d) in zip(P, V):
        by[d].append(C.score(p, t))
    res = {d: round(float(np.mean(s)), 1) for d, s in by.items()}; res["overall"] = round(float(np.mean([x for s in by.values() for x in s])), 1)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="resnet18"); ap.add_argument("--full", action="store_true")
    a = ap.parse_args(); torch.manual_seed(a.seed)
    tr, va = C.split(); tr = tr + (va if a.full else []); V = C.val_set()
    dl = torch.utils.data.DataLoader(DS(tr), batch_size=64, shuffle=True, num_workers=10, drop_last=True, persistent_workers=True)
    net = timm.create_model(a.name, pretrained=True, in_chans=2, num_classes=3).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * len(dl), pct_start=0.05)
    for ep in range(a.epochs):
        net.train()
        for x, y in dl:
            x, y = x.cuda(), y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.smooth_l1_loss(net(x).float(), y, beta=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep % 5 == 4 or ep == a.epochs - 1:
            print(ep, "val", json.dumps(evaluate([net], V)), flush=True)
    os.makedirs(RUNS, exist_ok=True); torch.save(net.state_dict(), f"{RUNS}/ctf_{a.name}_s{a.seed}{'_full' if a.full else ''}.pt")


if __name__ == "__main__":
    main()
