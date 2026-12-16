"""Image -> (a, b, c, gamma, n_atoms) regressor (ImageNet-pretrained ResNet via timm) used to select the
structure template among formula/prototype candidates and to set the lattice."""
import argparse, json, os
import numpy as np, torch, torch.nn as nn, timm
import data as S
from retrieval import split

RUNS = os.environ.get("STEM_RUNS", "work/runs/2.8")
TGT = ["a", "b", "c", "gamma", "nat"]


def targets(df):
    return np.array([[s["abc"][0], s["abc"][1], s["abc"][2], s["angles"][2], len(s["species"])] for s in df.s], np.float32)


def images(df):
    return np.stack([S.image(r) for _, r in df.iterrows()])[:, None]


NCLS = 75


class Net(nn.Module):
    """regression head (a, b, c, gamma, nat) + prototype classification head (NCLS logits)."""
    def __init__(self, name="resnet34"):
        super().__init__()
        self.b = timm.create_model(name, pretrained=True, in_chans=1, num_classes=0)
        self.h = nn.Linear(self.b.num_features, len(TGT) + NCLS)

    def forward(self, x):
        return self.h(self.b(x))


def norm_stats(y):
    return y.mean(0), y.std(0) + 1e-6


def augment(x):
    # flips keep a, b, gamma; a 180 deg rotation as well. Noise level augmentation.
    if np.random.rand() < 0.5: x = x.flip(-1)
    if np.random.rand() < 0.5: x = x.flip(-2)
    x = x + 0.03 * torch.rand(x.shape[0], 1, 1, 1, device=x.device) * torch.randn_like(x)
    return x


def train(Xtr, Ytr, Xva=None, Yva=None, epochs=40, bs=32, lr=3e-4, name="resnet34", tag="m", seed=0, Ctr=None, Cva=None, cls_w=0.5):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda"; mu, sd = norm_stats(Ytr)
    net = Net(name).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(Xtr) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    Xt = torch.tensor(Xtr); Yt = torch.tensor((Ytr - mu) / sd); Ct = torch.tensor(Ctr).long()
    scaler = torch.amp.GradScaler()
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for k in range(len(Xt) // bs):
            idx = perm[k * bs:(k + 1) * bs]
            x = augment(Xt[idx].to(dev)); y = Yt[idx].to(dev); cl = Ct[idx].to(dev)
            x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-6)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x).float()
                loss = nn.functional.smooth_l1_loss(o[:, :len(TGT)], y, beta=0.5) + cls_w * nn.functional.cross_entropy(o[:, len(TGT):], cl, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if Xva is not None and (ep % 5 == 4 or ep == epochs - 1):
            P = predict(net, Xva, mu, sd)
            acc = float((P[:, len(TGT):].argmax(1) == Cva).mean())
            print(ep, "val MAE", dict(zip(TGT, np.abs(P[:, :len(TGT)] - Yva).mean(0).round(3))), "proto acc %.3f" % acc, flush=True)
    os.makedirs(RUNS, exist_ok=True)
    torch.save(dict(sd=net.state_dict(), mu=mu, sdv=sd, name=name), f"{RUNS}/{tag}.pt")
    return net, mu, sd


@torch.no_grad()
def predict(net, X, mu, sd, tta=True):
    net.eval(); out = []
    for k in range(0, len(X), 64):
        x = torch.tensor(X[k:k + 64]).cuda()
        x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-6)
        vs = [x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)] if tta else [x]
        o = torch.stack([net(v).float() for v in vs])
        reg = o[..., :len(TGT)].mean(0).cpu().numpy() * sd + mu
        lp = torch.log_softmax(o[..., len(TGT):], -1).mean(0).cpu().numpy()
        out.append(np.concatenate([reg, lp], 1))
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--full", action="store_true"); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--name", default="resnet34"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cls_w", type=float, default=0.5)
    a = ap.parse_args()
    nm = f"{a.name}_w{a.cls_w}_s{a.seed}"
    tr = S.load("train"); tr["pid"] = np.load("results/proto_ids_train.npy")
    if a.full:
        te = S.load("test")
        net, mu, sd = train(images(tr), targets(tr), epochs=a.epochs, name=a.name, tag=f"full_{nm}", seed=a.seed, Ctr=tr.pid.values, cls_w=a.cls_w)
        np.save(f"{RUNS}/pred_test_{nm}.npy", predict(net, images(te), mu, sd))
    else:
        fit, val = split(tr)
        Xv, Yv = images(val), targets(val)
        net, mu, sd = train(images(fit), targets(fit), Xv, Yv, epochs=a.epochs, name=a.name, tag=f"val_{nm}", seed=a.seed,
                            Ctr=fit.pid.values, Cva=val.pid.values, cls_w=a.cls_w)
        np.save(f"{RUNS}/pred_val_{nm}.npy", predict(net, Xv, mu, sd))
