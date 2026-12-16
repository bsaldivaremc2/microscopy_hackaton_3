"""Specimen classifier for part B: ResNet18 on (log pattern, |g| map from the given calibration) trained on twin
simulations at 5 camera lengths with Poisson dose noise; a is then the twin's lattice parameter of that specimen
(diff mode uses the nominal lattices; strain only enters CBED)."""
import glob, json, collections, os
import numpy as np, torch, torch.nn as nn, timm
import common as C, diffraction as Dd

SP = ["au", "si", "sto"]; RUNS = "work/runs/1.9"
SYN = "work/data/1.9_tem/diff_synth"
DOSES = (None, 1000, 200, 50)


def enc(P, kpp):
    L = np.log1p(np.clip(P, 0, None)); L = (L - L.mean()) / (L.std() + 1e-6)
    yy, xx = np.indices(P.shape); g = np.hypot(yy - P.shape[0] / 2, xx - P.shape[1] / 2) * kpp / 0.5
    return np.stack([L, g]).astype(np.float32)


def noisy(P, dose, rng):
    return P if dose is None else rng.poisson(P * dose).astype(np.float32)


class DS(torch.utils.data.Dataset):
    def __init__(self, fs): self.z = [np.load(f) for f in fs]; self.d = [(z["pattern"], float(z["k_per_px_invA"]), SP.index(str(z["specimen"]))) for z in self.z]
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        rng = np.random.default_rng(); P, k, y = self.d[i]; P = noisy(P, DOSES[rng.integers(4)], rng)
        if rng.random() < 0.5: P = P[:, ::-1]
        if rng.random() < 0.5: P = P[::-1]
        P = np.rot90(P, rng.integers(4)).copy()
        return torch.from_numpy(enc(P, k)), y


@torch.no_grad()
def predict(net, Ps, ks):
    net.eval(); X = torch.tensor(np.stack([enc(P, k) for P, k in zip(Ps, ks)])).cuda()
    return torch.softmax(net(X).float(), 1).cpu().numpy()


def main():
    torch.manual_seed(0)
    tr = sorted(glob.glob(SYN + "_train/*.npz")); va = sorted(glob.glob(SYN + "/*.npz"))
    dl = torch.utils.data.DataLoader(DS(tr), batch_size=64, shuffle=True, num_workers=8, drop_last=True)
    net = timm.create_model("resnet18", pretrained=True, in_chans=2, num_classes=3).cuda()
    E = 15; opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=E * len(dl), pct_start=0.1)
    for ep in range(E):
        net.train()
        for x, y in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(net(x.cuda()).float(), y.cuda(), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    torch.save(net.state_dict(), f"{RUNS}/diff_cls.pt")
    # validation on the 90 held-out sims x 4 doses (different seed, generated separately)
    rng = np.random.default_rng(0); by = collections.defaultdict(list)
    for f in va:
        z = np.load(f); sp = str(z["specimen"]); L = int(z["L"])
        for dose in DOSES:
            P = noisy(z["pattern"], dose, rng); p = predict(net, [P], [float(z["k_per_px_invA"])])[0]; ps = SP[int(p.argmax())]
            s = C.score(dict(specimen=ps, a_A=Dd.NOMINAL[ps]), dict(specimen=sp, a_A=Dd.NOMINAL[sp]))
            by[f"L{L}"].append(s); by[f"dose_{dose}"].append(s); by["overall"].append(s)
    out = {k: round(float(np.mean(v)), 1) for k, v in by.items()}; print(json.dumps(out))
    json.dump(out, open("results/diffcnn_val.json", "w"), indent=1)


if __name__ == "__main__":
    main()
