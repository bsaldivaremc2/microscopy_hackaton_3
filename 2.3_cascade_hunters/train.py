"""Train a cascade classifier on unlimited pseudo-experiments from the organisers' generator; validate on a fixed
synthetic set (seeded, all level x profile cells) and on the 60 dev items with the official scorer."""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, timm
import common as C
from cascade_hunters.score import score as official_score

RUNS = "work/runs/2.3"
W = {"easy": 1, "medium": 2, "hard": 3}


class Stream(torch.utils.data.IterableDataset):
    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((wi.id if wi else 0) * 7919 + int(time.time() * 1000) % 100000)
        while True:
            try:
                d, g, i, _, _ = C.sample(rng)
            except ValueError:
                continue
            yield torch.from_numpy(C.encode(d, g)), i


def fixed_val(n_per=60, seed=12345):
    rng = np.random.default_rng(seed); X, y, lev = [], [], []
    for level in C.LEVELS:
        for prof in C.PROFILES:
            k = 0
            while k < n_per:
                try:
                    d, g, i, _, _ = C.sample(rng, level, prof)
                except ValueError:
                    continue
                X.append(C.encode(d, g)); y.append(i); lev.append(level); k += 1
    return np.stack(X), np.array(y), np.array(lev)


def weighted_near(pred, y, lev):
    A = C.near_matrix(); hit = A[pred, y] > 0
    per = {l: float(hit[lev == l].mean()) for l in W}
    return per, sum(W[l] * per[l] for l in W) / 6


@torch.no_grad()
def probs(net, X, bs=256):
    net.eval(); out = []
    for k in range(0, len(X), bs):
        x = torch.tensor(X[k:k + bs]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.softmax(net(x).float(), -1).cpu().numpy())
    return np.concatenate(out)


def dev_set():
    ids = C.ch.pseudo_ids("dev"); X = []
    for pid in ids:
        pe = C.ch.load_pseudo(pid, "dev"); X.append(C.encode(pe["didv"], pe["gate"]))
    return ids, np.stack(X)


def dev_score(net, ids, X):
    p = probs(net, X); cls = C.decide(p)
    sub = {r["id"]: r for r in C.submission_rows(ids, cls, p)}
    return official_score(sub, C.io.dev_answers())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--name", default="resnet18"); ap.add_argument("--tag", default="r18")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); torch.manual_seed(a.seed)
    Xv, yv, lv = fixed_val(); ids, Xd = dev_set()
    dl = torch.utils.data.DataLoader(Stream(), batch_size=a.bs, num_workers=12, prefetch_factor=8)
    net = timm.create_model(a.name, pretrained=True, in_chans=3, num_classes=len(C.NAMES)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time(); it = iter(dl); L = []
    for step in range(a.steps):
        net.train(); x, y = next(it); x, y = x.cuda(non_blocking=True), y.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(net(x).float(), y, label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); L.append(float(loss))
        if step % 2000 == 0 or step == a.steps - 1:
            p = probs(net, Xv); per, tot = weighted_near(C.decide(p), yv, lv)
            per_arg, tot_arg = weighted_near(p.argmax(1), yv, lv)
            ds = dev_score(net, ids, Xd)
            print(f"step {step} loss {np.mean(L[-500:]):.3f} {time.time()-t0:.0f}s | synth-val near {tot:.3f} {json.dumps({k: round(v, 3) for k, v in per.items()})} (argmax {tot_arg:.3f})"
                  f" | dev overall {ds['overall']:.3f}", flush=True)
    os.makedirs(RUNS, exist_ok=True); torch.save(net.state_dict(), f"{RUNS}/{a.tag}.pt")


if __name__ == "__main__":
    main()
