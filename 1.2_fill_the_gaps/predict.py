"""Predict with an ensemble of trained runs (+ flip TTA), calibrate std per mask kind on the
held-out self-supervised tasks, compare with the baseline, optionally submit to the server.

    python predict.py RUN [RUN ...] [--submit TAG]
"""
import argparse, json, os
import numpy as np
import torch

from data import load_127, DATASETS
from model import InpaintNet, normalize
from selfsup import make_tasks, task_metrics
from baseline import predict_raw as baseline_raw, fit_std_scales

RUNS = "work/runs/1.27"


def load_nets(runs):
    nets = []
    for r in runs:
        cfg = json.load(open(f"{RUNS}/{r}/config.json"))
        n = InpaintNet(cfg.get("encoder", "resnet34"), weights=None,
                       prefill=cfg.get("prefill", "pushpull")).cuda().eval()
        n.load_state_dict(torch.load(f"{RUNS}/{r}/model.pt", map_location="cuda"))
        nets.append(n)
    return nets, cfg


@torch.no_grad()
def predict(nets, masked, mask):
    """-> mean, std in original units. Ensemble + hflip/vflip TTA; var = E[sd^2] + Var[mu]."""
    obs = ~mask
    x, (c, s) = normalize(np.where(obs, masked, 0).astype(np.float32), obs)
    H, W = x.shape
    ph, pw = (-H) % 32, (-W) % 32                      # U-Net needs multiples of 32
    xp = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    op = np.pad(obs, ((0, ph), (0, pw)), mode="reflect")
    xt = torch.from_numpy(xp)[None, None].cuda()
    ot = torch.from_numpy(op.astype(np.float32))[None, None].cuda()
    mus, vars_ = [], []
    for n in nets:
        for flip in ([], [3], [2], [2, 3]):
            xi, oi = (xt.flip(flip), ot.flip(flip)) if flip else (xt, ot)
            mu, sd = n(xi, oi)
            if flip:
                mu, sd = mu.flip(flip), sd.flip(flip)
            mus.append(mu[0, 0]); vars_.append(sd[0, 0] ** 2)
    mus = torch.stack(mus)[:, :H, :W]; mu = mus.mean(0)
    var = torch.stack(vars_)[:, :H, :W].mean(0) + mus.var(0, unbiased=False)
    mu = mu.cpu().numpy() * s + c
    sd = np.sqrt(var.cpu().numpy()) * s
    mu = np.where(mask, mu, masked)
    return mu.astype(np.float32), sd.astype(np.float32)


def table(tasks, preds, scales):
    import pandas as pd
    rows = [dict(kind=t["kind"], ds=t["ds"],
                 **task_metrics(t, preds[t["id"]][0], preds[t["id"]][1] * scales[t["kind"]]))
            for t in tasks]
    df = pd.DataFrame(rows)
    k = df.groupby("kind")[["nrmse", "crps", "coverage_90", "calib_error"]].mean()
    return k, k.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--submit", default=None)
    ap.add_argument("--scales", default=None,
                    help="JSON of per-kind std scales; skips local calibration (use for --all models, "
                         "whose held-out images were seen in training)")
    a = ap.parse_args()
    nets, cfg = load_nets(a.runs)
    if a.scales:
        sm = json.load(open(a.scales))
        print("using std scales from", a.scales, sm)
    else:
        sm = calibrate(a, nets)
    if a.submit:
        submit(nets, sm, a.submit)


def calibrate(a, nets):
    val_ids = set(json.load(open(f"{RUNS}/{a.runs[0]}/config.json"))["val_ids"])
    tasks = [dict(t, id=f'{t["id"]}#{sd}') for sd in (123, 124, 125)
             for t in make_tasks(seed=sd) if t["id"] in val_ids]
    print(f"{len(tasks)} held-out self-supervised tasks")

    pb = {t["id"]: baseline_raw(t["masked"], t["mask"]) for t in tasks}
    pm = {t["id"]: predict(nets, t["masked"], t["mask"]) for t in tasks}
    sb, sm = fit_std_scales(tasks, pb), fit_std_scales(tasks, pm)
    one = {k: 1.0 for k in sb}
    for name, p, s in (("baseline (calibrated)", pb, sb), ("model (raw std)", pm, one),
                       ("model (calibrated)", pm, sm)):
        k, m = table(tasks, p, s)
        print(f"\n== {name}\n{k.round(4)}\nmean: " + "  ".join(f"{i}={v:.4f}" for i, v in m.items()))
    print("model std scales", {k: round(v, 2) for k, v in sm.items()})
    os.makedirs("results", exist_ok=True)
    json.dump(sm, open(f"results/scales_{'+'.join(a.runs)}.json", "w"))
    return sm


def submit(nets, sm, tag):
    from score import check
    tot = []
    for ds in DATASETS:
        preds = {}
        for sid, s in load_127(ds).items():
            mu, sd = predict(nets, s["masked"], s["mask"])
            preds[sid] = {"mean": mu, "std": sd * sm[s["kind"]]}
        res = check(preds, ds, tag=tag, maps=True)
        tot.append(res["overall"]["crps"])
    print("mean CRPS over datasets:", np.mean(tot))


if __name__ == "__main__":
    main()
