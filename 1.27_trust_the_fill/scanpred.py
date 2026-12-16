"""Challenge 1.2: choose which scan lines to measure in the next frame of a time series.

Sequential simulation on held-out SICM sessions: frame 0 is fully scanned; every later frame
only scans `budget` x H rows, chosen by a strategy that sees only past reconstructions; the
frame is then reconstructed from those rows (+ optionally the previous reconstruction).

Strategies
  random    random rows
  regular   evenly spaced rows, offset rotates every frame (each row refreshed periodically)
  adaptive  half the budget on a rotating regular grid (coverage), half on the rows with the
            largest predicted change: smoothed |R[t-1] - R[t-2]| per row, plus staleness
  uncert    60 % of the budget on a rotating regular grid; the rest chosen greedily where the
            model is least certain when the same grid is applied to the PREVIOUS reconstruction
            (row-mean std), with a minimum spacing so the extra rows stay spread out
  oracle    rows with the largest TRUE change |F[t] - R[t-1]| (not causal; shows that
            clustering rows on change is harmful)
Reconstructions
  inpaint   model inpainting of the current frame from its scanned rows only
  temporal  per pixel, use the previous reconstruction where the model's std is larger than
            the predicted temporal change (both per row), otherwise the inpainting

    python scanpred.py RUN [RUN ...]
"""
import argparse, os
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from data import load_12_frames
from metrics import metrics

SESSIONS = ["2020-06-16", "2022-04-19", "2022-04-20", "2022-04-22"]


def regular_rows(H, k, t):
    step = H / k
    off = (t * 0.618 * step) % step                     # golden-ratio offset rotation
    return np.unique((off + step * np.arange(k)).astype(int) % H)


def choose_uncert(H, k, t, hist, nets, predict, frac_base=0.6, min_gap=2):
    base = regular_rows(H, int(frac_base * k), t)
    prev = hist["R"][-1]
    mask = np.ones(prev.shape, bool); mask[base] = False
    _, sd = predict(nets, np.where(mask, np.nan, prev), mask)
    score = sd.mean(1)
    chosen = list(base)
    blocked = np.zeros(H, bool)
    for r in base:
        blocked[max(0, r - min_gap + 1):r + min_gap] = True
    for r in np.argsort(score)[::-1]:
        if len(chosen) >= k:
            break
        if not blocked[r]:
            chosen.append(r); blocked[max(0, r - min_gap + 1):r + min_gap] = True
    rest = [r for r in np.argsort(score)[::-1] if r not in set(chosen)]
    chosen += rest[:k - len(chosen)]
    return np.sort(np.array(chosen))


def choose(strategy, H, k, t, rng, hist, truth=None):
    if strategy == "random":
        return np.sort(rng.choice(H, k, replace=False))
    if strategy == "regular":
        return regular_rows(H, k, t)
    if strategy == "oracle":
        d = np.abs(truth - hist["R"][-1]).mean(1)
        return np.sort(np.argsort(d)[-k:])
    # adaptive
    base = regular_rows(H, k // 2, t)
    if len(hist["R"]) >= 2:
        change = np.abs(hist["R"][-1] - hist["R"][-2]).mean(1)
    else:
        change = np.zeros(H)
    change = ndi.gaussian_filter1d(change, 2)
    stale = (t - hist["last_scanned"]) / max(t, 1)
    score = change / (change.max() + 1e-12) + 0.3 * stale
    score[base] = -np.inf
    extra = np.argsort(score)[-(k - len(base)):]
    return np.sort(np.concatenate([base, extra]))


def simulate(frames, strategy, budget, recon, nets, predict, seed=0):
    rng = np.random.default_rng(seed)
    H, W = frames[0].shape
    k = int(round(budget * H))
    hist = dict(R=[frames[0].copy()], last_scanned=np.zeros(H))
    rows = []
    for t in range(1, len(frames)):
        F = frames[t]
        if strategy == "uncert":
            scan = choose_uncert(H, k, t, hist, nets, predict)
        else:
            scan = choose(strategy, H, k, t, rng, hist, truth=F)
        mask = np.ones((H, W), bool); mask[scan] = False
        masked = np.where(mask, np.nan, F)
        mu, sd = predict(nets, masked, mask)
        if recon == "temporal" and len(hist["R"]) >= 2:
            prev = hist["R"][-1]
            dchange = ndi.gaussian_filter1d(np.abs(hist["R"][-1] - hist["R"][-2]).mean(1), 2)[:, None]
            use_prev = mask & (sd > dchange)
            mu = np.where(use_prev, prev, mu)
            sd = np.where(use_prev, np.maximum(dchange, 1e-6) * np.ones_like(sd), sd)
        hist["R"].append(mu); hist["last_scanned"][scan] = t
        m = metrics(F, mu, sd, mask)
        rows.append(dict(t=t, nrmse=m["nrmse"], crps=m["crps"], coverage_90=m["coverage_90"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--strategies", nargs="+", default=["random", "regular", "adaptive", "uncert", "oracle"])
    ap.add_argument("--recons", nargs="+", default=["inpaint", "temporal"])
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.25, 0.5])
    ap.add_argument("--out", default="scanpred")
    a = ap.parse_args()
    from predict import load_nets, predict
    nets, _ = load_nets(a.runs)
    by = defaultdict(list)
    for f in load_12_frames():
        if f["session"] in SESSIONS:
            by[f["session"]].append(f["img"])
    out = []
    for budget in a.budgets:
        for strategy in a.strategies:
            for recon in a.recons:
                for s, frames in by.items():
                    for r in simulate(frames, strategy, budget, recon, nets, predict):
                        out.append(dict(session=s, budget=budget, strategy=strategy, recon=recon, **r))
                print(f"budget {budget} {strategy:9s} {recon:9s} done", flush=True)
    df = pd.DataFrame(out)
    os.makedirs("results", exist_ok=True)
    df.to_csv(f"results/{a.out}.csv", index=False)
    # average per session first so the long 2020 series does not dominate
    s = df.groupby(["budget", "strategy", "recon", "session"])[["nrmse", "crps", "coverage_90"]].mean()
    s = s.groupby(["budget", "strategy", "recon"]).mean()
    pd.set_option("display.width", 200)
    print(s.round(4))
    s.round(4).to_csv(f"results/{a.out}_summary.csv")


if __name__ == "__main__":
    main()
