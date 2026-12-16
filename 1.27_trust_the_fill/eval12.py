"""Challenge 1.2 reconstruction benchmark on held-out SICM sessions.

Masks come from the organisers' scar.py, metrics from their evaluate.py (on missing pixels),
plus our CRPS / calibration. Compares the biharmonic baseline with a trained model ensemble.

    python eval12.py RUN [RUN ...]
"""
import argparse, os, sys
import numpy as np
import pandas as pd

from data import load_12_frames, is_sicm_test, ROOT
from baseline import predict_raw as baseline_raw
from metrics import metrics as our_metrics

KIT = (f"{ROOT}/repos/2026_ML_for_Microscopy/1. Data Analysis & Reconstruction/"
       "1.2_Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction/starter_kit")
sys.path.insert(0, KIT)
import scar          # noqa: E402  organisers' masking tool
import evaluate      # noqa: E402  organisers' metrics

CONFIGS = {   # name -> (scar method, kwargs)
    "random_rows_25": ("random_rows", dict(fraction=0.25)),
    "random_rows_50": ("random_rows", dict(fraction=0.50)),
    "random_rows_75": ("random_rows", dict(fraction=0.75)),
    "regular_rows_keep1of2": ("regular_rows", dict(interval=2, keep_every=True)),
    "regular_rows_keep1of4": ("regular_rows", dict(interval=4, keep_every=True)),
    "pixel_runs": ("pixel_runs", dict(fraction_lines=0.5)),
    "lakes": ("lakes", {}),
    "blobs": ("blobs", {}),
    "cut_70": ("cut", dict(frac=0.7)),
}
KEYS = ["NRMSE", "PSNR", "SSIM", "Pearson", "gradient_Pearson",
        "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90", "crps", "calib_error"]


def run(methods, frames, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for fr in frames:
        gt = fr["img"]
        for cname, (meth, kw) in CONFIGS.items():
            mask = scar.METHODS[meth](gt.shape, rng, **kw)
            masked = np.where(mask, np.nan, gt)
            for mname, fn in methods.items():
                mu, sd = fn(masked, mask)
                m = evaluate.compute_metrics(gt, mu, mask, uncertainty=sd)
                o = our_metrics(gt, mu, sd, mask)
                rows.append(dict(frame=fr["file"], session=fr["session"], config=cname, method=mname,
                                 **{k: v for k, v in m.items()}, crps=o["crps"], calib_error=o["calib_error"]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tag", default="model")
    a = ap.parse_args()
    from predict import load_nets, predict
    nets, _ = load_nets(a.runs)
    test = [f for f in load_12_frames() if is_sicm_test(f)]
    print(f"{len(test)} held-out SICM frames from {len({f['session'] for f in test})} sessions")
    methods = {"biharmonic": lambda m, k: baseline_raw(m, k), a.tag: lambda m, k: predict(nets, m, k)}
    df = run(methods, test)
    os.makedirs("results", exist_ok=True)
    df.to_csv(f"results/eval12_{a.tag}.csv", index=False)
    keys = [k for k in KEYS if k in df.columns]
    summ = df.groupby(["config", "method"])[keys].mean()
    pd.set_option("display.width", 250)
    print(summ.round(4))
    print("\nmean over configs\n", df.groupby("method")[keys].mean().round(4))
    summ.round(4).to_csv(f"results/eval12_{a.tag}_summary.csv")


if __name__ == "__main__":
    main()
