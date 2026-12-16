"""Feature tables: synthetic training series (Poisson noise at the source case's counts, detector defects added
to 'detector' series) and all 90 cases."""
import glob, json, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import common as C, features as Fe

CASE = {c["case"]: c for c in C.CASES}


def add_defect(fr, rng):
    fr = fr.copy(); k0 = int(rng.integers(0, 5)); info = {}
    if rng.random() < 0.5:
        n = int(rng.integers(2, 40)); ys, xs = rng.integers(0, 112, n), rng.integers(0, 112, n); h = rng.uniform(2, 30, n)
        for k in range(k0, 5): fr[k, ys, xs] *= h
        info = dict(defect="hot", n=n, k0=k0)
    else:
        cidx = int(rng.integers(0, 112)); gain = rng.choice([-1, 1]) * rng.uniform(0.05, 0.8)
        if rng.random() < 0.5: fr[k0:, :, cidx] *= 1 + gain
        else: fr[k0:, cidx, :] *= 1 + gain
        info = dict(defect="line", gain=float(gain), k0=k0)
    return fr, info


def one_synth(f, seed):
    rng = np.random.default_rng(seed); z = np.load(f); c = CASE[str(z["case"])]; kind = str(z["kind"])
    fr = z["frames"].astype(np.float64); fr = fr / fr.mean() * float(c["counts_per_px"]) * rng.uniform(0.5, 1.5)
    if kind == "detector": fr, _ = add_defect(fr, rng)
    fr = rng.poisson(np.clip(fr, 0, None)).astype(np.float64)
    st = z["stage_nm"] + rng.normal(0, 0.02, z["stage_nm"].shape)
    x = Fe.features(fr, st, float(c["pixel_A"])); x.update(kind=kind, specimen=c["specimen"], y=int(kind != "sample"), src=f)
    return x


def one_case(c):
    fr, st = C.load(c); x = Fe.features(fr, st, float(c["pixel_A"]))
    x.update(case=c["case"], specimen=c["specimen"], split=c.get("split"), beam=C.beam_rule(c), label=C.DEV.get(c["case"], ""))
    return x


if __name__ == "__main__":
    fs = sorted(glob.glob(f"{C.SYN}/*.npz"))
    S = Parallel(n_jobs=12)(delayed(one_synth)(f, i) for i, f in enumerate(fs)); pd.DataFrame(S).to_parquet("results/feat_synth.parquet")
    K = Parallel(n_jobs=12)(delayed(one_case)(c) for c in C.CASES); pd.DataFrame(K).to_parquet("results/feat_cases.parquet")
    print(len(S), len(K))
