"""I-V curves of each tracked defect and its local background (datasets 1 and 2: same two defects, opposite sweeps).
Position of defect d in scan s = p_d + drift(t_s) from track.py (works also where the defect is invisible).
Defect current = mean in a disk (radius from the defect's radial contrast profile); background = annulus around it
(other defects masked). Contrast SNR = (I_def - I_bg) / (sigma_bg / sqrt(n_def)); per bias flags:
  indistinguishable  |SNR| < 3 in both scans at that bias
  untracked          no detection within 3 px of the predicted position (position from the drift model only)
  saturated          |I| >= 19.5 nA anywhere in the disk
dI/dV from the scan-averaged curve (Savitzky-Golay). Outputs results/iv_ds{1,2}.json, results/iv.png."""
import json, numpy as np
from scipy import ndimage as ndi
from scipy.signal import savgol_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import load_dataset, RUNS, SAT

R_BG = (14, 24)


def radius(Z, pos, scans):
    """Half-maximum radius of the mean |z| radial profile over the scans where the defect is detected."""
    prof = []
    for s in scans:
        y, x = pos[s]; yy, xx = np.mgrid[:256, :256]; r = np.hypot(yy - y, xx - x).astype(int)
        a = np.abs(Z[s].astype(np.float32)); prof.append(ndi.mean(a, r, range(30)))
    p = np.nanmean(prof, 0); p = p - p[20:30].mean(); half = np.flatnonzero(p < p[0] / 2)
    return int(np.clip(half[0] if len(half) else 4, 2, 10)), p


def run(i):
    d = load_dataset(i); T = np.load(f"{RUNS}/track_ds{i}.npz"); Z = T["Z"]; tr = T["tracks"]
    nd = len(T["py"]); S = len(d["bias"]); pos = np.stack([np.c_[T["py"][k] + T["drift_y"], T["px"][k] + T["drift_x"]] for k in range(nd)])   # (nd, S, 2)
    det = {k: {int(e[1]): (e[2], e[3]) for e in tr if int(e[0]) == k} for k in range(nd)}
    yy, xx = np.mgrid[:256, :256]; out = {"bias": d["bias"].tolist(), "px_nm": float(T["px_nm"]), "defects": []}
    for k in range(nd):
        rad, prof = radius(Z, pos[k], list(det[k])); rows = []
        for s in range(S):
            I = d["cur"][s].astype(np.float64); I = I - np.median(I, 0, keepdims=True) + np.median(I)   # column streaks, keep the level
            y, x = pos[k, s]; r = np.hypot(yy - y, xx - x); disk = r <= rad; ann = (r >= R_BG[0]) & (r <= R_BG[1])
            for o in range(nd):
                if o != k: ann &= np.hypot(yy - pos[o, s, 0], xx - pos[o, s, 1]) > R_BG[1]
            inside = 0 <= y < 256 and 0 <= x < 256 and disk.sum() > 0 and ann.sum() > 50
            idef, ibg, sbg = (I[disk].mean(), np.median(I[ann]), np.median(np.abs(I[ann] - np.median(I[ann]))) * 1.4826) if inside else (np.nan,) * 3
            tracked = s in det[k] and np.hypot(det[k][s][0] - y, det[k][s][1] - x) <= 3
            rows.append(dict(scan=s, bias=float(d["bias"][s]), I_def=idef, I_bg=ibg, snr=(idef - ibg) / (sbg / np.sqrt(disk.sum()) + 1e-18) if inside else np.nan,
                             tracked=bool(tracked), saturated=bool(inside and np.abs(I[disk]).max() >= SAT), y=float(y), x=float(x)))
        # aggregate per bias (two scans each)
        B = sorted(set(r["bias"] for r in rows)); agg = []
        for b in B:
            rr = [r for r in rows if r["bias"] == b]
            agg.append(dict(bias=b, I_def=float(np.nanmean([r["I_def"] for r in rr])), I_bg=float(np.nanmean([r["I_bg"] for r in rr])),
                            I_def_diff=float(abs(rr[0]["I_def"] - rr[-1]["I_def"])), snr=[float(r["snr"]) for r in rr],
                            indistinguishable=bool(all(abs(r["snr"]) < 3 for r in rr)), untracked=bool(not any(r["tracked"] for r in rr)), saturated=bool(any(r["saturated"] for r in rr))))
        Iv = np.array([a["I_def"] for a in agg]); Ib = np.array([a["I_bg"] for a in agg]); dV = np.diff(B).mean()
        for a, gd, gb in zip(agg, savgol_filter(Iv, 7, 2, deriv=1, delta=dV), savgol_filter(Ib, 7, 2, deriv=1, delta=dV)): a["dIdV_def"], a["dIdV_bg"] = float(gd), float(gb)
        out["defects"].append(dict(id=k, radius_px=rad, radius_nm=rad * float(T["px_nm"]), mean_pos_px=pos[k].mean(0).tolist(), n_detected=len(det[k]), per_bias=agg, per_scan=rows))
    json.dump(out, open(f"results/iv_ds{i}.json", "w"), indent=1, default=float); return out


if __name__ == "__main__":
    R = {i: run(i) for i in (1, 2)}
    for i, r in R.items():
        for D in r["defects"]:
            a = D["per_bias"]; ind = [x["bias"] for x in a if x["indistinguishable"]]; unt = [x["bias"] for x in a if x["untracked"]]
            print(f"ds{i} defect {D['id']} at {np.round(D['mean_pos_px'], 1)} r={D['radius_nm']:.1f} nm, detected in {D['n_detected']} scans; "
                  f"indistinguishable at {len(ind)} biases {ind}; untracked {len(unt)}")
