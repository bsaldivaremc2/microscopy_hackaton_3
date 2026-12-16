"""Drift correction and defect tracking without prior knowledge of defect positions or bias ranges.
1. Clean each current map: subtract column medians (vertical streaks) and normalise by a robust sigma -> z-map.
2. Detect blobs in every scan on the smoothed |z| map (local extrema above Z_DET, within a size window).
3. Link detections across scans (nearest neighbour after removing the running drift estimate) into tracks.
4. Fit a shared drift model: pos(defect d, scan s) = p_d + drift(t_s), drift = cubic polynomial in acquisition time.
   The residuals measure the tracking accuracy; the model predicts positions where the defect is not visible.
python track.py DATASET -> RUNS/track_ds{D}.npz"""
import sys, json, numpy as np
from scipy import ndimage as ndi
from common import load_dataset, RUNS

# per scan size: (smoothing sigma px, background sigma px or None for a plane, detection threshold, min separation px, max jump px)
P = {86: (3.0, 18.0, 10.0, 12, 25), 10: (12.0, None, 5.0, 40, 60)}
CFG = P[86]


def zmap(I):
    """Band-pass (or plane-subtracted) smoothed current map, in units of its own robust sigma."""
    sig, bg = CFG[:2]; I = I - np.median(I, 0, keepdims=True)  # column streaks
    g = ndi.gaussian_filter(I, sig)
    if bg: g = g - ndi.gaussian_filter(I, bg)
    else:
        yy, xx = np.mgrid[:I.shape[0], :I.shape[1]]; A = np.c_[xx.ravel(), yy.ravel(), np.ones(I.size)]; g = g - (A @ np.linalg.lstsq(A, g.ravel(), rcond=None)[0]).reshape(I.shape)
    g = g - np.median(g); return g / (np.median(np.abs(g)) * 1.4826 + 1e-18)


def detect(z, max_n=6):
    min_sep = CFG[3]; a = np.abs(z); peaks = (a == ndi.maximum_filter(a, size=2 * min_sep + 1)) & (a > CFG[2])
    ys, xs = np.nonzero(peaks); o = np.argsort(-a[ys, xs])[:max_n]
    out = []
    for y, x in zip(ys[o], xs[o]):
        if 6 <= y < z.shape[0] - 6 and 6 <= x < z.shape[1] - 6:   # skip edge artifacts
            w = a[y - 4:y + 5, x - 4:x + 5]; yy, xx = np.mgrid[-4:5, -4:5]   # sub-pixel centroid
            out.append((y + (w * yy).sum() / w.sum(), x + (w * xx).sum() / w.sum(), float(a[y, x]), int(np.sign(z[y, x]))))
    return out


def seconds(ts):
    import datetime as dt
    return np.array([dt.datetime.strptime(t, "%Y-%m-%d %I:%M:%S %p").timestamp() for t in ts]) - dt.datetime.strptime(ts[0], "%Y-%m-%d %I:%M:%S %p").timestamp()


def link(dets, max_jump=None):
    max_jump = max_jump or CFG[4]
    """Greedy tracking: each detection joins the track whose last position (plus the median recent drift) is nearest."""
    tracks = []
    for s, ds in enumerate(dets):
        for (y, x, a, sg) in ds:
            best, bd = None, max_jump
            for tr in tracks:
                ls, ly, lx = tr[-1][:3]
                if ls == s: continue
                d = np.hypot(y - ly, x - lx) / max(1, (s - ls) ** .5)
                if d < bd: best, bd = tr, d
            if best is None: tracks.append([(s, y, x, a, sg)])
            else: best.append((s, y, x, a, sg))
    return tracks


def fit_drift(tracks, t, deg=3, min_len=6):
    """Least squares: y_{d,s} = py_d + sum_k c_k t_s^k (k>=1), same for x. Returns drift(t) arrays, defect positions, residuals."""
    tr = [T for T in tracks if len(T) >= min_len]; nd = len(tr); tn = t / t.max()
    out = {}
    for ax, col in (("y", 1), ("x", 2)):
        rows, b = [], []
        for d, T in enumerate(tr):
            for e in T:
                r = np.zeros(nd + deg); r[d] = 1; r[nd:] = [tn[e[0]] ** k for k in range(1, deg + 1)]; rows.append(r); b.append(e[col])
        A, b = np.array(rows), np.array(b); c = np.linalg.lstsq(A, b, rcond=None)[0]
        out[ax] = dict(p=c[:nd], drift=np.array([[tn_ ** k for k in range(1, deg + 1)] for tn_ in tn]) @ c[nd:], resid=b - A @ c)
    return tr, out


if __name__ == "__main__":
    i = int(sys.argv[1]); d = load_dataset(i); CFG = P[int(round(d["size"][0] * 1e9))]; Z = np.array([zmap(I) for I in d["cur"]]); t = seconds(d["time"])
    dets = [detect(z) for z in Z]; tracks = link(dets); tr, fit = fit_drift(tracks, t)
    res = np.hypot(fit["y"]["resid"], fit["x"]["resid"]); px_nm = d["size"][0] * 1e9 / 256
    print(f"dataset {i}: {sum(map(len, dets))} detections in {sum(1 for x in dets if x)}/{len(dets)} scans; {len(tracks)} tracks, {len(tr)} kept "
          f"(lengths {[len(T) for T in tr]}); drift range y {np.ptp(fit['y']['drift']):.1f} px x {np.ptp(fit['x']['drift']):.1f} px; "
          f"residual median {np.median(res):.2f} px ({np.median(res) * px_nm:.2f} nm), 90% {np.percentile(res, 90):.2f} px")
    np.savez(f"{RUNS}/track_ds{i}.npz", Z=Z.astype(np.float16), t=t, drift_y=fit["y"]["drift"], drift_x=fit["x"]["drift"], py=fit["y"]["p"], px=fit["x"]["p"],
             tracks=np.array([(k, *e) for k, T in enumerate(tr) for e in T]), px_nm=px_nm)
