"""1.9 part B: specimen + cubic lattice parameter from a zone-axis diffraction pattern with a given k-calibration.
Peaks: background-subtracted local maxima, refined by an intensity-weighted centroid; the pattern centre is the
centroid of the direct beam refined by Friedel symmetry (g and -g pairs). Then for each specimen (au fcc,
si diamond, sto primitive perovskite) a is fitted so every peak's |g| lands on an allowed sqrt(h2+k2+l2)/a; the
specimen with the lowest robust residual wins, and a comes from a least-squares fit over the indexed peaks."""
import csv, json, sys
import numpy as np
from scipy import ndimage as ndi

NOMINAL = {"au": 4.078, "si": 5.431, "sto": 3.905}      # the twin's lattices (js/physics.js)
WIN = 0.025                                               # allowed calibration error on a


def allowed(sp, nmax=40):
    out = set()
    for h in range(0, 7):
        for k in range(0, 7):
            for l in range(0, 7):
                N = h * h + k * k + l * l
                if N == 0 or N > nmax: continue
                par = {h % 2, k % 2, l % 2}
                if sp == "sto": out.add(N)
                elif sp == "au" and len(par) == 1: out.add(N)
                elif sp == "si" and len(par) == 1 and not (h % 2 == 0 and (h + k + l) % 4 == 2): out.add(N)
    return np.sqrt(sorted(out))


SQ = {s: allowed(s) for s in NOMINAL}


THR = 6.0


def peaks(P, n=40, thr=None):
    thr = THR if thr is None else thr
    L = np.log1p(np.clip(P, 0, None))
    bg = ndi.median_filter(L, 9); S = ndi.gaussian_filter(L - bg, 1.0)
    mx = (S == ndi.maximum_filter(S, 7)) & (S > np.median(S) + thr * 1.4826 * np.median(np.abs(S - np.median(S))))
    yy, xx = np.nonzero(mx); v = S[yy, xx]; o = np.argsort(v)[::-1][:n]; yy, xx, v = yy[o], xx[o], v[o]
    pts = []
    W = np.clip(L - bg, 0, None)
    for y, x in zip(yy, xx):
        y0, y1, x0, x1 = max(y - 2, 0), min(y + 3, P.shape[0]), max(x - 2, 0), min(x + 3, P.shape[1])
        w = W[y0:y1, x0:x1]; gy, gx = np.mgrid[y0:y1, x0:x1]
        pts.append(((w * gy).sum() / w.sum(), (w * gx).sum() / w.sum()))
    return np.array(pts), v


def centre(P, pts):
    c = np.array(np.unravel_index(np.argmax(ndi.gaussian_filter(P, 2)), P.shape), float)
    for _ in range(3):                                   # Friedel refinement: midpoints of g / -g pairs
        mids = []
        for p in pts:
            q = 2 * c - p; d = np.linalg.norm(pts - q, axis=1); j = np.argmin(d)
            if d[j] < 2.5 and np.linalg.norm(p - c) > 5: mids.append((p + pts[j]) / 2)
        if len(mids) >= 4: c = np.median(mids, 0)
    return c


def fit(g, w):
    """g: |g| (1/A) of the peaks, w: their strengths. For each specimen, a is scanned within +-WIN of the twin's value;
    the score is the strength-weighted fraction of peaks lying within TOL of an allowed ring. Returns
    {specimen: (score, a, n_matched)} with a refined by least squares over the matched peaks."""
    res = {}
    for sp, a0 in NOMINAL.items():
        best = (-1.0, a0)
        for a in np.linspace(a0 * (1 - WIN), a0 * (1 + WIN), 401):
            x = g * a; e = np.min(np.abs(x[:, None] - SQ[sp][None]), 1) / x
            sc = float((w * np.exp(-(e / TOL) ** 2)).sum() / w.sum())
            if sc > best[0]: best = (sc, a)
        a = best[1]; x = g * a; k = np.argmin(np.abs(x[:, None] - SQ[sp][None]), 1); ok = np.abs(x - SQ[sp][k]) / x < 2 * TOL
        if ok.sum() >= 2:
            a = float((w[ok] * SQ[sp][k][ok] * g[ok]).sum() / (w[ok] * g[ok] ** 2).sum())
        res[sp] = (best[0], a, int(ok.sum()))
    return res


TOL = 0.006


def analyse(P, kpp):
    for thr in (THR, 4.5):                     # long camera lengths: few, broad spots -> lower the threshold
        pts, v = peaks(P, thr=thr)
        if len(pts) and (np.linalg.norm(pts - np.array(P.shape) / 2, axis=1) > 6).sum() >= 3: break
    if len(pts) == 0:
        return "au", NOMINAL["au"], {}, None
    c = centre(P, pts); r = np.linalg.norm(pts - c, axis=1)
    keep = r > 6; g = r[keep] * kpp; w = v[keep]
    if keep.sum() == 0:
        return "au", NOMINAL["au"], {}, c
    f = fit(g, w); sp = max(f, key=lambda s: f[s][0] + 1e-4 * f[s][2])
    return sp, f[sp][1], f, c


if __name__ == "__main__":
    import common as C
    rows = []
    for c in csv.DictReader(open(f"{C.CH}/data/cases.csv")):
        if c["part"] != "diffraction": continue
        P = np.load(f"{C.CH}/data/{c['file']}")["pattern"]
        sp, a, f, cen = analyse(P, float(c["k_per_px_invA"]))
        rows.append(dict(case=c["case"], specimen=sp, a_A=round(a, 4)))
        print(c["case"], c["camera_length_mm"], c["counts_per_px"], sp, round(a, 4), {s: (round(v[0], 3), round(v[1], 3), v[2]) for s, v in f.items()})
    json.dump(rows, open("results/diffraction_pred.json", "w"), indent=1)
