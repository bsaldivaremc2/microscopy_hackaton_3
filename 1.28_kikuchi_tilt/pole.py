"""Find the beam disc and the Kikuchi pole (zone-axis point, where the bands converge) in a FluCam pattern.
disc: threshold of the smoothed pattern -> centroid and equivalent radius (the optical axis reference).
bands: log intensity, high-pass; structure tensor gives each pixel's line direction and coherence.
pole: robust (Cauchy IRLS) least-squares point closest to the lines through every coherent pixel,
      excluding the disc rim (its tangents would pull the point) and far noisy pixels.
Returns pixel coordinates (full frame) and a per-pattern confidence (residual spread, line-direction spread)."""
import numpy as np
from scipy import ndimage as ndi


def disc(im):
    s = ndi.gaussian_filter(im, 3); thr = .5 * np.percentile(s, 99.9); m = s > thr
    lab, n = ndi.label(m); k = np.argmax(np.bincount(lab.ravel())[1:]) + 1; m = lab == k
    cy, cx = ndi.center_of_mass(m); return float(cy), float(cx), float(np.sqrt(m.sum() / np.pi))


def pole(im, sig=1.5, rho=5.0, rmax_f=3.2, rim=5, iters=15, scale=8.0):
    cy, cx, R = disc(im)
    L = np.log1p(np.maximum(im, 0)); H = L - ndi.gaussian_filter(L, 10)
    gy, gx = ndi.gaussian_filter(H, sig, order=(1, 0)), ndi.gaussian_filter(H, sig, order=(0, 1))
    Jxx, Jyy, Jxy = (ndi.gaussian_filter(a, rho) for a in (gx * gx, gy * gy, gx * gy))
    tr = Jxx + Jyy; det = Jxx * Jyy - Jxy ** 2; disc_ = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc_, tr / 2 - disc_; coh = ((l1 - l2) / (l1 + l2 + 1e-12)) ** 2
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)                    # dominant gradient direction = line NORMAL
    yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]; r = np.hypot(yy - cy, xx - cx)
    sigL = L > np.percentile(L[r > 4 * R], 90) if (r > 4 * R).any() else L > 0                   # above the far background
    use = (r < rmax_f * R) & (np.abs(r - R) > rim) & (coh > .3) & sigL
    w0 = (coh * l1)[use]; nx, ny = np.cos(th[use]), np.sin(th[use]); px, py = xx[use], yy[use]
    w = w0.copy(); x = np.array([cx, cy])
    for _ in range(iters):
        A = np.array([[np.sum(w * nx * nx), np.sum(w * nx * ny)], [np.sum(w * nx * ny), np.sum(w * ny * ny)]])
        b = np.array([np.sum(w * nx * (nx * px + ny * py)), np.sum(w * ny * (nx * px + ny * py))])
        x = np.linalg.solve(A + 1e-9 * np.eye(2), b)
        res = nx * (px - x[0]) + ny * (py - x[1]); w = w0 / (1 + (res / scale) ** 2)
    ev = np.linalg.eigvalsh(A / w.sum())                         # small eigenvalue = lines nearly parallel (weak geometry)
    return dict(disc_y=cy, disc_x=cx, R=R, pole_y=float(x[1]), pole_x=float(x[0]), n_px=int(use.sum()),
                resid=float(np.sqrt(np.average(res ** 2, weights=w))), geom=float(ev[0]))
