"""Physics features of one series (all explainable):
- resid_*: shift left between stage-registered frames (sub-pixel phase correlation): unlogged drift;
- hot_*, col_*: one-pixel-sharp outliers and column gain deviations in Poisson units, and their change over frames:
  detector defects;
- dmean: jump of the frame mean;
- corr_*: similarity of each registered frame to the first, relative to the Poisson noise ceiling; jump vs gradual;
- ps_*: change of the radial power spectrum (focus) and of its anisotropy (astigmatism) between frames."""
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter


def fshift(a, dx, dy):
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def pcorr(a, b, up=10):
    """Sub-pixel shift of b relative to a (phase correlation + parabolic refinement)."""
    F = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean())); c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    y, x = np.unravel_index(c.argmax(), c.shape); n, m = c.shape
    def par(cm, c0, cp): d = cm - 2 * c0 + cp; return 0.0 if d == 0 else 0.5 * (cm - cp) / d
    dy = par(c[(y - 1) % n, x], c[y, x], c[(y + 1) % n, x]); dx = par(c[y, (x - 1) % m], c[y, x], c[y, (x + 1) % m])
    yy = (y + n / 2) % n - n / 2 + dy; xx = (x + m / 2) % m - m / 2 + dx
    return np.array([xx, yy]), float(c.max())


def radial_ps(im):
    x = im - im.mean(); w = np.hanning(im.shape[0])[:, None] * np.hanning(im.shape[1])[None]
    P = np.abs(np.fft.fftshift(np.fft.fft2(x * w))) ** 2; n = im.shape[0]
    yy, xx = np.indices(P.shape); dy, dx = yy - n // 2, xx - n // 2; r = np.hypot(dy, dx).astype(int); th = np.arctan2(dy, dx)
    nb = n // 2; rp = np.bincount(r.ravel(), P.ravel(), minlength=n)[:nb] / np.maximum(np.bincount(r.ravel(), minlength=n)[:nb], 1)
    m = (r > 4) & (r < nb); c2 = (P[m] * np.cos(2 * th[m])).sum() / P[m].sum(); s2 = (P[m] * np.sin(2 * th[m])).sum() / P[m].sum()
    return np.log(rp[4:] + 1e-9), np.array([c2, s2])


def features(frames, stage_nm, pixel_A):
    f = frames.astype(np.float64); mu = f.mean((1, 2)); N = f.shape[0]; g = f / mu[:, None, None]
    px = stage_nm * 10 / pixel_A; out = {}
    out["dmean"] = float(np.abs(np.diff(mu)).max() / mu.mean() * np.sqrt(mu.mean() * f[0].size))   # in Poisson sigmas
    # measured motion of the image vs the logged stage: does the specimen follow the log?
    meas = np.array([pcorr(g[0], g[k])[0] for k in range(1, N)]); peak = np.array([pcorr(g[0], g[k])[1] for k in range(1, N)])
    log = px[1:] - px[0]; e = meas - log; en = np.linalg.norm(e, axis=1)
    stepm = np.array([pcorr(g[k], g[k + 1])[0] for k in range(N - 1)]); stepe = stepm - np.diff(px, axis=0); sen = np.linalg.norm(stepe, axis=1)
    out.update(follow_max=float(en.max()), follow_last=float(en[-1]), follow_step_max=float(sen.max()), follow_step_med=float(np.median(sen)),
               follow_jump=float(sen.max() / (np.median(sen) + 0.1)), follow_lin=float(np.linalg.norm(stepe.mean(0))), pc_peak_min=float(peak.min()),
               move_mag=float(np.linalg.norm(log, axis=1).max()))
    # register every frame onto frame 0 by the measured shift, then look at what is left
    t = min(int(np.ceil(np.abs(meas).max())) + 3, 40)
    reg = np.stack([g[0]] + [fshift(g[k], *meas[k - 1]) for k in range(1, N)])[:, t:-t, t:-t]
    hot, colz, rowz = [], [], []
    for k in range(1, N):
        r = reg[k] - reg[0]; s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9; z = r / s
        hot.append(int((np.abs(z) > 8).sum()))
        colz.append(np.abs(z.mean(0) * np.sqrt(z.shape[0])).max()); rowz.append(np.abs(z.mean(1) * np.sqrt(z.shape[1])).max())
    # detector frame: pixels that are outliers at the same detector position in every frame (defect present all along)
    raw = [(a - np.median(a)) for a in g]; zr = np.stack([(a - np.roll(a, 1, 0) / 2 - np.roll(a, -1, 0) / 2) for a in raw])
    zr = zr / (1.4826 * np.median(np.abs(zr)) + 1e-9); stuck = (np.abs(zr) > 6).all(0).sum()
    colr = np.array([a.mean(0) for a in g]); colr = colr - np.array([np.convolve(c, np.ones(5) / 5, "same") for c in colr])
    out.update(hot_max=float(max(hot)), hot_first=float(hot[0]), stuck=float(stuck), colz=float(max(colz)), rowz=float(max(rowz)),
               col_static=float(np.abs(np.median(colr[:, 3:-3], 0)).max() / (np.median(np.abs(colr[:, 3:-3])) + 1e-9)))
    # content: correlation to frame 0 and between neighbours, relative to the Poisson ceiling
    sv = max(reg[0].var() - 1 / mu.mean(), 1e-9); ceil = sv / (sv + 1 / mu.mean())
    m = np.array([np.corrcoef(reg[0].ravel(), r.ravel())[0, 1] for r in reg[1:]]) / ceil
    s = np.array([np.corrcoef(reg[k].ravel(), reg[k + 1].ravel())[0, 1] for k in range(N - 1)]) / ceil
    out.update(corr_min=float(m.min()), corr_last=float(m[-1]), step_corr_min=float(s.min()), step_corr_med=float(np.median(s)),
               corr_jump=float((1 - s.min()) / (np.median(1 - s) + 1e-3)), snr=float(np.log10(sv * mu.mean())))
    # optics: power spectrum (translation-invariant)
    R, A = zip(*[radial_ps(a) for a in g]); R = np.array(R); A = np.array(A)
    dR = np.array([np.sqrt(((R[k] - R[0]) ** 2).mean()) for k in range(1, N)]); dRs = np.array([np.sqrt(((R[k + 1] - R[k]) ** 2).mean()) for k in range(N - 1)])
    dA = np.linalg.norm(A - A[0], axis=1)[1:]; dAs = np.linalg.norm(np.diff(A, axis=0), axis=1)
    out.update(ps_max=float(dR.max()), ps_jump=float(dRs.max() / (np.median(dRs) + 1e-3)), ps_step_max=float(dRs.max()),
               an_max=float(dA.max()), an_step_max=float(dAs.max()), an_jump=float(dAs.max() / (np.median(dAs) + 1e-4)))
    # low-pass motion: blurring past the lattice period leaves only non-periodic content (edges, holes, boundaries),
    # so a crystal cannot hide an unlogged drift by a lattice vector
    lp = np.stack([gaussian_filter(a, 3) for a in g])
    def xc(a, b):
        a = a - a.mean(); b = b - b.mean(); F = np.fft.fft2(a * HW) * np.conj(np.fft.fft2(b * HW)); c = np.fft.ifft2(F).real
        y, x = np.unravel_index(c.argmax(), c.shape); n = c.shape[0]; return np.array([(x + n / 2) % n - n / 2, (y + n / 2) % n - n / 2])
    HW = np.hanning(g.shape[1])[None] * np.hanning(g.shape[1])[:, None]
    lm = np.array([xc(lp[0], lp[k]) for k in range(1, N)]); le = np.linalg.norm(lm + log, axis=1)    # xc returns -shift
    le2 = np.linalg.norm(lm - log, axis=1); lpe = np.minimum(le, le2)
    ls = np.array([xc(lp[k], lp[k + 1]) for k in range(N - 1)]); lse = np.minimum(np.linalg.norm(ls + np.diff(px, axis=0), axis=1), np.linalg.norm(ls - np.diff(px, axis=0), axis=1))
    out.update(lp_follow_max=float(lpe.max()), lp_follow_last=float(lpe[-1]), lp_step_max=float(lse.max()), lp_step_jump=float(lse.max() / (np.median(lse) + 0.5)))
    # Thon rings: scale factor between radial power spectra (a focus change rescales the ring radii)
    def ring_scale(r0, r1):
        q = np.arange(len(r0)); d0 = r0 - np.convolve(r0, np.ones(9) / 9, "same"); best = (-2, 1.0)
        for sc in np.linspace(0.85, 1.18, 34):
            d1 = np.interp(q * sc, q, r1 - np.convolve(r1, np.ones(9) / 9, "same")); v = np.corrcoef(d0[5:-5], d1[5:-5])[0, 1]
            if v > best[0]: best = (v, sc)
        return abs(np.log(best[1]))
    Rf = [radial_ps(a)[0] for a in g]
    rs = [ring_scale(Rf[0], Rf[k]) for k in range(1, N)]; rss = [ring_scale(Rf[k], Rf[k + 1]) for k in range(N - 1)]
    out.update(ring_scale_max=float(max(rs)), ring_scale_step_max=float(max(rss)), ring_scale_jump=float(max(rss) / (np.median(rss) + 0.005)))
    return out
