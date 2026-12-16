"""Cell-envelope analysis from IM/OM region masks + the raw ultralow-dose cryo-EM image.

Per cell (OM region with its contained IM region):
  * contours resampled at 1 px arc length, smoothed (sigma 3 px), outward normals, curvature
  * envelope "continuity" profile along the OM and IM contours: membrane contrast
        c(s) = mean(outside band) - mean(rim band)   (membranes are darker than their surroundings)
    sampled along the normal on a sigma-1.5 smoothed image, averaged over a 21 px arc window and
    normalised by the cell's median contrast -> continuity in ~[0, 1+]
  * breaks: arcs with continuity < thr for >= min_len px; count, total missing length, positions
  * polar vs lateral position of every contour point (major-axis coordinate |t| > 0.7 = pole)
  * IM-OM co-localisation of breaks, IM-OM separation (periplasm width) along the contour,
    curvature, and local separation heterogeneity (thickness proxy)
  * reliability flags: contour within 12 px of the tile border (tiling artefact risk), cell with
    low overall membrane contrast (low-contrast, breaks unreliable)
"""
import numpy as np
import cv2

BORDER = 12


def solidity(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    c = max(cs, key=cv2.contourArea)
    return float(cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1))


REJECTED = []


def pair_cells(items, min_area=500, min_solidity=0.75):
    """items: list of (cls, mask, score). Returns list of dict(om=mask, im=mask|None, score).
    OM masks that are not cell-shaped (thin open rings left by a segmentation failure, solidity
    < 0.75) are rejected and counted in REJECTED."""
    oms = []
    for c, m, s in items:
        if c == 1 and m.sum() >= min_area:
            if solidity(m) >= min_solidity:
                oms.append((m, s))
            else:
                REJECTED.append(int(m.sum()))
    ims = [(m, s) for c, m, s in items if c == 0 and m.sum() >= min_area]
    cells, used = [], set()
    for om, s in sorted(oms, key=lambda x: -x[0].sum()):
        best, bi = 0, None
        for j, (im, _) in enumerate(ims):
            if j in used:
                continue
            ov = (im & om).sum() / max(im.sum(), 1)
            if ov > best:
                best, bi = ov, j
        im = None
        if bi is not None and best > 0.6:
            used.add(bi); im = ims[bi][0]
        cells.append(dict(om=om, im=im, score=s))
    return cells


def contour(mask, sigma=3.0):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0].astype(np.float64)
    if len(c) < 20:
        return None
    # resample at 1 px arc length
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[c, c[:1]], axis=0).T))]
    n = int(d[-1])
    s = np.linspace(0, d[-1], n, endpoint=False)
    c = np.stack([np.interp(s, d, np.r_[c[:, k], c[:1, k]]) for k in range(2)], 1)
    # periodic gaussian smoothing
    k = int(3 * sigma); w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2); w /= w.sum()
    cp = np.r_[c[-k:], c, c[:k]]
    c = np.stack([np.convolve(cp[:, j], w, "valid") for j in range(2)], 1)
    t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([t[:, 1], -t[:, 0]], 1)
    # orient normals outward
    probe = np.round(c + 3 * nrm).astype(int)
    probe = np.clip(probe, 0, np.array(mask.shape[::-1]) - 1)
    if mask[probe[:, 1], probe[:, 0]].mean() > 0.5:
        nrm = -nrm
    dd = np.gradient(t, axis=0)
    kappa = (t[:, 0] * dd[:, 1] - t[:, 1] * dd[:, 0])
    return dict(xy=c, n=nrm, kappa=kappa)


def periodic_smooth(x, win):
    k = win // 2
    xp = np.r_[x[-k:], x, x[:k]]
    return np.convolve(xp, np.ones(win) / win, "valid")


def membrane_contrast(img_s, C, rim=(-3, 1), out=(4, 9)):
    offs = np.arange(min(rim[0], out[0]), max(rim[1], out[1]) + 1)
    P = C["xy"][:, None, :] + offs[None, :, None] * C["n"][:, None, :]
    v = cv2.remap(img_s, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT)
    r = v[:, (offs >= rim[0]) & (offs <= rim[1])].mean(1); o = v[:, (offs >= out[0]) & (offs <= out[1])].mean(1)
    return o - r


def runs(mask):
    """Circular runs of True -> list of (start, length)."""
    n = len(mask)
    if mask.all():
        return [(0, n)]
    if not mask.any():
        return []
    start = int(np.argmin(mask))           # a False position
    m = np.roll(mask, -start)
    out, i = [], 0
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            out.append(((i + start) % n, j - i)); i = j
        else:
            i += 1
    return out


def analyse_cell(img, cell, z_break=1.0, z_detect=4.0, rel_break=0.3, min_len=10, win=21, px_nm=None, s=1.0, blur=1.0):
    """s: pixel scale relative to the 1024p tiles (2 for 2048p); bands, windows and lengths scale with it."""
    min_len = int(round(min_len * s)); win = int(round(win * s)) | 1
    H, W = img.shape
    img_s = cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur)
    res = {}
    om_c = contour(cell["om"])
    if om_c is None:
        return None
    # major axis for polar/lateral
    ys, xs = np.nonzero(cell["om"]); P = np.stack([xs, ys], 1).astype(float); mu = P.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((P - mu).T)); ax = evecs[:, -1]
    half_len = np.abs((P - mu) @ ax).max()
    res["length_px"] = float(2 * half_len); res["width_px"] = float(2 * np.abs((P - mu) @ evecs[:, 0]).max())
    for name, mask in (("om", cell["om"]), ("im", cell["im"])):
        if mask is None:
            continue
        C = om_c if name == "om" else contour(mask)
        if C is None:
            continue
        # bands from the mean cross-envelope profile (test set): OM dark at -2..0 vs outside +3..+7;
        # IM dark at -1..0 (relative to the IM contour) vs the lighter periplasm at +2..+3
        bands = dict(om=((-2, 0), (3, 7)), im=((-1, 0), (2, 3)))[name]
        rim_, out_ = [tuple(int(round(v * s)) for v in b) for b in bands]
        c = membrane_contrast(img_s, C, rim=rim_, out=out_)
        cs = periodic_smooth(c, win)
        med = np.median(cs)
        cont = cs / (med + 1e-6) if med > 0 else np.zeros_like(cs)
        # noise of the arc-averaged contrast: robust std of point-to-point differences, ~2 px correlation
        sig_raw = 1.4826 * np.median(np.abs(np.diff(c) - np.median(np.diff(c)))) / np.sqrt(2)
        sig = sig_raw / np.sqrt(win / 2.0) + 1e-6
        z = cs / sig
        detectable = bool(np.median(z) >= z_detect)
        near_border = ((C["xy"][:, 0] < BORDER) | (C["xy"][:, 0] > W - 1 - BORDER) |
                       (C["xy"][:, 1] < BORDER) | (C["xy"][:, 1] > H - 1 - BORDER))
        brk = ((z < z_break) | (cont < rel_break)) & ~near_border & detectable
        # close gaps <= 8 px between break segments (noise makes long breaks flicker above threshold)
        if brk.any() and not brk.all():
            for s0, l0 in runs(~brk):
                if l0 <= 8 * s:
                    brk[(s0 + np.arange(l0)) % len(brk)] = True
        br = [(s, l) for s, l in runs(brk) if l >= min_len]
        tpos = ((C["xy"] - mu) @ ax) / (half_len + 1e-9)
        res[name] = dict(perimeter_px=len(cont), contrast_median=float(med), continuity=cont, near_border=near_border,
                         z=z, z_median=float(np.median(z)), detectable=detectable,
                         breaks=[dict(start=int(s), length=int(l), centre=C["xy"][(s + l // 2) % len(cont)].tolist(),
                                      polar=bool(abs(tpos[(s + l // 2) % len(cont)]) > 0.7)) for s, l in br],
                         missing_px=int(sum(l for _, l in br)), continuity_frac=float(1 - sum(l for _, l in br) / len(cont)),
                         xy=C["xy"], kappa=C["kappa"], tpos=tpos, border_frac=float(near_border.mean()))
    if "im" in res:
        # IM-OM separation along the OM contour (periplasm width proxy)
        imb = np.zeros((H, W), np.uint8)
        cv2.polylines(imb, [np.round(res["im"]["xy"]).astype(np.int32)], True, 1)
        dt = cv2.distanceTransform(1 - imb, cv2.DIST_L2, 5)
        xy = np.clip(np.round(res["om"]["xy"]).astype(int), 0, [W - 1, H - 1])
        sep = dt[xy[:, 1], xy[:, 0]]
        res["separation"] = dict(median=float(np.median(sep)), p90=float(np.percentile(sep, 90)),
                                 cv=float(sep.std() / (sep.mean() + 1e-9)), profile=sep)
        # co-localisation: IM break centres within 15 px of an OM break centre
        omc = [np.array(b["centre"]) for b in res["om"]["breaks"]]; imc = [np.array(b["centre"]) for b in res["im"]["breaks"]]
        res["colocalised_breaks"] = int(sum(any(np.linalg.norm(a - b) < 15 * s for b in omc) for a in imc))
    om = res["om"]
    res["curvature"] = dict(mean_abs=float(np.abs(om["kappa"]).mean()), p95=float(np.percentile(np.abs(om["kappa"]), 95)),
                            concave_frac=float((om["kappa"] < -0.01).mean()))
    res["flags"] = dict(touches_border=bool(om["border_frac"] > 0.02), om_low_contrast=not om["detectable"],
                        im_low_contrast=bool("im" in res and not res["im"]["detectable"]))
    return res
