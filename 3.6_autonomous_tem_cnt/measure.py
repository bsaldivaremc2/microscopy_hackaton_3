"""Zoomed diameter measurement: one 1.2e5x frame (0.17 nm/px, 87 nm field, defocus -300 nm, 1 s). The tube
orientation comes from the dominant direction of the Radon-like projection: rotate the band-passed image over 0-180
degrees and keep the angle whose column-projection has the largest variance (a straight segment then projects to a
sharp profile). The averaged cross-profile shows each wall as a dark dip; the outer diameter is the distance between
the outermost dips of the strongest dip cluster, plus one wall-spacing correction learned on training tubes."""
import numpy as np
from scipy import ndimage, signal

MAG, FOC, EXP, C2 = 1.2e5, -3e-7, 1.0, 21.2


def orient_profile(img, dx_nm):
    a = img - ndimage.gaussian_filter(img, 25); a = ndimage.gaussian_filter(a, 1.0)
    best = None
    for ang in np.arange(0, 180, 3):
        r = ndimage.rotate(a, ang, reshape=False, order=1, mode="constant", cval=0)
        m = np.ones_like(a); m = ndimage.rotate(m, ang, reshape=False, order=0) > 0.5
        prof = (r * m).sum(0) / np.maximum(m.sum(0), 1); sc = prof[100:-100].std()
        if best is None or sc > best[0]: best = (sc, ang, prof)
    sc, ang, prof = best
    for a2 in np.arange(ang - 2.5, ang + 2.6, 0.5):                      # refine
        r = ndimage.rotate(a, a2, reshape=False, order=1); m = ndimage.rotate(np.ones_like(a), a2, reshape=False, order=0) > 0.5
        p = (r * m).sum(0) / np.maximum(m.sum(0), 1); s2 = p[100:-100].std()
        if s2 > sc: sc, ang, prof = s2, a2, p
    return ang, prof, sc


def diameter(prof, dx_nm, k_thr=2.5):
    p = prof[60:-60]; base = ndimage.median_filter(p, 81); q = p - base; noise = 1.4826 * np.median(np.abs(q - np.median(q)))
    dips, _ = signal.find_peaks(-q, height=k_thr * noise, distance=max(1, int(0.25 / dx_nm)))
    if len(dips) < 2: return None, dips
    # strongest dip and the cluster around it: dips within 20 nm of each other, gaps < 9 nm (tube interior)
    s = np.argmax(-q[dips]); cl = [dips[s]]
    for d in sorted(dips, key=lambda d: abs(d - dips[s]))[1:]:
        if min(abs(d - c) for c in cl) * dx_nm < 9 and (max(cl + [d]) - min(cl + [d])) * dx_nm < 22: cl.append(d)
    if len(cl) < 2: return None, dips
    return (max(cl) - min(cl)) * dx_nm, dips


def measure(scope, settle=True):
    scope.set({"mag": MAG, "obj.focus": FOC, "c2": C2}); f = scope.acquire(EXP); dx = f.dx * 1e9
    ang, prof, sc = orient_profile(np.asarray(f.data, np.float64), dx)
    d, dips = diameter(prof, dx)
    return d, dict(angle=ang, strength=sc, n_dips=len(dips), dx=dx)
