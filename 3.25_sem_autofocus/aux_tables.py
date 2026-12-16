"""Directional (astigmatism-sensitive) features at every open-world cube point, same rendering as
feature_tables.py.  Per image (10 values, not log-transformed):
  for sigma in (1, 2): structure-tensor anisotropy (Jxx-Jyy)/(Jxx+Jyy), 2Jxy/(Jxx+Jyy), log lambda_max
  FFT mid-band (6..63) magnitude fraction in 4 orientation sectors (0, 45, 90, 135 deg)
-> results/aux_tables.npz
"""
import os
import numpy as np
import cv2
from sem_fastgym import SEMSimulator
from cache import DS

MARGIN = 2
_SECT = None


def sectors(shape):
    global _SECT
    if _SECT is None:
        H, W = shape
        fy, fx = np.meshgrid(np.fft.fftfreq(H) * H, np.fft.fftfreq(W) * W, indexing="ij")
        r = np.hypot(fy, fx); th = np.mod(np.degrees(np.arctan2(fy, fx)), 180)
        band = (r >= 6) & (r <= 63)
        _SECT = [band & (np.abs(((th - a + 90) % 180) - 90) < 22.5) for a in (0, 45, 90, 135)]
    return _SECT


def aux(img):
    g = img.astype(np.float32)
    out = []
    for s in (1.0, 2.0):
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        k = (0, 0)
        jxx = cv2.GaussianBlur(gx * gx, k, s).mean(); jyy = cv2.GaussianBlur(gy * gy, k, s).mean(); jxy = cv2.GaussianBlur(gx * gy, k, s).mean()
        tr = jxx + jyy + 1e-9
        lmax = 0.5 * (tr + np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2))
        out += [(jxx - jyy) / tr, 2 * jxy / tr, np.log(lmax + 1e-9)]
        g = cv2.GaussianBlur(g, (0, 0), s)          # second scale on a pre-smoothed image
    m = cv2.medianBlur(img, 7).astype(np.float32)
    w = np.outer(np.hanning(m.shape[0]), np.hanning(m.shape[1]))
    F = np.abs(np.fft.fft2((m - m.mean()) * w))
    e = np.array([F[s].sum() for s in sectors(m.shape)]); out += list(e / e.sum())
    return out


def build(vid):
    sim = SEMSimulator(DS, volume_id=vid)
    synth = sim._get_synth(vid)
    h = max(synth.images.half); H = h + MARGIN; n = 2 * H + 1
    out = np.zeros((n, n, n, 10))
    for iz in range(-H, H + 1):
        for ix in range(-H, H + 1):
            for iy in range(-H, H + 1):
                img, _ = synth.frame((iz, ix, iy))
                out[iz + H, ix + H, iy + H] = aux(img)
    return vid, out


if __name__ == "__main__":
    vids = sorted(d for d in os.listdir(DS) if d.startswith("vol_"))
    from concurrent.futures import ProcessPoolExecutor
    res = {}
    with ProcessPoolExecutor(12) as ex:
        for vid, out in ex.map(build, vids):
            res[vid] = out; print(vid, flush=True)
    np.savez("results/aux_tables.npz", **res)
