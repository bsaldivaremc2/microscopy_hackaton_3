"""Sharpness values at every point of each volume's open-world cube (recorded lattice + 2-step
synthetic margin, rendered exactly as SEMSimulator does), so search policies can be simulated
offline in milliseconds.  ->  results/feat_tables.npz  {vid: (n,n,n,M) float64}, plus h per volume.
"""
import os
import numpy as np
import cv2
from sem_fastgym import SEMSimulator
from sem_fastgym.features import steer_lmin
from cache import DS

MARGIN = 2


def tenengrad(img):
    g = img.astype(np.float32)
    return float((cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2).mean())


def normvar(img):
    g = img.astype(np.float64); return float(g.var() / (g.mean() + 1e-9))


MEASURES = {"lmin_s2": lambda im: steer_lmin(im, 2.0), "lmin_s1": lambda im: steer_lmin(im, 1.0),
            "lmin_s4": lambda im: steer_lmin(im, 4.0), "tenengrad": tenengrad, "normvar": normvar}


def build(vid):
    sim = SEMSimulator(DS, volume_id=vid)
    synth = sim._get_synth(vid)
    h = max(synth.images.half); H = h + MARGIN; n = 2 * H + 1
    out = np.zeros((n, n, n, len(MEASURES)))
    for iz in range(-H, H + 1):
        for ix in range(-H, H + 1):
            for iy in range(-H, H + 1):
                img, _ = synth.frame((iz, ix, iy))
                out[iz + H, ix + H, iy + H] = [f(img) for f in MEASURES.values()]
    return vid, h, out


if __name__ == "__main__":
    vids = sorted(d for d in os.listdir(DS) if d.startswith("vol_"))
    from concurrent.futures import ProcessPoolExecutor
    res = {}
    with ProcessPoolExecutor(12) as ex:
        for vid, h, out in ex.map(build, vids):
            res[vid] = out; res[vid + "_h"] = np.array(h); print(vid, h, flush=True)
    np.savez("results/feat_tables.npz", measures=np.array(list(MEASURES)), **res)
