"""1.18 trust the atoms: data access through the starter's prepared manifests, normalisation as in the starter,
heatmap targets, a learned column model (U-Net heatmap) used two ways:
  (1) as an enhancement: the heatmap image goes through the starter's FIXED finder (same settings as raw/Gaussian);
  (2) as a direct atom model: heatmap peaks + local centroid."""
import os, sys
import numpy as np
R = "work/repos/michack3-trustworthy-atoms"
sys.path.insert(0, f"{R}/src")
from atoms_challenge import data as AD, baseline as AB, metrics as AM
P = f"{R}/data/prepared"
RUNS = "work/runs/1.18"
os.environ.setdefault("TORCH_HOME", "work/weights/torch")


def rows(ds, split=None): return AD.read_manifest(f"{P}/{ds}", split)


def sample(ds, row):
    z = np.load(f"{P}/{ds}/{row['file']}", allow_pickle=False); return z["image"].astype(np.float32), z["xy"].astype(np.float32)


def norm(im):
    lo, hi = np.percentile(im, [1, 99]); return ((im - lo) / max(hi - lo, 1e-12)).astype(np.float32)


def heat(xy, shape, sig=1.0):
    yy, xx = np.indices(shape); H = np.zeros(shape, np.float32)
    for x, y in xy:
        x0, y0 = int(round(x)), int(round(y)); ys, xs = slice(max(y0 - 4, 0), y0 + 5), slice(max(x0 - 4, 0), x0 + 5)
        H[ys, xs] = np.maximum(H[ys, xs], np.exp(-((yy[ys, xs] - y) ** 2 + (xx[ys, xs] - x) ** 2) / (2 * sig ** 2)))
    return H
