"""1.25 sparse STEM defect detection: data (EMSeek WSe2, 107 x 1024^2 HAADF, ~150 point defects each),
grouped split by image index, predefined random sampling masks, defect centres, matching metrics."""
import glob, os
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import maximum_filter

D = "work/data/1.25_sparse/hf/atomic_defects/WSe2"
RUNS = "work/runs/1.25"
IDS = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{D}/image/*.png"))
SPLIT = {"train": [i for i in IDS if i <= 75], "val": [i for i in IDS if 75 < i <= 90], "test": [i for i in IDS if i > 90]}
FRACS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
RADIUS = 3.0                                     # px: a match must lie within 3 px (box size is 7 px)


def load(i):
    im = np.array(Image.open(f"{D}/image/{i}.png")).astype(np.float32) / 255.0
    B = np.array([[float(x) for x in l.split()] for l in open(f"{D}/bbox/{i}.txt") if l.strip()])
    H, W = im.shape; pts = np.stack([B[:, 2] * H, B[:, 1] * W], 1) - 0.5        # (y, x) pixel centres
    return im, pts


def mask(shape, frac, seed):
    """Predefined random pixel mask: the same (image, fraction) always gives the same observed pixels."""
    if frac >= 1: return np.ones(shape, bool)
    return np.random.default_rng(seed).random(shape) < frac


def mask_seed(i, frac): return 1000 * i + int(round(frac * 1000))


def peaks(hm, thr, nms=5):
    m = (hm == maximum_filter(hm, nms)) & (hm > thr); y, x = np.nonzero(m)
    return np.stack([y, x], 1).astype(np.float32), hm[y, x]


def match(pred, gt, r=RADIUS):
    if len(pred) == 0 or len(gt) == 0: return 0, len(pred), len(gt), []
    d = np.linalg.norm(pred[:, None] - gt[None], axis=2); c = np.where(d <= r, d, 1e6)
    a, b = linear_sum_assignment(c); ok = c[a, b] <= r
    return int(ok.sum()), len(pred) - int(ok.sum()), len(gt) - int(ok.sum()), list(d[a[ok], b[ok]])
