"""Synthetic masks that imitate the six 1.27 mask kinds (True = missing).
Statistics were matched to the real challenge masks (see README)."""
import numpy as np
from scipy import ndimage as ndi
from skimage.draw import line as draw_line, ellipse

KINDS = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]


def scan_lines(rng, H=256, W=256, frac=0.5):
    m = np.zeros((H, W), bool)
    m[rng.choice(H, int(round(frac * H)), replace=False)] = True
    return m


def random_lines(rng, H=256, W=256):
    m = np.zeros((H, W), bool)
    m[rng.choice(H, rng.integers(5, 12), replace=False)] = True
    m[:, rng.choice(W, rng.integers(5, 11), replace=False)] = True
    for _ in range(rng.integers(8, 20)):                      # thin streaks in random directions
        r0, c0, r1, c1 = rng.integers(0, H, 4)
        rr, cc = draw_line(r0, c0, r1, c1)
        m[rr, cc] = True
    return m


def lakes(rng, H=256, W=256):
    m = np.zeros((H, W), bool)
    for _ in range(rng.integers(4, 9)):
        r, c = rng.integers(0, H), rng.integers(0, W)
        a = rng.uniform(3, 25); b = a * rng.uniform(0.3, 1.0)
        rr, cc = ellipse(r, c, a, b, shape=(H, W), rotation=rng.uniform(0, np.pi))
        m[rr, cc] = True
    # torn edges
    edge = ndi.binary_dilation(m, iterations=2) & ~m
    m |= edge & (rng.random((H, W)) < 0.5)
    return m


def blobs(rng, H=256, W=256):
    m = np.zeros((H, W), bool)
    for _ in range(rng.integers(30, 45)):
        r, c = rng.integers(0, H), rng.integers(0, W)
        rad = rng.uniform(1.2, 5.5)
        rr, cc = ellipse(r, c, rad, rad, shape=(H, W))
        m[rr, cc] = True
    return m


def dropped_pixels(rng, H=256, W=256, frac=0.3):
    return rng.random((H, W)) < frac


def cutoff(rng, H=256, W=256, n=77):
    m = np.zeros((H, W), bool)
    m[H - n:] = True
    return m


GEN = dict(scan_lines=scan_lines, random_lines=random_lines, lakes=lakes, blobs=blobs,
           dropped_pixels=dropped_pixels, cutoff=cutoff)


def make(kind, rng, H=256, W=256):
    return GEN[kind](rng, H, W)
