"""1.20 quintuple-layer In2Se3: data (1000 simulated HAADF 256^2 images, 0.0992 A/px, exact column positions in
pixel-centre convention x_px/y_px, verified by centroids on clean images), split by image id (mod 10: 0-7 train,
8 validation, 9 test), matching (Hungarian, 0.5 A as in the brief), errors in pm, and distance metrics:
in-plane (nearest same-layer neighbour), out-of-plane (adjacent layers inside a quintuple layer, projected on the
layer normal) and van der Waals gap (L5 of one QL to L1 of the next, projected on the normal)."""
import csv
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

D = "work/data/1.20_ql/extracted/datasets_In2Se3/N1000_clean10_low0_high90"
RUNS = "work/runs/1.20"
PX = 0.099172
TOL = 0.5 / PX
MARGIN = 0.5 / PX                       # ignore columns within 0.5 A of the border (as the STO reference does)
TYPES = ["In", "Se_outer", "Se_center"]
META = list(csv.DictReader(open(f"{D}/meta.csv")))
_L = {}
for r in csv.DictReader(open(f"{D}/labels.csv")):
    _L.setdefault(int(r["image_id"]), []).append((float(r["x_px"]), float(r["y_px"]), r["site"], r["layer"]))
SPLIT = {"train": [i for i in range(1000) if i % 10 < 8], "val": [i for i in range(1000) if i % 10 == 8], "test": [i for i in range(1000) if i % 10 == 9]}


def image(i): return np.array(Image.open(f"{D}/{META[i]['file']}"), dtype=np.float32)
def labels(i): return _L[i]


def inside(x, y, size=256): return MARGIN <= x <= size - 1 - MARGIN and MARGIN <= y <= size - 1 - MARGIN


def match(P, G):
    """P, G: (n,2) arrays. Returns matched index pairs within TOL (Hungarian)."""
    if len(P) == 0 or len(G) == 0: return []
    d = np.hypot(P[:, None, 0] - G[None, :, 0], P[:, None, 1] - G[None, :, 1]); c = np.where(d <= TOL, d, 1e6)
    r, k = linear_sum_assignment(c); return [(a, b) for a, b in zip(r, k) if d[a, b] <= TOL]


def layer_normal(G, layers):
    """Unit normal to the atomic layers, from the direction joining same-layer neighbours (in-plane direction)."""
    v = []
    for L in set(layers):
        idx = [j for j, l in enumerate(layers) if l == L]
        if len(idx) < 2: continue
        Q = G[idx]; d = np.hypot(*(Q[:, None] - Q[None]).transpose(2, 0, 1)); np.fill_diagonal(d, 1e9); j = d.argmin(1)
        for a, b in enumerate(j):
            w = Q[b] - Q[a]; w = w / np.linalg.norm(w); v.append(w if w[0] >= 0 else -w)
    t = np.median(np.array(v), 0); t /= np.linalg.norm(t); return np.array([-t[1], t[0]])


def distance_pairs(G, layers):
    """Pairs (j, k, kind) on the ground-truth columns."""
    n = layer_normal(G, layers); h = G @ n; out = []
    Lnum = np.array([int(l[1:]) for l in layers])
    d = np.hypot(*(G[:, None] - G[None]).transpose(2, 0, 1)); np.fill_diagonal(d, 1e9)
    for j in range(len(G)):
        same = np.where(Lnum == Lnum[j])[0]; same = same[same != j]
        if len(same): k = same[np.argmin(d[j, same])]; out.append((j, k, "in_plane")) if j < k or j not in [x[1] for x in out] else None
        nxt = np.where(Lnum == Lnum[j] + 1)[0]
        if len(nxt):
            k = nxt[np.argmin(d[j, nxt])]
            if d[j, k] < 4.0 / PX: out.append((j, k, "out_of_plane"))
        if Lnum[j] == 5:
            l1 = np.where(Lnum == 1)[0]
            if len(l1):
                k = l1[np.argmin(d[j, l1])]
                if d[j, k] < 6.0 / PX: out.append((j, k, "vdw_gap"))
    return out, n


def dist(a, b, kind, n):
    v = b - a
    return float(np.linalg.norm(v)) if kind == "in_plane" else float(abs(v @ n))
