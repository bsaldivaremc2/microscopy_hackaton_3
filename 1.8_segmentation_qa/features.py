"""Ground-truth-free quality features for each candidate label map of an image (2D FIB-SEM set).
Three families:
  consensus   agreement with the other candidates (mean mIoU, leave-one-out majority deviation, lone-dissent pixels)
  shape       per-class area, connected components, tiny fragments, holes, boundary roughness (topology priors)
  image       does the candidate's class boundary sit on image edges? (mean gradient on boundary vs the others)
Also the true target (mIoU vs the proofread map; proofread = 1) for evaluation only.
python features.py -> RUNS/feat_fib.parquet ; per-pixel disagreement maps -> RUNS/maps/<id>.npz"""
import os, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import ndimage as ndi
import common as C

TINY = 64


def miou(a, b):
    v = []
    for c in C.CLASSES:
        x, y = a == c, b == c; u = (x | y).sum()
        if u: v.append((x & y).sum() / u)
    return float(np.mean(v)) if v else 1.0


def boundary(L):
    return (L != np.roll(L, 1, 0)) | (L != np.roll(L, 1, 1))


def one(args):
    i, r = args
    im, L = C.load(r); im = im.astype(np.float32); n = len(L)
    g = ndi.gaussian_gradient_magnitude(im, 1.5); g = g / (np.median(g) + 1e-6)
    bnd = [boundary(l) for l in L]; rows = []
    for k in range(n):
        others = [L[j] for j in range(n) if j != k]
        o = np.stack(others)
        cnt = np.stack([(o == c).sum(0) for c in (0,) + C.CLASSES])               # votes per class from the others
        votes_for_me = np.take_along_axis(cnt, np.searchsorted(np.array((0,) + C.CLASSES), L[k])[None], 0)[0]
        f = dict(image_id=r.image_id, batch=r.batch, slot=C.SLOTS[k], who=r["who_" + C.SLOTS[k]],
                 cons_miou=np.mean([miou(L[k], x) for x in others]),
                 lone=float((votes_for_me == 0).mean()),            # pixels where no other candidate agrees
                 minority=float((votes_for_me <= 1).mean()),         # at most one other agrees
                 edge_on_bnd=float(g[bnd[k]].mean()) if bnd[k].any() else 0.0)
        for c in C.CLASSES:
            m = L[k] == c; lab, nc = ndi.label(m); sizes = np.bincount(lab.ravel())[1:] if nc else np.array([])
            holes = ndi.binary_fill_holes(m) & ~m; _, nh = ndi.label(holes)
            area = m.mean(); bl = (m ^ np.roll(m, 1, 0)).sum() + (m ^ np.roll(m, 1, 1)).sum()
            f.update({f"area_{c}": area, f"ncomp_{c}": nc, f"tiny_{c}": int((sizes < TINY).sum()), f"tinyfrac_{c}": float(sizes[sizes < TINY].sum() / max(m.sum(), 1)),
                      f"holes_{c}": nh, f"rough_{c}": bl / (np.sqrt(m.sum()) + 1)})
        P = L[[r["who_" + s] for s in C.SLOTS].index("proofread")]
        f["target_miou"] = miou(L[k], P)
        rows.append(f)
    # per-pixel disagreement map among the candidates (fraction not agreeing with the plurality), stored at 1/4 res
    cnt = np.stack([(L == c).sum(0) for c in (0,) + C.CLASSES]); dis = 1 - cnt.max(0) / n
    os.makedirs(f"{C.RUNS}/maps", exist_ok=True); np.savez_compressed(f"{C.RUNS}/maps/{r.image_id}.npz", dis=dis[::4, ::4].astype(np.float16))
    return rows


def relative(F):
    """Features relative to the image's other candidates (difference to the image mean), so the ranker compares
    candidates of the same image."""
    num = [c for c in F.columns if c not in ("image_id", "batch", "slot", "who", "target_miou")]
    R = F[num] - F.groupby("image_id")[num].transform("mean"); R.columns = [c + "_rel" for c in num]
    return pd.concat([F, R], axis=1)


if __name__ == "__main__":
    d = C.table(); os.makedirs(C.RUNS, exist_ok=True)
    with Pool(8) as p: rows = [x for rr in p.map(one, list(d.iterrows())) for x in rr]
    F = relative(pd.DataFrame(rows)); F.to_parquet(f"{C.RUNS}/feat_fib.parquet"); print(F.shape)
