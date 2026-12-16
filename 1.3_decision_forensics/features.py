"""Locate every candidate patch in the AFM image (exact crop of normalised Amplitude2, centred at (x, y)) and
compute interpretable per-candidate features from all six DART channels plus context (position, distance to
previously selected locations of the same trace, candidate index). Context features use only decisions made
before the current step."""
import numpy as np, json
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
import common as C

CH = ["height", "amp1", "amp2", "phase1", "phase2", "freq"]


def norm(a): return (a - a.min()) / (a.max() - a.min())


def locate(T):
    A = C.afm(); im = norm(A[2].T).astype(np.float32); W = sliding_window_view(im, (20, 20)).reshape(-1, 400)
    key = {W[i].tobytes(): i for i in range(len(W))}
    P = np.array([np.array(T[s]["patches"], np.float32) for s in range(100)])
    pos = np.zeros((100, 20, 2), int)
    for s in range(100):
        for c in range(20):
            i = key.get(P[s, c].reshape(-1).tobytes())
            if i is None:
                i = int(np.abs(W - P[s, c].reshape(1, -1)).sum(1).argmin())
            y0, x0 = divmod(i, 237); pos[s, c] = (x0 + 10, y0 + 10)
    return pos


def channel_feats(A, x, y):
    f = {}
    for k, n in enumerate(CH):
        im = norm(A[k].T); p = im[y - 10:y + 10, x - 10:x + 10]
        gy, gx = np.gradient(p); lap = ndimage.laplace(p)
        f[f"{n}_mean"] = p.mean(); f[f"{n}_std"] = p.std(); f[f"{n}_range"] = np.ptp(p)
        f[f"{n}_grad"] = np.hypot(gx, gy).mean(); f[f"{n}_lap"] = np.abs(lap).mean()
        h, _ = np.histogram(p, 16, (0, 1)); h = h[h > 0] / 400; f[f"{n}_entropy"] = -(h * np.log(h)).sum()
    return f


def build():
    T = C.traces(); A = C.afm(); names = list(T)
    pos = locate(T[names[0]])
    for k in names:   # check: selected position equals located centre of the selected candidate
        t = T[k]; ok = np.mean([tuple(pos[s, t[s]["selected_candidate"]]) == tuple(t[s]["position"]) for s in range(100)]); print(k, "position check", ok)
    cache = {}
    for s in range(100):
        for c in range(20):
            x, y = map(int, pos[s, c])
            if (x, y) not in cache: cache[(x, y)] = channel_feats(A, x, y)
    rows = []
    for k in names:
        t = T[k]; hist = []
        for s in range(100):
            for c in range(20):
                x, y = map(int, pos[s, c]); f = dict(cache[(x, y)])
                f.update(trace=k, step=s, cand=c, x=x, y=y, chosen=int(c == t[s]["selected_candidate"]),
                         r_centre=np.hypot(x - 128, y - 128), cand_index=c)
                if hist:
                    H = np.array(hist); d = np.hypot(H[:, 0] - x, H[:, 1] - y)
                    f.update(d_prev_min=d.min(), d_last=d[-1], n_visited_30=int((d < 30).sum()))
                else:
                    f.update(d_prev_min=np.nan, d_last=np.nan, n_visited_30=0)
                rows.append(f)
            hist.append(tuple(pos[s, t[s]["selected_candidate"]]))   # located centre (gpt trace 2 has inconsistent `position`)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_parquet("work/runs/1.3_features.parquet"); print(df.shape)
    np.save("work/runs/1.3_positions.npy", pos)


if __name__ == "__main__":
    build()
