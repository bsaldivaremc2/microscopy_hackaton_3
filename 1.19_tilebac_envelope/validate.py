"""Synthetic-break validation: erase an OM arc of known length in real images (replace the membrane
band, offsets -4..+1 from the OM contour, with background texture sampled 6 px further out along
the same normals), then check whether the detector finds a break there.
Reports detection rate vs erased length, length error, and false-positive breaks per mm of contour
on the untouched contour.
"""
import json
import numpy as np
import cv2
import data as T, envelope as E


def erase_arc(img, C, s0, L, band=(-4, 1), shift=7, s=1.0):
    band = (band[0] * s, band[1] * s); shift = shift * s
    out = img.astype(np.float32).copy(); n = len(C["xy"])
    idx = (s0 + np.arange(L)) % n
    for d in np.arange(band[0], band[1] + 0.01, 0.5):
        for t in np.linspace(-0.5 * s, 0.5 * s, int(3 * s)):
            p = C["xy"][idx] + d * C["n"][idx] + t * np.stack([-C["n"][idx, 1], C["n"][idx, 0]], 1)
            q = C["xy"][idx] + (d + shift + (band[1] - band[0])) * C["n"][idx]
            src = cv2.remap(img.astype(np.float32), q[:, 0:1].astype(np.float32).T, q[:, 1:2].astype(np.float32).T, cv2.INTER_LINEAR)[0]
            pi = np.round(p).astype(int)
            ok = (pi[:, 0] >= 0) & (pi[:, 0] < img.shape[1]) & (pi[:, 1] >= 0) & (pi[:, 1] < img.shape[0])
            out[pi[ok, 1], pi[ok, 0]] = src[ok]
    return out


def main(lengths=(10, 20, 30, 50, 80), reps=3, seed=0, res=1024, s=1.0, blur=1.0, membrane="om", tag=""):
    rng = np.random.default_rng(seed)
    det = {L: [] for L in lengths}; lerr = {L: [] for L in lengths}; fp_len, fp_n = 0, 0
    for p in T.images("test", res):
        img = T.read(p)
        for cell in E.pair_cells([(c, T.poly_mask(q, img.shape), 1.0) for c, q in T.labels(p)]):
            base = E.analyse_cell(img, cell, s=s, blur=blur)
            if base is None or membrane not in base or not base[membrane]["detectable"] or base["flags"]["touches_border"]:
                continue
            C = E.contour(cell[membrane]); n = len(C["xy"])
            existing = np.zeros(n, bool)
            for b in base[membrane]["breaks"]:
                existing[(b["start"] + np.arange(b["length"])) % n] = True
            fp_len += n; fp_n += len(base[membrane]["breaks"])
            for L0 in lengths:
                L = int(round(L0 * s))
                for _ in range(reps):
                    s0 = int(rng.integers(n)); arc = (s0 + np.arange(L)) % n
                    if existing[arc].any():
                        continue
                    band = (-4, 1) if membrane == "om" else (-2, 1)
                    r = E.analyse_cell(erase_arc(img, C, s0, L, band=band, shift=7 if membrane == "om" else 3, s=s), cell, s=s, blur=blur)
                    hit = None
                    for b in r[membrane]["breaks"]:
                        bi = (b["start"] + np.arange(b["length"])) % n
                        if len(np.intersect1d(bi, arc)) >= 0.5 * min(L, b["length"]):
                            hit = b
                    det[L0].append(hit is not None)
                    if hit is not None:
                        lerr[L0].append((hit["length"] - L) / s)
    res = {"setting": dict(res=res, s=s, blur=blur, membrane=membrane), "n_cells_used": None,
           "fp_breaks_per_1000px_at_1024scale": 1000 * fp_n / max(fp_len / s, 1), "contour_px": fp_len}
    for L in lengths:
        res[f"L{L}"] = dict(n=len(det[L]), detection=float(np.mean(det[L])) if det[L] else None,
                            length_bias=float(np.mean(lerr[L])) if lerr[L] else None,
                            length_mae=float(np.mean(np.abs(lerr[L]))) if lerr[L] else None)
    print(json.dumps(res))
    with open("results/validation.jsonl", "a") as f:
        f.write(json.dumps(dict(tag=tag, **res)) + "\n")


if __name__ == "__main__":
    import sys
    for cfg in [dict(res=1024, s=1, blur=1.0, membrane="om"), dict(res=2048, s=2, blur=2.0, membrane="om"),
                dict(res=1024, s=1, blur=1.0, membrane="im"), dict(res=2048, s=2, blur=2.0, membrane="im")]:
        main(**cfg)
