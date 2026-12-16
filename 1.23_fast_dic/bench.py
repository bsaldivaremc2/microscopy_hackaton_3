"""Accuracy/speed benchmark on synthetic pairs with exact ground truth.
Pairs are rendered from the 'bmp' reference (held out from fine-tuning, which uses 'tif') unless --ref.
Metrics on the interior (16 px border excluded) and away from cracks:
  EPE mean / median (px), bias, strain RMSE (exx, eyy, exy) vs ground truth strain, runtime per 384^2 pair.
"""
import argparse, json, time
import numpy as np
import synth as S
from methods import classical_dic, grid_to_dense, dis_flow, RaftFlow, strain


def metrics(u, v, gu, gv, crack, b=16, mask=None):
    sl = (slice(b, -b), slice(b, -b))
    ok = ~cv2_dilate(crack)[sl] if mask is None else mask[sl]
    e = np.hypot(u[sl] - gu[sl], v[sl] - gv[sl])[ok]
    E = [x[sl][ok] for x in strain(u, v)]; G = [x[sl][ok] for x in strain(gu, gv)]
    srm = [float(np.sqrt(np.mean((a - g) ** 2))) for a, g in zip(E, G)]
    return dict(epe=float(e.mean()), epe_med=float(np.median(e)), epe95=float(np.percentile(e, 95)), strain_rmse=float(np.mean(srm)))


def cv2_dilate(m, k=9):
    import cv2
    return cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="bmp"); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--methods", default="dic,dis,raft")
    ap.add_argument("--raft_weights", default=None); ap.add_argument("--tag", default="")
    ap.add_argument("--refiner", default="work/runs/1.23/refiner/refiner.pt")
    ap.add_argument("--n_iter", type=int, default=2)
    ap.add_argument("--max_shift", type=float, default=8.0); ap.add_argument("--max_strain", type=float, default=0.03)
    ap.add_argument("--clean", action="store_true", help="no photometric changes / noise")
    ap.add_argument("--smooth", action="store_true", help="smooth fields only: affine + large-scale, no bands/cracks/small-scale")
    a = ap.parse_args()
    if a.clean:
        S.photometric = lambda rng, img: img.astype(np.float32)
    ref = S.load_ref(a.ref); rng = np.random.default_rng(1234)
    kw = dict(small_scale=0.0, p_band=0.0, p_crack=0.0, smooth_amp=0.5) if a.smooth else {}
    pairs = [S.make_pair(rng, ref, 384, max_shift=a.max_shift, max_strain=a.max_strain, **kw) for _ in range(a.n)]
    raft = RaftFlow(a.raft_weights) if "raft" in a.methods else None
    if raft is not None:
        raft(pairs[0][0], pairs[0][1])                      # warm-up
    ref_ = None
    if "refine" in a.methods:
        from refine import DisRefine
        ref_ = DisRefine(a.refiner, n_iter=a.n_iter); ref_(pairs[0][0], pairs[0][1])
    out = {}
    for name in a.methods.split(","):
        res, ts = [], []
        for I0, I1, gu, gv, cr in pairs:
            t = time.time()
            if name == "dic":
                ug, vg, gy, gx, _ = classical_dic(I0, I1, step=4, subset=31, search=int(a.max_shift * 1.8) + 4)
                u, v = grid_to_dense(ug, gy, gx, I0.shape), grid_to_dense(vg, gy, gx, I0.shape)
                b = int(gy[0, 0]) + 1
            elif name == "dis":
                u, v = dis_flow(I0, I1); b = 16
            elif name in ("dis+icgn", "refine+icgn"):
                from gpu_icgn import fast_dic
                import torch
                init = dis_flow(I0, I1) if name == "dis+icgn" else ref_(I0, I1)
                u, v, _ = fast_dic(I0, I1, init, step=4, subset=31); torch.cuda.synchronize(); b = 20
            elif name == "refine":
                u, v = ref_(I0, I1); b = 16
            elif name == "raft":
                import torch; u, v = raft(I0, I1); torch.cuda.synchronize(); b = 16
            ts.append(time.time() - t)
            res.append(metrics(u, v, gu, gv, cr, b=max(b, 16)))
        out[name] = {k: float(np.mean([r[k] for r in res])) for k in res[0]} | {"ms_per_384px": 1000 * float(np.median(ts))}
        print(name, json.dumps({k: round(x, 4) for k, x in out[name].items()}), flush=True)
    with open("results/bench.jsonl", "a") as f:
        f.write(json.dumps(dict(tag=a.tag, ref=a.ref, n=a.n, raft_weights=a.raft_weights, **out)) + "\n")


if __name__ == "__main__":
    main()
