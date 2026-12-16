"""Full-image pipeline on a real pair: displacement (px), strain (%), confidence (0..1), runtime,
and a DIC-style figure.  Confidence combines
  * local ZNCC between the reference and the loaded image warped back with the estimated field
    (31 px window): low where the pattern is lost, at cracks or with blur,
  * forward-backward consistency of the field (|d_fwd(x) + d_bwd(x + d_fwd(x))|).

    python pipeline.py --pair tif --method raft --weights RUN/raft.pt [--pixel_um 0.05]
"""
import argparse, json, time
import numpy as np
import cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import synth as S
from methods import RaftFlow, dis_flow, classical_dic, grid_to_dense, strain


def local_zncc(a, b, w=31):
    k = (w, w)
    ma, mb = cv2.blur(a, k), cv2.blur(b, k)
    va = cv2.blur(a * a, k) - ma ** 2; vb = cv2.blur(b * b, k) - mb ** 2; cab = cv2.blur(a * b, k) - ma * mb
    return cab / np.sqrt(np.maximum(va * vb, 1e-6))


def backwarp(I1, u, v):
    H, W = I1.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return cv2.remap(I1, xx + u, yy + v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def confidence(I0, I1, u, v, ub=None, vb=None):
    z = local_zncc(cv2.GaussianBlur(I0, (0, 0), 1.0), cv2.GaussianBlur(backwarp(I1, u, v), (0, 0), 1.0))
    c = np.clip((z - 0.5) / 0.45, 0, 1)
    if ub is not None:
        H, W = I0.shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ubw = cv2.remap(ub, xx + u, yy + v, cv2.INTER_LINEAR); vbw = cv2.remap(vb, xx + u, yy + v, cv2.INTER_LINEAR)
        fb = np.hypot(u + ubw, v + vbw)
        c = c * np.exp(-(fb / 0.5) ** 2)
    return c.astype(np.float32), z


def run(method, I0, I1, raft=None):
    t = time.time()
    if method == "raft":
        import torch
        u, v = raft(I0, I1); torch.cuda.synchronize()
    elif method in ("refine", "hybrid"):
        u, v = raft(I0, I1)
    elif method == "dis":
        u, v = dis_flow(I0, I1)
    else:
        ug, vg, gy, gx, _ = classical_dic(I0, I1, step=8, subset=31, search=25)
        u, v = grid_to_dense(ug, gy, gx, I0.shape), grid_to_dense(vg, gy, gx, I0.shape)
    return u, v, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="tif"); ap.add_argument("--method", default="raft")
    ap.add_argument("--weights", default=None); ap.add_argument("--pixel_um", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=6.0, help="strain smoothing (px)")
    ap.add_argument("--step", type=int, default=8, help="IC-GN grid step for the hybrid method")
    a = ap.parse_args()
    I0, I1 = S.load_pair(a.pair)
    if a.method == "refine":
        from refine import DisRefine
        raft = DisRefine(a.weights)
    elif a.method == "hybrid":
        from hybrid import Hybrid
        raft = Hybrid(a.weights, step=a.step)
    else:
        raft = RaftFlow(a.weights) if a.method == "raft" else None
    if raft is not None:
        raft(I0[:512, :512], I1[:512, :512])
    u, v, dt = run(a.method, I0, I1, raft)
    t = time.time()
    ub, vb = dis_flow(I1, I0)          # backward field for the forward-backward consistency term
    conf, z = confidence(I0, I1, u, v, ub, vb)
    exx, eyy, exy = strain(u, v, a.sigma)
    evm = np.sqrt(2 / 3 * (exx ** 2 + eyy ** 2 + 2 * exy ** 2))     # equivalent (von Mises-type) strain
    tc = time.time() - t
    res = dict(pair=a.pair, method=a.method, weights=a.weights, runtime_s=round(dt, 3), conf_runtime_s=round(tc, 3),
               timing=getattr(raft, "timing", None), fusion_weights=getattr(raft, "weights_mean", None),
               u_med=float(np.median(u)), v_med=float(np.median(v)),
               exx_mean_pct=float(100 * np.mean(exx[conf > 0.5])), eyy_mean_pct=float(100 * np.mean(eyy[conf > 0.5])),
               conf_mean=float(conf.mean()), zncc_med=float(np.median(z)))
    print(json.dumps(res))
    with open("results/pipeline.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    np.savez_compressed(f"results/field_{a.pair}_{a.method}.npz", u=u, v=v, exx=exx, eyy=eyy, exy=exy, conf=conf)
    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    items = [(u, "u (px)", "RdBu_r"), (v, "v (px)", "RdBu_r"), (conf, "confidence", "viridis"),
             (100 * exx, "εxx (%)", "RdBu_r"), (100 * eyy, "εyy (%)", "RdBu_r"), (100 * evm, "equivalent strain (%)", "magma")]
    for axi, (f, t_, cm) in zip(ax.ravel(), items):
        axi.imshow(I0, cmap="gray")
        lo, hi = np.percentile(f, [2, 98])
        if cm == "RdBu_r" and "strain" not in t_ and "ε" in t_:
            m = max(abs(lo), abs(hi)); lo, hi = -m, m
        im = axi.imshow(f, cmap=cm, alpha=0.65, vmin=lo, vmax=hi); axi.set_title(f"{t_}  [{a.method}]"); axi.axis("off")
        plt.colorbar(im, ax=axi, fraction=0.03)
    plt.tight_layout(); plt.savefig(f"results/fields_{a.pair}_{a.method}.png", dpi=45)


if __name__ == "__main__":
    main()
