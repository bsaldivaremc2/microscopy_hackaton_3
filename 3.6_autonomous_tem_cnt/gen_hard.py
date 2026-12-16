"""Hard examples from the agent's own pipeline on training samples: survey -> detector -> zoom at each detection;
label = a true tube within 4 nm of the zoom centre (presence) and its outer diameter. S1-S27 only (S28-S33 stay
for calibration)."""
import sys, numpy as np, torch, temtwin
from multiprocessing import get_context
from skimage.morphology import skeletonize
from scipy import ndimage
import common as C, gen as G


def work(args):
    s, seed, nsurv = args
    import agent as A; nets = A.Nets(); rng = np.random.default_rng(seed)
    sc, tr = temtwin.open(f"train-{s}", samples=[C.sample_text("train", s)], n=512, seed=seed)
    X, P, D = [], [], []
    for i in range(nsurv):
        gx, gy = rng.uniform(-30e-6, 30e-6, 2)
        C.goto(sc, gx, gy); sc.set({"mag": G.SURV["mag"], "obj.focus": G.SURV["foc"], "c2": G.SURV["c2"]}); f = sc.acquire(G.SURV["exp"]); dx = f.dx
        p = nets.detect(np.asarray(f.data, np.float32)); lab, n = ndimage.label(skeletonize(p > 0.5), np.ones((3, 3)))
        for c in range(1, n + 1):
            ys, xs = np.nonzero(lab == c)
            if len(ys) < 12: continue
            k = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2); tx, ty = gx + (xs[k] - 255.5) * dx, gy + (ys[k] - 255.5) * dx
            C.goto(sc, tx, ty); sc.set({"mag": G.ZOOM["mag"], "obj.focus": G.ZOOM["foc"], "c2": G.ZOOM["c2"]}); fz = sc.acquire(G.ZOOM["exp"])
            o = tr.obs(); c0 = np.array([o["obs.view_x"], o["obs.view_y"]]); tb = tr.tubes(*(c0 - 4e-9), *(c0 + 4e-9))
            def dist(t):
                a, b = np.array(t["a"][:2]), np.array(t["b"][:2]); v = b - a; w = np.clip((c0 - a) @ v / (v @ v), 0, 1); return np.linalg.norm(a + w * v - c0)
            tb = [t for t in tb if dist(t) < 4e-9]
            X.append(np.asarray(fz.data, np.float32)[128:384, 128:384].astype(np.float16)); P.append(int(bool(tb))); D.append(min(tb, key=dist)["outer"] * 1e9 if tb else np.nan)
    np.savez_compressed(f"{C.RUNS}/hard_{s}.npz", x=np.array(X).reshape(-1, 256, 256), p=np.array(P), d=np.array(D))
    return s, len(X), int(np.sum(P))


if __name__ == "__main__":
    ss = [f"S{i}" for i in range(1, 28)]
    with get_context("spawn").Pool(6) as pool:
        for r in pool.imap_unordered(work, [(s, 500 + i, int(sys.argv[1])) for i, s in enumerate(ss)]): print(r, flush=True)
