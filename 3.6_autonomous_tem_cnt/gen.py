"""Training data from the 33 training samples only.
survey: 512^2 frames at 1e4x (2 nm/px, 1 um field), defocus -5 um, 0.5 s; label = rasterised centre lines of the
        true tube segments (3 px wide) and the outer diameter on those pixels.
zoom:   256^2 frames at 1.2e5x (0.17 nm/px, 43 nm field), defocus -300 nm, 1 s, centred on a random point of a random
        tube plus a perpendicular offset ~N(0, 4 nm) (the survey localisation error); label = outer diameter of the
        true tube nearest the centre, and of whether it lies in a bundle."""
import sys, numpy as np, common as C, temtwin
from multiprocessing import Pool
from skimage.draw import line as dline
from scipy import ndimage

SURV = dict(mag=1e4, foc=-5e-6, exp=0.5, c2=21.7); ZOOM = dict(mag=1.2e5, foc=-3e-7, exp=1.0, c2=21.2)


def raster(tb, c, h, dx, n):
    m = np.zeros((n, n), np.float32); dmap = np.zeros((n, n), np.float32)
    for t in tb:
        a = (np.array(t["a"][:2]) - c + h) / dx; b = (np.array(t["b"][:2]) - c + h) / dx
        L = int(max(2, np.hypot(*(b - a)))); xs = np.linspace(a[0], b[0], L); ys = np.linspace(a[1], b[1], L)
        k = (xs >= 0) & (xs < n) & (ys >= 0) & (ys < n); m[ys[k].astype(int), xs[k].astype(int)] = 1; dmap[ys[k].astype(int), xs[k].astype(int)] = np.maximum(dmap[ys[k].astype(int), xs[k].astype(int)], t["outer"] * 1e9)
    return ndimage.maximum_filter(m, 3), ndimage.maximum_filter(dmap, 3)


def view(tr): o = tr.obs(); return np.array([o["obs.view_x"], o["obs.view_y"]])


def work(args):
    s, seed, n_surv, n_zoom = args; rng = np.random.default_rng(seed)
    sc, tr = temtwin.open(f"train-{s}", samples=[C.sample_text("train", s)], n=512, seed=seed)
    S, Z = [], []
    # survey frames: half random positions, half centred near a tube (so positives exist in sparse samples)
    allt = tr.tubes(-40e-6, -40e-6, 40e-6, 40e-6)
    for i in range(n_surv):
        if i % 2 and allt: t = allt[rng.integers(len(allt))]; p = np.array(t["a"][:2]) + rng.uniform(-4e-7, 4e-7, 2)
        else: p = rng.uniform(-30e-6, 30e-6, 2)
        C.goto(sc, *p); sc.set({"mag": SURV["mag"], "obj.focus": SURV["foc"], "c2": SURV["c2"]}); f = sc.acquire(SURV["exp"])
        c = view(tr); h = f.dx * 512 / 2; tb = tr.tubes(*(c - h), *(c + h)); m, dm = raster(tb, c, h, f.dx, 512)
        S.append((np.asarray(f.data, np.float32), m, dm))
    sc2, tr2 = temtwin.open(f"train-{s}", samples=[C.sample_text("train", s)], n=256, seed=seed + 1)
    tb = [t for t in tr2.tubes(-40e-6, -40e-6, 40e-6, 40e-6) if t["length"] > 60e-9]
    for i in range(n_zoom if tb else 0):
        t = tb[rng.integers(len(tb))]; a, b = np.array(t["a"][:2]), np.array(t["b"][:2]); u = rng.uniform(0.1, 0.9)
        d = (b - a) / np.linalg.norm(b - a); nrm = np.array([-d[1], d[0]]); p = a + u * (b - a) + nrm * rng.normal(0, 4e-9)
        C.goto(sc2, *p); sc2.set({"mag": ZOOM["mag"], "obj.focus": ZOOM["foc"], "c2": ZOOM["c2"]}); f = sc2.acquire(ZOOM["exp"])
        c = view(tr2); h = f.dx * 256 / 2; near = tr2.tubes(*(c - 3e-9), *(c + 3e-9))
        if not near: near = tr2.tubes(*(c - 10e-9), *(c + 10e-9))
        if not near: continue
        # nearest by point-segment distance
        def dist(t):
            a, b = np.array(t["a"][:2]), np.array(t["b"][:2]); v = b - a; w = np.clip((c - a) @ v / (v @ v), 0, 1); return np.linalg.norm(a + w * v - c)
        tt = min(near, key=dist)
        Z.append((np.asarray(f.data, np.float32), tt["outer"] * 1e9, int(bool(tt.get("bundle", 0))), dist(tt) * 1e9))
    np.savez_compressed(f"{C.RUNS}/gen_{s}.npz", sx=np.array([x for x, _, _ in S]).astype(np.float16), sm=np.array([m for _, m, _ in S]).astype(np.uint8), sd=np.array([d for _, _, d in S]).astype(np.float16),
                        zx=np.array([z[0] for z in Z]).reshape(-1, 256, 256).astype(np.float16), zd=np.array([z[1] for z in Z]), zb=np.array([z[2] for z in Z]), zo=np.array([z[3] for z in Z]))
    return s, len(S), len(Z)


if __name__ == "__main__":
    ss = C.samples("train"); ns, nz = int(sys.argv[1]), int(sys.argv[2])
    with Pool(8) as p:
        for r in p.imap_unordered(work, [(s, 100 + i, ns, nz) for i, s in enumerate(ss)]): print(r, flush=True)
