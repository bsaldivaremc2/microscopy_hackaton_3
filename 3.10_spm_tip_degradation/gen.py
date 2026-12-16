"""Pre-generate synthetic training scans with the organisers' digital twin (analytic surfaces, all 5 tip
classes, 1 and 5 nm/px, sampled confounders), mirroring the benchmark's class/pitch balance."""
import os, sys, numpy as np
from multiprocessing import Pool
import common as C
from simulator import surfaces, tips, twin

OUT = "work/data/3.10_spm_tip/synth"


def one(i):
    out = f"{OUT}/syn_{i:05d}.npz"
    if os.path.exists(out):
        return
    rng = np.random.default_rng(1_000_003 * i + 17)
    cls = tips.CLASSES[i % 5]; px = (1.0, 5.0)[(i // 5) % 2]
    kind = surfaces.SURFACE_KINDS[int(rng.integers(len(surfaces.SURFACE_KINDS)))]
    s = surfaces.generate_surface(kind, seed=int(rng.integers(2**62)), pixel_size_nm=px)
    sch, meta = tips.sample_tip_schedule(cls, seed=int(rng.integers(2**62)), pixel_size_nm=px)
    sc = twin.simulate_scan(s, sch, px, seed=int(rng.integers(2**62)), confounders=twin.sample_confounders(int(rng.integers(2**62))))
    R = np.asarray(tips.radius_per_line(sch), np.float32)
    # observability: first line where the ideal image differs from a clean-tip image by > 0.3 nm (as in the manifest)
    first_obs = -1
    if meta["onset_line"] >= 0:
        clean = twin.dilate_rows(s, tips.tip_schedule("clean", -1), px)
        D = np.abs(sc["ideal"] - clean - np.array([q.z_offset_nm for q in sch])[:, None]).max(1)
        idx = np.nonzero(D > 0.3)[0]; first_obs = int(idx[0]) if len(idx) else -1
    np.savez(out, trace=sc["height_trace"].astype(np.float16), retrace=sc["height_retrace"].astype(np.float16),
             cls=meta["degradation_class"], onset=meta["onset_line"], first_obs=first_obs, px=px, radius=R, kind=kind)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with Pool(16) as p:
        for k, _ in enumerate(p.imap_unordered(one, range(a, b), chunksize=2)):
            if k % 100 == 0:
                print(k, flush=True)
