"""Labelled diffraction patterns from the twin (diff mode) for validating part B: 3 specimens x 5 camera lengths x
6 fresh specimens/positions, saved noise-free; doses are applied later (pattern scaled to mean = dose, Poisson)."""
import os, sys
import numpy as np
D = "work/repos"
os.environ.setdefault("TEMVIEW_ROOT", f"{D}/TEM-view"); sys.path.insert(0, f"{D}/TEM-view-hackathon-2026/kit")
OUT = "work/data/1.9_tem/diff_synth"
import temview_kit as tk
K, N, SEED = (int(x) for x in sys.argv[1:4]) if len(sys.argv) > 3 else (0, 6, 5)
OUT = OUT if K == 0 else OUT + "_train"
tem = tk.connect(); os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(SEED); i = K
for sp in ("au", "si", "sto"):
    for L in (600, 800, 1000, 1500, 2000):
        for r in range(N):
            tem.set(mode="diff", specimen=sp, kV=200, camera_length_mm=L)
            try: tem.fresh_specimen()
            except Exception: pass
            tem.move(float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3)))
            a = tem.acquire(); P = a.arrays["pattern"].astype(np.float64)
            np.savez(f"{OUT}/d_{i:04d}.npz", pattern=(P / P.mean()).astype(np.float32), specimen=sp, L=L,
                     k_per_px_invA=a.meta["calibration"]["k_per_px_invA"]); i += 1
print(i)
