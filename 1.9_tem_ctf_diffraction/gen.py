"""Labelled CTF training/validation images from the organisers' TEM-view twin at the case settings
(Au on carbon, 200 kV, uncorrected Cs 1.2 mm, 224 px at 0.893 A = 20 nm FOV, defocus -150..-20 nm,
two-fold astigmatism A1 0-40 nm at a random axis). Images are noise-free (mean ~1); doses are applied later as
Poisson(counts * image), which reproduces the case statistics."""
import os, sys, time
import numpy as np

D = "work/repos"
os.environ.setdefault("TEMVIEW_ROOT", f"{D}/TEM-view"); sys.path.insert(0, f"{D}/TEM-view-hackathon-2026/kit")
OUT = "work/data/1.9_tem/ctf_synth"


def run(start, n, seed):
    import temview_kit as tk
    tem = tk.connect(); rng = np.random.default_rng(seed); os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for i in range(start, start + n):
        f = f"{OUT}/s_{i:05d}.npz"
        if os.path.exists(f):
            continue
        df = float(rng.uniform(-150, -20)); A = float(rng.uniform(0, 40)); ang = float(rng.uniform(0, 180))
        tem.set(mode="tem", specimen="au", kV=200, defocus_nm=df, fov_nm=20, corrector=False)
        tem.aberrations(A1=(A, ang))
        try:
            tem.fresh_specimen()
        except Exception:
            pass
        tem.move(float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2))) if hasattr(tem, "move") else None
        im = tem.acquire().image.astype(np.float32)
        np.savez(f, image=im, defocus_nm=df, astigmatism_nm=A, astigmatism_deg=ang)
        if (i - start) % 100 == 0:
            print(i, f"{(time.time()-t0)/(i-start+1):.2f}s/img", flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
