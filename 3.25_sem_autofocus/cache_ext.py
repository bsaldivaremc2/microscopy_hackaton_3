"""Extended volumes: recorded lattice plus the simulator's synthetic open-world margin (Gaussian
MTF beam model, as rendered by SEMSimulator when a controller steps outside the recorded cube),
centre-cropped to 256x256 to fit in RAM.

    python cache_ext.py [--margin 2]   ->  cache/vol_XX_ext.npz  (vol[iz+H, ix+H, iy+H], H = h + margin)
"""
import argparse, os
import numpy as np
from sem_fastgym import SEMSimulator
from cache import DS, CACHE

C0, C = 66, 256          # centre crop 66:322


def build(vid, margin):
    sim = SEMSimulator(DS, volume_id=vid)
    synth = sim._get_synth(vid)
    h = max(synth.images.half)
    H = h + margin; n = 2 * H + 1
    vol = np.zeros((n, n, n, C, C), np.uint8)
    for iz in range(-H, H + 1):
        for ix in range(-H, H + 1):
            for iy in range(-H, H + 1):
                img, _ = synth.frame((iz, ix, iy))
                vol[iz + H, ix + H, iy + H] = img[C0:C0 + C, C0:C0 + C]
    np.savez(f"{CACHE}/{vid}_ext.npz", vol=vol, h=h)
    return vid, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--margin", type=int, default=2); a = ap.parse_args()
    vids = sorted(d for d in os.listdir(DS) if d.startswith("vol_"))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(6) as ex:
        for vid, n in ex.map(build, vids, [a.margin] * len(vids)):
            print(vid, n, flush=True)
