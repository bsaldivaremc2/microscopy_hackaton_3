"""Pack each SEM-FASTGym volume into one uint8 array (h-indexed lattice) for fast training.

    python -I cache.py      ->  D:/.../data/3.25_sem_fastgym/cache/vol_XX.npz  (vol[iz+h, ix+h, iy+h] = 388x388 image)
"""
import csv, os, sys
import numpy as np
import cv2

ROOT = "work/data/3.25_sem_fastgym"
DS = f"{ROOT}/sem_fastgym_v1"
CACHE = f"{ROOT}/cache"


def pack(vid):
    rows = list(csv.DictReader(open(f"{DS}/{vid}/dataset_labels.csv")))
    h = max(abs(int(r["iz"])) for r in rows)
    n = 2 * h + 1
    vol = np.zeros((n, n, n, 388, 388), np.uint8)
    for r in rows:
        img = cv2.imread(f"{DS}/{vid}/{r['filename']}", cv2.IMREAD_GRAYSCALE)
        vol[int(r["iz"]) + h, int(r["ix"]) + h, int(r["iy"]) + h] = img
    np.savez(f"{CACHE}/{vid}.npz", vol=vol)
    return vid, n, len(rows)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    vids = sorted(d for d in os.listdir(DS) if d.startswith("vol_"))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for vid, n, k in ex.map(pack, vids):
            print(vid, n, k, flush=True)
