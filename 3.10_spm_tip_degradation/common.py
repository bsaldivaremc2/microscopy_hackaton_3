"""3.10 SPM tip degradation: paths, cached public scans, label manifests."""
import json, os, sys
import numpy as np

E = "work/data/3.10_spm_tip/extracted"
CACHE = "work/data/3.10_spm_tip/cache"
sys.path.insert(0, f"{E}/code")


def labels(split):
    return {m["scan_id"]: m for m in json.load(open(f"{E}/data/release/{split}/manifest_{split}.json"))}


def gated(split):
    return json.load(open(f"{E}/data/gated/{split}/manifest.json"))


def load(scan_id):
    z = np.load(f"{CACHE}/{scan_id}.npz")
    return z["trace"], z["retrace"]


def cache_split(split):
    """stream each gated container with a dummy predictor and keep the rows (training-data cache only)."""
    from evaluation.row_container import open_rows
    os.makedirs(CACHE, exist_ok=True)
    for e in gated(split):
        out = f"{CACHE}/{e['scan_id']}.npz"
        if os.path.exists(out):
            continue
        T = np.zeros((e["n_lines"], e["n_columns"]), np.float32); R = np.zeros_like(T)
        with open_rows(f"{E}/data/gated/{split}/{e['file']}", e) as rows:
            for _ in range(e["n_lines"]):
                y, t, r = rows.next_line(); T[y] = t; R[y] = r
                rows.submit(y, (0.0, [1, 0, 0, 0, 0]))
        np.savez_compressed(out, trace=T, retrace=R)


if __name__ == "__main__":
    for s in ("train", "val"):
        cache_split(s)
    L = {**labels("train"), **labels("val")}
    import collections
    print(collections.Counter((m["split"], m["degradation_class"], m["pixel_size_nm"]) for m in L.values()))
    print(collections.Counter(m["sample_source"] for m in L.values()))
