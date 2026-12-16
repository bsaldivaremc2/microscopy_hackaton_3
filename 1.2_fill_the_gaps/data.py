"""Data loading for challenge 1.27 (masked images) and 1.2 (clean SICM images)."""
import glob, json, os
import numpy as np

ROOT = "work"
D127 = f"{ROOT}/data/1.27_trust_the_fill"
D12 = f"{ROOT}/data/1.2_fill_the_gaps/Images/Images"
SCORING_DIR = (f"{ROOT}/repos/2026_ML_for_Microscopy/1. Data Analysis & Reconstruction/"
               "1.27_Trust the Fill - Uncertainty-Aware Inpainting of AFM, PFM, KPFM and STEM Images")
DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
MASK_KINDS = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]


def load_127(ds):
    """-> dict id -> {masked, mask, kind, frac}"""
    z = np.load(f"{D127}/{ds}.npz")
    man = json.load(open(f"{D127}/{ds}_manifest.json"))
    out = {}
    for m in man:
        sid = m["id"]
        out[sid] = dict(masked=z[f"{sid}__masked"], mask=z[f"{sid}__mask"],
                        kind=m["mask_kind"], frac=m["missing_fraction"])
    return out


def load_12_clean():
    """Clean SICM images from 1.2 (uint16 tiff/png) as float32 arrays, duplicates removed."""
    import tifffile
    from PIL import Image
    files = sorted(glob.glob(f"{D12}/*.tif*")) + sorted(glob.glob(f"{D12}/*.png"))
    seen, imgs = set(), []
    for f in files:
        a = tifffile.imread(f) if f.lower().endswith((".tif", ".tiff")) else np.array(Image.open(f))
        if a.ndim == 3:
            a = a[..., 0]
        a = a.astype(np.float32)
        h = hash(a[::7, ::7].tobytes())
        if h in seen or a.std() == 0:
            continue
        seen.add(h)
        imgs.append(a)
    return imgs


SICM_TEST_SESSIONS = ("2020-06-16", "2022-")   # held out for challenge 1.2 (prefix match)


def load_12_frames():
    """SICM frames with session/frame metadata, duplicates removed.
    -> list of dict(file, session, frame, img). Numbered files without date get session 'numbered'."""
    import re
    import tifffile
    from PIL import Image
    files = sorted(glob.glob(f"{D12}/*.tif*")) + sorted(glob.glob(f"{D12}/*.png"))
    seen, out = set(), []
    for f in files:
        name = os.path.basename(f)
        a = tifffile.imread(f) if name.lower().endswith((".tif", ".tiff")) else np.array(Image.open(f))
        if a.ndim == 3:
            a = a[..., 0]
        a = a.astype(np.float32)
        h = hash(a[::7, ::7].tobytes())
        if h in seen or a.std() == 0:
            continue
        seen.add(h)
        m = re.match(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})__0*(\d+)", name)
        if m:
            out.append(dict(file=name, session=m.group(1), time=m.group(2), frame=int(m.group(3)), img=a))
        else:
            n = re.match(r"0*(\d+)", name)
            out.append(dict(file=name, session="numbered", time="", frame=int(n.group(1)) if n else -1, img=a))
    out.sort(key=lambda d: (d["session"], d["time"], d["frame"]))
    return out


def is_sicm_test(frame):
    return frame["session"].startswith(SICM_TEST_SESSIONS)
