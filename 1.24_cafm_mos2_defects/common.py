"""1.24 data: Asylum Research .ibw cAFM scans of MoS2 (Box folder copied to D). Each scan: 256x256, 8 layers
(height/deflection/zsensor/current, trace+retrace); bias = SurfaceVoltage in the wave note."""
import glob, os, re, numpy as np
from igor2 import binarywave

D = "work/data/1.24_cafm"
RUNS = "work/runs/1.24"; os.makedirs(RUNS, exist_ok=True)
SAT = 19.5e-9   # amplifier limit is +-20 nA; treat |I| above this as saturated


def note_dict(note):
    out = {}
    for line in note.split("\r"):
        if ":" in line:
            k, v = line.split(":", 1); out[k.strip()] = v.strip()
    return out


def load_dataset(i):
    """-> dict of stacked arrays sorted by file number: height (trace), current trace/retrace (A), bias (V), file, time, size (m), offsets."""
    cache = f"{RUNS}/dataset{i}.npz"
    if os.path.exists(cache): return dict(np.load(cache))
    H, It, Ir, V, num, size, xo, yo, tm = [], [], [], [], [], [], [], [], []
    for f in sorted(glob.glob(f"{D}/Dataset_{i}/*.ibw")):
        w = binarywave.load(f)["wave"]; d = w["wData"]; n = note_dict(w["note"].decode("latin-1"))
        H.append(d[..., 0]); It.append(d[..., 6]); Ir.append(d[..., 7]); V.append(float(n["SurfaceVoltage"]))
        num.append(int(re.search(r"(\d+)\.ibw", f).group(1))); size.append(float(n["ScanSize"])); xo.append(float(n["XOffset"])); yo.append(float(n["YOffset"]))
        tm.append(n.get("Date", "") + " " + n.get("Time", ""))
    out = dict(height=np.array(H, np.float32), cur=np.array(It, np.float32), cur_re=np.array(Ir, np.float32), bias=np.array(V), fileno=np.array(num),
               size=np.array(size), xoff=np.array(xo), yoff=np.array(yo), time=np.array(tm))
    np.savez(cache, **out); return out


def flatten(h):
    """Plane + line-by-line median levelling of a topography image."""
    yy, xx = np.mgrid[:h.shape[0], :h.shape[1]]; A = np.c_[xx.ravel(), yy.ravel(), np.ones(h.size)]
    c = np.linalg.lstsq(A, h.ravel(), rcond=None)[0]; h = h - (A @ c).reshape(h.shape)
    return h - np.median(h, 1, keepdims=True)
