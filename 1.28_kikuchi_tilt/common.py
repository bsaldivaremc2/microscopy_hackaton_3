"""1.28 Kikuchi patterns: known FluCam CCD TIFs (alpha, beta in the filename, units of 0.01 deg presumably) and unknowns."""
import glob, os, re, numpy as np, tifffile
D = "work/data/1.28_kikuchi/raw/Hackathon Files"


def known():
    out = []
    for f in sorted(glob.glob(f"{D}/TIF Files Known/FluCam*.tif")):
        with open(f, "rb") as fh:
            if fh.read(4) not in (b"II*\x00", b"MM\x00*"): continue        # one ".tif" is really a JPEG
        m = re.search(r"CCD\s*([+-]?\d+)\s*([+-]?\d+)", os.path.basename(f))
        a, b = int(m.group(1)), int(m.group(2))
        out.append(dict(file=f, name=os.path.basename(f)[:-4], alpha=a / 100, beta=b / 100, haadf="no haadf" not in f.lower()))
    return out


def unknown():
    return [dict(file=f, name=os.path.basename(f)[:-4]) for f in sorted(glob.glob(f"{D}/Unknown/FluCam*.tif"))]


def load(f):
    a = tifffile.imread(f).astype(np.float32)
    return a[:512] if a.shape[0] > 512 else a                                # 533 rows: bottom info bar?
