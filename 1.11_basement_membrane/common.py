"""1.11 data access: labelled images (NeXus, image + basal-lamina mask) and unlabelled TIFs, all under work/data."""
import glob, os, logging, numpy as np, h5py, tifffile
logging.getLogger("tifffile").setLevel(logging.ERROR)
D = "work/data/1.11_bm"
RUNS = "work/runs/1.11"; os.makedirs(RUNS, exist_ok=True)
RAW = os.environ.get("NXS_IMAGE", "0") != "1"   # default: raw TIF image + NeXus mask
SBF_NM = 7.0   # README; the NeXus axis of the SBF-SEM file is in different units


def labelled():
    """-> list of (name, image uint8, mask bool, pixel size nm)"""
    out = []
    for f in sorted(glob.glob(D + "/nxs/*.nxs")):
        with h5py.File(f, "r") as h:
            g = h["entry1/measurement/event1/image1/image_2d"]; im = g["real"][()]; px = float(np.diff(g["axis_i"][()]).mean())
            m = h["entry1/measurement/event2/image1/image_2d/real"][()] > 0
        name = os.path.basename(f).split("_Basa")[0]
        if RAW:   # the NeXus image has the annotation burned in (13-31 grey levels darker inside the mask): use the raw TIF pixels
            t = tifffile.imread(D + ("/SBFSEM/slice_0031.tif" if "Hackathon" in name else f"/TEM/{name}.TIF")); im = t[:2048] if t.shape[0] == 2099 else t
            assert im.shape == m.shape
        out.append((name, im, m, SBF_NM if "Hackathon" in name else px))
    return out
