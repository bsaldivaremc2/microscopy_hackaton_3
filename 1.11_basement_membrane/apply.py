"""Segment and measure every image (labelled and unlabelled) with the ensemble of the 3 CV fold models.
Pixel size from the TIF XResolution tag (TEM) or the README (SBF-SEM, 7 nm). Output: results/morphometry.csv,
overlays in results/overlays/, masks under work/runs (RUNS/masks/*.png at 7 nm/px)."""
import os, glob, json, csv, warnings, logging, numpy as np, torch, tifffile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from common import D, RUNS, SBF_NM
from train import net, prep, predict, VER, grid
from quant import analyse
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
KEYS = ["length_um", "segments", "thickness_med_nm", "thickness_iqr_nm", "thickness_cv", "n_interruptions", "gap_total_nm", "continuity", "frac_thickened", "frac_thinned", "tortuosity_med"]


def load(tag):
    m = net().cuda(); m.load_state_dict(torch.load(f"{RUNS}/unet_{tag}.pt", map_location="cuda", weights_only=True)); return m


def load_models():
    """TEM: ensemble of the 3 CV models trained on raw TIF pixels; SBF-SEM: the model that also saw the top half of the
    labelled SBF slice (fold 1; only this SBF fold was trained)."""
    return {"TEM": [load(f"f{f}raw") for f in range(3)], "SBF-SEM": [load("f1rawsbf")]}


def overlay(x, q, prob, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(16, 8)); ax[0].imshow(x, cmap="gray"); ax[0].set_title(title, fontsize=9)
    ax[1].imshow(x, cmap="gray"); ys, xs = np.nonzero(q["_skel"]); th = q["_thick"]
    sc = ax[1].scatter(xs, ys, c=th, s=.4, cmap="viridis", vmin=np.percentile(th, 2) if len(th) else 0, vmax=np.percentile(th, 98) if len(th) else 1)
    for a, b, d in q["_gaps"]: ax[1].plot([a[1], b[1]], [a[0], b[0]], "r-", lw=2)
    plt.colorbar(sc, ax=ax[1], fraction=.04, label="local thickness (nm)"); ax[1].set_title("centreline coloured by thickness; red = interruption", fontsize=9)
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=70); plt.close()


if __name__ == "__main__":
    px = json.load(open("results/pixel_sizes.json")); M = load_models(); os.makedirs("results/overlays", exist_ok=True); os.makedirs(f"{RUNS}/masks", exist_ok=True)
    files = sorted(glob.glob(D + "/TEM/*.TIF")) + [f for f in sorted(glob.glob(D + "/SBFSEM/*.tif")) if "Basa" not in f]
    rows = []
    for f in files:
        name = os.path.basename(f); nm = SBF_NM if "slice" in name else px[name]
        im = tifffile.imread(f); im = im[:2048] if "TEM" in f and im.shape[0] == 2099 else im     # TEM TIFs carry a 51-row info bar
        g = grid(nm); x, _ = prep(im, None, nm, g); prob = np.mean([predict(m, x) for m in M["SBF-SEM" if "slice" in name else "TEM"]], 0); q = analyse(prob > .5, g)
        Image.fromarray((prob * 255).astype(np.uint8)).save(f"{RUNS}/masks/{name[:-4]}_prob.png")
        rows.append({"image": name, "modality": "SBF-SEM" if "slice" in name else "TEM", "pixel_nm": nm, "grid_nm": g} | {k: q[k] for k in KEYS})
        overlay(x, q, prob, f"results/overlays/{name[:-4]}.png", f"{name}  ({nm} nm/px, shown at %.2f nm/px)" % g + "")
        print(name, nm, {k: round(q[k], 3) if isinstance(q[k], float) else q[k] for k in KEYS}, flush=True)
    with open("results/morphometry.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
