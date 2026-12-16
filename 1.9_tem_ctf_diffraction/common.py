"""1.9 part A: dataset of simulated labelled CTF images, dose noise model, official case score, splits."""
import glob, math, os, sys
import numpy as np

SYN = "work/data/1.9_tem/ctf_synth"
REPO = "work/repos/TEM-view-hackathon-2026"
CH = f"{REPO}/challenges/03-analysis-ground-truth"
sys.path.insert(0, CH)
from score_analysis import case_score          # official per-case score
DOSES = (None, 1000, 200, 50)                   # None = noise-free


def files():
    return sorted(glob.glob(f"{SYN}/s_*.npz"))


def split():
    f = files(); return f[400:], f[:400]        # first 400 = validation (100 per dose)


def load(f):
    z = np.load(f); return z["image"], dict(defocus_nm=float(z["defocus_nm"]), astigmatism_nm=float(z["astigmatism_nm"]),
                                             astigmatism_deg=float(z["astigmatism_deg"]))


def noisy(im, dose, rng):
    if dose is None:
        return im.astype(np.float32)
    return rng.poisson(np.clip(im, 0, None) * dose).astype(np.float32)


def val_set(seed=2026):
    rng = np.random.default_rng(seed); out = []
    for k, f in enumerate(split()[1]):
        im, t = load(f); dose = DOSES[k % 4]
        out.append((noisy(im, dose, rng), t, "noise-free" if dose is None else str(dose)))
    return out


def score(pred, truth):
    p = {k: str(v) for k, v in pred.items()}; t = {k: str(v) for k, v in truth.items()}
    return case_score(p, t)
