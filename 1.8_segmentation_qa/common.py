"""1.8 segmentation QA: data access. 2D FIB-SEM set: 169 images x 4 candidate label maps (slots A-D),
key.csv says which slot is proofread / model_1..3. Cryo-ET set: 47 tomograms x up to 8 predictions, 5 GT."""
import os, numpy as np, pandas as pd, tifffile
D = "work/data/1.8_segqa"
FIB = f"{D}/fibsem"
RUNS = "work/runs/1.8"
SLOTS = "ABCD"
CLASSES = (1, 2, 3, 4)          # 0 = background


def table():
    d = pd.read_csv(f"{D}/data.csv"); k = pd.read_csv(f"{D}/key.csv").set_index("image_id")
    d["batch"] = d.image.str.extract(r"batch_(\d+)")[0].astype(int)
    for s in SLOTS: d["who_" + s] = d.image_id.map(k[s])
    return d


def load(row):
    im = tifffile.imread(f"{FIB}/{row.image}")
    labs = np.stack([tifffile.imread(f"{FIB}/{row['label_' + s]}") for s in SLOTS])
    return im, labs
