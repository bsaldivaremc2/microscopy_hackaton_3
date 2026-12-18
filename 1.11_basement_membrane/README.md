# 1.11 AI-Powered Basement Membrane Segmentation and Quantification — U-Net segmentation and membrane morphometry for TEM and SBF-SEM

We segment the basal lamina in human lung electron micrographs and measure it. The model is a U-Net with an ImageNet ResNet34 encoder, trained at a common 7 nm/px grid without upsampling low-magnification images. The same morphometry code runs on predicted and annotated masks and reports local thickness, continuity, interruptions and irregularity. In 3-fold cross-validation over the 9 annotated TEM images (every number on images the model never saw), the U-Net reaches **Dice 0.559 and centreline F1 0.694**. A tuned Sato ridge-filter baseline reaches 0.038 / 0.027. Applied to all 46 TEM images, the median membrane thickness is 75 nm (IQR 68–87) and continuity is 0.995.

We also report two data-quality findings for the organisers.
- **Burned-in annotations.** The annotation is visible in the image arrays of the NeXus training files.
- **Variable pixel size.** The pixel size varies between images.

**Video (under 2 min):** https://youtu.be/G_wZRsL1PTc · **Slides:** [PDF](../docs/1.11_basement_membrane.pdf), [PPTX](../docs/1.11_basement_membrane.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.11_basement_membrane.pdf)

## Challenge

Organisers: Charité and Humboldt University of Berlin. Detect and segment basement membranes at pixel level in TEM and SBF-SEM images of human lung tissue. Then quantify their thickness and continuity, identify interruptions and irregularities, and look for new morphological patterns. No official metric is defined. We report Dice and centreline precision/recall/F1 (35 nm tolerance) on held-out annotated images, and compare the morphometry from predicted and annotated masks.

## Data

- NOMAD upload: https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ (readable without login).
- TEM: 46 images, 9 of them annotated.
- SBF-SEM: 7 slices, 1 of them annotated.
- Annotations are the `event2` masks in the NeXus (`.nxs`) files.
- No data is redistributed.

**Data finding 1: the NeXus training images leak the label.**
- Inside the annotated membrane, the `.nxs` image is 13–31 grey levels darker than the raw TIF of the same micrograph. Elsewhere the difference is about 1 grey level.
- The `.nxs` images therefore appear to have been rendered with the annotation overlay burned in.
- A U-Net trained and scored on the `.nxs` images looks excellent (Dice 0.871, centreline F1 0.948). The same model finds only a fraction of the membrane on the raw TIFs.
- All our results use **raw TIF pixels with the NeXus masks** (`common.py`).

**Data finding 2: the pixel size is not constant.**
- The dataset README gives 15.61 nm/px for TEM. The TIF XResolution tags give 2.55–25.73 nm/px across images: 3.38, 4.19, 5.51, 12.13, 15.61, 19.98 and 25.73 nm.
- The NeXus axes agree for the annotated images.
- All thicknesses use each image's own pixel size (`results/pixel_sizes.json`).

## Approach

- **Resampling** (`train.py`). Every image is resampled to 7 nm/px, but never upsampled. Low-magnification images are processed at their native pixel size, because upsampling blurs the thin membrane. On image 05 (15.61 nm/px), upsampling gave Dice 0.003; native size gave 0.80 (tested with the leaky model).
- **Contrast.** Each image is normalised by its 1–99 % percentiles.
- **Model.** U-Net (`segmentation_models_pytorch`, ImageNet ResNet34 encoder).
  - 384 px tiles, 70 % of them centred on the membrane.
  - Augmentation: flips and rotations, contrast changes, noise.
  - Loss: BCE + Dice; 3000 steps.
  - Inference: 8× test-time augmentation, overlapping tiles.
- **Validation** (`evaluate.py`). 3-fold cross-validation over the 9 annotated TEM images, with folds balanced by pixel size.
- **Baseline.** A Sato ridge filter for dark lines, with sigma and threshold tuned on the training images of each fold.
- **Morphometry** (`quant.py`). The same code runs on predicted and annotated masks:
  - centreline by skeletonisation, with small objects and spurs removed;
  - **local thickness** = 2 × the distance transform at the centreline, in nm;
  - length and number of segments;
  - **interruptions** = endpoint pairs of different segments, within 400 nm of each other and facing each other;
  - **continuity** = length / (length + gaps);
  - **irregularity** = fraction of the centreline locally thickened or thinned (beyond median ± 3 MAD), thickness CV, and tortuosity (path length / end-to-end distance).
- **Application** (`apply.py`). TEM images use the ensemble of the 3 fold models. SBF-SEM slices use a model that also saw the top half of the annotated SBF-SEM slice.

## Results vs baseline

Held-out images only, raw TIF pixels (`results/evalraw.json`):

| Method | Dice | Centreline F1 (35 nm) | Centreline precision | Centreline recall |
|---|---|---|---|---|
| **U-Net (ours)** | **0.559** | **0.694** | 0.802 | 0.658 |
| Sato ridge filter (tuned per fold) | 0.038 | 0.027 | 0.014 | 0.281 |
| *U-Net trained and scored on the leaky NeXus images (not valid; `results/eval.json`)* | *0.871* | *0.948* | *0.976* | *0.929* |

**Per image (Dice).**

| Image | 26 | 44 | 46 | 39 | 38 | 11 | 28 | 17 | 05 (15.6 nm/px) |
|---|---|---|---|---|---|---|---|---|---|
| Dice | 0.83 | 0.70 | 0.68 | 0.60 | 0.58 | 0.57 | 0.47 | 0.43 | 0.17 |

**Thickness vs the annotation**, paired along the annotated centreline (14 044 points):
- Mean absolute error is 28 nm; the prediction is 17 nm thinner on average; r = 0.33.
- Median thickness per image agrees within about 10 nm in 4 of 9 images (11, 26, 38, 39).
- On image 28 the annotation covers the whole fused or thickened band (144 nm), while the model follows only its dense core (72 nm).

**SBF-SEM.**
- A model trained on TEM alone finds nothing in SBF-SEM (Dice 0).
- Adding the top half of the one annotated slice to training gives Dice 0.23 / centreline F1 0.32 on its bottom half.

**Variants that did not help.**
- More context (10.5 nm/px grid, 4000 steps): centreline F1 0.70 vs 0.69, Dice 0.53 (`results/evalrawg10.5.json`).
- Low-resolution augmentation, tested on the leaky setup: worse (`results/evalv2.json`).

**Application to all images** (`results/morphometry.csv`, one row per image):

| | TEM (46 images) | SBF-SEM (7 slices) |
|---|---|---|
| Membrane found | all 46, 1016 µm in total | all 7, 423 µm |
| Median thickness (median of image medians; IQR) | 75 nm (68–87) | 56 nm |
| Thickness CV within an image (median) | 0.33 | 0.25 |
| Interruptions per 100 µm | 4.9 | 17.2 (weak segmentation; an upper bound) |
| Continuity (median) | 0.995 | 0.968 |
| Locally thickened fraction (median) | 2.7 % | 0 % |
| Tortuosity (median) | 1.08 | 1.07 |

- **Thickness depends on magnification only through the resolution floor.**
  - Images at 2.55–5.51 nm/px give 73–77 nm (38 images).
  - Images at 12–26 nm/px give 103–137 nm (7 images), where a 75 nm band is only 3–6 px wide.
  - Over all 46 TEM images, the rank correlation of thickness with pixel size is 0.17.
  - Compare thickness only between images taken at ≤ 5.5 nm/px.
- **Most irregular membranes** (thickness CV ≥ 0.48): images 24, 08, 16, 27, 14 and 22.
  - Image 24 (CV 0.60) has a stretch locally thickened to about 250 nm, next to normal 50–100 nm lamina.
  - These are the first candidates for expert review of irregularities.
- **False traces.** Some traces fall on cell membranes inside cells, which is consistent with the held-out centreline precision of 0.80.

**Figures.**
- `results/cv_examples.png`: held-out predictions vs annotations on images 26, 28 and 17.
- `results/labels.png`, `results/label_zoom.png`: annotations.
- `results/overlays/`: centreline coloured by local thickness, interruptions in red. The folder is trimmed to 5 examples; `apply.py` regenerates all 53. The irregular image 24 is in `results/overlays/Os80_IIb_24.png`.

## Limitations

- **Little annotation.** There are only 9 annotated TEM images at 5 magnifications, so each training fold has 6. The annotation style varies: sometimes the whole band, sometimes only the lamina densa.
- **Recall is the weak point (0.66).** Faint or short stretches are missed, which also inflates the interruption counts. Treat interruptions from predictions as upper bounds and check them on the overlays.
- **SBF-SEM** has a single annotated slice. A few more annotated slices would help more than any transfer from TEM.
- **Pixel-limited thickness.** Thickness is measured from a thresholded mask at pixel resolution. A sub-pixel estimate from the probability profile across the centreline would be less threshold-sensitive.

## Reproduce

`work/` is a local root that holds the downloaded NOMAD data and the checkpoints. Paths are relative, so run the scripts from this folder.

| Path expected by the code | Content |
|---|---|
| `work/data/1.11_bm/nxs/*.nxs` | annotated NeXus files (image + `event2` mask) |
| `work/data/1.11_bm/TEM/*.TIF` | raw TEM TIFs (the annotated images are read from here as well) |
| `work/data/1.11_bm/SBFSEM/slice_*.tif` | raw SBF-SEM slices |
| `work/runs/1.11/` | checkpoints `unet_<tag>.pt`, held-out predictions `pred_<tag>.npz`, probability maps `masks/` |

| File | Role |
|---|---|
| `common.py` | data access: raw TIF image + NeXus mask (`NXS_IMAGE=1` reads the leaky NeXus image instead) |
| `train.py` | U-Net training per CV fold; held-out predictions. Environment options: `SBF_HALF=1` (add the top half of the SBF-SEM slice), `GRID_NM`, `STEPS`, `LOWRES` |
| `evaluate.py` | Dice and centreline metrics, Sato baseline, paired thickness → `results/eval<tag>.json` |
| `quant.py` | morphometry of a mask |
| `apply.py` | segments and measures all images → `results/morphometry.csv`, `results/overlays/` |
| `figures.py` | `results/cv_examples.png` |
| `results/pixel_sizes.json` | per-image pixel size from the TIF XResolution tags (read by `apply.py`) |

```bash
python train.py 0 && python train.py 1 && python train.py 2   # -> unet_f{0,1,2}raw.pt, pred_f{0,1,2}raw.npz
python evaluate.py                                            # -> results/evalraw.json
SBF_HALF=1 python train.py 1                                  # -> unet_f1rawsbf.pt (SBF-SEM model)
python apply.py                                               # -> results/morphometry.csv, results/overlays/
python figures.py                                             # -> results/cv_examples.png
NXS_IMAGE=1 python train.py 0                                 # optional: leaky-input control (repeat for folds 1, 2; then evaluate.py)
```

Requirements: Python 3.10+, PyTorch with CUDA, `segmentation_models_pytorch`, `numpy`, `scipy`, `scikit-image`, `h5py`, `tifffile`, `Pillow`, `matplotlib`.

## Model weights

`apply.py` needs four checkpoints in `work/runs/1.11/`:

| Checkpoint | Size | Role |
|---|---|---|
| `unet_f0raw.pt` | 97.9 MB | TEM, CV fold 0 (ensemble member) |
| `unet_f1raw.pt` | 97.9 MB | TEM, CV fold 1 (ensemble member) |
| `unet_f2raw.pt` | 97.9 MB | TEM, CV fold 2 (ensemble member) |
| `unet_f1rawsbf.pt` | 97.9 MB | SBF-SEM (fold 1 + top half of the annotated SBF-SEM slice) |

Download: [1.11.zip](https://drive.google.com/file/d/1cURULaBwKje6c0NyK4Ck6lbePnZYQJJH/view?usp=drive_link) (392 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 1.11.zip`, or run `python download_weights.py`, which uses a local `1.11.zip` if one is present.
