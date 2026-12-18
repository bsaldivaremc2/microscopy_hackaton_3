# 1.19 TileBac: Automated Quantification of Bacterial Cell Envelope Integrity — noise-calibrated membrane continuity along segmented contours

Starting from the organisers' pretrained YOLO26 segmentation of bacterial envelopes in ultralow-dose cryo-EM tiles, we measure the membrane signal directly in the image along each cell contour. The signal is expressed as a signal-to-noise score (z), and from it we derive, per cell:
- outer-membrane (OM) and inner-membrane (IM) breaks, missing length and continuity;
- polar vs lateral position of breaks and IM–OM co-localisation;
- IM–OM separation, curvature and thickness heterogeneity;
- flags for low contrast, tile borders and failed segmentations.

There is no ground truth for breaks, so we validated the detector by erasing membrane arcs of known length in real images. **OM breaks of 30 px or more are detected in 77–100 % of cases, with about 1.9 false breaks per 1000 px of contour.** IM breaks are **not** reliably measurable at this dose; we show this and do not claim IM breaks. Measurements from YOLO26 masks agree with those from ground-truth masks: Pearson r is 0.998 for cell length and 0.90 for OM signal, and 0.59–0.65 for break metrics.

**Video (under 2 min):** https://youtu.be/qwz_kT-2tsw · **Slides:** [PDF](../docs/1.19_tilebac_envelope.pdf), [PPTX](../docs/1.19_tilebac_envelope.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.19_tilebac_envelope.pdf)

## Challenge

- Task: using the TileBac cryo-EM dataset and its pretrained segmentation models, automatically quantify:
  - membrane breaks, missing membrane length and membrane continuity;
  - the spatial distribution of breaks (polar/lateral, IM–OM co-localisation);
  - envelope morphology (separation, curvature, thickness heterogeneity).
- Real breaks must be distinguished from low contrast, segmentation errors and tiling artefacts. Optional: an active-learning workflow.
- There is no fixed metric. We report a quantitative assessment of accuracy and reliability: synthetic-erasure detection rate and false-positive rate, and agreement between measurements from predicted and ground-truth masks.

## Data

- TileBac, Hugging Face https://huggingface.co/LynnMass (MIT). Associated manuscript: https://doi.org/10.64898/2026.06.08.731030.
- Used:
  - Benchmark annotations: 1024p YOLO polygons (816 augmented train, 18 valid, 52 test tiles) and the 2048p test/valid split. Class 0 = region enclosed by the IM, class 1 = region enclosed by the OM.
  - The organisers' pretrained models `1024-YOLO26-ULDM` (main) and `1024-YOLOv11-ULDM` (second model for active learning).
- Not used: raw tiles (58 GB) and stitched montages (9.5 GB).
- Nothing is redistributed in this repository.

## Approach

- **Segmentation fix** (`data.py`): YOLO predicts the OM class as the envelope **ring** (OM minus IM, ~6 k px), while the ground truth is the filled region (~60 k px). We rebuild the filled OM as the ring plus the IM regions it touches, then fill holes.
- **Contours** (`envelope.py`): resampled at 1 px arc length and smoothed (σ 3 px). Each point gets an outward normal, a curvature and a major-axis coordinate; |t| > 0.7 is a pole.
- **Membrane bands from the image:** the mean cross-envelope profile over all test cells sets the bands, measured as distance from the OM contour (negative = inside):
  - OM: dark line at −2…0 px, against background at +3…+7.
  - Periplasm: lighter, at −5…−4.
  - IM: dark line at −9…−7.
  - Contrast is the band difference on a σ = 1 smoothed image, averaged over a 21 px arc window.
- **Noise-calibrated breaks:**
  - z = contrast ÷ its noise (robust std of point-to-point differences).
  - A membrane is *detectable* in a cell if its median z ≥ 4. Otherwise the cell is flagged low-contrast and no breaks are reported.
  - A break is a run of ≥ 10 px where z < 1 or contrast < 0.3 × the cell median. Gaps ≤ 8 px are merged, and segments within 12 px of the tile border are excluded.
- **Per-cell outputs** (`results/cells_pred.csv`):
  - Break count, missing length, continuity, polar/lateral position, and IM–OM co-localisation (break centres < 15 px apart).
  - IM–OM separation: median, 90th percentile, and coefficient of variation as a thickness-heterogeneity proxy.
  - Curvature: mean |κ|, 95th percentile, concave fraction. Also cell length and width.
  - Border and low-contrast flags.
- **Artefact handling:**
  - Breaks near tile borders are excluded, and low-contrast cells are flagged.
  - Non-cell-shaped OM predictions (solidity < 0.75: open rings from failed segmentation) are rejected and counted.
- **Validation by synthetic erasure** (`validate.py`): in real test images, an OM (or IM) arc of known length is replaced with background texture sampled further out along the same normals. We then measure the detection rate and the length error, plus the false-break rate on the untouched contour.
- **Active learning** (`active.py`): each predicted cell gets an informativeness score: 0.5 × (1 − IoU between the YOLO26 and YOLOv11 OM masks) + 0.3 × fraction of contour with ambiguous signal (1 ≤ z < 3) + 0.2 × touching the tile border.

## Results vs baseline

There is no baseline for break quantification in the challenge material. We report the detector's validated accuracy and the reliability of measurements taken on predicted masks, using ground-truth masks as the reference.

**Synthetic erasure** (test split; detection rate per erased length, px at 1024 scale):

| Setting | False breaks / 1000 px | 10 px | 20 px | 30 px | 50 px | 80 px |
|---|---|---|---|---|---|---|
| **OM, 1024p** | **1.9** | 0.18 | 0.43 | **0.77** | **0.94** | **1.00** |
| OM, 2048p (σ 2) | 2.4 | 0.13 | 0.49 | 0.81 | 0.92 | 0.98 |
| IM, 1024p | 8.3 | 0.17 | 0.42 | 0.33 | 0.62 | 1.00 (n = 4) |
| IM, 2048p | 8.3 | 0.21 | 0.33 | 0.38 | 0.28 | 0.55 |

- **OM breaks of 30 px or more are reliably detected** (77–100 %), with about 0.5 false breaks per typical cell (~270 px of contour).
- **Missing length is a lower bound**: it is about 6 px short at 30 px, 14 px short at 50 px and 27 px short at 80 px, because the arc-window averaging shrinks the detected run.
- **IM breaks are not reliably measurable at this dose.** IM–periplasm contrast is ~4 grey levels, against ~20 for the OM. The IM is detectable in only 14 of 57 cells at 1024p.
- **2048p does not help.** The data is dose-limited: signal per unit area is set by the electron dose, not by the pixel count.

**Segmentation → measurement reliability.** 24 test cells matched between YOLO26 predictions and ground truth (mean OM IoU 0.97):

| Quantity | GT-mask mean | Predicted-mask mean | MAE | Pearson r |
|---|---|---|---|---|
| Cell length (px) | 271.9 | 270.4 | 4.0 | 0.998 |
| OM membrane signal z | 10.1 | 10.7 | 1.4 | 0.90 |
| IM–OM separation (px) | 5.6 | 4.9 | 0.87 | 0.82 |
| Mean curvature | 0.012 | 0.016 | 0.004 | 0.70 |
| OM continuity | 0.985 | 0.992 | 0.012 | 0.65 |
| OM break count | 0.50 | 0.46 | 0.38 | 0.62 |
| OM missing length (px) | 13.0 | 7.9 | 11.0 | 0.59 |

**Test split, YOLO26 masks.** Reliable cells only: not touching the border, OM detectable.
- **Breaks:** 1.0 OM breaks per cell; 3.3 % of OM length missing; 75 % of cells have at least one OM break of ≥ 10 px. With GT masks: 1.9 breaks per cell, 6.5 % missing.
- **Polar vs lateral:** OM break density is 1.06 per 1000 px at the poles vs 1.20 laterally, so there is no polar enrichment in this small test set.
- **IM–OM separation:** median 6.6 px, with a coefficient of variation along the contour of 0.10. Local blebs, where the OM separates, are visible in the overlays.
- **Tiling artefacts:** 38 predicted OM masks were not cell-shaped (open rings), and 26 of them (68 %) touch the tile border. The ring prediction fails when the tile cuts a cell.
- **IM:** the IM is never detectable in the predicted cells (median z < 4), so no IM breaks or co-localisation are claimed.
- **Active learning:** median model disagreement is 0.04. The top-ranked cells are border cells where only one model found the cell, which are exactly the tiling-artefact cases worth annotating (`results/active_learning_ranking.csv`).

Figures:
- [results/examples.png](results/examples.png): GT vs YOLO26.
- [results/zoom_cell.png](results/zoom_cell.png): one cell and its radial profiles.
- [results/overlays.png](results/overlays.png): membrane z along the contour, with OM breaks in red.

Tables:
- `results/cells_pred.csv`, `results/cells_gt.csv`: per-cell measurements.
- `results/summary.json`: population statistics.
- `results/validation.json(l)`: erasure validation.

## Limitations

- **IM breaks** cannot be measured reliably at ultralow dose with this signal model. IM values are low-confidence only.
- **Missing length is underestimated** (lower bound), and breaks shorter than ~20 px are mostly missed.
- **Small test set:** 52 tiles, 24 matched cells. The polar/lateral comparison is not conclusive.
- **Tile-border segmentation failures** dominate the rejected cells. Running on stitched montages, or merging tiles before segmentation, would fix this and give whole-cell statistics.
- **No physical units:** the 1024p tiles have no pixel size, so results are in pixels. Convert with the dataset's scale-bar images or the acquisition metadata.
- **Hand-tuned thresholds:** the z thresholds are set by hand. A learned continuity model trained on the erasure simulations could do better, especially for the IM.

## Reproduce

Run all commands from this folder. `work/` holds the downloaded dataset and the organisers' pretrained models:

| Path | Content | Used by |
|---|---|---|
| `work/data/1.19_tilebac/benchmark/annotated/1024p-YOLO/BCET Montage 2048-Tile.v8i.yolov11/` | 1024p tiles + YOLO polygon labels (`test/`, `valid/`, `train/`) | `data.py` |
| `work/data/1.19_tilebac/benchmark/annotated/2048p-YOLO/BCET Montage 2048-Tile.v10i.yolov11/` | 2048p tiles + labels | `validate.py` (2048p runs) |
| `work/weights/1.19/1024-YOLO26-ULDM/1024-YOLO26-ULDM.pt` | organisers' YOLO26 model | `run_tilebac.py`, `active.py` |
| `work/weights/1.19/1024-YOLOv11-ULDM/1024-YOLOv11-ULDM.pt` | organisers' YOLOv11 model | `active.py` |

| File | Role |
|---|---|
| `data.py` | images, YOLO polygons → masks, YOLO prediction with the ring → filled-OM fix |
| `envelope.py` | contours, membrane z profiles, breaks, separation, curvature, flags |
| `validate.py` | synthetic-erasure validation (OM/IM, 1024p/2048p) |
| `run_tilebac.py` | per-cell tables (GT and predicted masks), reliability, population statistics, overlays |
| `active.py` | active-learning ranking and tiling-artefact check |

```bash
python validate.py        # erasure validation -> results/validation.json(l)
python run_tilebac.py     # per-cell tables, reliability, summary, overlays.png
python active.py          # active-learning ranking
```

Requirements: Python 3.10+, `ultralytics` (YOLO26 support), numpy, opencv-python, pandas, matplotlib. YOLO inference takes ~0.1 s per tile. `data.py` sets a default `YOLO_CONFIG_DIR`; set this environment variable to override it.

## Model weights

We trained no weights. The method uses the organisers' pretrained models from https://huggingface.co/LynnMass: `1024-YOLO26-ULDM.pt` (6.6 MB) and `1024-YOLOv11-ULDM.pt` (6.1 MB). Place them under `work/weights/1.19/` as listed above.
