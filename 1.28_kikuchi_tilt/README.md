# 1.28 Kikuchi Line Identification for On-Axis Crystal Alignment — pole detection and tilt correction from one pattern

From a single FluCam Kikuchi pattern we locate the bright beam disc and the Kikuchi pole, the point where the bands converge. A calibrated affine map turns the pole's offset into the stage tilt and the α/β correction to the [110] zone axis, with an uncertainty. Leave-one-tilt-out against the known tilts:
- α error: mean 0.67° vs 2.97° for a no-image baseline; correlation 0.97.
- Overall tilt error: median 0.92° vs 3.08°.
- Zone axis located at α −2.30 ± 0.26°, β 2.67 ± 0.23°.

Patterns whose bands are hidden by the HAADF detector are flagged automatically.

**Video (under 2 min):** https://youtu.be/SjkivSHx0Yg · **Slides:** [PDF](../docs/1.28_kikuchi_tilt.pdf), [PPTX](../docs/1.28_kikuchi_tilt.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.28_kikuchi_tilt.pdf)

## Challenge

Purdue University. Take a Kikuchi pattern recorded at an unknown tilt; identify the bands and the pole; report how far and in which direction to tilt (α, β) to reach the zone axis, with uncertainty, evaluated against the known tilts.

## Data

Organisers' Zenodo record [10.5281/zenodo.25202751](https://doi.org/10.5281/zenodo.25202751), AlGaAs/GaAs. Not redistributed.
- FluCam CCD TIFs, 533×512; the bottom 21 rows are an info bar and are cropped.
- 18 known patterns at 14 distinct tilts. α and β are in the filename in units of 0.01°: `-308 +288` means α −3.08°, β +2.88°. Ranges: α −7.91 to +1.34°, β 1.83 to 3.29°.
- Some tilts are recorded with and without the HAADF detector.
- 2 unknown patterns. One known-tilt `.tif` is actually a JPEG and is skipped; a TIF at the same tilt exists.

## Approach

1. **Beam disc** (`pole.py`): threshold of the smoothed pattern gives the disc centre and radius (~30 px). This is the reference point on the camera.
2. **Bands and pole:** on log intensity with the slow background removed, the structure tensor gives every pixel's line direction and coherence.
   - The pole is the robust (Cauchy-weighted, iteratively reweighted) least-squares point closest to all these lines.
   - It uses coherent pixels within 3.2 disc radii, excluding the disc rim.
   - The fit residual in pixels is the confidence flag.
3. **Tilt model** (`fit.py`): `[dx, dy] = M ([α, β] − [α0, β0])`, where `(dx, dy)` is the pole offset from the disc centre.
   - The 2×2 `M` absorbs scale, camera rotation and tilt-axis skew; `(α0, β0)` is the zone-axis tilt.
   - For a new pattern: tilt = `(α0, β0) + M⁻¹[dx, dy]`; the correction to apply is `−M⁻¹[dx, dy]`.
4. **Validation:** leave-one-tilt-out (patterns at a repeated tilt are left out together).
   - Zone-axis uncertainty: bootstrap over tilt positions.
   - Uncertainty of a new estimate: the leave-one-out RMSE per axis.

## Results vs baseline

Leave-one-tilt-out on the 15 reliable known patterns. The baseline always predicts the mean tilt of the training patterns, i.e. it uses no image information.

| Metric | Ours | Baseline |
|---|---|---|
| α mean absolute error | **0.67°** (r = 0.97) | 2.97° |
| β mean absolute error | 0.36° (r = 0.80) | 0.44° |
| Tilt error, median / RMSE | **0.92° / 0.86°** | 3.08° / 3.46° |
| Correction in the right direction (axes with > 0.2° to go) | 83 % (25 of 30) | – |

- **Zone axis:** α −2.30 ± 0.26°, β 2.67 ± 0.23°. This agrees with the patterns that look on-axis (α −2.67 and −3.08).
- **Calibration:** the pole moves ~24 px per degree of α and ~58 px per degree of β, with the tilt axes rotated relative to the camera. `M` = [[2.83, 58.29], [24.46, 17.46]] px/°.
- **Confidence flag:** the 3 patterns taken with the HAADF detector blocking the bands outside the disc have residuals of 12.6–14.6 px, against 4.5–8.9 px for reliable patterns. They are flagged and excluded from fitting. Repeat patterns at one tilt give the same pole, e.g. (7.6, 55.6) vs (11.8, 56.9) px.
- **Unknown patterns** (`results/unknown.csv`):

| Pattern | Pole residual | Estimated tilt | Correction to the zone axis | Status |
|---|---|---|---|---|
| `FluCam CCD UNKNOW` | 7.9 px (reliable) | α ≈ 0.87°, β ≈ 4.37° | α −3.2 ± 0.7°, β −1.7 ± 0.4° | β is outside the calibrated range, so this is an extrapolation |
| `FluCam CCD UNKNOWN` | 13.9 px | – | – | Flagged: bands hidden by the HAADF detector; re-record without it |

- **Figures:**
  - [`results/montage_zoom.png`](results/montage_zoom.png): all patterns on a log scale.
  - [`results/poles.png`](results/poles.png): detected disc and pole.
  - [`results/tilt_eval.png`](results/tilt_eval.png): predicted vs known tilt, and corrections.

## Limitations

- **β is weakly determined.** It spans only 1.5° in this data, so its error is close to the trivial baseline. α, with a 9.3° range, is well resolved.
- **Small calibration set.** There are 14 tilt positions. The affine model is the simplest that fits; larger tilts would need the gnomonic (tan) projection.
- **HAADF-blocked patterns are flagged, not solved.** In patterns recorded with the HAADF detector, the bands inside the disc are too faint for this detector.
- **No closed-loop test.** The optional digital-twin test was not done.

## Reproduce

| File | Role |
|---|---|
| `common.py` | loads known and unknown patterns from `work/data/1.28_kikuchi/raw/Hackathon Files/` |
| `pole.py` | disc and pole detection |
| `detect.py` | runs the detection on all patterns → `results/poles.csv` |
| `fit.py` | tilt model, leave-one-tilt-out, bootstrap, unknowns; `--save-model` writes the calibration, `--model-dir` predicts from it without fitting |
| `figures.py` | evaluation figure |

```bash
# extract the Zenodo "Hackathon Files.zip" into work/data/1.28_kikuchi/raw/
python detect.py                 # disc + pole for every pattern -> results/poles.csv
python fit.py && python figures.py
python fit.py --save-model work/runs/1.28/models                       # also save the calibration
python fit.py --model-dir work/runs/1.28/models --tif new_pattern.tif  # inference only, no refit
```

Requirements: Python 3.10+, numpy, scipy, pandas, tifffile, matplotlib.

## Model weights

No trained network. The fitted state is the calibration, saved in `work/runs/1.28/models/`:

| File | Size | Content |
|---|---|---|
| `calibration.json` | 1.3 KB | `M` (2×2, px/°) and zone axis (α0, β0, °) at full precision, bootstrap SD, per-axis uncertainty (leave-one-tilt-out RMSE 0.74° / 0.44°), reliability threshold (residual ≤ 10 px), offset convention, the 15 patterns it was fitted on and their tilt range |

`python fit.py --model-dir work/runs/1.28/models` predicts the unknowns of `results/poles.csv` from it (or `--tif F ...` runs `pole.py` on new patterns first; `--out` writes a CSV). The loaded calibration reproduces `results/unknown.csv` exactly.

Download: [1.28.zip](https://drive.google.com/file/d/1T23H0xiql7AmDqgaEMLTons1VHvWVexA/view?usp=drive_link) (2 KB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the saved models. By hand: download the zip into this folder and run `unzip 1.28.zip`, or run `python download_weights.py`, which uses a local `1.28.zip` if one is present.
