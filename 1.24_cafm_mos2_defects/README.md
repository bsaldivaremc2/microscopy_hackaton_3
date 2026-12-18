# 1.24 Defect-Induced Electronic States in MoS₂ Using Conductive Atomic Force Microscopy — drift-corrected defect tracking and I–V extraction

The workflow takes a bias series of conductive-AFM current maps on MoS₂. It finds the defects without being told where they are, fits a drift model shared by all defects, and so follows each defect through the whole −2…+2 V range, including biases where the defect is invisible. It then extracts defect and local-background I–V curves, a contrast SNR, dI/dV and per-bias flags.

On datasets 1 and 2 (the same two defects, opposite sweep directions):
- the same 2 defects are found in both sweeps;
- the drift model fits the detections with a median residual of **0.31 nm / 0.50 nm**;
- both defects conduct less than the surrounding MoS₂ at positive bias;
- at **−0.3…−0.7 V** both defects show a small excess current (+2 to +6 pA, SNR 4–14) while the background carries none, in both sweep directions. This is the bias window consistent with a defect-induced in-gap state.

**Video (under 2 min):** https://youtu.be/kgYFzlRIGhU · **Slides:** [PDF](../docs/1.24_cafm_mos2_defects.pdf), [PPTX](../docs/1.24_cafm_mos2_defects.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.24_cafm_mos2_defects.pdf)

## Challenge

Organiser: UC Merced. The input is cAFM current maps of MoS₂ from −2.0 to +2.0 V in 0.1 V steps, with two scans per bias. The task:
- correct the spatial drift;
- detect and track individual defects without prior knowledge of their positions or of the biases where they show contrast;
- extract I–V curves of each defect and its local background;
- flag biases where a defect cannot be distinguished or tracked.

Extensions: dI/dV and identifying possible in-gap states. The challenge defines no metric or baseline and provides no ground truth.

## Data

- Organisers' repository, with the link to the data folder: https://github.com/joshers1998/MicroscopyHackathonProblem2026_UCMerced
- Four datasets of 82 Asylum Research `.ibw` scans each (256 × 256 px, 8 channels). The bias is read from `SurfaceVoltage` in each wave note.
  - Datasets 1 and 2: 86 nm field, the same two defects; sweeps +2→−2 V and −2→+2 V. **Analysed.**
  - Datasets 3 and 4: 10 nm field, a single defect. Not analysed (see Limitations).
- No scan saturates: the maximum current is 11.8 nA, against the ±20 nA limit.
- No data is redistributed.

## Approach

1. **Cleaning** (`track.py`). Column medians are subtracted to remove vertical streaks. The map is then band-passed (Gaussian σ 3 px minus σ 18 px) and expressed in units of its own robust σ. The topography channels are featureless on this flat flake (contact-mode streaks only), so **registration uses the current channel**.
2. **Detection without prior knowledge.** Local extrema with |z| > 10 are found in every scan, of either sign, at least 12 px apart and away from the edges.
3. **Tracking.** Detections are linked greedily from scan to scan, within 25 px.
4. **Drift model.** A least-squares fit of position(defect d, scan s) = p_d + drift(t_s), where the drift is a cubic polynomial in acquisition time shared by all defects.
   - The model predicts each defect's position also at biases where it is invisible.
   - Its residuals measure the tracking accuracy.
5. **I–V** (`iv.py`).
   - Defect current: mean in a disk whose radius is the half-maximum of the radial contrast profile.
   - Background: median in a 14–24 px annulus, with other defects masked out.
   - Contrast SNR = (I_def − I_bg) / (σ_bg / √n_disk), per scan.
   - dI/dV: Savitzky–Golay derivative (window 7, order 2) of the per-bias mean.
6. **Flags per bias.**
   - *Indistinguishable*: |SNR| < 3 in both scans.
   - *Untracked*: no detection within 3 px of the model position, so the position comes from the drift model only.
   - *Saturated*: |I| ≥ 19.5 nA anywhere in the disk.

## Results vs baseline

There is no organiser baseline and no ground truth, so validation is internal:
- tracking residuals;
- agreement between the two scans at each bias;
- agreement between the two sweep directions.

| | Dataset 1 (+2 → −2 V) | Dataset 2 (−2 → +2 V) |
|---|---|---|
| Defects found | 2 (detected in 48 and 38 of 82 scans) | the same 2 (51 and 44 scans) |
| Defect radius (contrast half-maximum) | 2.7 nm and 3.4 nm | 2.7 nm and 3.4 nm |
| Drift over the series | 7.7 px (y) × 11.3 px (x) = 2.6 × 3.8 nm | 11.0 × 8.6 px |
| Tracking residual, median / 90th percentile | 0.31 nm / 0.75 nm | 0.50 nm / 1.45 nm |
| Indistinguishable biases | about −1.9…−0.6 V and −0.1…0 V | about −1.6…−0.7 V and −0.2…+0.2 V |

**Electronic behaviour** (`results/iv.png`, `results/iv_ds1.json`, `results/iv_ds2.json`):

- **Positive sample bias: conduction-band transport.**
  - Current rises above about +0.5 V in the +2→−2 V sweep and above about +1.0 V in the −2→+2 V sweep.
  - Both defects **conduct less** than the surrounding MoS₂: the deficit at +2 V is 0.9–1.9 nA, with SNR −47 to −102.
  - The ≈ 0.5 V onset shift between the two sweeps is the largest systematic effect in the data. It may be sweep-direction hysteresis or a change of tip state between the series.
- **−0.3…−0.7 V: possible in-gap state.**
  - The background carries no current here, yet both defects show a small excess current of **+2 to +6 pA (SNR 4–14)**.
  - The two scans at each bias agree within 0.1–1.7 pA.
  - The excess appears for both defects and in both sweep directions.
  - It peaks at −0.4 V in the +2→−2 V sweep and at −0.5 to −0.7 V in the reverse sweep.
- **−0.7…−1.8 V:** the defects are indistinguishable from the background in both sweeps.
- **Near −2 V:** the contrast becomes negative again (SNR about −10 to −20), possibly the onset of conduction at negative bias.

![I–V, contrast SNR and dI/dV of both defects in both sweeps](results/iv.png)

Other outputs:
- `results/iv_ds{1,2}.json`: per-scan positions, currents, SNR and flags for each defect.
- `results/defect_match.json`: correspondence of the defects between the two datasets.
- `results/look_ds1.png`, `results/look_ds3.png`: raw current maps.

## Limitations

- **Datasets 3 and 4 (10 nm field) are not analysed.**
  - The single defect covers most of the field and leaves no local background, and the detector locks onto edge artifacts.
  - A suggested route: register consecutive scans by cross-correlation, then compare a fixed disk with the field border.
- **The background reads −30 to −50 pA at negative bias**, most likely an amplifier offset. Defect currents are therefore reported relative to the local background, not as absolute values.
- **The drift model is interpolated across the invisible window.**
  - It is a cubic in time, fitted only on biases where the defects are visible.
  - Inside the long invisible window (−0.6…−1.8 V), positions are interpolated across about 8 minutes of acquisition.
  - The error there is bounded by the ~1 px residuals at the window's edges, but it was not measured inside the window.
- **No ground truth.** All validation is internal.

## Reproduce

`work/` is a local root that holds the downloaded data and intermediate files. Paths are relative, so run the scripts from this folder.

| Path expected by the code | Content |
|---|---|
| `work/data/1.24_cafm/Dataset_{1,2}/*.ibw` | downloaded scans |
| `work/runs/1.24/` | cache `dataset{i}.npz`, tracking output `track_ds{i}.npz` |

| File | Role |
|---|---|
| `common.py` | `.ibw` loading (bias, scan size, time from the wave note), cache |
| `track.py` | cleaning, detection, tracking, shared drift fit → `work/runs/1.24/track_ds{i}.npz` |
| `iv.py` | I–V, SNR, flags, dI/dV → `results/iv_ds{1,2}.json` |
| `figures.py` | `results/iv.png`, `results/defect_match.json` |

```bash
python track.py 1
python track.py 2
python iv.py
python figures.py
```

Requirements: Python 3.10+, `numpy`, `scipy`, `matplotlib`, `igor2`.

## Model weights

No trained weights are needed. The workflow has no learned model.
