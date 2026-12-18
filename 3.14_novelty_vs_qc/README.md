# 3.14 Active Novelty Discovery vs. Quality Control — physics-feature outlier triage for an active-learning loop

An autonomous scan meets outliers. Some are new physics and some are measurement artifacts, and the loop must decide whether each is worth following up. We classify every incoming spectrum as normal, novelty or artifact, using 15 physics-motivated features computed relative to the spectra already measured on the same sample. The classifier is a LightGBM model trained only on other samples. Because the challenge provides no labels, we built a benchmark with known ground truth on the organisers' simulator data.
- **Single spectra:** novelty vs artifact AUC is 0.969–0.995 on held-out samples.
- **Active loop:** follow-ups chosen by the classifier waste 61–67 % fewer measurements than chasing every outlier on two of the three BEPS samples. Artifact-triggered follow-ups drop from 4–14 to 0–0.2, and as many novel regions are found.

**Video (under 2 min):** https://youtu.be/zmd42MrnDjU · **Slides:** [PDF](../docs/3.14_novelty_vs_qc.pdf), [PPTX](../docs/3.14_novelty_vs_qc.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/3.14_novelty_vs_qc.pdf)

## Challenge

Organiser: Yongtao Liu (ORNL). In an autonomous microscopy loop, classify each incoming outlier as physically meaningful novelty or as noise/artifact, in a form that fits into an active-learning loop. No labels and no official metric are given. We report:
- macro-F1 and AUCs for single-spectrum triage;
- wasted follow-up measurements, novel regions found and report precision for the loop.

## Data

- `mexpsimu` 0.1.1 (PyPI), the simulator of the challenge. Quick-start notebook: https://github.com/yongtaoliu/notebooks/blob/main/mexpsimu_quickstart.ipynb
- It plays back 4 recorded scanning-probe datasets:
  - three BEPS piezoresponse scans of PbTiO₃ (`PTO_BEPS_1d3um`, `PTO_BEPS_1d7um`, `PTO_BEPS_3um`; 65² or 100² pixels, 3 or 8 voltage cycles per spectrum);
  - one cAFM scan with a real localized defect (`artificial_defect_cAFM`).
- No data is redistributed. The data ship inside the `mexpsimu` package.

**Benchmark with known ground truth** (`bench.py`):

| Class | Generators | Properties |
|---|---|---|
| Physical novelty (5 blobs per map, radius 2–4 px) | `pinch` (antiferroelectric-like pinched loop), `leak` (leakage / electrochemical current at high bias), `step2` (second switching event), `imprint` (large voltage shift), `coercive` (much wider or narrower loop) | spatially coherent, repeatable, identical in every voltage cycle |
| Real novelty | cAFM defect, radius 3 px around its brightest point | real data, single voltage sweep |
| Artifacts | `spike`, `dropout`, `jump` (tip slip), `burst`, `pickup` (periodic interference), `clip` (saturation), `drift`, `contact` (gain loss) | transient: 4 % of measurements, redrawn on every measurement; plus 12 persistent bad pixels per map |
| Control: in-distribution variants | loops of the other PTO scan, amplitude change, polarisation reversal | not novel: such domains already exist in the sample |

- Every measurement gets re-measurement noise (half the cycle-to-cycle noise), so re-measuring is informative.
- **Negative finding.** Reversal, amplitude change and cross-sample loops occur naturally in a ferroelectric domain map. An unsupervised kNN gate passed them about as often as normal pixels (1–17 % vs 5 %). They therefore form the control class, and the classifier calls them normal in 54–75 % of cases.

## Approach

1. **Reference** (`features.py`). The reference is the set of spectra measured so far on the same sample; it needs no labels.
2. **15 features per spectrum:**
   - PCA reconstruction error, Mahalanobis distance and kNN distance to the reference;
   - **cycle-to-cycle consistency** (maximum, RMS, fraction of points > 4σ): physics repeats every voltage cycle, transient artifacts do not;
   - high-frequency energy, flat runs, flat extremes (clipping), CUSUM jump, cycle trend (drift), periodic-residual peak (pickup);
   - loop amplitude and correlation with the median loop.
3. **Classifier** (`passive.py`). A 3-class LightGBM (normal / novelty / artifact), trained only on the other samples (leave-one-sample-out).
4. **Calibrated novelty threshold.** τ is set by an inner leave-one-sample-out on the training samples, for 2 % false alarms on normal pixels. Calibration matters because novelty covers only about 1.5 % of the area.
5. **Active loop** (`active.py`).
   - A coarse grid is visited in random order (stride 6 px; 4 px for cAFM).
   - A measurement judged novel queues its 4 neighbours at 2 px ("chasing").
   - The budget is 1.5 × the number of grid points.
   - Policies compared:
     - `chase_all`: chase every unsupervised kNN outlier (the baseline);
     - `clf`: chase when the classifier says novelty;
     - `clf_conf`: `clf` plus re-measurement of artifact-like readings and spatial confirmation before reporting;
     - `gate_conf`: kNN gate plus re-measurement and spatial confirmation, with no classifier.

## Results vs baseline

### Single-spectrum triage

Source: `results/passive.json`. Leave-one-sample-out, 3 maps per sample.

| Test sample | Macro-F1 (3 classes) | Outlier vs normal AUC | **Novelty vs artifact AUC** | Novelty vs artifact AUC, 3 generator types never seen in training |
|---|---|---|---|---|
| BEPS 1d3um | 0.878 | 0.967 | **0.995** | 0.991 |
| BEPS 1d7um | 0.729 | 0.899 | **0.969** | 0.968 |
| BEPS 3um | 0.859 | 0.963 | **0.995** | 0.991 |

- **Baseline.** The unsupervised kNN gate alone reaches only 0.58–0.67 AUC for outlier vs normal.
- **Unseen generator types.** In the type-holdout run, `clip`, `pickup` and `coercive` were left out of training. Held-out recall was:
  - `clip`: 1.0;
  - `pickup`: 0.71–0.81;
  - `coercive`: 0.28–0.64.

  A new kind of novelty is more often called *normal* than *artifact*.

### Active loop

Source: `results/active.json`, `results/active.png`. 20 seeds; mean ± standard error.

| Sample | Policy | Wasted follow-ups | of which artifact-triggered | Blobs found | Report precision |
|---|---|---|---|---|---|
| BEPS 1d3um | chase every outlier (baseline) | 43.1 ± 6.0 | 4.2 | 0.75 ± 0.17 | 0.17 |
| | **classifier** | **14.1 ± 1.9** | **0.0** | 0.95 ± 0.24 | 0.40 |
| | classifier + confirm | 25.1 ± 2.7 | 4.2 | 0.85 ± 0.18 | **0.58** |
| BEPS 3um | chase every outlier (baseline) | 114.0 ± 10.7 | 13.7 | 1.40 ± 0.26 | 0.12 |
| | **classifier** | **44.5 ± 6.8** | **0.2** | 1.45 ± 0.21 | 0.34 |
| | classifier + confirm | 66.0 ± 8.5 | 11.9 | 1.00 ± 0.16 | 0.39 |
| BEPS 1d7um (hard) | chase every outlier (baseline) | 69.5 ± 5.7 | 7.9 | 0.60 ± 0.18 | 0.09 |
| | **classifier** | **24.4 ± 2.7** | **0.0** | 0.50 ± 0.13 | 0.11 |
| cAFM, real defect | chase every outlier (baseline) | 29.4 ± 2.7 | 2.8 | 1.00 | 0.46 |
| | **gate + confirm (no classifier)** | 34.2 ± 3.5 | 1.4 | 1.00 | **0.54** |
| | classifier (BEPS-trained) | 35.0 ± 2.3 | 2.4 | 1.00 | 0.38 |

![Active loop: wasted follow-ups and blobs found](results/active.png)

- **Classifier vs chasing every outlier (1d3um and 3um):**
  - 61–67 % fewer wasted measurements;
  - it almost never chases an artifact (0–0.2 vs 4–14 measurements);
  - 2–3× higher precision;
  - as many novel blobs found, within the error bars.
- **Confirmation by re-measurement:**
  - raises precision on 1d3um (0.58), but costs extra measurements;
  - on 3um it finds fewer blobs;
  - it pays off only when false reports are expensive.
- **Single-sweep data (cAFM):**
  - cycle features do not exist there, so the BEPS-trained classifier does not transfer;
  - the modality-agnostic rule (re-measure plus spatial confirmation) does best, with precision 0.54.
- **Remaining waste.** After calibration, most remaining waste comes from false alarms on normal pixels, not from artifacts.

Other figures:
- `results/look.png`: the four datasets.
- `results/generators.png`: the first generator set. Its novelty row (xsample, imprint, coercive, amp, reverse) mixes in what became the in-distribution control class, and it also shows the artifacts and the ground-truth maps.
- `results/generators_v2.png`: the final novelty generators (pinch, leak, step2, imprint, coercive) against normal loops.

**Recommendation for an active-learning loop:**
1. Triage each outlier with label-free physics checks: cycle repeatability, high-frequency / flat-run / jump / drift statistics, and distance to the spectra measured so far.
2. Set the novelty threshold for the expected base rate of novelty, not at p = 0.5.
3. Do not chase outliers classified as artifacts. Re-measure once only if missing a hidden novelty is costly. Without cycle structure, rely on re-measuring plus agreement with spatial neighbours.
4. Report a novelty only after a neighbouring point agrees: real physics is spatially coherent, bad pixels are isolated.

## Limitations

- **Injected ground truth.** Novelties and artifacts come from our generators, and real artifact statistics may differ. The type-holdout test and the real cAFM defect are only partial checks.
- **Small test.** There are only three BEPS samples for leave-one-sample-out. The 1d7um scan (8 cycles, two very different populations) is clearly harder.
- **No labels for the data's own anomalies.** Some "false alarms" may be real rare domains.

## Reproduce

| File | Role |
|---|---|
| `bench.py` | `Scope`: a `mexpsimu` scope with injected novelty/artifacts and hidden ground truth |
| `features.py` | reference built from the spectra measured so far, and the 15 features |
| `passive.py` | single-spectrum triage, leave-one-sample-out and type-holdout → `results/passive.json`, `results/passive_data.npz`; `--save DIR` / `--load DIR` store or reuse the fitted models |
| `active.py` | active loop with all policies, 20 seeds → `results/active.json` (reads `results/passive_data.npz`, else the copy from the weights zip) |
| `figures.py` | `results/active.png` |

The code uses no `work/` paths, because the data ship inside the `mexpsimu` package; only the optional saved models live under `work/runs/3.14/models/`.

```bash
pip install mexpsimu==0.1.1 lightgbm scikit-learn scipy numpy matplotlib
python passive.py
python active.py
python figures.py
```

## Model weights

The classifiers that produced the numbers above are stored as LightGBM text models (`booster.save_model`, no pickle) in `work/runs/3.14/models/` (~1.5 MB each, 11 MB in total):

| File | What it is |
|---|---|
| `loso_PTO_BEPS_1d3um.txt`, `loso_PTO_BEPS_1d7um.txt`, `loso_PTO_BEPS_3um.txt` | leave-one-sample-out classifier for that test sample, trained on the other two BEPS samples (single-spectrum table and active loop) |
| `typeholdout_PTO_BEPS_*.txt` (3) | same, trained without the `clip`, `pickup` and `coercive` generator types (type-holdout run) |
| `all_beps.txt` | trained on all three BEPS samples: used for the cAFM active loop, and the model to deploy on a new sample |
| `tau.json` | novelty threshold τ per test sample (2 % false alarms, inner leave-one-sample-out) |

Input: the 15 features of `features.py`, in the order of `features.NAMES`. Output: probabilities for classes 0 normal, 1 novelty, 2 artifact.

Save while fitting with `--save DIR`; run inference without fitting with `--load DIR`:

```bash
python passive.py --save work/runs/3.14/models    # refit (default) and store the models
python active.py  --save work/runs/3.14/models
python passive.py --load work/runs/3.14/models    # no fitting; features from results/ or the weights zip
python active.py  --load work/runs/3.14/models
```

Loaded models reproduce `results/passive.json` and `results/active.json` exactly.

Download: [3.14.zip](https://drive.google.com/file/d/14YIg8HBSIuH_ot1ncGDszRCoesr1NE4p/view?usp=drive_link) (12 MB; a `README.md` inside describes every file). It also holds the features of the reported run (`work/runs/3.14/data/passive_data.npz`), used when `results/` has no copy.

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the saved models and data. By hand: download the zip into this folder and run `unzip 3.14.zip`, or run `python download_weights.py`, which uses a local `3.14.zip` if one is present.
