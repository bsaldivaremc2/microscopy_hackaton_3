# 1.10 Sample, instrument or beam? — physics rule + physics features trained on the TEM-view twin

Each case is a short TEM image series with a change in it, and the task is to decide whether the change comes from the sample, the instrument or the electron beam. Beam damage is decided by an explainable rule derived from the twin's damage physics (specimen, kV, dose rate). Sample vs instrument is decided by a gradient-boosting classifier on physically meaningful features, trained only on series we simulated with the organisers' TEM-view twin. On the 30 labelled dev cases, which the classifier never sees, the official scorer gives **86.0 against 51.2 for the public baseline** (all cases 89.8, contested specimens 82.2).

**Video (under 2 min):** https://youtu.be/MXxSt4FKjow · **Slides:** [PDF](../docs/1.10_sample_instrument_beam.pdf), [PPTX](../docs/1.10_sample_instrument_beam.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.10_sample_instrument_beam.pdf)

## Challenge

- Kit `Advanced-EM/TEM-view-hackathon-2026`, challenge `05-sample-instrument-beam`.
- **Data:** 90 series of 5 frames each (112² px, in counts, 2 s apart), with logged stage positions (±0.02 nm). 30 dev cases are labelled and 60 test cases are not. The classes sample / instrument / beam are balanced.
- **Score:** 100 × macro-F1, averaged with the same score computed on the contested specimens only (graphene `gr` and apoferritin `bio`).
- **Published test scores:** always `sample` 15.5; most common origin per specimen about 34; `baseline.py` 50.2.

## Data

- The case series, dev labels and scorer come from the kit repository above.
- Training data: 4200 labelled series simulated with the organisers' TEM-view twin (`gen.py`).
- No data is redistributed.

## Approach

**1. Beam damage is a materials question.** In TEM-view, damage depends on specimen, kV and dose rate: radiolysis through a critical dose `Dc300 · β²`, and a knock-on threshold for graphene above 80 kV. We checked this by running the twin at the case dose rates:
- bio keeps a frame correlation of 0.99 over 10 s at 0.5 e/Å²/s, which falls to 0.94 at 3 e/Å²/s;
- mof decorrelates even at 0.4 e/Å²/s;
- gr at 2500 e/Å²/s decorrelates at 200 kV but not at 80 kV.

The rule (`common.beam_rule`) is explainable and does not look at the frames:

| Specimen | Called beam when |
|---|---|
| mof | always |
| gr | 200 kV |
| bio | dose rate ≥ 1.2 e/Å²/s (dev beam cases 1.50–2.71, non-beam ≤ 0.90) |
| au / si / sto | never |

**2. Sample vs instrument** for all other cases uses physics features (`features.py`):
- **Follow the log:**
  - measured image motion (sub-pixel phase correlation) minus the logged stage motion, both from frame 0 and frame to frame;
  - the same on low-pass images (σ = 3 px), where only edges, holes and boundaries remain, so a crystal cannot hide an unlogged drift by shifting a whole lattice vector.
- **Detector:**
  - outliers in the registered residual (robust z > 8);
  - column and row means of the residual;
  - pixels stuck at the same detector position in every frame;
  - static column gain;
  - a jump of the frame mean, measured in Poisson σ.
- **Content:** correlation of the registered frames to frame 0 relative to the Poisson ceiling, and a "one jump then flat" ratio.
- **Optics:** changes in the radial power spectrum and its two-fold anisotropy (astigmatism), and a Thon-ring scale factor between frames (a focus step rescales the ring radii).

**3. Training data from the twin** (`gen.py`, 4200 series):
- **Settings:** each series uses a real non-beam case's specimen, kV, dose rate and pixel size. Its logged stage track is resampled from a real case of the same specimen (scaled ×0.5–1.5).
- **Timing:** frames are 40 × 50 ms steps apart, so the twin's own thermal drift and dose are included.
- **Optics:** randomised (corrector on/off, defocus −120 to −5 nm), because the case optics are not published.
- **Labels:** half the series are sample. The other half are instrument, one of:
  - a focus step;
  - an astigmatism step;
  - unlogged drift (steady or a jump);
  - a detector defect (hot pixels, or a row/column with a different gain).
- **Noise:** Poisson noise at the case counts (×0.5–1.5) and the 0.02 nm log error are added when the features are built.

**4. Classifier:** scikit-learn HistGradientBoosting.
- Synthetic 5-fold CV accuracy by kind: sample 0.90, focus 0.89, astig 0.90, detector 0.87, drift 0.71.
- By specimen: au 0.96, bio 0.95, gr 0.83, si 0.83, sto 0.79.
- The final test model adds the 20 labelled non-beam dev cases (weight 20) and averages 5 seeds.
- A second model names the artifact kind for instrument calls (column `artifact_kind` in `results/predictions_detail.csv`).

**Finding:** the twin's thermal drift is real. In dev "sample" cases, the image does not follow the stage log exactly (about 1 px). The baseline uses a fixed 1.5 px drift threshold and a plain correlation drop, and this is what causes its false "instrument" calls on real specimens.

## Results vs baseline

30 labelled dev cases, official scorer:

| Method | All | Contested | **Final** |
|---|---|---|---|
| Public baseline `baseline.py` | 50.0 | 52.4 | **51.2** (published test score 50.2) |
| Our beam rule + "sample" for everything else | 55.6 | 55.6 | 55.6 |
| **Ours:** beam rule + GBM trained only on twin series (dev never seen) | 89.8 | 82.2 | **86.0** |
| Ours: twin + dev cases (weight 20), leave-one-out on dev | 89.8 | 82.2 | 86.0 |

- Beam: 30 / 30 dev cases correct.
- Non-beam: 17 / 20 correct. The three misses are two apoferritin instrument cases (case-055, case-079), both called sample, and one SrTiO₃ unlogged-drift case (case-021).
- Test predictions: 21 sample / 20 beam / 19 instrument, consistent with the stated class balance. Four test cases are flagged unsure (|p − 0.5| < 0.2).

Files in `results/`:
- `predictions.csv`: official columns `case, origin`, all 90 cases.
- `predictions_detail.csv`: p(instrument), artifact kind and the unsure flag.
- `train_eval.json`: synthetic CV and dev score.
- `dev_reference.json`: baseline and rule-only dev scores.
- Figures: [`results/twin_settings.png`](results/twin_settings.png), [`results/case_vs_twin.png`](results/case_vs_twin.png), [`results/bio_inspect.png`](results/bio_inspect.png).

## Limitations

- **Unlogged drift on periodic crystals** (sto, gr) is the hardest instrument class (CV 0.71). Most of the lattice information is ambiguous under translation; only edges, boundaries and holes resolve it.
- **Apoferritin focus/astigmatism steps:** both dev bio instrument cases are missed. Our simulated step range for bio may not match the organisers' (the bio defocus scale is µm). This is the main open issue for the contested score.
- **Optics domain gap:** we could not pin down the exact optics of the case images, so the optics are randomised in training.
- Scores on a simulator are not proof of performance on real data, as the organisers' README also notes.
- The dev set is small (30 cases).

## Reproduce

| File | Role |
|---|---|
| `common.py` | Paths, cases, dev labels, beam rule |
| `gen.py` | Labelled twin series (`gen.py <start> <n> <seed>`) |
| `features.py` | Physics features |
| `build.py` | Feature tables → `results/feat_synth.parquet`, `results/feat_cases.parquet` |
| `train.py` | Synthetic CV and dev evaluation (GBM trained on twin series only) → `results/train_eval.json`; `--save-models DIR` / `--model-dir DIR` |
| `predict.py` | Final model (twin + dev, 5 seeds) and artifact-kind model → `results/predictions.csv`, `results/predictions_detail.csv`; `--save-models DIR` / `--model-dir DIR` |
| `hgb_io.py` | Saves a fitted gradient-boosting model as plain arrays (`.npz`, no pickle) and predicts from them |

`work/` (not in the repo) holds the cloned organiser repositories and the simulations:

- `work/repos/TEM-view-hackathon-2026/`: the kit. Scripts use `kit/` (`temview_kit`) and `challenges/05-sample-instrument-beam/` (`data/cases.csv`, `data/dev_labels.csv`, case files, scorer).
- `work/repos/TEM-view/`: the TEM-view simulator (environment variable `TEMVIEW_ROOT`; runs headless through Node).
- `work/data/1.10_origin/synth/`: 4200 simulated series (npz).

Run order (inside this folder):

```bash
for k in 0 1 2 3 4 5; do python gen.py $((k*700)) 700 $((10+k)) & done; wait   # 4200 series
python build.py                      # feature tables
python train.py --save-models work/runs/1.10/models     # CV + dev score (flag optional: saves the model)
python predict.py --save-models work/runs/1.10/models   # final predictions
```

Requirements: Python 3, numpy, scipy, pandas, pyarrow, scikit-learn, joblib, Node for the headless TEM-view. No GPU is needed.

## Model weights

No neural network is involved. The fitted gradient-boosting models behind the reported numbers are saved in `work/runs/1.10/models/` by `train.py` and `predict.py` with `--save-models work/runs/1.10/models`. scikit-learn has no non-pickle format, so `hgb_io.py` stores each model's trees as plain arrays in an `.npz` (loaded with `allow_pickle=False`) and predicts from them directly.

| File | Size | Contents |
|---|---|---|
| `twin_only.npz` | 816 KB | Sample vs instrument, trained on the 4200 twin series only (`train.py`); gives the dev score 86.0 |
| `final_seed0.npz` … `final_seed4.npz` | 613 KB each | Final test models: twin series + 20 dev cases (weight 20), seeds 0–4, probabilities averaged (`predict.py`) |
| `kind.npz` | 2.3 MB | Artifact kind (focus, astig, drift, detector) for instrument calls (`predict.py`) |
| `features.json` | 1 KB | Feature column order (plus specimen one-hot), seeds, threshold 0.5 |
| `feat_cases.parquet` | 46 KB | Physics features of the 90 cases (copy of `results/feat_cases.parquet` from `build.py`), the only input inference needs |

Inference without refitting (uses `results/feat_cases.parquet` if present, otherwise the copy in the models folder):

```bash
python train.py --model-dir work/runs/1.10/models     # dev score of the twin-only model (no CV)
python predict.py --model-dir work/runs/1.10/models   # results/predictions.csv, results/predictions_detail.csv
```

The loaded models reproduce the dev score (89.8 / 82.2 / 86.0) and the test predictions of the fitted ones exactly.

Download: [1.10.zip](https://drive.google.com/file/d/1VzRATabcVcWGr5HqQ2qgaQ-4mX5C4bFK/view?usp=drive_link) (6.4 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the saved models. By hand: download the zip into this folder and run `unzip 1.10.zip`, or run `python download_weights.py`, which uses a local `1.10.zip` if one is present.
