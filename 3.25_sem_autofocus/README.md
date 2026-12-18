# 3.25 Fast and Robust Autofocus–Autostigmation Adjustment on SEM — learned "probe star and jump" controller

We build a closed-loop autofocus and autostigmation (AFAS) controller for SEM-FASTGym. The controller first acquires a 6-image "star" of probes (±2 lattice steps on each of focus, stigmator X and stigmator Y). From these 7 images it computes sharpness and astigmatism features, and gradient-boosted classifiers predict where the optimum is. The controller jumps there in one move, then certifies the result with a short local search on a robust sharpness measure (structure-tensor λmin). We ran the official harness with 5-fold cross-validation on unseen specimens. The controller reaches **0.943 exact success in 19.7 steps on average, against 0.900 in 33.0 steps for the strongest classical baseline (greedy hill climbing on the same sharpness measure)**: +4.3 points of success with 40 % fewer steps. The gain grows under tight step budgets.

**Video (under 2 min):** https://youtu.be/Y29uNcf0DEc · **Slides:** [PDF](../docs/3.25_sem_autofocus.pdf), [PPTX](../docs/3.25_sem_autofocus.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/3.25_sem_autofocus.pdf)

## Challenge

- Build closed-loop AFAS controllers that converge to the optimal focus and stigmation in as few steps as possible, across diverse specimens and magnifications. They are benchmarked on SEM-FASTGym, an offline simulator built from exhaustively sampled focus/stigmation volumes of 40 regions across 10 specimens (Hitachi SU7000).
- The official metric (`sem_fastgym.evaluate_controller`) is **exact success**: stop exactly at the expert optimum (0,0,0). It is computed with 5-fold CV over volumes (unseen specimens), a maximum of 50 steps, and the open world (margin 2). Mean steps and the outcome breakdown are also reported.

## Data

- SEM-FASTGym v1.0 dataset: Zenodo, https://doi.org/10.5281/zenodo.25042491 (CC BY 4.0, 2.7 GB). It contains 40 volumes of 7³, 9³ or 11³ micrographs (388×388) on a (focus, stig X, stig Y) lattice centred on the expert optimum.
- Simulator, harness and folds: https://github.com/zzy-kevin/SEM-FASTGym (MIT), installed as the `sem_fastgym` package. Its `configs/folds_cv5.json` defines the folds.
- In the simulator, every `step`/`move_to`/`acquire` costs **one step regardless of distance**, so a model that predicts where the optimum is can jump there directly.
- Nothing is redistributed in this repository.

## Approach

- **Objective:** we evaluated sharpness measures on all 40 volumes. Steerable-filter λmin at σ = 2 (from `sem_fastgym.features`) has its global maximum exactly at the expert optimum in **39/40 volumes**, against 34/40 for Tenengrad. The task then becomes finding the global maximum of a noisy, nearly unimodal 3-D function in as few evaluations as possible.
- **Controller** (`learned.py` policy, `official.py` on the live harness):
  1. **Star:** acquire ±2 steps on each axis around the start (6 steps). ±2 is the largest probe that can never leave the open-world margin from a recorded start.
  2. **Features** from these 7 images, at no extra step cost. For 5 sharpness measures (λmin σ 1/2/4, Tenengrad, normalised variance), we compute the log-ratio of each probe to the centre and the centre minus the star median. Optionally, 10 directional astigmatism features of the centre: structure-tensor anisotropy at 2 scales, and FFT mid-band energy in 4 orientation sectors (`aux_tables.py`).
  3. **Jump:** one scikit-learn `HistGradientBoostingClassifier` per axis predicts the optimum offset (−5..5); the controller acquires it (1 step).
  4. **Refine:** a ±1 star around the best point seen, and a second model predicts a jump. Then unit-step steepest ascent on λmin σ2 certifies the local maximum. One "escape" jump is tried, and the controller always finishes on the best point seen.
  5. **Budget-aware stop:** when one step is left, move to the best point seen and stop instead of being truncated.
- **Training:**
  - The classifiers are trained per CV fold on the training volumes only (seconds on CPU).
  - Training uses feature tables precomputed at every point of each volume's open-world cube (`feature_tables.py`, `aux_tables.py`), rendered exactly as the simulator does.
  - `offline.py` replicates the harness step accounting, so a policy can be scored on every start of every held-out volume in about a second.
- **Negative finding:** an image-based CNN (ImageNet ResNet34 on pairs of micrographs at a known offset, predicting the optimum offset) did not generalise to unseen specimens. It reached 0.054 exact success with pure jumps (fold 0), with validation per-axis accuracy ~0.2. The blur per lattice step varies ~10× between volumes, and 32 training volumes are too few. Hand-crafted, normalised sharpness features generalise; raw images do not. Code is kept in `train_pair.py` / `controller.py`.

## Results vs baseline

**Official harness** (`evaluate_controller`, 5-fold CV on unseen volumes, 100 random starts per held-out volume, 800 episodes per fold, cap 50 steps). The learned controller uses the 5 sharpness measures with 1 escape jump. Each cell is exact success / mean steps.

| Fold | Baseline: greedy hill climb, λmin σ2 (steps 2→1) | **Learned star-jump controller** |
|---|---|---|
| 0 | 0.953 / 32.6 | 0.996 / 19.8 |
| 1 | 0.908 / 32.8 | 0.939 / 19.7 |
| 2 | 0.825 / 32.9 | 0.859 / 19.4 |
| 3 | 0.956 / 33.7 | 0.990 / 20.7 |
| 4 | 0.859 / 32.7 | 0.931 / 19.0 |
| **Mean** | **0.900 / 33.0** | **0.943 / 19.7** |

The learned controller had almost no truncations (0.25 % of episodes, fold 1 only) and no left-area failures.

Other baselines, official harness, fold 0:

| Method | Exact success | Mean steps |
|---|---|---|
| Stop at start | 0.001 | 1.0 |
| Greedy hill climb, Tenengrad (steps 2→1) | 0.369 | 30.2 |
| Coordinate line search, λmin (steps 2→1) | 0.906 | 22.4 |
| Pair CNN, pure jumps (negative result) | 0.054 | 5.5 |

**Offline replica** (5-fold CV, every start of every held-out volume, about 25 k episodes): ablation and tight step budgets. Each cell is success / mean steps.

| Policy | Success / mean steps |
|---|---|
| Hill climb λmin (2→1) | 0.871 / 33.5 |
| Learned star, λmin σ2 only | 0.892 / 21.9 |
| + 5 sharpness measures | 0.913 / 20.1 |
| + escape jump | 0.921 / 20.1 |
| **+ directional astigmatism features** | **0.932 / 19.4** |

| Step cap | Learned (with directional features) | Hill climb λmin |
|---|---|---|
| 50 | 0.932 | 0.877 |
| 25 | 0.916 | 0.351 |
| 20 | 0.872 | 0.166 |
| 15 | 0.676 | 0.062 |
| 12 | 0.519 | 0.033 |

**First-stage probe pattern.** Offline, success / mean steps:

| Cap | ±2 star (6 probes) | +2 on each axis only (3) | ±2 diagonal tetrahedron (4) |
|---|---|---|---|
| 50 | **0.932** / 19.4 | 0.919 / 17.7 | 0.926 / 18.2 |
| 25 | 0.916 / 19.0 | 0.905 / 17.3 | 0.914 / 17.9 |
| 20 | 0.872 / 18.0 | 0.872 / 16.5 | **0.886** / 17.1 |
| 15 | 0.676 / 14.8 | 0.760 / 14.1 | **0.782** / 14.3 |
| 12 | 0.519 / 11.9 | **0.541** / 11.8 | 0.531 / 11.9 |

Recommendation: use the 6-probe star for budgets of 25 steps or more, and the 4-probe diagonal tetrahedron (which also exposes focus–stigmator coupling) for 15–20 steps.

Figures:
- [results/afas_summary.png](results/afas_summary.png): success vs step budget (offline) and per-fold harness comparison.
- [results/vol12_axes.png](results/vol12_axes.png): example micrographs along each axis.

Raw harness logs: `results/controller_results.jsonl`.

## Limitations

- **Ceiling:** λmin's global maximum misses the expert optimum in 1 of 40 volumes, where it peaks one step away. A controller that certifies on λmin therefore cannot exceed ~0.975.
- **Variants not yet confirmed on the live harness:** the directional-feature and tetrahedron variants are evaluated offline only. Offline they gain about +1 point of success and about −1.5 steps.
- **No comparison with the organisers' RL agent:** its released checkpoint was trained on all 40 volumes, so its scores leak the test volumes, and we did not complete a cross-validated run.
- **Simulator only:** evaluated in the offline simulator, not on a live microscope. The controller needs only numpy, OpenCV and scikit-learn, so it could be wrapped in the SEM-FASTGym `SEMInterface` adapter.

## Reproduce

Run all commands from this folder, with `sem_fastgym` installed (`pip install -e work/repos/SEM-FASTGym`). `work/` holds the downloaded data and the cloned organiser repository:

| Path | Content | Used by |
|---|---|---|
| `work/data/3.25_sem_fastgym/sem_fastgym_v1/` | dataset (`vol_XX/`, from the repo's `scripts/download_dataset.py` or Zenodo) | `cache.py`, `feature_tables.py`, `aux_tables.py`, `controller.py`, `official.py`, `baselines_ref.py` |
| `work/repos/SEM-FASTGym/` | cloned simulator repo (folds in `configs/folds_cv5.json`) | `offline.py`, `rl_ref.py` |
| `work/data/3.25_sem_fastgym/cache/`, `work/runs/3.25/` | packed volumes, pair-CNN checkpoints (negative result only), saved jump models (`models/`) | `cache.py`, `train_pair.py`, `controller.py`, `learned.py`, `official.py` |

| File | Role |
|---|---|
| `feature_tables.py` | 5 sharpness measures at every open-world cube point → `results/feat_tables.npz` |
| `aux_tables.py` | 10 directional astigmatism features → `results/aux_tables.npz` |
| `offline.py` | exact offline replica of the harness step accounting, classical policies |
| `learned.py` | feature-star jump models (gradient boosting), policy, offline CV and step caps; `--save DIR` / `--load DIR` store or reuse the fitted models |
| `official.py` | learned policy on live images through `evaluate_controller`; `--load DIR` uses saved models |
| `baselines_ref.py` | stop-at-start, hill climb, coordinate line search on the official harness |
| `cache.py`, `cache_ext.py`, `train_pair.py`, `controller.py` | image pair-CNN controller (negative result) |
| `rl_ref.py` | organisers' pretrained RL agent wrapper (not completed) |

```bash
python feature_tables.py                                  # ~5 min for 40 volumes
python aux_tables.py
python learned.py lmin_s2,lmin_s1,lmin_s4,tenengrad,normvar aux 50,25,20,15,12   # offline CV + caps
for k in 0 1 2 3 4; do
  python official.py --fold $k                            # learned controller, official harness
  python baselines_ref.py --fold $k --method hill_lmin    # hill-climb baseline
done
```

Requirements: Python 3.10+, `sem_fastgym` (and its dependencies), numpy, opencv-python, scikit-learn, and PyTorch (imported by `controller.py`, which `official.py` loads for the dataset path). The final controller does not need a GPU. `timm` is needed only for the pair CNN.

## Model weights

The gradient-boosting jump models behind the numbers above are stored in `work/runs/3.25/models/`. scikit-learn has no native export for `HistGradientBoostingClassifier`, so each model is saved as its plain tree arrays in a compressed `.npz` (no pickle); `learned.SavedGBM` reloads it and reproduces sklearn's `predict`.

| Path | Size | What it is |
|---|---|---|
| `star_5m/fold{0..4}.npz` | ~10 MB each | models of the reported controller (5 sharpness measures), trained on the training volumes of that CV fold; each file holds the stage-1 (±2 star) and stage-2 (±1 star) model for each axis (focus, stig X, stig Y) |
| `star_5m/all.npz` | 11 MB | same, trained on all 40 volumes: for deployment only, not for CV scores |
| `star_5m/config.json` | 6 KB | measures, feature order per stage, labels, hyperparameters, fold volumes, sklearn version |
| `star_5m_aux/` | 61 MB | same set for the offline variant with the 10 directional astigmatism features |

Save while fitting with `--save DIR` (`learned.py`); run inference without fitting with `--load DIR` (`learned.py`, `official.py`):

```bash
python learned.py lmin_s2,lmin_s1,lmin_s4,tenengrad,normvar --save work/runs/3.25/models/star_5m
python learned.py lmin_s2,lmin_s1,lmin_s4,tenengrad,normvar aux 50,25,20,15,12 --save work/runs/3.25/models/star_5m_aux
python learned.py lmin_s2,lmin_s1,lmin_s4,tenengrad,normvar --load work/runs/3.25/models/star_5m   # offline CV, no fitting
python official.py --fold 0 --load work/runs/3.25/models/star_5m                                   # official harness, no fitting
```

Loaded models give exactly the offline results of freshly fitted ones; `official.py --load` reproduces the harness numbers above.

Optional, negative result only: pair CNN `work/runs/3.25/pair_resnet34_f0/net.pt` (86.4 MB).

Download (all of the above): [3.25.zip](https://drive.google.com/file/d/1vjdPazVQCpyGKKJ55JwhUIVpgLbWCpd0/view?usp=drive_link) (222 MB; a `README.md` inside describes every file). It also holds the precomputed `feat_tables.npz` and `aux_tables.npz` (`work/runs/3.25/tables/`), used when `results/` has no copy, so `learned.py` runs without the dataset.

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the saved models and data. By hand: download the zip into this folder and run `unzip 3.25.zip`, or run `python download_weights.py`, which uses a local `3.25.zip` if one is present.
