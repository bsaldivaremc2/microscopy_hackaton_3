# 1.18 Can We Trust the Atoms? — Learned column enhancement with a learned trust score

Atom-column finders must be accurate and must say when not to trust them. We replace the starter's Gaussian smoothing by a U-Net column heatmap fed through the **same fixed finder**, and replace the starter's image confidence by a gradient-boosting model of image F1 trained only on validation scenes. On the held-out noise-ladder test (4848 images, official scorer), **F1 rises from 0.956 to 0.993 and the matched position error falls from 0.461 to 0.251 px vs the starter's Gaussian baseline; the failure rate among the 25 % most-trusted images falls from 6.9 % to 0 %**. On the 10 experimental images (never used for training or tuning) F1 rises from 0.927 to 0.964 and error from 0.261 to 0.169 px.

**Video (under 2 min):** https://youtu.be/6ncYBEiUCtE · **Slides:** [PDF](../docs/1.18_trust_the_atoms.pdf), [PPTX](../docs/1.18_trust_the_atoms.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.18_trust_the_atoms.pdf)

## Challenge

Locate atomic columns in noisy (S)TEM images, attach column- and image-level confidence, and show where the method fails. Starter and scorer: `DL4EM/michack3-trustworthy-atoms` (`atoms_challenge.cli evaluate`): 2-px matching tolerance, pooled F1, mean error of matched columns, selective evaluation at 25/50/75/100 % coverage ranked by image confidence, failure = image F1 < 0.8.

## Data

All from the starter, prepared with its restricted-pickle converter (CC BY 4.0, ParticleLocSeg). Nothing is redistributed here.

| Set | Size | Use |
|---|---|---|
| Experimental | 10 images | Transfer test only; never used for training or tuning |
| Noise ladder | 500 scenes x 12 noise levels: validation 96 scenes / 1152 images, test 404 scenes / 4848 images | Validation fits the confidence model; test is held out |
| Training archive | 10 000 synthetic images | Declared external training data for the U-Net |

## Approach

- **Column model:** U-Net (ResNet18 encoder, ImageNet weights) mapping the normalised image to a Gaussian column heatmap; trained on the 10 000 training images with extra shot/Gaussian noise augmentation; 8-fold test-time augmentation.
- **Controlled comparison**, four methods on the same images:

| Method | What it is |
|---|---|
| `raw` | Starter finder (local maxima + centroid, default settings) on the raw image |
| `gaussian` | Same finder on a Gaussian (1 px) smoothed image; the starter baseline |
| `unet_enh` | Same finder, same settings, on the U-Net heatmap; isolates the effect of the enhancement |
| `unet_direct` | Heatmap peaks (threshold 0.3, NMS 4 px) + local centroid; column confidence = peak height |

- **Image confidence.** Baseline (`base_conf`): the starter's median prominence / noise. Ours (`learned_conf`): gradient-boosting regression of image F1, fit on ladder validation scenes only and then frozen. Trust features: agreement between U-Net columns and the independent raw-Gaussian finder (F1, mean shift), fraction of weak/ambiguous heatmap peaks, peak-height quantiles, noise estimate, column counts.
- Predictions are written in the starter's prediction-CSV contract and scored by the starter's evaluator.

## Results vs baseline

Official scorer. Failure rate = fraction of accepted images with F1 < 0.8 at the given coverage.

| Set | Method | F1 | Mean matched error (px) | Failure rate @25 % / 50 % / 100 % coverage |
|---|---|---|---|---|
| Ladder test (4848) | raw | 0.829 | 0.738 | 19.1 / 20.8 / 27.4 % |
| | gaussian (starter baseline) | 0.956 | 0.461 | 6.9 / 4.4 / 2.6 % (base conf) -> **0 / 0** / 2.6 % (learned conf) |
| | **unet_enh** (same finder) | **0.993** | **0.251** | 0.5 / 0.4 / 0.31 % -> **0 / 0** / 0.31 % |
| | **unet_direct** | **0.994** | **0.252** | 0 / 0 / 0.31 % |
| Experimental (10) | raw | 0.944 | 0.410 | 0 failures |
| | gaussian (starter baseline) | 0.927 | 0.261 | 0 |
| | **unet_enh** | **0.964** | **0.169** | 0 |
| | **unet_direct** | **0.966** | **0.168** | 0 |

F1 by noise level on the ladder test:

| Noise | 00 | 03 | 06 | 08 | 09 | 10 | 11 |
|---|---|---|---|---|---|---|---|
| raw | 0.983 | 0.976 | 0.912 | 0.792 | 0.710 | 0.634 | 0.517 |
| gaussian | 0.975 | 0.972 | 0.967 | 0.958 | 0.947 | 0.924 | 0.878 |
| unet_enh | 0.998 | 0.998 | 0.997 | 0.995 | 0.992 | 0.987 | 0.964 |
| unet_direct | 0.999 | 0.998 | 0.997 | 0.996 | 0.993 | 0.989 | 0.963 |

Findings:

1. A learned enhancement improves both detection and position through the identical finder, and transfers to experimental data. Gaussian smoothing instead lowers experimental F1 below raw (0.944 -> 0.927).
2. The starter's confidence is anti-informative for the Gaussian method: its most-trusted 25 % of images fail 2.6x more often (6.9 %) than the whole set (2.6 %). The learned confidence removes failures at 25 % and 50 % coverage.
3. Characteristic failure of the learned model: lattice-phase hallucination at the highest noise. 15 / 4848 test images fail, 13 of them at noise level 11. Six have F1 = 0 with FP ≈ FN: the network outputs a complete, regular lattice offset from the true one by more than 2 px. Some receive learned confidence ≈ 0.71, because the agreement feature does not catch them when the raw-Gaussian finder is also lost. No single-method result at the highest noise should be accepted without an independent check.

Files: [`results/eval_summary.json`](results/eval_summary.json) (all methods x confidence variants, precision/recall/F1/error and selective curves), [`results/per_image_experimental.csv`](results/per_image_experimental.csv) (per-image scores, trust features and confidences), [`results/look.png`](results/look.png) (training, ladder noise 00/06/11 and experimental examples with annotated columns).

## Limitations

- Synthetic scenes are procedural Gaussian lattices.
- The 10 experimental images succeed for every method, so they cannot test the confidence model; their annotations are approximate.
- ParticleLocSeg images have no physical calibration, so errors are reported in px, not nm.
- The learned confidence can remain high for hallucinated, phase-shifted lattices at the highest noise (see finding 3).

## Reproduce

| File | Role |
|---|---|
| `common.py` | Access to the starter's prepared manifests, normalisation, heatmap targets |
| `train.py` | Trains the U-Net heatmap model -> `work/runs/1.18/unet_heat.pt` |
| `run.py` | Runs all four methods and computes trust features on ladder validation/test and experimental sets -> `results/pred_*.pkl` |
| `confidence.py` | Fits the learned confidence on validation (saved to `work/runs/1.18/models/`; `--model-dir` loads it instead), writes prediction CSVs, runs the official evaluator -> `results/eval_summary.json`, `results/per_image_*.csv` |

`work/` (relative to the directory you run from) holds the cloned starter, its prepared data and checkpoints:

- `work/repos/michack3-trustworthy-atoms/` — starter repository (its `src/` is added to the path; the evaluator is run from it).
- `work/repos/michack3-trustworthy-atoms/data/prepared/{training,ladder,experimental}/` — data prepared with the starter's converter.
- `work/runs/1.18/` — `unet_heat.pt`, prediction CSVs and evaluator outputs (`eval_*`).
- `work/weights/torch/` — cache for the ImageNet encoder weights.

```bash
cd 1.18_trust_the_atoms
git clone https://github.com/DL4EM/michack3-trustworthy-atoms work/repos/michack3-trustworthy-atoms
pip install -e work/repos/michack3-trustworthy-atoms
# download and prepare the experimental, ladder and training sets with the starter's converter (see its README)
python train.py
python run.py
python confidence.py
```

Requirements: Python 3, PyTorch with CUDA, `segmentation_models_pytorch`, numpy, scipy, pandas, scikit-learn, and the starter package `atoms_challenge`.

## Model weights

| File | Size | Role |
|---|---|---|
| `work/runs/1.18/unet_heat.pt` | 57.4 MB | ResNet18 U-Net column heatmap |
| `work/runs/1.18/models/conf_unet_enh.npz` | 1.2 MB | Learned image confidence for `unet_enh` (300 trees) |
| `work/runs/1.18/models/conf_unet_direct.npz` | 1.2 MB | Learned image confidence for `unet_direct` |
| `work/runs/1.18/models/conf_gaussian.npz` | 1.2 MB | Learned image confidence for `gaussian` |

The confidence models are the gradient-boosting regressors fitted on ladder validation (seed 0) that produced the reported numbers. They are stored as plain tree tables (`.npz`, no pickle: node arrays, baseline and feature order). `confidence.py` saves them on every fit. With `--model-dir` it loads them instead of fitting, and gives identical confidences (max difference 0) and identical scorer results:

```bash
python confidence.py --model-dir work/runs/1.18/models   # uses results/pred_*.pkl from run.py, else the Parquet copies from the zip
```

Download: [1.18.zip](https://drive.google.com/file/d/1XZfpdUWk3h_zsHrj4CulPgAQSsXWxJ2o/view?usp=drive_link) (97 MB; a `README.md` inside describes every file). It also holds the U-Net predictions of `run.py` as Parquet (`work/runs/1.18/preds/`), so `confidence.py --model-dir` runs without a GPU.

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints and saved models. By hand: download the zip into this folder and run `unzip 1.18.zip`, or run `python download_weights.py`, which uses a local `1.18.zip` if one is present.
