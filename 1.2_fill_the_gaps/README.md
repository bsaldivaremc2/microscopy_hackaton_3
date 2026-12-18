# 1.2 Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction — CRPS U-Net with uncertainty-guided line selection

We reconstruct masked regions of SICM images with a per-pixel mean and standard deviation, and we simulate which scan lines to measure in the next frame of a time-lapse. The reconstruction model is a U-Net (ImageNet-pretrained ResNet34 encoder). It corrects a harmonic prefill of the gaps and is trained with a Gaussian CRPS loss on synthetic masks that include the organisers' `scar.py` damage types. We tested on 88 held-out SICM frames from unseen sessions, with the organisers' masks and metrics, averaged over 9 mask configurations. The U-Net beats biharmonic inpainting on accuracy (**NRMSE 0.0243 vs 0.0254, PSNR 37.13 vs 36.93 dB**) and clearly on uncertainty (**CRPS 0.0088 vs 0.0108, calibration error 0.086 vs 0.151**). For next-frame line selection, our uncertainty-guided strategy gives the lowest reconstruction error at every scan budget we tested (15, 25 and 50 % of rows).

The code in this folder is self-contained. A few files (server scoring, latent diffusion) are not used for this challenge; see the file table below.

**Video (under 2 min):** https://youtu.be/wCAou4FCwEU · **Slides:** [PDF](../docs/1.2_fill_the_gaps.pdf), [PPTX](../docs/1.2_fill_the_gaps.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.2_fill_the_gaps.pdf)

## Challenge

- Organiser: Zahra Ayar Dulabi (EPFL).
- The tasks:
  - Fill the missing parts of SPM/SICM/STEM images, staying faithful to the measured data.
  - Give a per-pixel confidence and evaluate the missing pixels with MSE, PSNR, SSIM and correlation.
  - Reconstruct from as few scanned lines as possible, and predict which lines can be skipped in the next frame from previous frames and uncertainty.
  - Show how the skip pattern and the amount skipped affect the result.
- Judged on accuracy on masked pixels, uncertainty calibration, generalisation to unseen data and physical plausibility. There is no server: teams build their own split with the starter kit's masking tool (`scar.py`) and metric script (`evaluate.py`).

## Data

- Clean SICM images: Zenodo record 24306933 (access link with token on the organisers' [challenge page](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.3_Fill%20the%20Gaps%3A%20Probabilistic%20Microscopy%20Inpainting%20and%20Scan%20Prediction)). The record has 592 uint16 TIFF/PNG files (588 unique, 200×300 or 256×256): time-lapse sessions with frames ~8 min apart, plus a numbered block without timing.
- Starter kit (`scar.py`, `evaluate.py`): [KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy), folder `1. Data Analysis & Reconstruction/1.2_*/starter_kit`.
- **Our test split:** sessions `2020-06-16` (44 frames, frame-to-frame correlation 0.99) and all `2022-*` sessions (44 frames) = 88 frames, never used for training. The remaining 500 frames are used for training (`data.is_sicm_test`).
- Training also uses publicly released masked AFM/PFM/KPFM/STEM images from the organisers' repository (folder `1.27_*`), in self-supervised form (hide visible pixels and learn on those). No ground truth from them is used.
- Nothing is redistributed in this repository.

## Approach

- **Reconstruction model** (`model.py`, `train.py`):
  - Input: harmonic prefill of the gaps (push-pull pyramid, then Laplace/Jacobi iterations), the mask, and the image with zeros in the gaps.
  - Network: `segmentation_models_pytorch` U-Net with an ImageNet-pretrained ResNet34 encoder. Outputs mean = prefill + correction and std = softplus.
  - Loss: Gaussian CRPS on hidden pixels.
  - Training masks: 50 % from the organisers' `scar.py` samplers (random/regular rows, pixel runs, lakes, blobs, cuts), 50 % generic shapes (full rows/columns, thin streaks, irregular holes, small disks, dropped pixels, cut-off edge).
  - 8 000 steps on 192² crops.
- **Inference:** 4 flips (TTA). std² = mean predicted variance + variance across flips. The std is used as predicted, with no per-configuration recalibration on the test frames.
- **Baseline:** biharmonic inpainting (`skimage`) with a std that grows with the distance to the nearest observed pixel (`baseline.py`).
- **Next-frame line selection** (`scanpred.py`):
  - A sequential simulation on the held-out time-lapse sessions. Frame 0 is fully scanned; each later frame scans only a budget of rows, chosen from past reconstructions only. The frame is then reconstructed by the model.
  - `uncert` (ours): 60 % of the budget on a regular grid whose offset rotates every frame. The rest goes greedily to the rows where the model is least certain when that grid is applied to the previous frame's reconstruction (rows at least 2 apart).
- **Negative findings that matter:**
  - Training masks must cover the test patterns. Without `scar.py` masks, the model failed on perfectly alternating rows (NRMSE 0.14 vs 0.014).
  - Concentrating rows where the image changed is harmful: a non-causal "oracle" using the true change gets NRMSE 0.19, because clustered rows leave large gaps. Reusing the previous frame for unscanned rows also hurts, because cells move. Coverage first, uncertainty second.

## Results vs baseline

**Reconstruction.** 88 held-out SICM frames, organisers' `scar.py` masks and `evaluate.py` metrics on masked pixels, mean over 9 mask configurations:

| Method | NRMSE | PSNR | SSIM | CRPS | Calib. error | Cov90 |
|---|---|---|---|---|---|---|
| Baseline: biharmonic | 0.0254 | 36.93 | **0.939** | 0.0108 | 0.151 | 0.946 |
| U-Net, generic masks only (no `scar.py`) | 0.0427 | 33.80 | 0.862 | 0.0203 | 0.087 | 0.882 |
| **U-Net + 50 % `scar.py` masks (final)** | **0.0243** | **37.13** | 0.935 | **0.0088** | **0.086** | 0.913 |

Effect of the skip pattern and amount (NRMSE / CRPS, from `results/eval12_unet_scar_summary.csv`):

| Mask configuration | Biharmonic | U-Net (final) |
|---|---|---|
| random rows 25 % | 0.0163 / 0.0052 | 0.0159 / 0.0038 |
| random rows 50 % | 0.0183 / 0.0056 | 0.0179 / 0.0042 |
| random rows 75 % | 0.0211 / 0.0069 | 0.0212 / 0.0055 |
| regular rows, keep 1 of 2 | 0.0137 / 0.0048 | 0.0134 / 0.0032 |
| regular rows, keep 1 of 4 | 0.0187 / 0.0062 | 0.0181 / 0.0044 |
| pixel runs | 0.0147 / 0.0048 | 0.0145 / 0.0034 |
| lakes | 0.0316 / 0.0150 | 0.0318 / 0.0134 |
| blobs | 0.0156 / 0.0062 | 0.0154 / 0.0047 |
| cut at 70 % | 0.0785 / 0.0428 | 0.0706 / 0.0369 |

- At the same number of skipped rows, regular skipping beats random skipping (keep 1 of 2 vs random 50 %: NRMSE 0.0134 vs 0.0179).
- The U-Net lowers CRPS on every configuration. Its NRMSE is lower or equal except on random rows 75 % and lakes, where it is marginally higher.

**Next-frame line selection.** Sequential simulation on the held-out time-lapse sessions; NRMSE / CRPS on unscanned pixels:

| Rows scanned | random | regular (rotating offset) | **uncert (ours)** |
|---|---|---|---|
| 15 % | 0.0387 / 0.0103 | 0.0303 / **0.0065** | **0.0296** / 0.0079 |
| 25 % | 0.0246 / 0.0062 | 0.0261 / **0.0052** | **0.0233** / 0.0054 |
| 50 % | 0.0188 / 0.0044 | 0.0231 / 0.0042 | **0.0158 / 0.0037** |

Full tables: `results/eval12_*.csv` (per frame and summaries) and `results/scanpred_uncert*.csv`. `results/scanpred*.csv` holds the other strategies: change-driven `adaptive`, the oracle, and temporal reuse.

## Limitations

- At 15–25 % of rows, `uncert` has the lowest NRMSE, but the plain rotating regular grid has a slightly lower CRPS.
- SSIM is marginally below biharmonic (0.935 vs 0.939), and coverage-90 is 0.913 (target 0.90).
- Evaluated on SICM only, the data provided for this challenge; AFM, PFM, KPFM and STEM were not tested here.
- The line-selection study is a simulation on recorded frames, not a closed loop on an instrument. Session frames are ~8 min apart, so cells move between frames.

## Reproduce

Run all commands from this folder. `work/` (create it, or symlink it, next to the code) holds the downloaded data, the cloned organiser repository and the checkpoints:

| Path | Content | Used by |
|---|---|---|
| `work/data/1.2_fill_the_gaps/Images/Images/` | SICM frames (Zenodo 24306933) | `data.py` |
| `work/data/1.27_trust_the_fill/` | extra masked AFM/PFM/KPFM/STEM images (`<dataset>.npz` + manifest), used for self-supervised training | `data.py` |
| `work/repos/2026_ML_for_Microscopy/` | organisers' repo; `eval12.py` uses `1.2_.../starter_kit` (`scar.py`, `evaluate.py`) | `eval12.py`, `train.py --p_scar`, `scanpred.py` |
| `work/runs/1.27/<run>/` | `model.pt` + `config.json` | `train.py`, `predict.py`, `eval12.py`, `scanpred.py` |
| `work/weights/` | `TORCH_HOME` / `HF_HOME` cache (ImageNet ResNet34) | `model.py` |

| File | Role |
|---|---|
| `data.py` | loaders; SICM frames with session metadata; test-split definition |
| `masks.py`, `metrics.py`, `selfsup.py` | synthetic masks, metrics, self-supervised calibration tasks |
| `model.py`, `train.py`, `predict.py` | U-Net with harmonic prefill and CRPS loss, training, ensemble/TTA + calibration |
| `baseline.py` | biharmonic baseline with distance-based std |
| `eval12.py` | 1.2 benchmark: held-out sessions, `scar.py` masks, `evaluate.py` metrics, model vs biharmonic |
| `scanpred.py` | next-frame line-selection simulation |
| other files | not used for this challenge (server scoring, latent diffusion) |

```bash
python train.py --prefill harmonic --steps 8000 --sicm_holdout --p_scar 0.5 --out work/runs/1.27/r34h_sicmho_scar_s0
python eval12.py r34h_sicmho_scar_s0 --tag unet_scar                       # reconstruction benchmark
python scanpred.py r34h_sicmho_scar_s0 --strategies random regular uncert --recons inpaint \
       --budgets 0.15 0.25 0.5 --out scanpred_uncert                       # line selection
```

Requirements: Python 3.10+, PyTorch with CUDA, `segmentation_models_pytorch`, numpy, scipy, scikit-image, pandas, tifffile, Pillow. Training takes about 14 min with ~2.4 GB of GPU memory.

## Model weights

| Checkpoint | Size | Needed for |
|---|---|---|
| `work/runs/1.27/r34h_sicmho_scar_s0/{model.pt,config.json}` | 97.9 MB | final 1.2 model (trained without the test sessions) |

Download: [1.2.zip](https://drive.google.com/file/d/1q3tivZaQWTBXimqO7uzsLriqknMTT6m_/view?usp=drive_link) (98 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 1.2.zip`, or run `python download_weights.py`, which uses a local `1.2.zip` if one is present.
