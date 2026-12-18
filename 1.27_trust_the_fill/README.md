# 1.27 Trust the Fill: Uncertainty-Aware Inpainting of AFM, PFM, KPFM and STEM Images — probabilistic U-Net ensemble on a harmonic prefill

We fill the missing pixels of real AFM, PFM, KPFM and HAADF-STEM images and predict a per-pixel standard deviation. The final method is an ensemble of three U-Nets (ImageNet-pretrained ResNet34 encoder). Each network corrects a harmonic (Laplace) prefill of the holes and outputs a mean and a std, trained with a Gaussian CRPS loss. Training uses no ground truth from the challenge: clean SICM frames with synthetic masks, plus self-supervised tasks built on the masked challenge images themselves. On the organisers' scoring server the ensemble reaches a **mean CRPS of 0.0313, against 0.0469 for biharmonic inpainting with a calibrated distance-based std (33 % lower)**. We also trained a latent-diffusion inpainter (frozen FLUX VAE). It scores 0.0341 but gives more realistic, textured fills.

**Video (under 2 min):** https://youtu.be/LQAlY3p9n_Q · **Slides:** [PDF](../docs/1.27_trust_the_fill.pdf), [PPTX](../docs/1.27_trust_the_fill.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.27_trust_the_fill.pdf)

## Challenge

- Organiser: Aditya Raghavan (UTK). Input: 122 single-channel 256×256 images in five datasets (AFM height 21, PFM amplitude 21, topography 51, KPFM 10, HAADF-STEM 19), each with one of six kinds of missing data.
- Output: a mean image and a per-pixel uncertainty (std) for every masked image, plus a short write-up of the method and where it fails.
- Scoring runs on the organisers' server with hidden ground truth, on missing pixels only. Metrics are NRMSE, NMAE, PSNR, SSIM, Pearson, Gaussian CRPS, calibration error, coverage-90 and uncertainty–error correlation, averaged per mask kind and then over mask kinds. **Our main metric is CRPS** (it combines accuracy and uncertainty), averaged over the five datasets.

## Data

- **1.27 images:** downloaded from the organisers' scoring server with `scoring_client.get_data` from the challenge repository ([KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy), folder `1. Data Analysis & Reconstruction/1.27_*`). Each dataset comes as `<name>.npz` (`<id>__masked` with NaN holes, `<id>__mask`) plus `<name>_manifest.json` (mask kind, missing fraction).
- Mask kinds (measured): `scan_lines` (128 random full rows, 50 %), `random_lines` (full rows, full columns and thin diagonal streaks, ~7.5 %), `lakes` (4–8 irregular holes, 2–8 %), `blobs` (30–45 small disks, 2 %), `dropped_pixels` (random pixels, 30 %), `cutoff` (last 77 rows missing, i.e. extrapolation, 30 %).
- **Extra training images:** publicly released clean SICM frames (Zenodo record 24306933, 588 unique frames), with synthetic holes. All frames are used.
- Nothing is redistributed in this repository.

## Approach

- **Input (3 channels):** a harmonic prefill of the holes (push-pull pyramid fill, then 300 Jacobi iterations of the Laplace equation inside the holes), the observation mask, and the image with zeros in the holes. Each image is robustly normalised using the median and the 1–99 percentile range of its observed pixels.
- **Network:** `segmentation_models_pytorch` U-Net with an ImageNet-pretrained ResNet34 encoder (transfer learning). Two outputs: mean = prefill + learned correction, and std = softplus + 1e-3. The network only has to learn a correction to a smooth fill.
- **Loss:** Gaussian CRPS on the hidden pixels.
- **Training data (no challenge ground truth):**
  - 40 % of samples: clean SICM frames with synthetic masks that imitate the six 1.27 kinds (`masks.py`).
  - 60 % of samples: self-supervised tasks on the 1.27 images. A second synthetic mask hides *visible* pixels, and the loss uses only those pixels.
  - 20 % of the 1.27 images (by image) are held out for validation and calibration.
- **Training settings:** random 192×192 crops, h/v flips, batch 24, AdamW 3e-4 with a one-cycle schedule, 8 000 steps, bf16 autocast.
- **Inference:** 3 seeds × 4 flips. The final std² is the mean of the predicted variances (aleatoric) plus the variance of the means (epistemic). One std multiplier per mask kind is fitted to minimise CRPS on held-out self-supervised tasks.
- **Generative variant (`ldm.py`):**
  - Frozen pretrained FLUX VAE (16 channels, from `ostris/Flex.1-alpha`) maps 256² to a 32×32×16 latent. We chose it because it reconstructs our images at or below the noise floor; the 4-channel SD/SDXL VAEs do not (`results/vae_check.json`).
  - The denoiser is an LDM U-Net (96.6 M parameters) trained from scratch with rectified flow.
  - It is conditioned on the harmonic prefill and the mask, both pixel-unshuffled to latent resolution.
  - Loss is weighted by the fraction of truly observed pixels under each latent cell (ambient-diffusion style), so real holes do not teach the model.
  - At inference it draws 32 samples (30 Euler steps each) and computes the per-pixel mean and std, with the same per-kind calibration.
- **Negative findings that matter:**
  - The prefill matters more than anything else. Replacing a coarse push-pull fill with the harmonic fill lowered the local CRPS from 0.0407 to 0.0358; before that, the U-Net lost to biharmonic on thin lines.
  - Retraining on all 122 images or using a 6-model ensemble gives no gain (differences ≤ 0.0002). The score is limited by the method, not by data or ensemble size.

## Results vs baseline

Organisers' scoring server (hidden ground truth, all 122 images). CRPS is a fraction of the image range; lower is better. "Local" is the mean CRPS on 72 held-out self-supervised tasks.

| Method | CRPS afm / pfm / topo / kpfm / stem | **Mean CRPS** | Local CRPS |
|---|---|---|---|
| Baseline: biharmonic + calibrated distance-based std | 0.0199 / 0.0461 / 0.0338 / 0.0683 / 0.0662 | 0.0469 | 0.0434 |
| U-Net, harmonic prefill, 1 seed (`r34h_s0`) | 0.0172 / 0.0312 / 0.0245 / 0.0353 / 0.0501 | 0.0316 | 0.0358 |
| **U-Net ensemble `r34h_s0..2` + flip TTA (final)** | 0.0166 / 0.0310 / 0.0243 / 0.0350 / 0.0495 | **0.0313** | 0.0359 |
| U-Net ensemble retrained on all 122 images | 0.0164 / 0.0313 / 0.0242 / 0.0351 / 0.0506 | 0.0315 | – |
| Latent diffusion (`ldm_s0`, 32 samples) | 0.0198 / 0.0344 / 0.0271 / 0.0381 / 0.0512 | 0.0341 | 0.0384 |

Improvement of the final ensemble over biharmonic, server CRPS, per mask kind (%; negative = worse):

| Kind | afm_height | kpfm | pfm_amplitude | stem | topography |
|---|---|---|---|---|---|
| blobs | −13 | +6 | +1 | +19 | −25 |
| cutoff | +27 | +72 | +60 | +44 | +49 |
| dropped_pixels | +26 | −1 | +1 | +13 | −9 |
| lakes | −17 | +8 | +13 | +29 | −12 |
| random_lines | −1 | +3 | −1 | +10 | −20 |
| scan_lines | +11 | +13 | +6 | +11 | −3 |

- **Wins:** `cutoff` on every dataset (+27 to +72 %), STEM on every mask kind, and `scan_lines` on 4 of 5 datasets. Every mask kind counts equally in the score, so most of the overall gain comes from `cutoff`.
- **Losses:** small holes (`blobs`, `lakes`, thin `random_lines`) on the smooth datasets (topography, afm_height). Biharmonic is already near-perfect there, and the network adds error.
- **Uncertainty:** the uncertainty–error correlation is 0.2–0.5, except on STEM (≈ 0), where noise dominates the error.
- Per-dataset, per-mask server metrics: `results/server_scores.jsonl`. Calibration scales: `results/scales_r34h_s0+r34h_s1+r34h_s2.json`.
- Figures:
  - Server error maps for the ensemble: [afm_height](results/maps_ens3_afm_height/afm_height.png), [pfm_amplitude](results/maps_ens3_pfm_amplitude/pfm_amplitude.png), [topography](results/maps_ens3_topography/topography.png), [kpfm](results/maps_ens3_kpfm/kpfm.png), [stem](results/maps_ens3_stem/stem.png).
  - Error maps for the LDM: `results/maps_ldm_s0_n32_*/`.
  - LDM samples vs U-Net mean: [results/ldm_samples.png](results/ldm_samples.png).

**Regression vs generative.** The LDM beats biharmonic but not the regression ensemble on CRPS, and mixing the two gives no gain. It is much better where texture matters: on `cutoff`, each LDM sample continues grains and domains realistically, while the U-Net mean is a flat, averaged continuation (`results/ldm_samples.png`). CRPS rewards the blurred posterior mean, so this does not show in the score. It does match the "physically plausible fill" requirement.

## Limitations

- **`cutoff` (extrapolation):** the ensemble predicts a smooth, averaged continuation with a broad, flat std. This scores well on CRPS but does not have realistic texture. The LDM samples do have texture, at a higher CRPS.
- **Small holes on smooth images** (topography, afm_height): the method is worse than biharmonic.
- **Overconfident std in some cases:** coverage-90 is 0.77–0.78 on pfm/stem `dropped_pixels` and 0.83 on topography `scan_lines`. Thin grain boundaries in topography `scan_lines` are lost, and the std is overconfident there.
- **STEM:** the error is dominated by noise (noise floor 0.072 of the range), so the std cannot track the error. Neither model continues the atomic lattice: the LDM saw only ~15 STEM training images, and a Fourier (Papoulis–Gerchberg) fill (`periodic.py`) gave small, inconsistent gains.
- **Longer LDM training (60 k steps) is worse on held-out tasks** (CRPS 0.0402 vs 0.0389 with 16 samples). Its samples are too similar to each other, so its uncertainty is overconfident.

## Reproduce

Run all commands from this folder. `work/` (create it, or symlink it, next to the code) holds the downloaded data, the cloned organiser repository and the checkpoints:

| Path | Content | Used by |
|---|---|---|
| `work/data/1.27_trust_the_fill/` | `<dataset>.npz` + `<dataset>_manifest.json` from the scoring server | `data.py` (all 1.27 scripts) |
| `work/data/1.2_fill_the_gaps/Images/Images/` | extra clean SICM frames (Zenodo 24306933) | `data.py` (training) |
| `work/repos/2026_ML_for_Microscopy/` | organisers' repo: `scoring_client.py` and SICM mask/metric tools (`scar.py`, `evaluate.py`) | `score.py`, `train.py --p_scar`, `train_ldm.py`, `eval12.py` |
| `work/runs/1.27/<run>/` | `model.pt` + `config.json` (U-Net checkpoints) | `train.py`, `predict.py` |
| `work/runs/ldm/<run>/` | `ema.pt` + `config.json` (LDM checkpoints) | `train_ldm.py`, `predict_ldm.py` |
| `work/weights/` | `TORCH_HOME` / `HF_HOME` cache (ImageNet ResNet34, FLUX VAE) | `model.py`, `ldm.py` |

| File | Role |
|---|---|
| `data.py` | paths and loaders for 1.27 and the SICM frames |
| `masks.py` | synthetic masks imitating the six 1.27 kinds |
| `metrics.py` | local copies of the server metrics |
| `selfsup.py` | self-supervised held-out tasks (hide visible pixels, score on them) |
| `baseline.py` | biharmonic inpainting + distance-based std (`--submit` scores it on the server) |
| `model.py` | U-Net, harmonic/push-pull prefill, CRPS loss |
| `train.py` | U-Net training |
| `predict.py` | ensemble + flip TTA, per-kind std calibration, `--submit TAG` |
| `score.py` | sends predictions to the scoring server, logs `results/server_scores.jsonl`, saves error maps |
| `vae_check.py` | VAE reconstruction check (SD, SDXL, FLUX) |
| `ldm.py`, `train_ldm.py`, `predict_ldm.py` | latent-diffusion inpainter: model, training, sampling/submission |
| `periodic.py` | Fourier fill for STEM (tried, not adopted) |
| `eval12.py`, `scanpred.py` | SICM benchmark and line selection; not used for this challenge |

```bash
python baseline.py --submit                                                # baseline on the server
for s in 0 1 2; do
  python train.py --prefill harmonic --steps 8000 --seed $s --out work/runs/1.27/r34h_s$s
done
python predict.py r34h_s0 r34h_s1 r34h_s2 --submit ens3                    # calibrate on held-out tasks + submit
# generative variant (optional)
python vae_check.py
python train_ldm.py --out work/runs/ldm/ldm_s0                             # 20 k steps
python predict_ldm.py ldm_s0 --samples 32 --submit ldm_s0_n32
```

Requirements: Python 3.10+, PyTorch with CUDA, `segmentation_models_pytorch`, `diffusers` (LDM only), numpy, scipy, scikit-image, pandas, tifffile, Pillow. Each U-Net trains in about 14 min with ~2.4 GB of GPU memory. LDM training needs ~2.7 GB at batch 32.

## Model weights

| Checkpoint | Size | Needed for |
|---|---|---|
| `work/runs/1.27/r34h_s0/{model.pt,config.json}` | 97.9 MB | final ensemble |
| `work/runs/1.27/r34h_s1/{model.pt,config.json}` | 97.9 MB | final ensemble |
| `work/runs/1.27/r34h_s2/{model.pt,config.json}` | 97.9 MB | final ensemble |
| `work/runs/ldm/ldm_s0/{ema.pt,config.json}` | 386.6 MB | latent-diffusion variant (optional) |

`config.json` holds the held-out image ids used for calibration. The ImageNet encoder and the FLUX VAE are downloaded automatically from their public sources.

Download: [1.27.zip](https://drive.google.com/file/d/1RWMO9FW1itpqI1mnLnavqv8Xfy2Y_FVl/view?usp=drive_link) (680 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 1.27.zip`, or run `python download_weights.py`, which uses a local `1.27.zip` if one is present.
