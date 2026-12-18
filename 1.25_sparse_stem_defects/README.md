# 1.25 Sparse STEM Defects — Reconstruction-free vs reconstruct-then-detect defect finding

Can single-atom point defects be found directly from sparsely sampled STEM pixels, or must the image be reconstructed first, and what is the minimum sampling budget? We compare five pipelines built on the same U-Net on 107 annotated WSe2 HAADF images, with a fixed image-level split, predefined random sampling masks and one-to-one matching. A reconstruction network followed by a detector fine-tuned on reconstructions (`recon+det_ft`) reaches **F1 0.76 at 20 % of pixels (localisation 0.57 px) vs 0.51 for the reconstruct-then-detect baseline from the brief** (`recon+det`), and 0.86 vs 0.71 at 30 %. A reconstruction-free detector with a fixed interpolation channel (`direct+pp`) is competitive from 30 % upward and is the best detector on full images (F1 0.975).

**Video (under 2 min):** https://youtu.be/VnvGCrAy3ZQ · **Slides:** [PDF](../docs/1.25_sparse_stem_defects.pdf), [PPTX](../docs/1.25_sparse_stem_defects.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.25_sparse_stem_defects.pdf)

## Challenge

Detect point defects in STEM images acquired with sparse (sub-sampled) scanning, either directly from the sparse measurements or after reconstruction, and determine the sampling fraction needed for reliable detection. No official split, masks or scorer are provided, so we defined them (below). Metric: precision / recall / F1 of defect positions with one-to-one Hungarian matching within 3 px, mean localisation error of matched defects, and GPU time per 1024x1024 image.

## Data

- EMSeek `atomic_defects/WSe2` on Hugging Face: `gary23ai/EMSeek` (about 100 MB).
- 107 HAADF images, 1024x1024, 8-bit; 124–178 point defects per image (YOLO boxes of 7 px, single class).
- Split by image id: 1–75 train, 76–90 validation, 91–107 test (17 test images, about 2600 defects). The images are independent fields.
- Predefined random pixel masks seeded by (image id, fraction), so every pipeline sees the same observed pixels. Fractions: 1, 2, 5, 10, 20, 30, 50, 100 %.
- No data is redistributed in this repository.

## Approach

- One U-Net architecture throughout (ResNet34 encoder, ImageNet weights, 2 input channels: values and mask), trained on random 256-px crops of the training images with sampling fractions drawn log-uniform in 0.5–70 %. Detectors output a Gaussian heatmap (sigma 1.5 px, focal loss); peaks are found by 5-px non-maximum suppression.
- Five pipelines:

| Name | What it does |
|---|---|
| `direct` | (zero-filled observed values, mask) -> defect heatmap. No reconstruction. |
| `direct+pp` | As `direct`, but the zero-filled channel is replaced by a fixed push-pull interpolation (not learned, no reconstruction loss). |
| `interp+det` | Push-pull interpolation -> detector trained on full images. Classical baseline. |
| `recon+det` | Learned reconstruction U-Net (L1) -> the same full-image detector. Baseline from the brief. |
| `recon+det_ft` | Learned reconstruction -> detector fine-tuned on reconstructions. |

- Detection threshold chosen per pipeline and fraction on the 15 validation images (max F1), then applied unchanged to test.
- Negative findings that matter:
  - Zero-filled sparse input (`direct`) fails at every sub-sampled fraction: zeros look like dark atom columns to the network.
  - Reconstruction PSNR is a poor proxy for defect detectability: push-pull PSNR rises from 20.5 to 25.9 dB while `interp+det` F1 stays at or below 0.24; a clean-image detector on learned reconstructions (`recon+det`) loses most of the benefit because defect contrast is weakened.

## Results vs baseline

Test set (17 images, about 2600 defects), our scorer (`evaluate.py`). F1, with localisation error in px for the best entry of each row.

| Fraction | direct | direct+pp | interp+det | recon+det (baseline) | recon+det_ft |
|---|---|---|---|---|---|
| 1 % | 0.00 | 0.01 | 0.01 | 0.00 | **0.11** / 0.78 |
| 2 % | 0.00 | 0.01 | 0.01 | 0.01 | **0.19** / 0.70 |
| 5 % | 0.00 | 0.11 | 0.01 | 0.06 | **0.35** / 0.65 |
| 10 % | 0.01 | 0.31 | 0.10 | 0.19 | **0.54** / 0.61 |
| 20 % | 0.01 | 0.60 | 0.18 | 0.51 | **0.76** / 0.57 |
| 30 % | 0.03 | 0.76 | 0.24 | 0.71 | **0.86** / 0.56 |
| 50 % | 0.12 | 0.85 | 0.22 | **0.89** / 0.72 | 0.88 / 0.59 |
| 100 % | 0.75 | **0.975** / 0.67 | 0.93 / 0.69 | 0.93 | 0.83 |

- Minimum budget: F1 >= 0.75 (localisation about 0.6 px) needs about 20 % of pixels with `recon+det_ft` and about 30 % with `direct+pp`; F1 >= 0.85 needs about 30 % and 50 % respectively. Below 5 % no method detects single-atom defects (each 7-px defect then has about 2 observed pixels).
- Learned reconstruction PSNR: 23.4 dB at 1 % up to 27.0 dB at 50 %; push-pull interpolation: 20.5–25.9 dB.
- Speed: every pipeline runs in 20–90 ms per 1024x1024 image on a 12 GB GPU (bf16), so speed does not decide between them.
- The fine-tuned detector trades full-image performance for sparse robustness (F1 0.83 at 100 %); use `direct+pp` or the clean detector when the full image is available.
- Full per-fraction precision, recall, F1, localisation error, threshold, time and PSNR: [`results/eval_test.json`](results/eval_test.json).
- Example image with annotated defects, a sparse sampling mask and a zoomed crop: [`results/sample.png`](results/sample.png).

## Limitations

- Random point masks only; line or spiral scan patterns used on real instruments were not tested.
- One network per pipeline covers all fractions; fraction-specific models would likely improve the direct variants.
- Annotations come from EMSeek and were not audited; single class, so no defect typing.
- The reference FSHNet repository was not run (its checkpoints are trained on other data).

## Reproduce

| File | Role |
|---|---|
| `common.py` | Data loading, image-level split, predefined masks, peak finding, Hungarian matching |
| `train.py` | Trains one U-Net per mode: `direct`, `directpp`, `recon`, `det`, `detft` |
| `prefill.py` | Fixed push-pull interpolation (`push_pull_fill`) used by `direct+pp` and `interp+det` |
| `evaluate.py` | Runs the five pipelines on validation (threshold) and test; writes `results/eval_test.json` |

`work/` (relative to the directory you run from) holds downloaded data and checkpoints:

- `work/data/1.25_sparse/hf/atomic_defects/WSe2/{image,bbox}/` — EMSeek WSe2 images (`<id>.png`) and YOLO boxes (`<id>.txt`).
- `work/runs/1.25/` — checkpoints written by `train.py` and read by `evaluate.py`.
- `work/weights/` — cache for the ImageNet encoder weights (set by `prefill.py`).

`push_pull_fill` (fixed push-pull interpolation) is in `prefill.py` in this folder.

```bash
cd 1.25_sparse_stem_defects
# data: Hugging Face dataset gary23ai/EMSeek, folder atomic_defects/WSe2 -> work/data/1.25_sparse/hf/
python train.py direct
python train.py directpp
python train.py recon
python train.py det
python train.py detft      # needs det.pt and recon.pt
python evaluate.py         # -> results/eval_test.json
```

Requirements: Python 3, PyTorch with CUDA, `segmentation_models_pytorch`, numpy, scipy, Pillow. A 12 GB GPU is sufficient.

## Model weights

`evaluate.py` loads five checkpoints from `work/runs/1.25/` (ResNet34 U-Nets):

| Checkpoint | Size | Used by |
|---|---|---|
| `direct.pt` | 97.9 MB | `direct` |
| `directpp.pt` | 97.9 MB | `direct+pp` |
| `recon.pt` | 97.9 MB | `recon+det`, `recon+det_ft` |
| `det.pt` | 97.9 MB | `interp+det`, `recon+det` |
| `detft.pt` | 97.9 MB | `recon+det_ft` |

Download: [1.25.zip](https://drive.google.com/file/d/1OaGHEarPZWjwY53WMSoVAnPPtze6Dn8_/view?usp=drive_link) (489 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 1.25.zip`, or run `python download_weights.py`, which uses a local `1.25.zip` if one is present.
