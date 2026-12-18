# 1.23 AI-Based Displacement and Strain Measurement as a Fast Alternative to DIC — DIS initialisation + GPU-batched IC-GN, with a learned sub-pixel refiner

We compute dense displacement, strain and confidence maps between a reference and a loaded SEM image of a deformed specimen. Our recommended pipeline does not run the slow per-subset integer search of conventional DIC. A fast dense optical flow (OpenCV DIS) initialises **all** IC-GN subsets at once, and the IC-GN refinement (affine subsets, ZNSSD, bicubic interpolation) runs batched on the GPU. A confidence map comes from back-warping correlation and forward–backward consistency. On the real 1634 N pair, this pipeline **agrees with conventional CPU DIC to 0.016 px (median)**, at ~0.3–0.5 s per megapixel. On synthetic smooth fields it matches CPU DIC accuracy (0.036 vs 0.034 px end-point error). We also trained a learned sub-pixel refiner (DIS + U-Net residual). Fused with the classical candidates by per-pixel image evidence, it is the most accurate method on synthetic *localised* deformation (shear bands, cracks): 0.063 px against 0.103 px for CPU DIC.

**Video (under 2 min):** https://youtu.be/8HrnCTMWniM · **Slides:** [PDF](../docs/1.23_fast_dic.pdf), [PPTX](../docs/1.23_fast_dic.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.23_fast_dic.pdf)

## Challenge

- Task: from reference and loaded microscope images of a mechanically loaded specimen, determine displacement and strain maps. Computation must be much faster than conventional digital image correlation, while keeping comparable accuracy (typically 0.01–0.05 px). Results should be ready before the next image is acquired.
- Expected output: displacement and strain maps, with a comparison of accuracy and processing time per image against conventional DIC.

## Data

- Two example image pairs and a task description, provided by the organisers ([organisers' Nextcloud share](https://cloud.hiz-saarland.de/s/3F67NqaZit7ErjP)). **No ground truth.**
  - `Referenz oben.tif` / `Test 1634N oben.tif`: 2304×3072 SEM. The bottom 232 rows hold a data bar and are cropped.
  - `Referenz 2500 oben.bmp` / `Test 78k oben2500.bmp`: 1536×2048, heavily deformed.
  - In both loaded images, slip lines appear and a crack opens on the right. Real displacements are up to ~20 px (drift plus strain).
- Accuracy is therefore measured on **synthetic pairs with exact ground truth** (`synth.py`):
  - Crops of a real reference image are warped with a known field: translation, affine strain and rotation, smooth random fields at two scales, optional shear bands and opening cracks.
  - Photometric changes are added: gain/offset, gamma, blur and noise.
  - **Cross-specimen protocol:** learned components train on the `tif` reference and are benchmarked on the `bmp` reference.
- The real pairs are used for agreement with conventional DIC and for qualitative checks.
- Nothing is redistributed in this repository.

## Approach

- **Conventional DIC reference** (`methods.classical_dic`, CPU): ZNCC integer search, then IC-GN with an affine shape function, ZNSSD and bicubic interpolation. A σ = 1 Gaussian prefilter is essential: without it, Sobel gradients and bicubic interpolation disagree on pixel-scale texture, and IC-GN oscillates (0.2 px error instead of 0.005 px on pure translation).
- **Recommended fast pipeline:**
  1. DIS dense optical flow (CPU, ~0.1 s per MP) gives the initial guess. The previous field can serve instead in incremental mode.
  2. GPU-batched IC-GN (`gpu_icgn.fast_dic`): affine subsets of 31 px on a step-8 grid, all subsets solved in parallel in PyTorch (`grid_sample` bicubic). A subset that diverges or ends with ZNCC < 0.8 falls back to the initial flow.
  3. Strain from Gaussian-derivative small-strain on the dense field (`methods.strain`).
  4. Confidence (`pipeline.confidence`) = local ZNCC between the reference and the back-warped loaded image (σ = 1 prefilter), multiplied by the forward–backward consistency. It flags the crack and regions of low pattern quality.
- **AI components:**
  - **Learned refiner** (`refine.py`): DIS flow, then a U-Net (ImageNet ResNet18 encoder, full-resolution output) predicts the residual flow from [I0, back-warped I1, difference]. Two unrolled iterations; 6 000 steps on synthetic `tif` pairs.
  - **Appearance-augmented variant** (`--appearance 0.6`): adds random line families and smooth contrast changes to I1 during training.
  - **Evidence fusion** (`hybrid.py`): the candidate fields are DIS, the refiner, and GPU IC-GN with subsets 31 and 21. Each pixel takes a softmax-weighted average (τ = 0.002, smoothed 4 px) of the candidates. Each candidate is weighted by its local ZNCC (15 px) after back-warping, which uses only test-time image evidence.
- **Negative finding:** pretrained optical flow is not precise enough for sub-pixel DIC. RAFT-large has a 0.233 px error. Fine-tuning it on synthetic pairs (`train_raft.py`) brings this to 0.154 px, still worse than DIS (0.079 px). RAFT works at 1/8 resolution with convex upsampling, which limits sub-pixel precision.

## Results vs baseline

**Synthetic, cross-specimen** (`bmp` reference, 12 pairs of 384², noise σ ≤ 6/255; end-point error mean in px / strain RMSE / ms per pair; borders and cracks excluded):

| Method | Smooth fields (affine + large-scale) | Localised (small-scale, shear bands, cracks) | ms per pair |
|---|---|---|---|
| Baseline: CPU conventional DIC (subset 31, step 4) | **0.034** / 0.0019 | 0.103 / 0.0066 | 2,000–3,600 |
| DIS optical flow | 0.058 / 0.0039 | 0.079 / 0.0054 | 14–76 |
| Learned refiner | 0.063 / 0.0040 | 0.072 / 0.0048 | 95–117 |
| **DIS/refiner + GPU IC-GN, subset 31, step 4** | 0.036 / 0.0022 | 0.104 / 0.0061 | 218–320 |
| GPU IC-GN, subset 31, step 8 | 0.036 / 0.0023 | 0.109 / 0.0063 | 110 |
| **Evidence fusion (refiner + IC-GN + DIS)** | 0.037 / 0.0023 | **0.063** / 0.0041 | ~400 |
| RAFT-large, pretrained (localised set) | – | 0.233 / 0.0099 | 189 |

On pure translation with no noise: CPU DIC 0.005 px, DIS 0.025 px, pretrained RAFT 0.056 px.

**Real pairs (no ground truth).** Agreement with CPU conventional DIC on the central 1024² crop. The reference is DIC on a step-16 grid (3,481 points) with integer search. Values are median / 95th-percentile difference in px, plus runtime for the crop:

| Method | tif pair (1634 N) | bmp pair (78 kN, heavily deformed) | ms |
|---|---|---|---|
| CPU DIC reference | – | – | 3,200 / 1,100 |
| DIS | 0.122 / 0.29 | 0.566 / 1.78 | ~105 |
| Learned refiner | 0.129 / 0.33 | 2.27 / 9.3 (fails) | ~125 |
| Learned refiner + appearance augmentation | 0.105 (median) | 0.85 (median) | – |
| **DIS + GPU IC-GN (16 k points, step 8)** | **0.016 / 0.044** | **0.146 / 0.93** | 300–540 |
| Evidence fusion | 0.081 / 0.22 | 0.445 / 1.70 | ~660 |

**Full images** (`pipeline.py --method hybrid --step 8`, evidence fusion):
- Runtime: 5.1 s for the tif pair (2072×3072) and 2.3 s for the bmp pair (1536×2048).
- Median local ZNCC after back-warping: 0.99 (tif) and 0.92 (bmp).
- The crack is recovered as a displacement jump and flagged by the confidence map.

Figures:
- Displacement, strain and confidence maps: [results/fields_tif_hybrid.png](results/fields_tif_hybrid.png), [results/fields_bmp_hybrid.png](results/fields_bmp_hybrid.png). DIS only: [tif](results/fields_tif_dis.png), [bmp](results/fields_bmp_dis.png).
- Input pairs: [results/inputs.png](results/inputs.png).

Logs: `results/bench.jsonl`, `results/pipeline.jsonl`, `results/real_agreement.txt`, `results/refiner_app_eval.txt`.

## Limitations

- **No ground truth on real data:** accuracy on real images is measured only as agreement with conventional DIC.
- **The learned refiner does not yet transfer to heavily deformed real images.** The 78 kN image shows *new* slip lines, an appearance change that synthetic warps do not contain, and the refiner reads it as motion. Appearance augmentation cuts its error from 2.27 to 0.85 px, but it is still worse than plain DIS (0.57 px). Use the refiner only behind the evidence fusion or the confidence map.
- **Localised deformation:** affine-subset IC-GN (and CPU DIC) is biased on shear bands and sub-subset variations (~0.10 px). Only the learned refiner with fusion does better there.
- **Strain is noisy on noisy SEM images.** More smoothing, or subset-based strain, would help.
- **No physical units:** the pixel size is not read from the images. Pass `--pixel_um` to `pipeline.py` to get displacements in µm.

## Reproduce

Run all commands from this folder. `work/` holds the downloaded data and the checkpoints:

| Path | Content | Used by |
|---|---|---|
| `work/data/1.23_dic/raw/AI_DIC/` | the four example images (`Referenz oben.tif`, `Test 1634N oben.tif`, `Referenz 2500 oben.bmp`, `Test 78k oben2500.bmp`) | `synth.py` (all scripts) |
| `work/runs/1.23/refiner/refiner.pt` | learned refiner | `refine.py` (output), `bench.py`, `hybrid.py` via `pipeline.py --weights` |
| `work/runs/1.23/raft_ft/raft.pt` | fine-tuned RAFT (negative result) | `train_raft.py`, `bench.py --raft_weights` |
| `work/weights/torch/` | `TORCH_HOME` cache (ImageNet encoder, torchvision RAFT) | `methods.py`, `refine.py` |

| File | Role |
|---|---|
| `synth.py` | image loading; synthetic deformation fields, warping and photometric/appearance changes |
| `methods.py` | CPU conventional DIC, DIS flow, tiled RAFT, strain |
| `gpu_icgn.py` | GPU-batched IC-GN initialised from a dense flow (`fast_dic`) |
| `refine.py` | learned refiner (DIS + U-Net residual): model and training |
| `hybrid.py` | evidence fusion of DIS, refiner and GPU IC-GN (subsets 31 and 21) |
| `pipeline.py` | full-image pipeline on a real pair: fields, strain, confidence, runtime, figure |
| `bench.py` | synthetic benchmark (EPE, strain RMSE, runtime) |
| `train_raft.py` | RAFT fine-tuning (negative result) |

```bash
# synthetic benchmark (cross-specimen: bmp reference)
python bench.py --methods dic,dis,dis+icgn,refine,refine+icgn --n 12 --max_strain 0.03 [--smooth]
# train the learned refiner (and the appearance-augmented variant)
python refine.py train --steps 6000 --out work/runs/1.23/refiner
python refine.py train --steps 6000 --appearance 0.6 --out work/runs/1.23/refiner_app
# full-image pipeline on the real pairs (evidence fusion, step 8)
python pipeline.py --pair tif --method hybrid --weights work/runs/1.23/refiner/refiner.pt --step 8
python pipeline.py --pair bmp --method hybrid --weights work/runs/1.23/refiner/refiner.pt --step 8
python pipeline.py --pair tif --method dis                     # DIS only
```

To run the recommended DIS + GPU IC-GN pipeline on its own:

```python
import synth as S
from methods import dis_flow, strain
from gpu_icgn import fast_dic
I0, I1 = S.load_pair("tif")
u, v, conf = fast_dic(I0, I1, init=dis_flow(I0, I1), step=8, subset=31)
exx, eyy, exy = strain(u, v, 6.0)
```

Requirements: Python 3.10+, PyTorch with CUDA, torchvision (RAFT), `segmentation_models_pytorch` (refiner), opencv-python (with DIS optical flow), numpy, tifffile, matplotlib.

## Model weights

The recommended pipeline (DIS + GPU IC-GN) needs **no trained weights**. Checkpoints for the AI components:

| Checkpoint | Size | Needed for |
|---|---|---|
| `work/runs/1.23/refiner/refiner.pt` | 57.4 MB | learned refiner and evidence fusion (`--method hybrid`) |
| `work/runs/1.23/refiner_app/refiner.pt` | 57.4 MB | appearance-augmented refiner |
| `work/runs/1.23/raft_ft/raft.pt` | 21.1 MB | fine-tuned RAFT (negative result, optional) |

Download: [1.23.zip](https://drive.google.com/file/d/1LaB6ADsv9oEgyBuB_aChfJtklBBdaiFG/view?usp=sharing) (136 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 1.23.zip`, or run `python download_weights.py`, which uses a local `1.23.zip` if one is present.
