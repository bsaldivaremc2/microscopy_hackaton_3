# 1.20 Accurate Interatomic Distances in Quintuple-Layer STEM — U-Net heatmaps with sub-pixel offset regression

Measuring interatomic distances in quintuple-layer (QL) In₂Se₃ requires finding every atomic column with picometre precision, including across the van der Waals gap. We compare the conventional Atomap workflow named in the brief with a U-Net that predicts per-site column heatmaps plus sub-pixel offset maps, using one shared evaluation code. On 100 held-out simulated test images (about 9400 columns), **the U-Net finds all columns (detection 1.000 vs 0.780 for Atomap), cuts the mean position error from 9.95 to 1.22 pm, and removes Atomap's systematic +6.04 pm overestimate of the van der Waals gap (U-Net −0.01 ± 1.42 pm)**.

**Video (under 2 min):** https://youtu.be/go-TtZKmBHE · **Slides:** [PDF](../docs/1.20_ql_interatomic_distances.pdf), [PPTX](../docs/1.20_ql_interatomic_distances.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.20_ql_interatomic_distances.pdf)

## Challenge

Locate atomic columns in HAADF-STEM images of quintuple-layer materials and measure in-plane, out-of-plane and van der Waals-gap interatomic distances accurately, comparing against a conventional method (Atomap). Metric from the brief: columns matched within 0.5 Å; we report detection rate, false detections, position error (pm) and distance errors (pm).

## Data

- Source: the organisers' [Google Drive folder](https://drive.google.com/drive/folders/1wsxEU55OP1QJIsK5rneBGxkC72Rs1HbX?usp=sharing), `datasets_In2Se3.zip` (237 MB). Not redistributed here.
- 1000 simulated HAADF images, 256x256 at 0.0992 Å/px, of β-In₂Se₃ [100]. Thickness 10–50 nm; random rotation, offset, blur 0.2–0.6 Å, scale/shear ±2 %, jitter <= 0.5 px. 90 % high-noise (98–984 e⁻/px) and 10 % clean.
- Exact column positions are provided; we verified with centroids on clean images that `x_px/y_px` use the pixel-centre convention.
- Split by image id: id mod 10 = 0–7 train (800), 8 validation (100), 9 test (100). All choices were made on validation; test was run once.

## Approach

- **Baseline (Atomap):** `get_atom_positions` (separation 9 px, chosen on validation among 7/9/12) -> Sublattice -> centre-of-mass refinement -> 2D-Gaussian refinement.
- **Ours:** U-Net (ResNet34 encoder, ImageNet weights) -> 3 site heatmaps (In, Se-outer, Se-centre; Gaussian sigma 2 px) + 2 sub-pixel offset maps (vector from each pixel to the nearest column centre, supervised within 3 px). Columns = heatmap peaks (NMS 7 px, threshold 0.3) + heatmap-weighted offsets over the 3x3 neighbourhood; 8-fold flip/rotation test-time augmentation with offset vectors rotated back. Trained 10k steps on the 800 training images with extra Poisson (dose re-sampling) and read-noise augmentation.
- **Shared evaluation (`evaluate.py`):** Hungarian matching within 0.5 Å; columns within 0.5 Å of the border ignored (as in the organisers' STO script). Distances on matched columns: in-plane = nearest same-layer neighbour; out-of-plane = adjacent layers inside a QL, projected on the layer normal; vdW gap = L5 -> next QL's L1, projected on the normal.

## Results vs baseline

Test split (100 images, about 9400 columns), shared evaluation code.

| | Atomap (baseline) | **U-Net + offsets** |
|---|---|---|
| Detection rate (0.5 Å) | 0.780 | **1.000** |
| False detections / column | 0.034 | **0.0001** |
| Position error \|e\| (pm) | 9.95 | **1.22** |
| std x / y (pm) | 9.56 / 9.56 | **1.25 / 1.24** |
| In-plane distance error, mean ± std (pm) | +0.38 ± 11.73 | **+0.12 ± 1.26** |
| Out-of-plane distance error (pm) | −0.67 ± 13.33 | **+0.03 ± 1.05** |
| **vdW-gap distance error (pm)** | **+6.04 ± 12.13** (systematic) | **−0.01 ± 1.42** |
| \|e\| on clean / noisy images (pm) | 3.94 / 10.38 | **0.95 / 1.24** |
| \|e\| at 10 / 30 / 50 nm thickness (pm) | 9.3 / 9.9 / 10.8 | 1.13 / 1.19 / 1.44 |
| Time / image | 0.5 s (CPU) | 0.06 s (GPU, 8x TTA) |

U-Net |e| per site: In 1.24, Se-outer 1.21, Se-centre 1.20 pm. Full breakdowns per site, axis, distance type, dose and thickness: [`results/test_summary.json`](results/test_summary.json). Raw predicted positions: `results/{atomap,unet}_*.json`.

Findings:

1. Atomap overestimates the van der Waals gap by +6 pm: the Gaussian fits of the outer Se columns are pulled towards their own QL's neighbours, because the gap side has no neighbour. It also has 3.9 pm error on noise-free images. The U-Net's distance errors are unbiased (|mean| <= 0.12 pm) with about 1 pm spread.
2. At 0.5 Å tolerance and the validated separation, Atomap misses 22 % of the columns in this dense projection, mostly Se columns close to In. Its distance statistics therefore come from an easier subset; the gap to the U-Net is, if anything, understated.
3. Thicker samples degrade both methods slightly (U-Net 1.13 -> 1.44 pm).

## Limitations

- Every image comes from one relaxed In₂Se₃ supercell, so train and test differ in crop, rotation, distortion and noise, not in structure. The U-Net may partly learn this lattice.
- Transfer to Bi₂Te₃ or experimental images was not tested; no such data was provided.
- Atomap used a single sublattice with default refinement. A per-sublattice workflow could reduce its misses, but not the neighbour-pull bias of independent Gaussian fits.

## Reproduce

| File | Role |
|---|---|
| `common.py` | Data, split, matching, distance definitions |
| `atomap_base.py` | Atomap baseline: `python atomap_base.py <split> [separation]` -> `results/atomap_<split>_sep<sep>.json` |
| `unet.py` | `python unet.py train`; `python unet.py <split> [threshold]` -> `results/unet_<split>.json` |
| `evaluate.py` | Shared evaluation: `python evaluate.py <predictions.json>` prints the metrics |

`work/` (relative to the directory you run from) holds downloaded data and checkpoints:

- `work/data/1.20_ql/extracted/datasets_In2Se3/N1000_clean10_low0_high90/` — extracted `datasets_In2Se3.zip` (images and position CSV).
- `work/runs/1.20/unet.pt` — U-Net checkpoint.
- `work/weights/torch/` — cache for the ImageNet encoder weights.

```bash
cd 1.20_ql_interatomic_distances
# unzip datasets_In2Se3.zip into work/data/1.20_ql/extracted/
python atomap_base.py valsmall 7; python atomap_base.py valsmall 9; python atomap_base.py valsmall 12   # pick separation on 20 val images
python atomap_base.py test 9
python unet.py train
python unet.py val 0.3          # threshold check on validation
python unet.py test 0.3
python evaluate.py results/atomap_test_sep9.json
python evaluate.py results/unet_test.json
```

Requirements: Python 3, PyTorch with CUDA, `segmentation_models_pytorch`, numpy, scipy, Pillow; `atomap` and `hyperspy` for the baseline.

## Model weights

| Checkpoint | Size | Role |
|---|---|---|
| `unet.pt` | 97.9 MB | ResNet34 U-Net, heatmaps + offsets (place in `work/runs/1.20/`) |

Download: [1.20.zip](https://drive.google.com/file/d/1F9XHT_qulUWm6mmdW8SH5rUXMy0UYzFV/view?usp=drive_link) (98 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 1.20.zip`, or run `python download_weights.py`, which uses a local `1.20.zip` if one is present.
