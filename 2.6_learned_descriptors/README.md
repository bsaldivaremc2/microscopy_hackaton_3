# 2.6 Automated learning of atomic or mesoscale descriptors — symmetry-free local-pattern descriptors with a learned merge

We learn descriptors of atomically resolved (simulated STM) images of a binary Se/Te lattice without imposing any symmetry or physics prior. The lattice and the site classes are found from the image itself. Each site's 3×3 neighbourhood pattern is histogrammed, and patterns whose frequencies are statistically indistinguishable across the simulation library are merged. Following the organisers' notebook protocol, the descriptor must identify the Ising-model parameters of an image.
- **NN model:** the learned-merge descriptor reaches **0.74** exact identification.
- **New situation (added next-nearest-neighbour interaction):** it reaches **0.95**.
- This matches the textbook physics codebook (0.77 / 0.97 from the image, 0.72 / 0.95 on the true lattice) and is far above the notebook's k-means baseline (0.46 / 0.68).

**Video (under 2 min):** https://youtu.be/vdfP5wyfb28 · **Slides:** [PDF](../docs/2.6_learned_descriptors.pdf), [PPTX](../docs/2.6_learned_descriptors.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/2.6_learned_descriptors.pdf)

## Challenge

Organiser: Rama Vasudevan (ORNL). Learn descriptors for atomically resolved images that are competitive with textbook physics-based descriptors, without imposing physics priors such as symmetry. The method should keep working in a new situation, namely when next-nearest-neighbour (NNN) interactions are added to the Ising model. Performance is gauged by how well images generated with different model parameters can be told apart. Our metric is the exact parameter-identification rate under the notebook's nearest-library protocol.

## Data

- Baseline notebook (IMC-21 workshop): https://github.com/pycroscopy/IMC21-Workshop/blob/main/notebooks/13_00_Knowledge_Extraction_FeSeTe.ipynb
  - binary Se/Te lattice, Kawasaki Monte Carlo with a nearest-neighbour (NN) unlike-pair energy w0;
  - rendered STM images;
  - the physics codebook (12 symmetry-reduced NN configurations);
  - the k-means codebook on 3×3-atom pixel windows;
  - comparison of histograms by statistical distance.
- All images are simulated by `sim.py`. No external data are used or redistributed.

## Approach

- **Simulator** (`sim.py`). The notebook's model, compiled with numba (about 0.04 s per 48×48 lattice, 300 sweeps). It is **extended with an NNN unlike-pair energy w1**. The STM renderer is identical to the notebook's: Gaussian atoms, jitter, slow background, noise σ 0.12.
- **Lattice from the image** (`desc.py`).
  - Pitch from the FFT of the row and column profiles; phase from the folded profile.
  - Site value from a 3×3 px matched filter, after removing the slow background.
  - Sites are split into 2 classes by 2-means.
  - With no prior, the pitch is correct (8 px) and **99.4 % of sites are classified correctly**.
- **Learned-merge descriptor.**
  - Histogram of the raw 3×3 binary site patterns (512 bins).
  - Two patterns are merged when their frequencies agree within counting noise across all library simulations (RMS z-score < 1.2, average-linkage clustering). This gives 14–16 groups.
  - Patterns related by a true symmetry have identical expected frequencies, so this is a data-driven route to symmetry reduction.
- **Evaluation** (`evaluate.py`). The notebook's protocol:
  - a library of 3 simulations per parameter value;
  - 5 test images per value from fresh seeds;
  - each test image is assigned to the nearest library entry by statistical distance.
- **Scenarios.**
  - **A** (NN only): w0 = 0…1.2 in 13 steps; 65 test images.
  - **B** (NN + NNN, the new situation): w0 ∈ {0.3, 0.6, 0.9} × w1 ∈ {−0.3 … 0.3} in 5 steps; 75 test images.

Descriptors compared:

| Descriptor | Bins | Prior imposed |
|---|---|---|
| physics codebook, true lattice (oracle) | 12 | NN shell + D4 symmetry |
| physics codebook from the image | 12 | NN shell + D4 symmetry |
| notebook k-means on pixel windows (baseline) | 12 | none |
| k-means on 5×5 site neighbourhoods | 32 | none |
| site 2-point correlations, all offsets in a 5×5 window | 12 | none |
| raw 3×3 binary patterns | 512 | none |
| raw NN-cross patterns | 32 | NN shell, no symmetry |
| **3×3 patterns with learned merge** | 14–16 | none |

## Results vs baseline

Exact identification rate of the parameter value (A: w0 step 0.1; B: steps of 0.3 × 0.15). Source: `results/eval.json`, `results/eval_log.txt`.

| Descriptor | A (NN) | B (NN + NNN) |
|---|---|---|
| physics codebook, oracle lattice | 0.72 | 0.95 |
| physics codebook, from image | 0.77 | 0.97 |
| notebook k-means on pixel windows (baseline) | 0.46 | 0.68 |
| k-means on 5×5 site neighbourhoods | 0.55 | 0.55 |
| site 2-point correlations | 0.49 | 0.53 |
| raw 3×3 patterns (512 bins) | 0.57 | 0.87 |
| raw NN-cross patterns (32 bins) | **0.74** | **0.95** |
| **3×3 patterns, learned merge** | **0.74** | **0.95** |

![Exact parameter identification per descriptor](results/accuracy.png)

- **Parity with the physics descriptor, with no symmetry imposed.**
  - The learned-merge descriptor and the raw NN-cross histogram match the physics codebook in both scenarios, with w0 RMSE 0.035–0.055.
  - The notebook's k-means baseline is far behind.
  - With 65–75 test images, one image is 1.3–1.5 %, so differences of a few points are within noise.
- **New situation (NNN).**
  - The NN-only physics codebook still works on the B grid, because w1 also changes NN statistics. But it cannot represent diagonal pairs explicitly.
  - The 3×3 descriptor covers them by construction and needs no redesign.
- **What the merge learns.**
  - It does not recover the exact D4 symmetry orbits: with 39 small library images, counting noise blurs rare patterns.
  - Instead, the 14–16 groups are organised by the **number of unlike NN and NNN neighbours**, which explains 58–59 % of their variance. That is the quantity that enters the energy.
  - So the method discovers an energy-relevant coarse-graining rather than the symmetry itself.
- **Some reduction is needed.** Raw 512-bin histograms without merging lose 15–20 points, because the histogram is too sparse for 46×46 sites.

## Limitations

- **The merge threshold (1.2) was chosen from a sweep evaluated on the same test images** (sweep values 0.6, 0.9, 1.2, 1.5). The results at each threshold (A / B):

  | Threshold | A | B |
  |---|---|---|
  | 0.9 | 0.66 | 0.93 |
  | 1.2 | 0.74 | 0.95 |
  | 1.5 | 0.79 | 0.92 |

  The raw NN-cross histogram involves no tuned threshold and reaches the same 0.74 / 0.95.
- **Two-class site classification (2-means) assumes a binary alloy.** For more species, k-means with k selected by BIC would be needed.
- **Only simulated images** are used, with the notebook's renderer.
- **Coarse parameter grids** (B has 15 cells): this tests discrimination, not continuous estimation.

## Reproduce

The code uses no `work/` paths, because all images are simulated.

| File | Role |
|---|---|
| `sim.py` | Kawasaki Monte Carlo with NN (w0) and NNN (w1) energies; STM rendering as in the notebook |
| `desc.py` | lattice detection from the image and all descriptors (`MERGE_Z` sets the merge threshold, default 1.2) |
| `evaluate.py` | scenarios A and B, nearest-library identification → `results/eval.json`; `--save-model` / `--model-dir` save / load the fitted state |
| `figures.py` | `results/accuracy.png` |

```bash
pip install numpy scipy scikit-learn numba matplotlib
python evaluate.py | tee results/eval_log.txt
python figures.py
MERGE_Z=0.9 python evaluate.py      # threshold sweep (overwrites results/eval.json)
python evaluate.py --save-model work/runs/2.6/models                          # also save the fitted state
python evaluate.py --model-dir work/runs/2.6/models --out /tmp/eval.json      # load it: no library simulation or fitting
```

## Model weights

No network. Several parts are fitted on the library images of each scenario, so they are saved in `work/runs/2.6/models/` (MERGE_Z = 1.2):

| File | Size | Content |
|---|---|---|
| `descriptors_A.npz` | 142 KB | scenario A: parameter grid; learned merge groups (512 ints, 14 groups); pixel-window scaler + 12 k-means centres (notebook baseline); 32 k-means centres on 5×5 site neighbourhoods; library mean descriptor per parameter value for all 8 descriptors |
| `descriptors_B.npz` | 152 KB | same for scenario B (16 groups) |
| `meta.json` | 1 KB | merge threshold, seeds, lattice settings, array definitions, distances |

Not stored, because it is recomputed per image: lattice detection and the per-image 2-means site classification.

`python evaluate.py --model-dir work/runs/2.6/models` loads them and only simulates and identifies the test images (2 min instead of 5). Loaded and freshly fitted runs both give exactly `results/eval.json` (0.74 / 0.95 for the learned merge).

Download: [2.6.zip](https://drive.google.com/file/d/1uunF1khjd6Scckyj8lC0K35RpvuZfkkN/view?usp=drive_link) (0.3 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the saved models. By hand: download the zip into this folder and run `unzip 2.6.zip`, or run `python download_weights.py`, which uses a local `2.6.zip` if one is present.
