# 2.8 Atomic structure from STEM images — CNN-guided template retrieval

We recover the full crystal structure (lattice, species, fractional coordinates) of a 2D material from one simulated STEM image and its chemical formula. A ResNet34 reads the lattice, atom count and structural prototype from the image. These predictions select a template structure from the training set among candidates with the same formula or the same anonymous stoichiometry. The template's species are then substituted and its atomic heights adapted to the new chemistry. On the 352-image test split, scored locally with the official StructureMatcher settings, the pipeline reaches a **match rate of 0.966, RMS 0.076 (normalised) and MAE(a) 0.141 Å**. The formula-only baseline reaches 0.645 / 0.107 / 0.458 Å. Both challenge targets (MAE(a) < 0.3 Å, RMS < 0.1) are met.

**Video (under 2 min):** https://youtu.be/4cPFgqDCdxU · **Slides:** [PDF](../docs/2.8_structure_from_stem.pdf), [PPTX](../docs/2.8_structure_from_stem.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/2.8_structure_from_stem.pdf)

## Challenge

- **Input:** 256x256 simulated STEM images of C2DB 2D materials, plus the chemical formula of each sample.
- **Output:** lattice a, b, c, alpha, beta, gamma, species and fractional coordinates, written as jarvis-leaderboard AtomGen files (`id,target,prediction`, POSCAR strings).
- **Targets:** MAE(a) < 0.3 Å and RMSD < 0.1.
- **Metric:** our reimplementation of `atombench_inverse/scripts/scripts_consolidated/compute_metrics.py`. It runs pymatgen `StructureMatcher(stol=0.5, ltol=0.3, angle_tol=10)` on primitive, Niggli-reduced cells and reports the match rate and mean `get_rms_dist`. `get_rms_dist` is normalised by (V/n)^(1/3), so it is not in Å. We report this leaderboard quantity and, separately, the value converted to Å.

## Data

- Hugging Face dataset [`knc6/microscopygpt-c2db-stem`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem): 3155 train and 352 test images. The formula is in each sample's question text.
- No data is redistributed. `run.sh` downloads the dataset.

Dataset properties that shaped the method:

| Finding | Consequence |
|---|---|
| Every structure is a 1x1x1 cell viewed along (0 0 1). Most of c is vacuum (15–28 Å). | c and z are not visible in a top-view image and must come from chemistry. |
| Every test formula has a training structure with the same anonymous stoichiometry (e.g. ABC2). 55% of test formulas appear in train exactly. | Template retrieval always has candidates. |
| C2DB holds several polymorphs per formula. | Retrieval by formula alone picks the right structure only 38% of the time. |
| The 3155 training structures collapse into 75 anonymous prototypes (StructureMatcher `fit_anonymous`). | Choosing the prototype is a 75-class classification problem. |

## Approach

1. **Image CNN** (`cnn.py`): ImageNet-pretrained timm ResNet34 with a 1-channel input.
   - A regression head predicts a, b, c, gamma and n_atoms (Smooth-L1 loss, flip and noise augmentation, flip test-time augmentation).
   - An optional 75-way prototype classification head is enabled with `--cls_w 0.5`. It improves the prototype choice but hurts lattice regression. We therefore train two model families, two seeds each: regression outputs come from `cls_w=0` and prototype log-probabilities from `cls_w=0.5`.
2. **Candidate retrieval** (`retrieval.py`): the candidates are all training structures with the same reduced formula, plus all with the same anonymous formula. For anonymous matches, species are substituted by stoichiometric role. Ties are broken by elemental similarity (group, row, electronegativity, radius).
3. **Image-guided choice** (`select_eval.py`): each candidate is scored as weighted |Δa| + |Δb| + |Δγ| + |Δn_atoms| against the CNN prediction, plus 0.3 × chemical substitution cost, minus λ·log p(prototype) with λ = 3. The lowest score wins.
4. **Chemistry adaptation** (`refine_z.py`): each atom's z offset from the slab centre is scaled by the ratio of the new element's covalent radius to the template element's. The vacuum is kept, and a, b are taken from the template. Blending in the CNN-predicted lattice gave the same RMS but a lower match rate.

A simple HAADF forward model with normalised cross-correlation (`forward.py`) was tried for physics-based re-ranking. It did not match the dataset generator closely enough (NCC < 0.5), so it is not part of the final pipeline.

## Results vs baseline

**Test split** (352 images; models trained on all training data; scored locally with the official matcher settings):

| Variant | Match rate | RMS (normalised) | MAE a (Å) |
|---|---|---|---|
| Baseline: first candidate by formula (no image) | 0.645 | 0.107 | 0.458 |
| **Final pipeline** (2 regression + 2 prototype CNNs) | **0.966** | **0.076** | **0.141** |
| Challenge target | – | < 0.1 | < 0.3 |

- Test CNN MAE: a 0.15 Å, b 0.14 Å, c 0.62 Å, gamma 1.5°, n_atoms 0.50.
- RMS converted to Å (normalised × (V/n)^(1/3)): median 0.13 Å, mean 0.31 Å; 42% of structures are below 0.1 Å.

**Validation ablation** (10% of train held out; models trained on the other 90%):

| Variant | Match rate | RMS (normalised) | MAE a (Å) |
|---|---|---|---|
| First candidate by formula (no image) | 0.616 | 0.097 | 0.465 |
| + image-guided choice (regression only) | 0.971 | 0.079 | 0.118 |
| + prototype log-probabilities (λ = 3) | 0.978 | 0.068 | 0.122 |
| + per-atom z adaptation (**final**) | **0.978** | **0.065** | **0.123** |
| Oracle: true lattice | 0.975 | 0.081 | 0 |
| Oracle: true lattice + true z | 0.987 | 0.058 | 0 |
| Oracle: true lattice + true in-plane xy | 0.975 | 0.042 | 0 |

Validation CNN MAE: a 0.14 Å, b 0.16 Å, c 0.66 Å, gamma 1.4°, n_atoms 0.51; prototype accuracy 75%. The oracle rows show that almost none of the remaining error comes from the lattice. It splits between the in-plane prototype choice (the true in-plane xy roughly halves the RMS) and the atomic heights (z, thickness).

Files in `results/`:
- `AI-AtomGen-c2db_stem_structure-test-rmse.csv`: predicted POSCAR structures. `predict.py` also writes a `.csv.zip` of it for the leaderboard.
- `AI-AtomGen-c2db_stem_structure_a-test-mae.csv`: predicted lattice parameter a.
- `test_metrics.json`: the test metrics above.
- `select_eval.jsonl`: the validation variants.
- Figure: [`results/examples.png`](results/examples.png).

## Limitations

- RMS < 0.1 is met for the leaderboard's normalised RMS. If the target is meant in literal Å, the mean (0.31 Å) does not meet it, although the median (0.13 Å) is close.
- The method retrieves templates, so it cannot produce a prototype that is absent from the training set.
- Atomic heights come from a covalent-radius heuristic, not from the image.
- The metric is a local reimplementation of the organisers' script, not an official leaderboard score.

## Reproduce

| File | Role |
|---|---|
| `data.py` | Data loading, answer parsing, POSCAR writer, official-style metrics |
| `protos.py` | Assigns the 75 anonymous prototypes to training structures → `results/proto_ids_train.npy` |
| `cnn.py` | Image → lattice / n_atoms / prototype CNN. Trains and saves the checkpoint and its test predictions. |
| `retrieval.py` | Formula and prototype candidates, species substitution |
| `select_eval.py` | Candidate scoring; validation variants → `results/select_eval.jsonl` |
| `refine_z.py` | Covalent-radius z adaptation |
| `predict.py` | Final pipeline → submission files and `results/test_metrics.json` |
| `forward.py` | Exploratory HAADF forward model (not used in the final pipeline) |
| `run.sh` | End-to-end script |
| `environment.yml`, `Dockerfile` | Environment |

`work/` (not in the repo) holds the downloaded data and the checkpoints. Both paths can be overridden:

- `work/data/2.8_stem_structure/hf/`: the Hugging Face dataset (environment variable `STEM_DATA`, default `work/data/2.8_stem_structure`).
- `work/runs/2.8/`: checkpoints `full_*.pt` / `val_*.pt` and per-model predictions `pred_test_*.npy` / `pred_val_*.npy` (environment variable `STEM_RUNS`).

Run order (inside this folder; `run.sh` runs all of it):

```bash
conda env create -f environment.yml && conda activate stem28
python -c "from huggingface_hub import snapshot_download as d; import data as S; d('knc6/microscopygpt-c2db-stem', repo_type='dataset', local_dir=S.D + '/hf')"
python protos.py
for s in 0 1; do
  python cnn.py --full --cls_w 0.0 --seed $s    # lattice / n_atoms regressors
  python cnn.py --full --cls_w 0.5 --seed $s    # + prototype classifier
done
python predict.py
```

For the validation ablation, run `cnn.py` without `--full`. It trains on 90% of train and writes `pred_val_<name>_w<cls_w>_s<seed>.npy`. Then run `select_eval.py <comma-separated tags>` (and `refine_z.py` for the z variant), which appends to `results/select_eval.jsonl`.

The full run takes about 45 minutes on one 12 GB GPU. The Dockerfile (`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`) installs the same dependencies, sets `STEM_DATA=/data` and runs `run.sh`. Requirements: Python 3.12, PyTorch, timm, numpy, pandas, pyarrow, pillow, pymatgen, jarvis-tools, huggingface_hub, matplotlib, and a CUDA GPU.

## Model weights

The final pipeline uses four ResNet34 checkpoints, written by `cnn.py --full` to `work/runs/2.8/`:

| Checkpoint | Role | Size |
|---|---|---|
| `full_resnet34_w0.0_s0.pt` | Lattice / n_atoms regressor, seed 0 | 85.4 MB |
| `full_resnet34_w0.0_s1.pt` | Lattice / n_atoms regressor, seed 1 | 85.4 MB |
| `full_resnet34_w0.5_s0.pt` | Prototype classifier, seed 0 | 85.4 MB |
| `full_resnet34_w0.5_s1.pt` | Prototype classifier, seed 1 | 85.4 MB |

`val_resnet34_s0.pt` (85.4 MB) is the 90%-train model used only for the validation ablation. `predict.py` consumes the cached per-model predictions (`pred_test_*.npy`) that `cnn.py` writes next to each checkpoint.

Download: [2.8.zip](https://drive.google.com/file/d/14_IVe94BLX_P7Xe0dImD7IvENI9yusyN/view?usp=drive_link) (428 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 2.8.zip`, or run `python download_weights.py`, which uses a local `2.8.zip` if one is present.
