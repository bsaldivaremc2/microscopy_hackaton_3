# 1.8 Segmentation Quality Assessment Without Ground Truth — ranking candidate segmentations by consensus and learned shape cues

Given several candidate segmentations of the same image or tomogram, we rank them without ground truth. On the 2D FIB-SEM set, a two-stage ranker puts the proofread segmentation first in 89 % of images (random 24 %), recovers the whole quality order in 73 % (random 4 %) and finds the worst candidate in 93 %. On cryo-ET vesicles, consensus Dice ranks the 8 predictions with Spearman 0.82 against the ground-truth Dice (random 0.00). A per-pixel disagreement map shows where to look, and image-level disagreement orders the review queue.

**Video (under 2 min):** https://youtu.be/qFokcvvmbuI · **Slides:** [PDF](../docs/1.8_segmentation_qa.pdf), [PPTX](../docs/1.8_segmentation_qa.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.8_segmentation_qa.pdf)

## Challenge

Rosalind Franklin Institute. Assess segmentation quality and flag likely errors without ground-truth labels: rank all predictions given for each image or tomogram, provide quality metrics and/or spatial maps of probable errors, and a strategy to prioritise expert review.

## Data

Not redistributed. Organisers' Zenodo records:
- 2D in-process cryo-PFIB SEM images of lamella milling, [10.5281/zenodo.24786597](https://zenodo.org/records/24786597): 169 images (1024×1536, 7 batches), 4 candidate label maps each (classes 0, 1, 2, 4), and `key.csv` naming which candidate is the proofread map and which are model 1–3. A second set of 169 images is held back by the organisers.
- Cryo-ET synaptic vesicles, [10.5281/zenodo.24830753](https://zenodo.org/records/24830753): 47 tomograms (100×512×512) with 8 binary predictions each; ground truth for 5 tomograms.
- The placenta sCT set (record 24831145) was not used.

## Approach

**2D: what "quality" means.** The proofread map is the best candidate. The three models are not consistently ordered (the order model 1 < 2 < 3 holds in 1 % of images), so each image's true order is the mIoU of each model to the proofread map. `key.csv` is used only to evaluate.

- **Ground-truth-free features per candidate** (`features.py`):
  - consensus: mean mIoU with the other candidates; fraction of pixels no other candidate agrees with;
  - shape and topology per class: area, connected components, tiny fragments, holes, boundary roughness;
  - image evidence: mean image gradient on the candidate's class boundaries;
  - each also relative to the image's mean, so candidates of one image are compared with each other.
- **Ranker** (`rank.py`): LightGBM lambdarank, validated leave-one-batch-out over the 7 batches (3 seeds averaged).
- **Two-stage final ranking:** the ranker picks the best candidate; consensus orders the remaining three. Consensus ranks the models among themselves better than the ranker (Spearman 0.90 vs 0.79), while the ranker is much better at spotting the proofread map.
- **Spatial map:** per-pixel disagreement among the candidates. **Review priority:** images ordered by mean disagreement.

**Cryo-ET** (`cryo.py`): with 5 labelled tomograms there is nothing to train on, so the scores are unsupervised:
- consensus Dice with the other 7 predictions;
- lone and minority voxels;
- tiny fragments;
- fraction of foreground in vesicle-like (compact, sphere-sized) components;
- a fixed rank-average of these.

The 5 ground-truth tomograms are used only to evaluate.

## Results vs baseline

**2D FIB-SEM**, 169 images, leave-one-batch-out:

| Ranker | Proofread ranked 1st | Worst found | Spearman | Whole order right | mIoU lost by the pick |
|---|---|---|---|---|---|
| Random (20 draws) | 0.244 | 0.239 | −0.01 | 0.036 | 0.057 |
| Consensus mIoU | 0.278 | 0.834 | 0.563 | 0.249 | 0.024 |
| Fewest tiny fragments | 0.420 | 0.550 | 0.379 | 0.166 | 0.022 |
| Edge alignment | 0.172 | 0.485 | 0.266 | 0.083 | 0.036 |
| LightGBM ranker | 0.894 | 0.852 | 0.862 | 0.592 | 0.005 |
| **Two-stage (final)** | **0.894** | **0.929** | **0.882** | **0.728** | **0.005** |

- **Review priority:** image-level disagreement correlates with the error of the worst model in the image (Spearman 0.74). Reviewing the top 10 / 20 / 30 % of images catches 14 / 27 / 35 of the 47 images in which some model is below 0.9 mIoU.
- **Examples:** [`results/example_hard.png`](results/example_hard.png) and [`results/example_easy.png`](results/example_easy.png) show the image, the 4 candidates with true and predicted rank, and the disagreement map.

**Cryo-ET**, 5 ground-truth tomograms, 40 predictions, true Dice 0.79–0.90:

| Score | Spearman (mean of 5) | Best picked | Dice lost by the pick | Worst found |
|---|---|---|---|---|
| Random (50 draws) | 0.00 | 0.12 | 0.044 | 0.13 |
| **Consensus Dice (final)** | **0.819** | 0.40 | **0.008** | 0.20 |
| Fewest lone voxels | 0.458 | 0.40 | 0.031 | 0.20 |
| Vesicle-like fraction | 0.333 | 0.20 | 0.038 | 0.20 |
| Fewest tiny fragments | 0.209 | 0.00 | 0.077 | 0.20 |
| Rank-average of the four | 0.651 | 0.40 | 0.009 | 0.40 |

The full ranking of the 8 predictions for all 47 tomograms is in `results/cryo_ranking.csv`, and the tomogram review order in `results/cryo_review.csv`.

## Limitations

- **The ranker partly learns what the proofread map looks like.** Without consensus features it still ranks the proofread map first in 88 % of images. That is valid for the organisers' held-back set, which has the same structure. For data without a proofread candidate, the consensus part is what transfers.
- **The cryo-ET score was chosen on the same 5 tomograms used for evaluation,** among the variants listed, so its numbers are optimistic. With only 5 groups the spread is large.
- **The hand-made vesicle-shape priors did not help.**
- **The 5 cryo ground-truth tomograms span a narrow quality range** (mean Dice 0.84–0.85), too narrow to test the tomogram-level review order.

## Reproduce

| File | Role |
|---|---|
| `common.py` | paths and loaders (`work/data/1.8_segqa/…`) |
| `features.py` | 2D candidate features and disagreement maps → `work/runs/1.8/` |
| `rank.py` | rankers, leave-one-batch-out evaluation → `results/rank_eval.json`, `results/ranking_fib.csv`; saves fold models to `work/runs/1.8/models/`, `--model-dir` loads them instead of fitting |
| `figures.py` | 2D example figures |
| `cryo.py` | cryo-ET scores, evaluation and ranking → `results/cryo_*.{json,csv}` |

```bash
# work/data/1.8_segqa/: data.csv, key.csv, labels.csv; data.zip extracted to fibsem/;
#                       CryoET_Synaptic_Vesicle.zip extracted to cryo/
python features.py && python rank.py && python figures.py
python cryo.py
```

Requirements: Python 3.10+, numpy, scipy, pandas, pyarrow, scikit-learn, lightgbm, tifffile, matplotlib.

## Model weights

Saved to `work/runs/1.8/models/` (33 MB) by every `rank.py` run, in LightGBM text format (no pickle; each file stores its feature order). Loading them reproduces `results/rank_eval.json` and `results/ranking_fib.csv` exactly.

| Files | Count | Size | What |
|---|---|---|---|
| `all_b<batch>_s<seed>.txt` | 21 | 11 MB | Full-feature ranker, one per held-out batch (1–7) and seed (0–2); produces the "LightGBM ranker" and "Two-stage" rows |
| `nocons_b<batch>_s<seed>.txt` | 21 | 11 MB | Ranker without consensus features (Limitations, 88 %) |
| `conly_b<batch>_s<seed>.txt` | 21 | 11 MB | Ranker with consensus features only |

```bash
python rank.py --model-dir work/runs/1.8/models    # same results/rank_eval.json and ranking_fib.csv, no fitting
```

For new images (e.g. the organisers' held-back set), compute features with `features.py` and call `rank.score_new(F)`: it averages the 21 `all_*` models and applies the two-stage rule. The cryo-ET part has no fitted parameters: its scores and thresholds are fixed in `cryo.py`.

Download: [1.8.zip](https://drive.google.com/file/d/1VuVNHfpciVbyQe6ALpva4bA67RWUYKjN/view?usp=drive_link) (34 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the saved models. By hand: download the zip into this folder and run `unzip 1.8.zip`, or run `python download_weights.py`, which uses a local `1.8.zip` if one is present.
