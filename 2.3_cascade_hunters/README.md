# 2.3 Cascade hunters (magic-angle graphene STM) — CNN trained on the organisers' pseudo-experiment generator

We identify the theory parameters (twist angle θ, dielectric screening ε, tunnelling ratio w0/w1) behind a simulated STM dI/dV cascade of magic-angle twisted bilayer graphene. A ResNet18 classifier over the 86 grid cascades is trained on an unlimited stream of pseudo-experiments from the organisers' own forward model. It is combined with a decision rule that maximises the expected near-hit score. On the 60 dev pseudo-experiments, under the official scorer, it reaches a **weighted near-hit rate of 1.000 (all exact hits)**, against 0.833 for the organisers' correlation-matcher baseline. On 3000 fresh synthetic held-out items it also scores 1.000 at every difficulty level.

**Video (under 2 min):** https://youtu.be/zKfNKqTPzfs · **Slides:** [PDF](../docs/2.3_cascade_hunters.pdf), [PPTX](../docs/2.3_cascade_hunters.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/2.3_cascade_hunters.pdf)

## Challenge

- **Scored task (task 2):** for each of 240 test pseudo-experiments, identify the theory grid point (θ, ε, w0/w1).
  - The pseudo-experiments are theory cascades passed through the organisers' STM forward model with 4 distortion profiles (noisy-tip, warm-broad, miscalibrated, mixed) at 3 levels (easy ×0.5, medium ×1, hard ×2).
  - The grid has 86 IPT theory cascades: θ 1.00–1.10° in 0.02° steps, ε 4–10, w0/w1 ∈ {0.7, 0.8, 0.9}.
- **Metric:** near-hit rate (|Δθ| ≤ 0.02°, |Δε| ≤ 1, same w0/w1), weighted easy 1 : medium 2 : hard 3.

## Data

- Organisers' code: repository [`omniscale-ai/cascade-hunters`](https://github.com/omniscale-ai/cascade-hunters), cloned and installed in editable mode (`pip install -e`).
- Data: Hugging Face dataset [`omniscale-ai/cascade-hunters`](https://huggingface.co/datasets/omniscale-ai/cascade-hunters) (289 MB). It holds the theory cascades, the dev/test pseudo-experiments and the digitised real panels.
- Training data is generated on the fly with the organisers' generator, so no extra data is needed. Nothing is redistributed.

## Approach

1. **Unlimited training data** from the organisers' generator (`pseudo_set.params_for` + `make_pseudo`). Each item has a random grid cascade, profile, level, jitter 0.7–1.3 and random seed. Generation takes about 8 ms per item, in DataLoader workers. The test set comes from the same generator with a secret seed, so there is no distribution shift.
2. **Input encoding:** the gate columns that are kept are placed on the full 101-column nominal gate grid (188 bias points). There are 3 channels:
   - column-normalised dI/dV;
   - its log;
   - a mask of present columns (miscalibrated gates remove or shift columns).
3. **Model:** ImageNet-pretrained ResNet18 (timm, 3-channel input). Trained with 86-way cross-entropy (label smoothing 0.05) for 12k steps at batch size 64.
4. **Decision rule:** pick the grid point whose near-hit neighbourhood holds the most posterior mass, and break ties by the point's own probability. Without the tie-break, the rule picked near-but-wrong neighbours and the exact-hit rate dropped to about 5%. The reported sigmas come from the posterior spread.

## Results vs baseline

| Set | Organisers' baseline (correlation matcher) | Ours |
|---|---|---|
| Synthetic held-out, 720 items (60 per level × profile) | 0.819 weighted near (hard 0.70; hard miscalibrated 0.43, hard mixed 0.37) | **1.000** |
| Fresh synthetic held-out, 3000 items | – | near **1.000**, exact **1.000** at every level |
| Dev, 60 items (official scorer) | 0.833 | **1.000** (exact 1.0, mean Δθ = Δε = 0, 2σ coverage 1.0) |
| Test, 240 items | 0.842 (published) | predictions in `results/submission_test.csv`; max posterior ≥ 0.948 on every item |

The baseline's score on our synthetic held-out set (0.819) is close to its published test score (0.842), so the held-out set is a fair proxy for the test. Test labels are hidden, so we report no test score for our model.

Files in `results/`:
- `eval.json`: held-out and dev scores.
- `submission_test.csv`: test predictions (`id, theta, eps, w0w1` + sigmas).
- `real_fits.json`: exploratory real-data fits (see below).

### Exploratory, not scored: real STM panels (task 3)

`real.py` fits digitised real cascades blind. Each panel is converted to filling with its own gate calibration, resampled onto the generator grid, and scored by the CNN and by the baseline matcher. The authors' twist angle is compared only after the fit.

| Panel | CNN top (p) | Baseline top (r) | Authors' θ |
|---|---|---|---|
| Wong et al. 2020, fig. 1c low-res | θ1.02 w0.7 ε4 (0.13) | θ1.00 w0.9 ε6 (0.08) | 1.06 |
| Wong et al. 2020, fig. 1c high-res | θ1.02 w0.7 ε4 (0.12) | θ1.02 w0.9 ε4 (0.16) | 1.06 |
| Oh et al. 2021, fig. 1c | θ1.00 w0.8 ε10 (0.18) | θ1.00 w0.7 ε8 (0.29) | 1.13 |
| Choi et al. 2021, fig. 4a | θ1.00 w0.8 ε10 (0.06) | θ1.00 w0.7 ε10 (0.18) | 1.06 |
| Zhang et al. 2026, fig. 1b (planar tunnelling) | θ1.00 w0.7 ε8 (0.05) | θ1.00 w0.7 ε4 (0.06) | 1.06 |

- Real data is out of distribution. Posteriors are diffuse (≤ 0.18, compared with about 0.95 on pseudo-experiments), and the baseline correlations are weak.
- The two Wong 2020 resolutions give the same top point. Wong 2020 and Oh 2021, which are the same device according to the organisers, do not agree.
- The fits sit at θ ≈ 1.03–1.04° (posterior mean), below the measured 1.06–1.13°. This is consistent with the organisers' note that IPT narrows the pinned windows and makes resets earlier, which biases θ and ε read off IPT fits.

## Limitations

- The perfect scores hold because training and test come from the same simulator. The model has learned the forward model, not real-device physics.
- The real-data fits above are unconstrained. A credible task 3 would need feature-level fitting (pinned-window widths, reset positions, branch energies), comparison with the QMC reference, and off-grid solver runs.

## Reproduce

| File | Role |
|---|---|
| `common.py` | Generator wrapper, input encoding, decision rule, submission rows |
| `train.py` | On-the-fly training with synthetic and dev validation → `work/runs/2.3/r18.pt` |
| `predict.py` | Test predictions → `results/submission_test.csv` |
| `real.py` | Exploratory real-panel fits → `results/real_fits.json` |

`work/` (not in the repo) holds the downloaded data and the checkpoint:

- `work/data/2.3_cascade/hf/`: the Hugging Face dataset (exported as `CASCADE_HUNTERS_DATA`).
- `work/repos/cascade-hunters/`: the organisers' repository, installed with `pip install -e`, which provides the `cascade_hunters` package.
- `work/runs/2.3/r18.pt`: the trained checkpoint.

Run order (inside this folder):

```bash
git clone https://github.com/omniscale-ai/cascade-hunters work/repos/cascade-hunters && pip install -e work/repos/cascade-hunters
huggingface-cli download omniscale-ai/cascade-hunters --repo-type dataset --local-dir work/data/2.3_cascade/hf
python train.py            # 12k steps x 64, about 10 min on one GPU
python predict.py          # -> results/submission_test.csv
python real.py             # optional, exploratory task 3
```

Requirements: Python 3, PyTorch, timm, numpy, scipy, the `cascade_hunters` package, and a CUDA GPU.

## Model weights

| Checkpoint | Role | Size |
|---|---|---|
| `r18.pt` | ResNet18 86-way classifier (only model needed) | 45.0 MB |

Place it in `work/runs/2.3/`.

Download: [2.3.zip](https://drive.google.com/file/d/15IAvTyMkHW_GS6TmLD4HvMBnFaXpZVT7/view?usp=drive_link) (45 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 2.3.zip`, or run `python download_weights.py`, which uses a local `2.3.zip` if one is present.
