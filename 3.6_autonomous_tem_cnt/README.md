# 3.6 Sample-Efficient Carbon Nanotube Characterization Using Autonomous TEM — survey-and-zoom agent with a reactor-log prior

An autonomous agent drives the `tem_sim` virtual TEM over a carbon-nanotube sample and estimates the distribution of tube diameters as instrument time accumulates. It starts from a prior predicted from the sample's reactor log, surveys at low magnification with a U-Net tube detector, zooms on each detected tube, and measures its diameter with a CNN regressor that also decides whether a tube is present. On the 25 unseen eval samples, the 1-Wasserstein distance to the true distribution falls from 1.787 nm (prior only, 0 s) to **0.808 nm after 480 s**. The pooled training distribution baseline scores 4.229 nm.

**Video (under 2 min):** https://youtu.be/bVSIT0UrhNk · **Slides:** [PDF](../docs/3.6_autonomous_tem_cnt.pdf), [PPTX](../docs/3.6_autonomous_tem_cnt.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/3.6_autonomous_tem_cnt.pdf)

## Challenge

Build an agent that chooses TEM imaging conditions and measurements so that it estimates the CNT diameter distribution of a sample in as little instrument time as possible. The score is the 1-Wasserstein distance (W1, nm) between the estimated and true diameter distributions, as a function of instrument time. Scoring uses the organisers' `score.py`.

## Data

- Simulator and API: https://github.com/cab-ucf/tem_sim (Python package `temtwin`, built from the Rust source).
- CNT samples: https://github.com/cab-ucf/tem_cnt_data (train S1–S33, eval S1–S25, encrypted test split, `score.py`).

Uses:
- training samples S1–S27 to generate training frames;
- S28–S33 as a held-out calibration set;
- eval S1–S25 for the reported results only.

The test split is encrypted and was not evaluated. This repository does not redistribute any data.

## Approach

1. **Prior from the reactor log** (`prior.py`). Kernel regression maps catalyst size, temperature, feed and time to the log-quantiles of the diameter distribution. The bandwidth (0.5) was chosen by leave-one-out on the training samples. Catalyst size alone correlates 1.00 with the median diameter.
2. **Survey** (`agent.py`). The agent takes low-magnification frames (1e4×, 0.5 s) on a spiral grid with 1.1 µm steps. A U-Net (ResNet18 encoder, `surv.pt`) segments the tubes, and the mask is skeletonised. Each skeleton component of at least 12 px gets one zoom at its middle pixel.
3. **Stage correction** (`common.goto`). The stage misses its target by about 25 nm. After each move the agent reads back the actual stage position and applies an image shift to cancel the residual, which brings the error to about 1 nm.
4. **Zoom measurement** (`models.py`). The agent takes a high-magnification frame (1.2e5×, 1 s) and keeps the central 256² crop. A ResNet18 (`Diam2`, `diam2.pt`) outputs a diameter, its uncertainty σ and a tube-present logit. A measurement is kept if σ < 0.25 and p(present) > 0.5.
5. **Estimate.** The estimate blends the prior with the n kept diameters, with weights K/(K+n) and n/(K+n). K = 20 was chosen on the calibration samples (S28–S33) before the agent was run on eval.
6. **Training data** (`gen.py`, `gen_hard.py`).
   - Survey and zoom frames come from the simulator on S1–S27, with labels taken from the known tube geometry.
   - "Hard" examples come from running the agent pipeline itself on S1–S27: 1273 zooms, of which 496 contain a tube. Training the presence head on them was essential.
   - Without that head, about 80 % of zooms contained no tube, but the regressor still reported a diameter (about 1.2 nm). The first agent therefore got *worse* with more instrument time.
7. **Negative result.** A hand-crafted wall-profile measurement (`measure.py`, checked by `val_measure.py`) had a mean absolute error of 3.27 nm with oracle placement. The CNN regressor reaches 0.36 nm MAE, with 92 % of measurements within 1 nm.

## Results vs baseline

Eval split (25 samples never used for training or tuning). W1 in nm, mean over samples.

| Instrument time | Agent, K = 20 (pre-registered, headline) | Agent, K = 2 (chosen after seeing eval; reference only) |
|---|---|---|
| 0 s (reactor-log prior only) | 1.787 | 1.787 |
| 15 s | 1.658 | 1.193 |
| 60 s | 1.416 | 0.884 |
| 120 s | 1.242 | 0.725 |
| 240 s | 1.023 | 0.618 |
| **480 s** | **0.808** | 0.535 |

| Baseline | W1 (nm) |
|---|---|
| Pooled training distribution | 4.229 |
| Reactor-log prior (our step 1, 0 s) | 1.787 |

- The table is computed with the challenge's quantile W1 (`common.w1`). Running the organisers' `score.py` on the exported estimates gives 1.787 (0 s), 0.809 (480 s, K = 20) and 0.536 (480 s, K = 2).
- At 480 s the agent improves on its own prior for **25 of 25** eval samples, by 55 % on average at K = 20. It makes 61 measurements on average by 480 s.
- **About K.** On the calibration samples the prior was already very good (W1 0.341), so K = 20 won there (0.341 → 0.223 at 480 s). On eval the prior is much worse, and trusting the measurements more (K = 2) would have been better. Because K = 2 was picked after seeing eval, **K = 20 is the headline number**.

Figures: `results/look_S4.png` (survey frame) and `results/look_tube.png` (zoomed tube).

## Limitations

- **Bad prior and few accepted measurements give the worst samples.**
  - S15 goes from 5.51 to 2.02 at K = 20; its measurements are good (0.54 at K = 2), but the prior dominates.
  - S16 goes from 3.53 to 1.91.
  - S1 goes from 2.12 to 2.01, with 17 of 140 zooms kept.
  - S5 goes from 1.06 to 1.04, with 11 zooms kept.
- **Only 39 % of zooms pass the filter** (median 49 kept per sample).
- **Accepted measurements can be biased.** On S1, S5 and S8, K = 2 is worse than K = 20. Those measurements are probably biased toward the tube kinds the survey network detects most easily, so secondary tube kinds are under-sampled.
- **K is fixed.** A better rule would set K from the disagreement between the prior and the measurements, e.g. a two-sample test or a Bayesian mixture update.
- **The test split was not evaluated** (it is encrypted).

## Reproduce

`work/` is a local root that holds:
- the cloned organiser repositories;
- generated training data;
- the checkpoints.

Paths are relative, so run the scripts from this folder with `work/` placed (or linked) next to them.

| Path expected by the code | Content |
|---|---|
| `work/repos/tem_cnt_data/` | clone of the `tem_cnt_data` repository (`train/`, `eval/`, `score.py`) |
| `work/runs/3.6/` | generated frames (`gen_S*.npz`, `hard_S*.npz`), priors and checkpoints (`surv.pt`, `diam.pt`, `diam2.pt`) |
| `work/weights/torch/` | torchvision/timm cache for ImageNet encoder weights |

| File | Role |
|---|---|
| `common.py` | paths, sample loading, truth quantiles, W1, `goto` with stage correction |
| `prior.py` | pooled and reactor-log priors (baselines), scored with `score.py` |
| `gen.py` | simulated survey and zoom training frames from S1–S27 |
| `gen_hard.py` | hard examples from the agent's own survey → detect → zoom pipeline |
| `models.py` | survey U-Net, diameter regressor, and `Diam2` (diameter + presence) training |
| `agent.py` | the autonomous agent; writes per-sample traces and W1 at each time checkpoint |
| `export.py` | rebuilds the estimates at time T and blend K from the traces → `score.py`-compatible `.npz` |
| `measure.py`, `val_measure.py` | hand-crafted measurement (negative result) and its oracle check |
| `results/` | per-sample agent traces (`agent_eval_*.json`, `agent_train_*.json` for calibration), `val_measure.json`, figures |

Run order:

```bash
pip install ./work/repos/tem_sim/py            # temtwin (needs a Rust toolchain)
python prior.py                                 # baselines: pooled 4.229, reactor-log 1.787
python gen.py 40 150                            # 40 survey + up to 150 zoom frames per training sample
python models.py surv                           # -> work/runs/3.6/surv.pt
python models.py diam                           # -> work/runs/3.6/diam.pt (needed by gen_hard.py)
python gen_hard.py 25                           # 25 survey frames per sample; hard examples -> hard_S*.npz
python models.py diam2                          # -> work/runs/3.6/diam2.pt (final regressor + presence head)
python agent.py train S28,S29,S30,S31,S32,S33   # calibration (choose K)
python agent.py eval S1,S8,S15,S22              # repeat for the remaining eval samples
python export.py 480 20                         # -> results/est_eval_t480_K20.npz
python work/repos/tem_cnt_data/score.py results/est_eval_t480_K20.npz work/repos/tem_cnt_data/eval
```

Requirements: Python 3.11+, PyTorch with CUDA, `segmentation_models_pytorch`, `timm`, `numpy`, `scipy`, `scikit-image`, and `temtwin` (from `tem_sim`).

## Model weights

The final agent needs two checkpoints in `work/runs/3.6/`:

| Checkpoint | Size | Role |
|---|---|---|
| `surv.pt` | 57.4 MB | survey U-Net (ResNet18 encoder) |
| `diam2.pt` | 44.8 MB | zoom regressor with presence head (final) |

`diam.pt` (44.8 MB) is the earlier regressor without a presence head. It is needed only to regenerate the hard examples with `gen_hard.py`.

Download: [3.6.zip](https://drive.google.com/file/d/1_eO_Wm3yzKbK6XR2yPPkpuhcUGwbtWlm/view?usp=drive_link) (147 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 3.6.zip`, or run `python download_weights.py`, which uses a local `3.6.zip` if one is present.
