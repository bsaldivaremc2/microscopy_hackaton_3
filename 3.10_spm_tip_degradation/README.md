# 3.10 SPM tip degradation detection (streaming) — causal CNN+GRU line detector

We detect AFM/SPM tip degradation while the scan is still running, one line at a time, and classify the failure mode. A strictly causal 1D-CNN + GRU network reads each new trace/retrace line pair and outputs a degradation probability, class probabilities and the tip apex radius. It is trained on synthetic scans from the organisers' digital twin plus the public training scans. The final detector averages the logits of two such networks. On the 50 public validation scans, run through the official streaming harness, it reaches **mean / median latency 105.5 / 13 lines and macro-F1 0.76**. The organisers' baseline reaches 409 / 358 lines and macro-F1 0.10.

**Video (under 2 min):** https://youtu.be/EtD9srTGiPw · **Slides:** [PDF](../docs/3.10_spm_tip_degradation.pdf), [PPTX](../docs/3.10_spm_tip_degradation.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/3.10_spm_tip_degradation.pdf)

## Challenge

- **Task:** a streaming detector `Detector(scan_info).step(y, trace, retrace) -> (p_deg, class_probs[5])` that must be strictly causal. The harness audits this by intervention. `finalize()` may return the tip radius per line and a surface.
- **Classes:** 0 clean, 1 gradual blunting, 2 abrupt fracture, 3 double tip, 4 debris pickup.
- **Official scoring:**
  - The threshold τ is the smallest value with a false-alarm rate (FAR) ≤ 5% on the pooled train+val clean scans.
  - Latency is ŷ0 − y0. A missed or premature trigger counts as N − y0.
  - Macro-F1 over the 5 classes: class 0 if there is no trigger, else the argmax over classes 1–4 on the last line.
  - Secondary metrics: radius RMSE (classes 1–2) and surface RMSE.

## Data

- The organisers' challenge package ([Auburn Box zip](https://auburn.box.com/shared/static/zx0ykai4grtyyp7w9atx21nwoxdhcuyn.zip), 1.68 GB) contains:
  - the digital twin (line-by-line Villarrubia dilation with drift, bow, 1/f line noise and parachuting confounders);
  - gated per-line `.afmr` scan containers (150 train / 50 val; 1024x1024 trace + retrace at 1 or 5 nm/px);
  - label manifests (class, onset y0, first observable line, tip parameters);
  - the evaluation harness (`code/evaluation/score.py`).
- The 200 public scans are balanced over class and pixel size.
- Used here: the twin, to generate 2000 synthetic training scans, and the 150 train scans, read through the gated streamer, for training. The 50 val scans are used for evaluation.
- No data is redistributed.

## Approach

- **Synthetic data** (`gen.py`): scans from the organisers' twin covering analytic surfaces, all 5 classes, 1 and 5 nm/px, and sampled confounders. For each scan we record the first observable line (> 0.3 nm deviation from a clean tip, as defined in the manifest) and the radius per line.
- **Per-line features** (`model.py`), computed causally:
  - min(trace, retrace) and trace − retrace, each with the line median removed, plus the x-gradient, asinh-compressed;
  - per-line autocorrelation (lags 1–64), which mainly improved fracture detection.
- **Network:** a 1D CNN encodes a window of the 4 most recent lines (mean/max/std pooling), and a GRU carries state across lines. Heads predict the degradation logit, class logits (1–4) and log apex radius.
- **Loss** (`train.py`), four terms:
  - per-line BCE, with lines counted as degraded from the first observable line;
  - softplus(max logit) on clean scans and pre-onset lines, which penalises false alarms and premature triggers;
  - class cross-entropy after onset;
  - radius Smooth-L1.
- **Streaming** (`detector.py`): the same networks run one line at a time on CPU, keeping a 4-line buffer and the GRU state.
  - Final ensemble: logit mean of `det_v3` and `det_v4`, τ = 0.695 (pooled train+val calibration).
  - `finalize()` returns a non-decreasing radius per line.
- **Negative finding:** double tips stay the hardest class. Several never exceed the 0.3 nm observability threshold, but they still count in latency.

## Results vs baseline

Public validation (50 scans). τ is calibrated on pooled train+val clean scans, as in the official rules.

| Detector | τ | Latency mean / median (lines) | Valid / premature / missed | Macro-F1 | Radius RMSE cls 1–2 mean / median (nm) |
|---|---|---|---|---|---|
| Do nothing (organisers) | – | 429 / 384 | 0 / 0 / 40 | 0.07 | 17.6 / 15.8 |
| Organisers' baseline (τ from val) | 0.855 | 409 / 358 | 2 / 0 / 38 | 0.10 | 12.1 / 9.6 |
| Single model v1 (CNN+GRU, no autocorrelation) | 0.873 | 166 / 107 | 31 / 1 / 8 | 0.61 | 12.9 / 8.1 |
| Single model v3 (+ autocorrelation) | 0.968 | 125 / 13 | 5 missed | 0.72 | 11.0 / 6.3 |
| Single model v3, τ from val clean scans only (conservative) | 0.994 | 170 / 55 | 10 missed | 0.69 | – |
| Single model v4 (+ autocorrelation, seed 1) | 0.756 | 147 / 42 | 6 missed | 0.66 | 12.0 / 6.5 |
| **Final: v3+v4 ensemble** (official harness + audit) | 0.695 | **105.5 / 13** | 35 / 3 / 2 | **0.76** | 11.4 / 5.6 |

Final detector by class:

| Class | Latency mean / median (lines) | F1 |
|---|---|---|
| 0 clean | – | 0.80 |
| 1 blunting | 141 / 73 | 0.86 |
| 2 fracture | 30.5 / 5 | 0.67 |
| 3 double tip | 166 / 77 | 0.70 |
| 4 debris | 85 / 5 | 0.78 |

- **Harness check:** `score.py run --detector detector:Detector` streamed all 50 validation scans, and the intervention audit passed (no `CausalityError`). Streamed probabilities match batch inference within 0.008. For the v1 detector, the official `score` output reproduces our numbers (latency 165.75 / 107.0, macro-F1 0.608).
- Full per-model results: `results/final_eval.jsonl` (written by `final_eval.py`). Figure: [`results/examples.png`](results/examples.png).

## Limitations

- **False alarms on unseen scans:** under the official pooled rule, τ is set mostly by clean training scans that the model has seen. As a result, 2 of 10 validation clean scans trigger (20%, pooled 2/40 = 5%). The FAR on the hidden test is likely above 5%. The val-only-τ row gives a conservative estimate.
- Double tips have the longest latency and most of the misses.
- No deconvolved surface is returned, so the surface metric scores the harness default (mean of the two channels).
- All results are on the public validation split; the blind test has not been scored.

## Reproduce

| File | Role |
|---|---|
| `common.py` | Paths, label manifests, caches the public scans by streaming the gated containers |
| `gen.py` | Synthetic training scans from the organisers' digital twin |
| `model.py` | Causal CNN+GRU with optional autocorrelation features |
| `train.py` | Training on synthetic + real scans, validation with the official conventions |
| `final_eval.py` | Ensemble evaluation: pooled τ, per-class latency, radius RMSE → `results/final_eval.jsonl` |
| `detector.py` | Harness-compatible streaming detector (ensemble; weights from `TIPDET_WEIGHTS`) |

`work/` (not in the repo) holds the organisers' package, the generated data and the checkpoints:

- `work/data/3.10_spm_tip/extracted/`: the extracted challenge package. Scripts use `code/` (simulator, evaluation), `data/release/{train,val}/manifest_*.json` and `data/gated/{split}/`.
- `work/data/3.10_spm_tip/cache/`: public scans cached as npz (training only).
- `work/data/3.10_spm_tip/synth/`: synthetic scans (2000 scans, about 8 GB).
- `work/runs/3.10/`: checkpoints `det_v3.pt`, `det_v4.pt`.

Run order (inside this folder; `<pkg>` = `work/data/3.10_spm_tip/extracted`):

```bash
export PYTHONPATH=.:<pkg>/code
python common.py                                         # cache the 150 + 50 public scans
python gen.py 0 2000                                     # synthetic twin scans
python train.py --steps 12000 --w_max 1.0 --p_real 0.25 --ac --tag det_v3            # model v3
python train.py --steps 12000 --w_max 0.5 --p_real 0.3 --ac --seed 1 --tag det_v4     # model v4
python final_eval.py det_v3,det_v4                       # pooled tau, validation metrics
python <pkg>/code/evaluation/score.py run --detector detector:Detector ...   # official harness
```

Requirements: Python 3, PyTorch, numpy, and the organisers' package dependencies. Training needs a CUDA GPU; the streaming detector runs on CPU. For the blind test, follow the organisers' `blind_submit.py` in the blind-test package.

## Model weights

| Checkpoint | Role | Size |
|---|---|---|
| `det_v3.pt` | Ensemble member 1 (autocorrelation features) | 1.8 MB |
| `det_v4.pt` | Ensemble member 2 (autocorrelation features, seed 1) | 1.8 MB |

Both are needed for the final detector. They are small enough to commit to this repository; place them in `work/runs/3.10/` or set `TIPDET_WEIGHTS=path/det_v3.pt,path/det_v4.pt`.

Download: [3.10.zip](https://drive.google.com/file/d/1uXzBjzCj3FtDYka0NphdjfGXrWGvW2O3/view?usp=drive_link) (4 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 3.10.zip`, or run `python download_weights.py`, which uses a local `3.10.zip` if one is present.
