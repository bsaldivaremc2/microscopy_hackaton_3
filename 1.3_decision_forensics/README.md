# 1.3 Decision-Making Forensics — Recovering the objectives of autonomous AFM agents from their traces

Given decision traces of simulated and GPT-driven agents that each picked one of 20 candidate patches per step on the same AFM scan, we infer what each agent was optimising. We locate every candidate in the scan, describe it with interpretable image, multi-channel and history features, and fit single-feature rules, two-feature rules and conditional-logit rewards on steps 0–69, scoring once on held-out steps 70–99. **Five of seven simulated agents are recovered as simple objectives (brightest, darkest, smoothest, vertical or horizontal features) with 73–100 % held-out top-1 accuracy vs 5 % random; for GPT, run 0 is best explained by a preference for locations near earlier visits (47 % top-1), but no model transfers between GPT runs (2–6 %), so GPT shows no reproducible objective over image features.**

**Video (under 2 min):** https://youtu.be/a8w8g--j_Nw · **Slides:** [PDF](../docs/1.3_decision_forensics.pdf), [PPTX](../docs/1.3_decision_forensics.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.3_decision_forensics.pdf)

## Challenge

From the provided decision traces of autonomous-microscopy agents (simulated and GPT), infer the decision objective each agent follows and quantify how well it predicts the agent's choices; the brief asks to complete a statement of the form "the agent appears to prefer ..., quantified by ...". Evaluation used here: held-out top-1 (and top-3) accuracy of predicting the selected candidate among 20; random = 5 %.

## Data

- Source: the notebook and data in the organisers' [challenge folder](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.3_Decision-Making%20Forensics). Not redistributed here.
  - One DART AFM scan (`scan_main_0000.ibw`, 6 channels, 256x256).
  - 3 GPT traces and 7 simulated traces (the notebook lists 8 simulated traces; `simulated_decision_trace_7` is not in the folder). Each trace has 100 steps x 20 candidate patches (20x20).
- The pickles are treated as untrusted: they are loaded with a restricted unpickler that resolves only numpy and builtin types (`common.py`).
- Facts established before modelling:
  1. All 10 traces show exactly the same 100 candidate sets; differences between traces come only from the decision maker.
  2. Patches are exact crops of the min-max normalised Amplitude2 channel, so every candidate can be located in the scan to obtain its position and the other five channels.
  3. The three GPT runs almost never agree: same choice on 1 % (runs 0/1) and 4 % (runs 0/2) of steps, i.e. chance level (5 %).
  4. `score` is always 1.0 in the simulated traces and carries no information.
  5. In `gpt_decision_trace_2`, `position` never matches any candidate of its step, while `selected_candidate` and `selected_patch` agree on all 100 steps; we use the located centre of the selected patch as the visit history.

## Approach

- **Features per candidate**, computed on the patch the agent saw: intensity (mean, percentiles), spread (std, MAD), gradients (|∂x|, |∂y|, anisotropy), texture (Laplacian, FFT high/low-frequency fractions, entropy, autocorrelation, ...); statistics of the other five channels at the same location; context (position, distance to the trace's earlier visits, local visit count). Only information available before each decision is used.
- **Models:** (1) single-feature rule (argmax/argmin); (2) two-feature rule (z-score sum or product); (3) conditional logit, i.e. a linear reward with a softmax over the 20 candidates. LightGBM lambdarank is a non-linear reference.
- **Split:** rules and weights fitted on steps 0–69, scored once on steps 70–99 of the same trace. For GPT we also fit on two runs and test on the third.

## Results vs baseline

Held-out top-1 accuracy on steps 70–99 (30 decisions per trace); baseline = random choice, 5 %.

| Trace | Discovered objective (rule picked on training steps) | Rule | Cond. logit | LightGBM | Cond. logit top-3 |
|---|---|---|---|---|---|
| sim 0 | **brightest patch** (max mean amplitude) | **100%** | 83% | 87% | 100% |
| sim 1 | **darkest patch** (min mean amplitude) | **100%** | 83% | 70% | 97% |
| sim 2 | **most uniform / smoothest** (min std + min Sobel) | **93%** | 93% | 83% | 100% |
| sim 4 | **vertical features** (max \|∂x\| − total gradient) | **87%** | 77% | 83% | 97% |
| sim 5 | **horizontal features** (min \|∂x\| − \|∂y\|) | 73% | **77%** | 73% | 97% |
| sim 6 | rough / high-frequency texture (min neighbour autocorrelation; LightGBM: low-frequency fraction) | 50% | 40% | **53%** | 83% |
| sim 3 | unclear: low kurtosis + high-frequency content | 33% | 27% | **37%** | 77% |
| **GPT 0** | **near earlier visits** (min distance to previous selections) | 37% | **47%** | 33% | 60% |
| GPT 1 | low std + negative skew (dark, featureless areas) | **27%** | 23% | 27% | 50% |
| GPT 2 | none found | 10% | 3% | 10% | 20% |
| GPT, cross-run (fit on 2 runs, test on 3rd) | – | – | 2 / 6 / 5% | – | 7–20% |

![Held-out accuracy per trace](results/accuracy.png)

- [`results/accuracy.png`](results/accuracy.png): held-out accuracy of the rule picked on training steps, per trace.
- [`results/decision_examples.png`](results/decision_examples.png): a held-out step showing actual vs predicted candidates.
- [`results/analysis.json`](results/analysis.json): rules, conditional-logit weights, cross-run results; [`results/combos.json`](results/combos.json): pair rules, LightGBM, locality baselines.

Interpretation:

- **Simulated agents.** Five of seven follow simple single-image objectives, recovered at 15–20x random. sim 3 and sim 6 depend on frequency content but are not captured by any one feature; they may be stochastic choosers or use features outside our library. Their top-3 accuracy (77–83 %) shows the preference is still strongly captured.
- **GPT, completed statement for run 0:** "The agent appears to prefer candidates close to locations it has already visited. We quantified this with a conditional-logit reward on distance-to-history and texture features and predicted 47 % of its selections on unseen later steps."
- **Caution on locality:** even the content-driven simulated agents score 43–57 % on "nearest to an earlier visit", because good patches cluster in space. The GPT 0 locality may reflect a stable content preference rather than an explicit spatial strategy.
- **Decisive negative result:** models do not transfer between GPT runs (2–6 %), and the runs disagree at chance level on identical candidates. Each run's behaviour is a run-specific drift: run 0 local exploitation, run 1 dark low-contrast patches, run 2 indistinguishable from random.

## Limitations

- Only 30 held-out decisions per trace (±9 % standard error at 50 %).
- GPT's prompt, temperature and the history it was shown are unknown. The decisive next experiment is repeated runs at temperature 0 with the history prompt varied.
- One simulated trace listed in the notebook (`simulated_decision_trace_7`) was not available.

## Reproduce

| File | Role |
|---|---|
| `common.py` | Restricted (safe) loading of the trace pickles and the AFM `.ibw` scan |
| `features.py` | Locates every candidate in the scan; channel and context features -> `work/runs/1.3_features.parquet`, `work/runs/1.3_positions.npy` |
| `patchfeats.py` | Patch texture/statistics library |
| `analyse.py` | Single-feature rules, conditional logit, GPT cross-run -> `work/runs/1.3_features_full.parquet`, `results/analysis.json` |
| `combos.py` | Two-feature rules, LightGBM lambdarank, locality baselines -> `results/combos.json` |
| `infer.py` | Scores the saved fitted models on the held-out steps without refitting (`--model-dir`) |
| `figures.py` | `results/accuracy.png`, `results/decision_examples.png` |

`work/` (relative to the directory you run from) holds downloaded data and intermediate feature tables:

- `work/data/1.3_forensics/gdrive/` — `scan_main_0000.ibw` and the `*decision_trace_*.pkl` files from the organisers' folder.
- `work/runs/` — feature tables written by `features.py` and `analyse.py`.

```bash
cd 1.3_decision_forensics
mkdir -p work/runs
python features.py
python analyse.py --save-models work/runs/1.3/models   # flag optional: also saves the fitted models
python combos.py --save-models work/runs/1.3/models
python figures.py
```

Requirements: Python 3, numpy, scipy, pandas, pyarrow, PyTorch (CPU is enough), LightGBM, matplotlib, `igor2` (reads the `.ibw` scan).

## Model weights

No neural network is involved. The fitted models behind the reported numbers are saved as plain text and JSON (no pickle) in `work/runs/1.3/models/`, written by `analyse.py` and `combos.py` with `--save-models work/runs/1.3/models`:

| File | Size | Contents |
|---|---|---|
| `analyse_models.json` | 85 KB | Per trace: the single-feature rule (feature, sign) and the conditional-logit reward (feature order, training mean/std, weights), fitted on steps 0–69; the three GPT cross-run models |
| `combos_models.json` | 3 KB | Per trace: the two-feature rule (features, signs, sum/product, training mean/std); LightGBM feature order |
| `lgbm_<trace>.txt` (10 files) | 230–275 KB each (2.7 MB total) | LightGBM lambdarank models (LightGBM text format) |

Inference without refitting (needs `work/runs/1.3_features_full.parquet`, from `features.py` + `analyse.py`):

```bash
python infer.py --model-dir work/runs/1.3/models
```

It scores every saved model on held-out steps 70–99 (cross-run models on the held-out run) and checks the result against `results/analysis.json` and `results/combos.json`; all values match.

Download: [1.3.zip](https://drive.google.com/file/d/12yi-tNfZTtMsbIx_heCjjspQSrgVFBHY/view?usp=drive_link) (4.1 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the saved models. By hand: download the zip into this folder and run `unzip 1.3.zip`, or run `python download_weights.py`, which uses a local `1.3.zip` if one is present.
