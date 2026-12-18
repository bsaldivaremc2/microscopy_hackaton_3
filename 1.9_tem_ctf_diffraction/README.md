# 1.9 TEM analysis against known truth (CTF + diffraction) — CNNs trained on the TEM-view twin

We measure CTF parameters (defocus, two-fold astigmatism and its axis) from 60 TEM images. We also identify the specimen and lattice parameter in 32 diffraction patterns. Both parts are solved with ResNet18 models trained on labelled simulations from the organisers' own TEM-view digital twin. The organisers hold the case truth, so we score on held-out twin simulations with the official per-case score. On these, **CTF scores 97.6 against 84.1 for TEM-view's reference `fit_ctf_image`**, and **diffraction scores 100 against 87.7 for a rule-based indexer that measures a**.

**Video (under 2 min):** https://youtu.be/z5MJeeLrUYM · **Slides:** [PDF](../docs/1.9_tem_ctf_diffraction.pdf), [PPTX](../docs/1.9_tem_ctf_diffraction.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/1.9_tem_ctf_diffraction.pdf)

## Challenge

- Kit `Advanced-EM/TEM-view-hackathon-2026`, challenge `03-analysis-ground-truth`, using the TEM-view simulator at pinned commit `54f8bba`.
- **Part A, CTF (60 cases):** 224² images of Au on carbon (200 kV, Cs 1.2 mm, 0.893 Å/px; doses 50 / 200 / 1000 / noise-free). Report defocus, two-fold astigmatism and its axis.
- **Part B, diffraction (32 cases):** 256² zone-axis or polycrystalline patterns at camera lengths 600–2000 mm, with `k_per_px` given. Report the specimen (au, si or sto) and the lattice parameter a.
- **Score** (`score_analysis.py`):
  - CTF: 100 × g(Δdf, 5 nm) · g(Δastig, 3 nm) · axis factor (10°).
  - Diffraction: 50 for the right specimen + 50 · g(Δa, 0.02 Å).

## Data

- The case files come from the kit repository above. Our training and validation data are simulated with the twin, which runs headless through Node via `temview_kit.connect()`. No data is redistributed.
- **CTF** (`gen.py`): 8000 twin images at the case settings.
  - Settings: `mode=tem`, Au, 200 kV, `corrector=False` (Cs 1.2 mm), FOV 20 nm (0.893 Å/px), 224².
  - Sampling: defocus U(−150, −20) nm; A1 U(0, 40) nm at an axis U(0, 180)°.
  - Images are saved noise-free (mean ≈ 1). Doses are applied as Poisson(dose × image), which reproduces the cases' mean and standard deviation at each dose.
  - Validation: the first 400 images (100 per dose). Training: the other 7600.
- **Diffraction** (`gen_diff.py`, mode `diff`): 3 specimens × 5 camera lengths.
  - 90 validation patterns (seed 5) and 3000 training patterns (separate seeds), each with a fresh specimen and stage position.
  - Each pattern is normalised to mean 1, then Poisson noise is applied at the dose.

## Approach

**Part A, CTF**
- **Input:** the windowed log power spectrum, plus a copy with the radial mean removed so rings and ellipses stand out.
- **Model:** ImageNet-pretrained ResNet18 (2 channels) regressing (df, A·cos 2θ, A·sin 2θ). The double-angle encoding removes the 180° axis ambiguity.
- **Training:** fresh Poisson noise at a random dose on every draw, 40 epochs. The final prediction averages 2 seeds.
- **Finding:** TEM-view's reference fitter reports defocus about 2.9 nm too negative at every dose (mean error −2.5 to −3.0 nm). This bias alone costs it about 25% per case (g(2.9, 5) = 0.71). Our model has a defocus bias of +0.04 nm.

**Part B, diffraction**
- **Lattice parameter:** the twin's diffraction mode uses fixed lattices (`js/physics.js`: Au 4.078, Si 5.431, SrTiO₃ 3.905 Å). Strain only enters CBED, and the metadata report the true camera length as nominal with zero ellipticity. So once the specimen is right, the twin's lattice value is the best estimate of a.
- **Rule-based measurement** (`diffraction.py`): peak finding, a Friedel-refined pattern centre, and ring indexing within ±2.5%. The measured a scatters about ±0.02 Å around the twin's values. It is kept in `results/diffraction_cases.json` for transparency, but the reported a is the twin's value.
- **Specimen classifier** (`diffcnn.py`): a ResNet18 on two channels (log pattern, and a |g| map from the given calibration). Identifying the specimen is the hard part. Au appears as randomly oriented nanoparticles (a polycrystalline spot pattern). At 1500–2000 mm only a few broad low-order spots fit on the detector, and the rule-based indexer misses some of these.

## Results vs baseline

Official per-case score on held-out twin simulations:

| Part | Method | Noise-free | 1000 | 200 | 50 | Overall |
|---|---|---|---|---|---|---|
| A | **Baseline:** TEM-view `fit_ctf_image` (README: "about 85") | 86.7 | 82.1 | 84.9 | 82.9 | **84.1** |
| A | CNN, ResNet18 (one seed) | 97.6 | 97.8 | 97.6 | 95.1 | 97.0 |
| A | **CNN ensemble, 2 seeds (final)** | 98.1 | 98.4 | 98.1 | 95.7 | **97.6** |
| B | Baseline: rule-based indexer, measured a | – | – | – | – | 87.7 |
| B | Rule-based indexer + the twin's lattice a | 98.9 | 95.6 | 96.7 | 95.6 | 96.7 |
| B | **CNN specimen classifier + the twin's lattice a (final)** | 100 | 100 | 100 | 100 | **100** (all camera lengths) |

**Part A details** (`results/ctf_breakdown.json`):
- Defocus MAE 0.3 nm; astigmatism MAE 0.2 nm.
- Near focus (−30 to −20 nm): MAE 0.43 nm, score 96.7.
- Weakest regime: small astigmatism (< 3 nm), score 90.6. The axis is poorly defined there, and the scorer still weights it by A/3.
- Dose 50 costs about 2 points.

**On the 60 real CTF cases:** the reference fitter and our model agree to a median of 1.3 nm. Four cases differ by more than 10 nm (ctf-000, 001, 027, 041). All four are near focus with large astigmatism; we predict −21 to −25 nm. On these the reference fitter returns −45 to −89 nm with a low fit score (0.2–0.3), i.e. it fails when few rings are visible.

**Part B details:** the classifier gets 360 / 360 held-out patterns right (90 patterns × 4 doses). On the 32 real cases, the CNN and the rule-based indexer agree on 31 (12 sto, 10 si, 10 au). The exception is diff-025 (2000 mm, noise-free): the rule-based indexer finds no spots and falls back to au, while the CNN says si (p = 0.96). We use the CNN.

Files in `results/`:
- Predictions: `predictions.csv` (92 rows, official columns).
- Validation: `ctf_val.json`, `reference_val.json`, `ctf_breakdown.json`, `diffcnn_val.json`, `diffraction_val.json`.
- Per-case diffraction details: `diffraction_cases.json`, `diffraction_pred.json`.
- Figures: [`results/diff_sims.png`](results/diff_sims.png), [`results/diff_cases.png`](results/diff_cases.png).

## Limitations

- All scores come from our own twin simulations; the case truth is held by the organisers. Hidden generator choices (specimen region, thickness, drift) could differ. There is evidence that the distributions match: the case images match our noise statistics, and the reference fitter scores 84.1 on our data against "about 85" in the organisers' README.
- In Part B, a is taken from the twin's fixed lattice table, not measured. This is correct for this simulator but would not carry over to real or strained specimens.

## Reproduce

| File | Role |
|---|---|
| `common.py` | CTF dataset, dose noise model, official case score, splits |
| `gen.py` | Labelled CTF simulations from the twin (`gen.py <start> <n> <seed>`) |
| `cnn.py` | Part A CNN training (`--seed`) → `work/runs/1.9/ctf_resnet18_s<seed>.pt` |
| `gen_diff.py` | Labelled diffraction simulations (`gen_diff.py <start> <n> <seed>`; start 0 = validation set, start > 0 = training set) |
| `diffraction.py` | Rule-based peak finding and indexing |
| `val_diff.py` | Validation of the rule-based indexer → `results/diffraction_val.json` |
| `diffcnn.py` | Part B specimen classifier → `work/runs/1.9/diff_cls.pt`, `results/diffcnn_val.json` |
| `predict.py` | Final predictions for the 92 cases → `results/predictions.csv`, `results/diffraction_cases.json` |

`work/` (not in the repo) holds the cloned organiser repositories, the simulations and the checkpoints:

- `work/repos/TEM-view-hackathon-2026/`: the kit. Scripts use `kit/` (`temview_kit`) and `challenges/03-analysis-ground-truth/` (`score_analysis.py`, `data/cases.csv`, case files).
- `work/repos/TEM-view/`: the simulator at commit `54f8bba` (environment variable `TEMVIEW_ROOT`; needs Node 24).
- `work/data/1.9_tem/ctf_synth/`, `work/data/1.9_tem/diff_synth/`, `work/data/1.9_tem/diff_synth_train/`: simulations (about 8000 CTF + 3090 diffraction npz).
- `work/runs/1.9/`: checkpoints.

Run order (inside this folder):

```bash
for k in 0 1 2 3; do python gen.py $((20+k*2000)) 2000 $((100+k)) & done; wait   # 8000 CTF simulations
python cnn.py --seed 0 && python cnn.py --seed 1
python gen_diff.py                          # 90 validation patterns (defaults: start 0, seed 5)
for k in 1 2 3 4; do python gen_diff.py $((k*100000)) 50 $((k+50)) & done; wait  # 3000 training patterns
python diffcnn.py
python val_diff.py                          # optional: rule-based indexer validation
python predict.py                           # -> results/predictions.csv
```

Requirements: Python 3, PyTorch, timm, numpy, scipy, Node 24 for the headless TEM-view, and a CUDA GPU.

## Model weights

| Checkpoint | Role | Size |
|---|---|---|
| `ctf_resnet18_s0.pt` | Part A CTF regressor, seed 0 | 44.8 MB |
| `ctf_resnet18_s1.pt` | Part A CTF regressor, seed 1 | 44.8 MB |
| `diff_cls.pt` | Part B specimen classifier | 44.8 MB |

Place them in `work/runs/1.9/`.

Download: [1.9.zip](https://drive.google.com/file/d/12FB8D-uU6UD1oAG-6bBlSt4FnqH6Jn7a/view?usp=drive_link) (134 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the checkpoints. By hand: download the zip into this folder and run `unzip 1.9.zip`, or run `python download_weights.py`, which uses a local `1.9.zip` if one is present.
