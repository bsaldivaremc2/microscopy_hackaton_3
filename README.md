# Microscopy Hackathon 3 — solutions

Solutions to 23 challenges of the [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (ML for Microscopy, December 2026).
Each challenge has its own folder with a README (challenge, data, approach, results vs baseline, limitations, how to reproduce) and its code.
Data are not redistributed: each README links the organisers' sources. Trained weights and fitted models are on Google Drive, one zip per challenge named by its number (e.g. `1.27.zip`, with a `README.md` inside describing every file). Where needed, the zip also holds the precomputed inputs inference reads. The folder README links it, and `python download_weights.py` in that folder downloads it, checks the checksums and unpacks it into `work/runs/...`, where the scripts read it. Fitted models (gradient boosting, calibrations, codebooks) are stored as LightGBM text, JSON or plain-array `.npz` files, never pickle. A `--model-dir`/`--load` flag on the scripts reuses them instead of refitting, and reproduces the reported numbers. 1.19 uses the organisers' published models and 1.24 has no learned model, so neither has a zip.

## Summary

| # | Challenge | Folder | Video | Our result | Baseline / reference |
|---|---|---|---|---|---|
| 1.2 | Fill the gaps (scan-line inpainting) | [1.2_fill_the_gaps](1.2_fill_the_gaps) | [YouTube](https://youtu.be/wCAou4FCwEU) | Mean NRMSE 0.0243, CRPS 0.0088; lower CRPS on all 9 mask configurations; uncertainty-guided line selection has the lowest NRMSE at 15, 25 and 50 % of rows | Biharmonic 0.0254 / 0.0108 |
| 1.3 | Decision-making forensics | [1.3_decision_forensics](1.3_decision_forensics) | [YouTube](https://youtu.be/a8w8g--j_Nw) | Top-1 next-action accuracy 73–100 % on 5 of 7 simulated operators; GPT operators 47 / 27 / 10 % | Random 5 % |
| 1.8 | Segmentation quality without ground truth | [1.8_segmentation_qa](1.8_segmentation_qa) | [YouTube](https://youtu.be/qFokcvvmbuI) | 2D: proofread ranked first 0.894, whole order right 0.728, worst found 0.929; cryo-ET: Spearman 0.819 with true Dice | Random 0.244 / 0.036 / 0.239; cryo random 0.00 |
| 1.9 | TEM analysis vs known truth (CTF + diffraction) | [1.9_tem_ctf_diffraction](1.9_tem_ctf_diffraction) | [YouTube](https://youtu.be/z5MJeeLrUYM) | CTF score 97.6; diffraction 100 (simulated held-out) | Reference method 84.1 |
| 1.10 | Sample vs instrument vs beam | [1.10_sample_instrument_beam](1.10_sample_instrument_beam) | [YouTube](https://youtu.be/MXxSt4FKjow) | Macro-F1 86.0 (dev, official scorer) | 51.2 |
| 1.11 | Basement membrane segmentation | [1.11_basement_membrane](1.11_basement_membrane) | [YouTube](https://youtu.be/G_wZRsL1PTc) | Held-out Dice 0.559, centreline F1 0.694; morphometry on all images; label leak found in the NeXus images | Sato ridge filter 0.038 / 0.027 |
| 1.18 | Can we trust the atoms? | [1.18_trust_the_atoms](1.18_trust_the_atoms) | [YouTube](https://youtu.be/6ncYBEiUCtE) | F1 0.993 (ladder), 0.964 (experimental) | 0.956 / 0.927 |
| 1.19 | TileBac envelope integrity | [1.19_tilebac_envelope](1.19_tilebac_envelope) | [YouTube](https://youtu.be/qwz_kT-2tsw) | Outer-membrane breaks ≥ 30 px detected in 77–100 %, ~2 false per 1000 px; measurement agreement r 0.6–0.998 | Ground-truth annotations |
| 1.20 | Interatomic distances in quintuple layers | [1.20_ql_interatomic_distances](1.20_ql_interatomic_distances) | [YouTube](https://youtu.be/go-TtZKmBHE) | Distance error 1.22 pm; vdW-gap bias −0.01 pm | Atomap 9.95 pm; +6.0 pm |
| 1.23 | Fast digital image correlation | [1.23_fast_dic](1.23_fast_dic) | [YouTube](https://youtu.be/8HrnCTMWniM) | 0.016 px vs reference DIC, ~0.4 s per megapixel, confidence map | CPU reference DIC |
| 1.24 | Defect states in MoS₂ (conductive AFM) | [1.24_cafm_mos2_defects](1.24_cafm_mos2_defects) | [YouTube](https://youtu.be/kgYFzlRIGhU) | 2 defects tracked blind (residual 0.3–0.5 nm); I–V and dI/dV vs background; in-gap candidate at −0.3…−0.7 V | No ground truth (internal consistency) |
| 1.25 | Defect detection from sparse STEM | [1.25_sparse_stem_defects](1.25_sparse_stem_defects) | [YouTube](https://youtu.be/VnvGCrAy3ZQ) | F1 0.76 at 20 % sampling; 0.975 at full sampling | Reconstruct-then-detect baselines (in README) |
| 1.27 | Trust the fill (inpainting with uncertainty) | [1.27_trust_the_fill](1.27_trust_the_fill) | [YouTube](https://youtu.be/LQAlY3p9n_Q) | Server mean CRPS 0.0313 (U-Net ensemble), 0.0341 (latent diffusion) | 0.0469 |
| 1.28 | Kikuchi lines for on-axis alignment | [1.28_kikuchi_tilt](1.28_kikuchi_tilt) | [YouTube](https://youtu.be/SjkivSHx0Yg) | Tilt from one pattern: α MAE 0.67°, median tilt error 0.92°; zone axis located ±0.26° | Mean-tilt baseline 2.97° / 3.08° |
| 2.3 | Cascade hunters (magic-angle graphene STM) | [2.3_cascade_hunters](2.3_cascade_hunters) | [YouTube](https://youtu.be/zKfNKqTPzfs) | Dev score 1.000; exact on 3000 fresh synthetic cases | 0.833 |
| 2.6 | Learned atomic descriptors (Ising) | [2.6_learned_descriptors](2.6_learned_descriptors) | [YouTube](https://youtu.be/vdfP5wyfb28) | Parameter identification 0.74 (NN) / 0.95 (NN+NNN), no symmetry imposed | Physics codebook 0.72–0.77 / 0.95–0.97; notebook k-means 0.46 / 0.68 |
| 2.8 | Atomic structure from STEM | [2.8_structure_from_stem](2.8_structure_from_stem) | [YouTube](https://youtu.be/4cPFgqDCdxU) | Match 0.966, RMS 0.076, lattice MAE 0.14 Å | Targets: RMS < 0.1, MAE < 0.3 Å |
| 3.6 | Autonomous TEM: CNT diameters | [3.6_autonomous_tem_cnt](3.6_autonomous_tem_cnt) | [YouTube](https://youtu.be/bVSIT0UrhNk) | Wasserstein distance 0.808 nm after 480 s; 25 / 25 samples improved | Reactor prior 1.787 nm |
| 3.10 | SPM tip degradation | [3.10_spm_tip_degradation](3.10_spm_tip_degradation) | [YouTube](https://youtu.be/EtD9srTGiPw) | Latency mean / median 105.5 / 13 lines, macro-F1 0.76, 2 / 40 missed | 409 / 358 lines, macro-F1 0.10 |
| 3.14 | Novelty vs quality control | [3.14_novelty_vs_qc](3.14_novelty_vs_qc) | [YouTube](https://youtu.be/zmd42MrnDjU) | Novelty-vs-artifact AUC 0.969–0.995; 61–67 % fewer wasted measurements, 2–3× precision | Chasing every outlier |
| 3.18 | RL for atomic fabrication | [3.18_atomfab_rl](3.18_atomfab_rl) | [YouTube](https://youtu.be/QOitaKCWq4c) | Completion trimer 0.891 / hexagon 0.922 | Organisers' planner 0.922 / 0.906; greedy 0.656 / 0.641 |
| 3.21 | TwinLitho (inverse e-beam lithography) | [3.21_twinlitho](3.21_twinlitho) | [YouTube](https://youtu.be/Gu9F4mUjiL4) | Pattern IoU 0.973 / 1.000 / 0.29 | 0.320 / 0.795 / 0.082 |
| 3.25 | SEM autofocus and autostigmation | [3.25_sem_autofocus](3.25_sem_autofocus) | [YouTube](https://youtu.be/Y29uNcf0DEc) | Success 0.943 in 19.7 steps (official 5-fold) | Hill climbing 0.900 in 33.0 steps |

The exact splits, scorers and caveats for every number are in the folder READMEs.

## Docs

In [`docs/`](docs/README.md), for every challenge: slide decks as PDF and PPTX with speaker notes, a 2-page project summary ([`docs/summaries/`](docs/summaries)), and the video scripts and slides. The videos are linked in the table above.

## Conventions

- Python 3.12. Every challenge folder has its own `requirements.txt` (versions pinned to the ones used for the reported results) and `environment.yml`:
  ```bash
  cd <challenge folder>
  conda env create -f environment.yml        # or: python -m venv .venv && .venv/bin/pip install -r requirements.txt
  ```
  PyTorch is pinned to the CUDA 12.8 wheels; organiser packages that are not on PyPI are listed at the end of each `requirements.txt` and must be cloned under `work/repos/` first (see the folder README).
- Scripts read inputs and write checkpoints under a relative `work/` folder (`work/data/…` downloaded datasets, `work/repos/…` cloned organiser repositories, `work/runs/…` checkpoints and intermediate outputs). Run each script from its own folder after creating `work/` there or symlinking it.
- Hardware used: a single 12 GB GPU.
