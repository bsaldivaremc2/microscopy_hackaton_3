# 3.18 Reinforcement learning for atomic fabrication — Monte-Carlo rollout planner for AtomFab-Gym

We steer Si dopants in graphene with a simulated electron beam into a target structure. The planner scores every legal beam command (site × dose) with Monte-Carlo rollouts of a model built only from the public observation. It uses no learned network. On a fresh evaluation seed (64 paired episodes per target, never used for tuning), it completes the **trimer in 0.891** and the **hexagon in 0.922** of episodes, at parity with the organisers' risk-weighted planner (0.922 / 0.906). It clearly beats the dose-aware (0.875 / 0.828), greedy (0.656 / 0.641), tabular-Q (0.500 / 0.000) and random baselines.

**Video (under 2 min):** https://youtu.be/QOitaKCWq4c · **Slides:** [PDF](../docs/3.18_atomfab_rl.pdf), [PPTX](../docs/3.18_atomfab_rl.pptx) · **Project summary (2 pages):** [PDF](../docs/summaries/3.18_atomfab_rl.pdf)

## Challenge

Build an agent that moves Si atoms in graphene with the electron beam into a target configuration of one's choice. It should avoid protected and sensitive sites, structural damage and excess beam exposure. Policies are compared against the baseline policies in AtomFab-Gym on structural accuracy, fabrication reliability (completion), beam exposure, action efficiency and damage.

## Data

- Environment: AtomFab-Gym, https://github.com/glorenz1/atomfab-gym (version 0.6.3), with the hybrid JAX-MD backend for every evaluation.
- No external data are used, and nothing is redistributed.

Targets, both taken from the starter examples in `run.py`:

| Target | Target sites | Protected sites | Sensitive sites |
|---|---|---|---|
| Bent trimer | 3 | 1 | 2 |
| Six-site hexagon | 6 | 2 | 2 |

Lattice sizes and budgets are set in `run.py` (`EX`).

## Approach

The policy is in `rollout.py`.

- **Information used.** The agent sees only the public observation:
  - the target and the neighbour graph;
  - protected sites, remaining budgets and the action mask;
  - the published per-site rates of intended exchange, unintended exchange, damage and miss for each dose.
- **Internal model.**
  - An intended exchange moves the Si to the commanded carbon.
  - An unintended exchange moves it to a random legal neighbour.
  - Damage is penalised.
  - A miss changes nothing.
- **Root decision.** Each legal command is scored by the mean value of M = 24 Monte-Carlo continuations. An episode's value is 6·success − 4·damage − 0.08·exposure − 0.02·actions, the starter notebook's reward weights.
- **Base policy inside the rollouts.**
  - It picks the command with the best expected progress per cost.
  - Progress is the drop in optimal assignment distance: Hungarian matching on shortest-path hops that avoid protected sites.
  - Cost is dose + 0.7 + 22·p_damage + 2·p_unintended.
- **Damage is non-terminal inside the model**, although the real environment ends the episode on damage. This was chosen on a separate tuning seed (845319, 32 episodes): 0.875 / 0.812 completion vs 0.844 / 0.656 with terminal damage (trimer / hexagon). The terminal model made the planner too timid on the hexagon, so it ran out of budget.

## Results vs baseline

Final run: seed 20261216, 64 paired episodes per target, hybrid JAX-MD backend, evaluated with AtomFab-Gym's `evaluate` (`run.py`).

| Controller | Trimer: completed | exposure | actions | Hexagon: completed | exposure | actions | s / episode (trimer / hexagon) |
|---|---|---|---|---|---|---|---|
| **Ours: rollout planner** | 0.891 | 7.94 | 4.08 | **0.922** | 15.59 | 8.64 | 1.8 / 12.2 |
| Organisers' risk-weighted planner | **0.922** | 7.00 | 3.33 | 0.906 | 11.11 | 5.38 | ~0 |
| Dose-aware | 0.875 | 5.14 | 2.48 | 0.828 | 10.42 | 5.14 | ~0 |
| Greedy | 0.656 | 6.58 | 6.58 | 0.641 | 12.98 | 12.98 | ~0 |
| Starter shaped tabular Q (1536 steps) | 0.500 | 13.03 | 8.64 | 0.000 | 19.62 | 19.05 | ~0 |
| Random | 0.047 | 19.69 | 10.06 | 0.000 | 37.23 | 18.70 | ~0 |

- **At parity with the organisers' planner.** It completes 2 fewer episodes on the trimer and 1 more on the hexagon, out of 64 each. A binomial 95 % interval at 0.9 with n = 64 is about ±0.07, so neither difference is significant.
- **Clearly better than the other baselines**: dose-aware, greedy, the learned tabular Q policy and random.
- **More costly per episode.** It uses more dose and more actions than the organisers' planner, and is slower per episode.
- **The task is about risk control, not path finding.** For every controller, damage-free completion equals completion: any damage event ends the episode as a failure, so completion ≈ 1 − damage rate.
- Structural accuracy and damage rates per controller are in `results/final_*.txt` and `results/summary_*_20261216.json`.

Tuning seed (845319, 32 episodes; used only to choose settings):

| Setting | Trimer | Hexagon |
|---|---|---|
| Rollout, damage non-terminal inside the model (chosen) | 0.875 | 0.812 |
| Rollout, damage terminal inside the model | 0.844 | 0.656 |
| Organisers' planner | 0.844 | 0.844 |
| Dose-aware | 0.812 | 0.781 |

## Limitations

- **The internal model uses only the published rates.** Anything else the MD backend does is not modelled.
- **It is slow**: about 12 s per hexagon episode on CPU. Fine for a benchmark, slow for interactive use.
- **The joined-rings target (`double_ring`) was not evaluated.**
- **It is a planner, not a learned policy.** The RL baseline (tabular Q) fails on the hexagon, and a deep RL agent would need far more environment steps on the MD backend than were available.

## Reproduce

| File | Role |
|---|---|
| `rollout.py` | the rollout planner (`RolloutPolicy`) |
| `run.py` | trains the starter's shaped tabular Q (or loads it with `--model-dir`; saves it with `--save-model`), runs the paired evaluation against all baselines, writes reports |
| `results/report_<target>_<seed>.json` | full AtomFab-Gym evaluation reports |
| `results/summary_<target>_<seed>.json` | per-controller summary (completion, accuracy, exposure, actions, damage, inference time) |
| `results/final_*.txt` | console output of the final runs |
| `results/tune*_*.txt` | console output of the tuning runs |

The code uses no `work/` paths. AtomFab-Gym only needs to be installed:

```bash
git clone https://github.com/glorenz1/atomfab-gym work/repos/atomfab-gym
pip install -e work/repos/atomfab-gym          # Python 3.12, jax, jax-md
python run.py trimer 64 20261216                # final evaluation (also: hexagon, double_ring)
python run.py hexagon 64 20261216
python run.py trimer 32 845319                  # tuning seed
python run.py trimer 64 20261216 --model-dir work/runs/3.18/models   # use the saved Q-table instead of retraining
```

Set `TERMINAL_DAMAGE = True` in `rollout.py` to reproduce the terminal-damage ablation.

Requirements: Python 3.12, `atomfab-gym` 0.6.3 with `jax` and `jax-md`, `numpy`, `scipy`.

## Model weights

The rollout planner has no learned parameters. The only fitted object is the tabular-Q baseline (1536 steps, seed 17), saved per target in `work/runs/3.18/models/`:

| File | Size | Content |
|---|---|---|
| `qtable_trimer.npz` | 107 KB | `states` (438 str: comma-joined Si sites, `Agent.state`), `q` (438 × n_actions float64, columns = AtomFab action ids) |
| `qtable_hexagon.npz` | 397 KB | same, 811 states |
| `qtable_<target>.json` | <1 KB | design, budgets, reward weights, training settings, state/action indexing |

`python run.py <target> 64 20261216 --model-dir work/runs/3.18/models` loads the table instead of retraining; `--save-model <dir>` writes it. Retraining is deterministic: the saved tables are identical to fresh ones, and the loaded trimer table replays every episode of `results/report_trimer_20261216.json` exactly (completion 0.500 trimer, 0.000 hexagon).

Download: [3.18.zip](https://drive.google.com/file/d/1kAdHrDhNdOyfaeLnvAGJZdEaODSl5aak/view?usp=drive_link) (0.5 MB; a `README.md` inside describes every file).

From this folder run `python download_weights.py`. It downloads the zip, checks the SHA-256 of every file and unpacks it into `work/runs/...`, where the scripts read the saved models. By hand: download the zip into this folder and run `unzip 3.18.zip`, or run `python download_weights.py`, which uses a local `3.18.zip` if one is present.
