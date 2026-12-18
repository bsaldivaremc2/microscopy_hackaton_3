"""Paired evaluation on the hybrid JAX MD backend: rollout policy vs the organisers' baselines (random, greedy,
dose-aware, risk-weighted planner) and the starter's shaped tabular Q learner (trained as in the notebook)."""
import argparse, json, os, time, numpy as np
from atomfab_gym import FabricationEnv, StructureDesign, RunSettings, decode_action
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate
from rollout import RolloutPolicy, W_SUCCESS, W_DAMAGE, W_EXPOSURE, W_ACTION

EX = {"trimer": (StructureDesign("Bent trimer", 3, 2, target=(2, 3, 12), protected=(6,), sensitive=(4, 11)), RunSettings(2, 18, 32)),
      "hexagon": (StructureDesign("Six-site hexagon", 5, 4, target=(22, 23, 37, 38, 39, 40), protected=(2, 3), sensitive=(16, 21)), RunSettings(4, 32, 55)),
      "double_ring": (StructureDesign("Joined rings", 5, 4, target=(22, 23, 37, 38, 39, 40, 53, 54, 55, 56)), RunSettings(5, 45, 80))}
WEIGHT = dict(distance=1., occupancy=.5, completion=6., geometry=.2, exposure=.08, action=.02, damage=4.)


def shaped(t):
    i, w = t.info, WEIGHT
    return dict(distance=-w["distance"] * i["distance_delta"], occupancy=w["occupancy"] * i["occupancy_delta"], completion=w["completion"] * i["success"],
                exposure=-w["exposure"] * i["step_exposure"], action=-w["action"], damage=-w["damage"] * (i["event"] == "damage"))


Q_TRAIN = dict(steps=1536, seed=17, epsilon=0.25, alpha=0.2, gamma=0.95)


def save_q(q, d, name):
    """Q-table -> <d>/qtable_<name>.npz (states: str, q: float64 [n_states, n_actions]) + .json (training/indexing metadata)."""
    os.makedirs(d, exist_ok=True); states = sorted(q.q)
    np.savez(f"{d}/qtable_{name}.npz", states=np.array(states), q=np.array([q.q[k] for k in states]))
    design, settings = EX[name]
    json.dump(dict(target=name, design=repr(design), settings=repr(settings), backend="hybrid", reward_weights=WEIGHT, training=Q_TRAIN,
                   n_states=len(states), n_actions=len(q.q[states[0]]),
                   state="comma-joined Si site indices, atomfab_gym Agent.state(obs) = silicon_sites(obs)",
                   action="row index = atomfab_gym action id (encode_action/decode_action: Si slot, direction, dose); argmax over the action mask",
                   unseen_state="first legal action (Agent.__call__)"), open(f"{d}/qtable_{name}.json", "w"), indent=1)


def load_q(d, name):
    z = np.load(f"{d}/qtable_{name}.npz"); return Agent({str(k): v for k, v in zip(z["states"], z["q"])})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("episodes", type=int); ap.add_argument("seed", type=int)
    ap.add_argument("--model-dir", help="load the tabular-Q baseline from <dir>/qtable_<name>.npz instead of retraining it")
    ap.add_argument("--save-model", help="save the trained tabular-Q baseline to <dir>/qtable_<name>.npz/.json")
    a = ap.parse_args(); name, episodes, seed = a.name, a.episodes, a.seed; design, settings = EX[name]
    t0 = time.time()
    if a.model_dir: q = load_q(a.model_dir, name)
    else:
        with FabricationEnv(design, settings, reward_fn=shaped, backend="hybrid") as env: q = Agent.train(env, **Q_TRAIN)
    if a.save_model: save_q(q, a.save_model, name)
    tq = time.time() - t0
    roll = RolloutPolicy(M=24, seed=0)
    plan = EvaluationPlan(design, settings, episodes=episodes, backend="hybrid")
    rep = evaluate(plan, roll, comparators={"shaped_q": q}, baselines=("random", "greedy", "dose_aware", "planner"), seed=seed,
                   training={"q_steps": 1536, "q_seed": 17, "q_loaded_from": a.model_dir, "rollout": dict(M=24, weights=[W_SUCCESS, W_DAMAGE, W_EXPOSURE, W_ACTION])})
    S = rep["summaries"]; json.dump(rep, open(f"results/report_{name}_{seed}.json", "w"), default=str)
    rows = {}
    for k, v in S.items():
        g = lambda m: (v.get(m) or {}).get("mean")
        rows[k] = dict(complete=v["completion_rate"], damage_free=v["damage_free_completion_rate"], accuracy=g("accuracy_pct"), exposure=g("exposure"),
                       actions=g("actions"), damage_events=g("damage_events"), infer_s=g("inference_s"))
        print("%-11s complete %.3f dmg-free %.3f acc %5.1f exposure %5.2f actions %5.2f dmg %.3f infer %.2fs" % (k, *[rows[k][x] or 0 for x in rows[k]]))
    json.dump(rows, open(f"results/summary_{name}_{seed}.json", "w"), indent=1)
    print("Q %s %.0fs, total %.0fs" % ("load" if a.model_dir else "train", tq, time.time() - t0))
