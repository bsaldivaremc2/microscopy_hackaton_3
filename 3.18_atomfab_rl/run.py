"""Paired evaluation on the hybrid JAX MD backend: rollout policy vs the organisers' baselines (random, greedy,
dose-aware, risk-weighted planner) and the starter's shaped tabular Q learner (trained as in the notebook)."""
import sys, json, time, numpy as np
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


if __name__ == "__main__":
    name, episodes, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); design, settings = EX[name]
    t0 = time.time()
    with FabricationEnv(design, settings, reward_fn=shaped, backend="hybrid") as env: q = Agent.train(env, steps=1536, seed=17, epsilon=0.25, alpha=0.2, gamma=0.95)
    tq = time.time() - t0
    roll = RolloutPolicy(M=24, seed=0)
    plan = EvaluationPlan(design, settings, episodes=episodes, backend="hybrid")
    rep = evaluate(plan, roll, comparators={"shaped_q": q}, baselines=("random", "greedy", "dose_aware", "planner"), seed=seed,
                   training={"q_steps": 1536, "q_seed": 17, "rollout": dict(M=24, weights=[W_SUCCESS, W_DAMAGE, W_EXPOSURE, W_ACTION])})
    S = rep["summaries"]; json.dump(rep, open(f"results/report_{name}_{seed}.json", "w"), default=str)
    rows = {}
    for k, v in S.items():
        g = lambda m: (v.get(m) or {}).get("mean")
        rows[k] = dict(complete=v["completion_rate"], damage_free=v["damage_free_completion_rate"], accuracy=g("accuracy_pct"), exposure=g("exposure"),
                       actions=g("actions"), damage_events=g("damage_events"), infer_s=g("inference_s"))
        print("%-11s complete %.3f dmg-free %.3f acc %5.1f exposure %5.2f actions %5.2f dmg %.3f infer %.2fs" % (k, *[rows[k][x] or 0 for x in rows[k]]))
    json.dump(rows, open(f"results/summary_{name}_{seed}.json", "w"), indent=1)
    print("Q train %.0fs, total %.0fs" % (tq, time.time() - t0))
