"""Organisers' pretrained ONNX RL agent (trained on all 40 volumes -> leaky reference on any fold)."""
import json, sys, time
sys.path.insert(0, "work/repos/SEM-FASTGym/scripts")
from afas_rl_v2 import CONFIG, run_rl_pipeline
from sem_fastgym import evaluate_controller
from controller import DATASET


def ctl(sim):
    run_rl_pipeline(sem=sim, grab_image_fn=sim.grab_image, roi_coords=None, stats={})
    sim.stop()


if __name__ == "__main__":
    fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t0 = time.time()
    s = evaluate_controller(ctl, DATASET, fold=fold, max_steps=50, max_starts_per_volume=100, seed=0)
    res = {k: s[k] for k in ["n_episodes", "exact_success", "wrong_stop", "truncated", "left_area", "mean_steps", "failure_distance"]}
    print(json.dumps(res), f"{time.time()-t0:.0f}s")
    with open("results/controller_results.jsonl", "a") as f:
        f.write(json.dumps(dict(run="pretrained_rl_all40_LEAKY", fold=fold, starts=100, max_steps=50, **res)) + "\n")
