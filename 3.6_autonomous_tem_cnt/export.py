"""Rebuild agent estimates from the saved traces and write score.py-compatible .npz files.
python export.py T K  ->  results/est_eval_t{T}_K{K}.npz"""
import sys, json, glob, numpy as np
from agent import estimate, prior_q
T, K = float(sys.argv[1]), float(sys.argv[2]); r = {}
for f in glob.glob("results/agent_eval_*.json"): r.update(json.load(open(f)))
est = {}
for s, v in r.items():
    meas = [e["d"] for e in v["trace"] if e["kept"] and e["t"] <= T]
    est[s] = estimate(prior_q("eval", s), meas, K)
np.savez(f"results/est_eval_t{int(T)}_K{int(K)}.npz", **est)
