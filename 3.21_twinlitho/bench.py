"""Benchmark on the notebook's three splits with the notebook's metrics and timing protocol (training and scoring
outside the timer). Methods: the notebook's Uniform and Physics 35, plus ours:
  IoU-opt 300      : GPU inverse design on the soft-developed pattern, nominal process
  Robust-opt 300   : same, loss averaged over 8 processes perturbed around the nominal one
  U-Net            : learned planner, one forward pass
  U-Net + refine 30: learned planner + 30 IoU-opt steps (nominal)
Planners only ever see the nominal process; the process-shift split scores with the notebook's shifted twin."""
import csv, json, sys
from time import perf_counter
import numpy as np, torch
import tl_core as T, opt as O, mlplan as M

net = M.net().cuda(); net.load_state_dict(torch.load(M.RUN)); net.eval()
ENS = O.ensemble(T.twin.process)


def sync(): torch.cuda.synchronize()


METHODS = {
    "Uniform": lambda m: 1.6 * m,
    "Physics 35": lambda m: T.twin.inverse(m)[0],
    "IoU-opt 300": lambda m: O.optimise(m, [T.twin.process]),
    "Robust-opt 300": lambda m: O.optimise(m, ENS),
    "U-Net": lambda m: M.predict(net, [m])[0],
    "U-Net + refine 30": lambda m: O.optimise(m, [T.twin.process], steps=30, init=M.predict(net, [m])[0], lr=0.1),
}


def bench(cases, evaluator):
    rows = []
    for fam, seed in cases:
        mask = T.geometry(fam, seed, T.SIZE if hasattr(T, "SIZE") else 80, 0.5)
        for name, f in METHODS.items():
            sync(); t0 = perf_counter(); dose = f(mask); sync(); ms = 1e3 * (perf_counter() - t0)
            assert np.all((dose >= 0) & (dose <= 4.0)) and np.isfinite(dose).all()
            sc = T.metrics(evaluator.forward(dose) >= 1, mask, evaluator.process.pitch)
            dev = evaluator.forward(dose) >= 1
            rows.append(dict(family=fam, seed=seed, method=name, ms=ms, mean_dose=float(dose.mean()), IoU=float(sc["IoU"]), Dice=float(sc["Dice"]),
                             edge_nm=sc["edge_nm"], missed_px=int((mask.astype(bool) & ~dev).sum()), excess_px=int((~mask.astype(bool) & dev).sum())))
    return rows


if __name__ == "__main__":
    M.predict(net, [T.geometry("lines", 0)]); O.optimise(T.geometry("lines", 0), [T.twin.process], steps=5)   # warm-up
    splits = {"Held-out layouts": bench(T.test_cases, T.twin), "Unseen bowties": bench(T.unseen_cases, T.twin), "Process shift": bench(T.test_cases, T.shifted)}
    out = []; summ = {}
    for sp, rows in splits.items():
        for r in rows: out.append(dict(split=sp, **r))
        for meth in METHODS:
            d = [r for r in rows if r["method"] == meth]; e = np.array([r["edge_nm"] for r in d], float); v = e[np.isfinite(e)]
            summ[f"{sp}|{meth}"] = dict(IoU=round(np.mean([r["IoU"] for r in d]), 3), Dice=round(np.mean([r["Dice"] for r in d]), 3),
                                       edge_nm=round(float(v.mean()), 3) if len(v) else None, undefined=int(len(e) - len(v)),
                                       mean_dose=round(np.mean([r["mean_dose"] for r in d]), 3), ms=round(np.mean([r["ms"] for r in d]), 1),
                                       missed_px=round(np.mean([r["missed_px"] for r in d]), 1), excess_px=round(np.mean([r["excess_px"] for r in d]), 1))
            print(sp, meth, summ[f"{sp}|{meth}"], flush=True)
    with open("results/benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)
    json.dump(summ, open("results/summary.json", "w"), indent=1)
