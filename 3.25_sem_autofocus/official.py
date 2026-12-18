"""Run the learned star-jump policy on the official SEM-FASTGym harness (live images).

Models are trained (per fold, training volumes only) on the precomputed tables; at run time every
acquired micrograph is featurised with exactly the same functions, and the same policy code runs
against an adapter that turns SEMSimulator into the offline `Ep` interface.

    python official.py --fold 0 [--measures lmin_s2,lmin_s1,lmin_s4,tenengrad,normvar] [--aux] [--escapes 1]
    python official.py --fold 0 --load work/runs/3.25/models/star_5m   # saved fold models, no fitting (measures/aux from config.json)
"""
import argparse, json, os, time
import numpy as np
from sem_fastgym import evaluate_controller
from sem_fastgym.simulator import EpisodeDone
from feature_tables import MEASURES
import learned as L
from offline import load, folds
from controller import DATASET


class SimEp:
    """Adapter: offline Ep interface over a live SEMSimulator. Values are the objective
    (log lmin_s2); full feature vectors are kept for the jump models."""
    def __init__(self, sim, measures, aux):
        self.sim, self.measures, self.aux = sim, measures, aux
        self.start = None; self.T = None
        self.cache, self.vec = {}, {}
        self._add((0, 0, 0), sim.image)
        self.rel = (0, 0, 0)

    def _add(self, rel, img):
        v = [np.log(max(MEASURES[m](img), 1e-12)) for m in self.measures]
        if self.aux:
            from aux_tables import aux
            v += list(aux(img))
        self.vec[rel] = np.array(v); self.cache[rel] = v[0]

    def val(self, rel):
        rel = tuple(int(x) for x in rel)
        if rel not in self.cache:
            img = self.sim.acquire(*rel)          # raises EpisodeDone on left_area / truncation
            self.rel = rel; self._add(rel, img)
        return self.cache[rel]

    def goto(self, rel):
        if tuple(rel) != tuple(self.sim.rel_pos):
            self.sim.acquire(*rel)


def make_live_policy(m1, m2, escapes):
    """Same logic as learned.make_policy but features come from the stored vectors."""
    def policy(ep):
        orig_feats_val = ep.val

        class VecView:  # feats() is given per-measure vectors
            pass
        pos = (0, 0, 0)
        for models, star in ((m1, L.STAR2), (m2, L.STAR1)):
            for dd in star:
                ep.val(tuple(p + d for p, d in zip(pos, dd)))
            x = L.feats(ep.vec[pos], [ep.vec[tuple(p + d for p, d in zip(pos, dd))] for dd in star])
            off = L.predict(models, x)
            if any(off):
                ep.val(tuple(p + o for p, o in zip(pos, off)))
            pos = max(ep.cache, key=ep.cache.get)
        for _ in range(escapes + 1):
            pos = L.climb(ep, pos)
            best = max(ep.cache, key=ep.cache.get)
            if best != pos:
                pos = best; continue
            if escapes == 0:
                break
            for dd in L.STAR1:
                ep.val(tuple(p + d for p, d in zip(pos, dd)))
            x = L.feats(ep.vec[pos], [ep.vec[tuple(p + d for p, d in zip(pos, dd))] for dd in L.STAR1])
            off = L.predict(m2, x)
            cand = tuple(p + o for p, o in zip(pos, off))
            if not any(off) or cand in ep.cache or ep.val(cand) <= ep.val(pos):
                break
            pos = cand
        ep.goto(max(ep.cache, key=ep.cache.get))
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--measures", default="lmin_s2,lmin_s1,lmin_s4,tenengrad,normvar")
    ap.add_argument("--aux", action="store_true")
    ap.add_argument("--escapes", type=int, default=1)
    ap.add_argument("--starts", type=int, default=100)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--load", help="folder with models saved by learned.py --save (skips fitting)")
    a = ap.parse_args()
    if a.load:
        cfg = json.load(open(f"{a.load}/config.json")); a.measures, a.aux = ",".join(cfg["measures"]), cfg["aux"]
    measures = a.measures.split(",")
    assert measures[0] == "lmin_s2"
    if a.load:
        L.N_LOG[0] = len(measures) if a.aux else 0           # as use_measures() sets it
        m1, m2 = L.load_models(f"{a.load}/fold{a.fold}.npz")
    else:
        tables = load("lmin_s2")
        L.use_measures(tables, measures, aux=a.aux)
        f = next(f for f in folds() if f["fold"] == a.fold)
        m1, m2 = L.fit(tables, f["train"], L.STAR2), L.fit(tables, f["train"], L.STAR1)
    pol = make_live_policy(m1, m2, a.escapes)

    def ctl(sim):
        ep = SimEp(sim, measures, a.aux)
        try:
            pol(ep)
        except EpisodeDone:
            return
        sim.stop()
    t0 = time.time()
    s = evaluate_controller(ctl, DATASET, fold=a.fold, max_steps=a.max_steps, max_starts_per_volume=a.starts, seed=0)
    res = {k: s[k] for k in ["n_episodes", "exact_success", "macro_success", "wrong_stop", "truncated", "left_area", "mean_steps", "failure_distance"]}
    print(json.dumps(res), f"{time.time()-t0:.0f}s", flush=True)
    with open("results/controller_results.jsonl", "a") as fh:
        fh.write(json.dumps(dict(run=f"learned_star{'_aux' if a.aux else ''}_esc{a.escapes}", measures=a.measures,
                                 fold=a.fold, starts=a.starts, max_steps=a.max_steps, **({"models": a.load} if a.load else {}), **res)) + "\n")


if __name__ == "__main__":
    main()
