"""Reference controllers on the official harness: stop-at-start and greedy hill climbing
on sharpness (Tenengrad and the RL agent's steer_lmin feature), coarse (2) then fine (1) steps.

    python baselines_ref.py --fold 0 --method hill_tenengrad
"""
import argparse, json, os, time
import numpy as np
import cv2
from sem_fastgym.features import steer_lmin
from controller import DATASET


def tenengrad(img):
    g = img.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float((gx ** 2 + gy ** 2).mean())


MEAS = {"tenengrad": tenengrad, "lmin": lambda im: steer_lmin(im, 2.0)}


def hill(measure, steps=(2, 1)):
    f = MEAS[measure]

    def ctl(sim):
        pos = tuple(sim.rel_pos); cache = {pos: f(sim.image)}

        def val(p):
            if p not in cache:
                cache[p] = f(sim.acquire(*p))
            return cache[p]
        for step in steps:
            while True:
                best, bv = pos, cache[pos]
                for ax in range(3):
                    for s in (-step, step):
                        nb = list(pos); nb[ax] += s; nb = tuple(nb)
                        v = val(nb)
                        if v > bv:
                            best, bv = nb, v
                if best == pos:
                    break
                pos = best
        if tuple(sim.rel_pos) != pos:
            sim.move_to(*pos)   # acquisition at the chosen point (costs one step, as in the paper's harness)
        sim.stop()
    return ctl


def line(measure, first=2):
    """Cyclic coordinate ascent: along each axis probe both sides, keep walking while it improves."""
    f = MEAS[measure]

    def ctl(sim):
        pos = tuple(sim.rel_pos); cache = {pos: f(sim.image)}

        def val(p):
            if p not in cache:
                cache[p] = f(sim.acquire(*p))
            return cache[p]

        def nb(p, ax, d):
            q = list(p); q[ax] += d; return tuple(q)
        for step in ((first, 1) if first > 1 else (1,)):
            while True:
                moved = False
                for ax in range(3):
                    for sgn in (1, -1):
                        while val(nb(pos, ax, sgn * step)) > cache[pos]:
                            pos = nb(pos, ax, sgn * step); moved = True
                if not moved:
                    break
        if tuple(sim.rel_pos) != pos:
            sim.move_to(*pos)
        sim.stop()
    return ctl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--method", default="hill_tenengrad")
    ap.add_argument("--starts", type=int, default=100)
    ap.add_argument("--max_steps", type=int, default=50)
    a = ap.parse_args()
    from sem_fastgym import evaluate_controller
    kind, _, meas = a.method.partition("_")
    ctl = (lambda sim: sim.stop()) if a.method == "stop_at_start" else {"hill": hill, "line": line, "line1": lambda m: line(m, 1), "hill1": lambda m: hill(m, (1,))}[kind](meas)
    t0 = time.time()
    s = evaluate_controller(ctl, DATASET, fold=a.fold, max_steps=a.max_steps, max_starts_per_volume=a.starts, seed=0)
    keys = ["n_episodes", "exact_success", "macro_success", "wrong_stop", "truncated", "left_area", "mean_steps", "failure_distance"]
    res = {k: s[k] for k in keys}
    print(json.dumps(res), f"{time.time()-t0:.0f}s")
    os.makedirs("results", exist_ok=True)
    with open("results/controller_results.jsonl", "a") as fh:
        fh.write(json.dumps(dict(run=a.method, fold=a.fold, starts=a.starts, max_steps=a.max_steps, **res)) + "\n")


if __name__ == "__main__":
    main()
