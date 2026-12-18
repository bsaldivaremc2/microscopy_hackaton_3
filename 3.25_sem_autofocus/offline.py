"""Offline replica of the SEM-FASTGym step accounting on precomputed sharpness tables, plus
search policies. Lets us evaluate a policy on every start of every volume in seconds.

Accounting (same as SEMSimulator, open world margin 2, cap 50):
  reset = 1 step; every acquisition (any distance) = +1; leaving |p_a| > h + 2 ends the episode
  (left_area); attempting an acquisition with steps >= cap ends it (truncated); stop -> success iff
  the current position is the optimum (0,0,0).
"""
import json, os
import numpy as np

FEAT = "results/feat_tables.npz" if os.path.exists("results/feat_tables.npz") else "work/runs/3.25/tables/feat_tables.npz"   # shipped in 3.25.zip
FOLDS = "work/repos/SEM-FASTGym/configs/folds_cv5.json"
MARGIN = 2


class Done(Exception):
    pass


class Budget(Exception):
    """Raised before the last affordable acquisition: the caller moves to the best point seen."""


class Ep:
    def __init__(self, table, h, start, cap=50):
        self.T, self.h, self.H, self.cap = table, h, h + MARGIN, cap
        self.abs = tuple(start); self.start = tuple(start)
        self.steps, self.outcome = 1, None
        self.cache = {(0, 0, 0): self._f(self.abs)}
        self.rel = (0, 0, 0)
        self.budget_aware = False

    def _f(self, a):
        return float(self.T[a[0] + self.H, a[1] + self.H, a[2] + self.H])

    def acquire(self, rel, final=False):
        rel = tuple(int(v) for v in rel)
        if self.budget_aware and not final and self.steps >= self.cap - 1:
            raise Budget
        if self.steps >= self.cap:
            self.outcome = "truncated"; raise Done
        a = tuple(s + r for s, r in zip(self.start, rel))
        self.steps += 1
        if any(abs(v) > self.H for v in a):
            self.abs = a; self.outcome = "left_area"; raise Done
        self.abs, self.rel = a, rel
        v = self._f(a)
        self.cache[rel] = v
        return v

    def val(self, rel):
        rel = tuple(rel)
        return self.cache[rel] if rel in self.cache else self.acquire(rel)

    def goto(self, rel):
        if tuple(rel) != self.rel:
            self.acquire(rel)

    def stop(self):
        self.outcome = "success" if self.abs == (0, 0, 0) else "wrong_stop"


def run(policy, table, h, start, cap=50, budget_aware=True, **kw):
    ep = Ep(table, h, start, cap); ep.budget_aware = budget_aware
    try:
        try:
            policy(ep, **kw)
        except Budget:
            best = max(ep.cache, key=ep.cache.get)
            if best != ep.rel:
                ep.acquire(best, final=True)
        if ep.outcome is None:
            ep.stop()
    except Done:
        pass
    return ep.outcome, ep.steps, sum(abs(v) for v in ep.abs)


def load(measure="lmin_s2"):
    z = np.load(FEAT)
    m = list(z["measures"]).index(measure)
    vids = sorted(k for k in z.files if k.startswith("vol_") and not k.endswith("_h"))
    return {v: (np.log(np.maximum(z[v][..., m], 1e-12)), int(z[v + "_h"])) for v in vids}


def folds():
    return json.load(open(FOLDS))["folds"]


def evaluate(policy, tables, vids, cap=50, n_starts=None, seed=0, **kw):
    rng = np.random.default_rng(seed)
    out = []
    for v in vids:
        T, h = tables[v]
        starts = [(a, b, c) for a in range(-h, h + 1) for b in range(-h, h + 1) for c in range(-h, h + 1)]
        if n_starts:
            starts = [starts[i] for i in rng.choice(len(starts), n_starts, replace=False)]
        for s in starts:
            o, st, d = run(policy, T, h, s, cap, **kw)
            out.append((v, o, st, d))
    succ = np.mean([o == "success" for _, o, _, _ in out])
    per_vol = {}
    for v, o, _, _ in out:
        per_vol.setdefault(v, []).append(o == "success")
    return dict(success=float(succ), macro=float(np.mean([np.mean(x) for x in per_vol.values()])),
                steps=float(np.mean([s for _, _, s, _ in out])),
                wrong_stop=float(np.mean([o == "wrong_stop" for _, o, _, _ in out])),
                truncated=float(np.mean([o == "truncated" for _, o, _, _ in out])),
                left_area=float(np.mean([o == "left_area" for _, o, _, _ in out])),
                worst_vols=sorted(((round(float(np.mean(x)), 2), v) for v, x in per_vol.items()))[:3])


# ----------------------------------------------------------------------------- policies

def _nb(p, ax, d):
    q = list(p); q[ax] += d; return tuple(q)


def hill(ep, steps=(2, 1)):
    """Steepest ascent over the 6 neighbours (reference)."""
    pos = (0, 0, 0)
    for s in steps:
        while True:
            best = pos
            for ax in range(3):
                for sg in (-1, 1):
                    q = _nb(pos, ax, sg * s)
                    if ep.val(q) > ep.val(best):
                        best = q
            if best == pos:
                break
            pos = best
    ep.goto(pos)


def pattern(ep, steps=(2, 1), momentum=True):
    """First-improvement pattern search with momentum: keep moving along a direction while it
    improves, try the most recently successful directions first; certify the end point with
    all 6 unit neighbours."""
    pos = (0, 0, 0)
    dirs = [(ax, sg) for ax in range(3) for sg in (1, -1)]
    for s in steps:
        while True:
            moved = False
            for i, (ax, sg) in enumerate(list(dirs)):
                q = _nb(pos, ax, sg * s)
                if ep.val(q) > ep.val(pos):
                    pos = q; moved = True
                    while momentum and ep.val(_nb(pos, ax, sg * s)) > ep.val(pos):
                        pos = _nb(pos, ax, sg * s)
                    dirs.remove((ax, sg)); dirs.insert(0, (ax, sg))
                    # the opposite direction cannot improve right after a successful move
                    break
            if not moved:
                break
    ep.goto(pos)


def parabolic(ep, s0=2, cycles=4, certify=True):
    """Per-axis parabola through (-s, 0, +s) in log-sharpness, jump to the rounded vertex
    (clipped to +-2s), cycle the axes; then unit-step hill climb to certify."""
    pos = (0, 0, 0)
    s = s0
    for c in range(cycles):
        moved = False
        for ax in range(3):
            f0, fm, fp = ep.val(pos), ep.val(_nb(pos, ax, -s)), ep.val(_nb(pos, ax, s))
            den = fm - 2 * f0 + fp
            if den < 0:
                t = 0.5 * s * (fm - fp) / den
                t = int(np.clip(np.round(t), -2 * s, 2 * s))
            else:
                t = -s if fm > fp else s
            if t != 0:
                q = _nb(pos, ax, t)
                if ep.val(q) > f0:
                    pos = q; moved = True
        if not moved:
            if s == 1:
                break
            s = 1
    if certify:
        hill_from(ep, pos)
    else:
        ep.goto(pos)


def hill_from(ep, pos, s=1):
    while True:
        best = pos
        for ax in range(3):
            for sg in (-1, 1):
                q = _nb(pos, ax, sg * s)
                if ep.val(q) > ep.val(best):
                    best = q
        if best == pos:
            break
        pos = best
    ep.goto(pos)


POLICIES = {"hill": hill, "pattern": pattern, "parabolic": parabolic}

if __name__ == "__main__":
    import sys, time
    tables = load(sys.argv[1] if len(sys.argv) > 1 else "lmin_s2")
    for name, pol in POLICIES.items():
        t = time.time()
        r = [evaluate(pol, tables, f["val"]) for f in folds()]
        print(f"{name:10s} success {np.mean([x['success'] for x in r]):.3f}  steps {np.mean([x['steps'] for x in r]):.1f}"
              f"  per fold {[round(x['success'], 3) for x in r]}  {time.time()-t:.0f}s")
