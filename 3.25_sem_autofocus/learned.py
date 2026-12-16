"""Learned jump from a probe star of log-sharpness values (steer_lmin, sigma 2).

Features at centre c: log f(c + d) - log f(c) for every probe offset d in the star (default +-2 on
each axis), + log f(c) - median over the star. Label: optimum offset -c per axis (clipped to +-5).
One gradient-boosted classifier per axis, trained on the training volumes of a CV fold only.
Policy: star at the start -> jump to the predicted optimum -> (optionally a second star + jump)
-> unit-step hill climb to certify the end point.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from offline import load, folds, evaluate, hill_from, _nb, MARGIN

STAR2 = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]
STAR1 = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
CLIP = 5


def feats(vals_c, vals_star):
    """vals_*: scalars or per-measure vectors (log values)."""
    vs = np.asarray(vals_star, float); vc = np.asarray(vals_c, float)
    d = (vs - vc).ravel()
    med = vc - np.median(np.concatenate([vs.reshape(len(vals_star), -1), vc.reshape(1, -1)]), 0)
    extra = vc.ravel()[N_LOG[0]:] if vc.ndim and N_LOG[0] else []
    return np.concatenate([d, np.atleast_1d(med), extra])


def dataset(tables, vids, star, region=None):
    X, Y = [], []
    for v in vids:
        T, h = tables[v]; H = h + MARGIN
        T = FT.get(v, T)
        r = h if region is None else min(region, h)
        for a in range(-r, r + 1):
            for b in range(-r, r + 1):
                for c in range(-r, r + 1):
                    vc = T[a + H, b + H, c + H]
                    vs = [T[a + H + d[0], b + H + d[1], c + H + d[2]] for d in star]
                    X.append(feats(vc, vs)); Y.append(np.clip([-a, -b, -c], -CLIP, CLIP))
    return np.array(X), np.array(Y)


def fit(tables, vids, star):
    X, Y = dataset(tables, vids, star)
    return [HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=0).fit(X, Y[:, ax]) for ax in range(3)]


def predict(models, x):
    return tuple(int(m.predict(x[None])[0]) for m in models)


def pred_table(models, T, h, star):
    """Batch-predict the offset at every cube point whose star stays inside the cube."""
    H = h + MARGIN; r = H - max(max(abs(v) for v in d) for d in star)
    T = FT.get(VID_OF.get(id(T)), T)
    pts = [(a, b, c) for a in range(-r, r + 1) for b in range(-r, r + 1) for c in range(-r, r + 1)]
    X = np.array([feats(T[a + H, b + H, c + H], [T[a + H + d[0], b + H + d[1], c + H + d[2]] for d in star]) for a, b, c in pts])
    P = np.stack([m.predict(X) for m in models], 1)
    return {p: tuple(int(v) for v in q) for p, q in zip(pts, P)}


def make_policy(m1, star1=STAR2, m2=None, star2=STAR1, max_jump=None, tabs=None, escapes=0):
    """tabs: {id(T): (pred_table_stage1, pred_table_stage2)} for fast offline evaluation."""
    def policy(ep):
        pos = (0, 0, 0)
        for k, (models, star) in enumerate(((m1, star1), (m2, star2))):
            if models is None:
                continue
            vs = [ep.val(tuple(p + d for p, d in zip(pos, dd))) for dd in star]
            a = tuple(s + p for s, p in zip(ep.start, pos))
            if tabs is not None and a in tabs[id(ep.T)][k]:
                off = tabs[id(ep.T)][k][a]
            else:
                off = predict(models, feats(ep.val(pos), vs))
            if max_jump is not None:
                off = tuple(int(np.clip(o, -max_jump, max_jump)) for o in off)
            if any(off):
                cand = tuple(p + o for p, o in zip(pos, off))
                ep.val(cand)
                # keep the best point seen so far as the next centre
            pos = max(ep.cache, key=ep.cache.get)
        if escapes == 0:
            hill_from(ep, pos)
            return
        for _ in range(escapes + 1):
            pos = climb(ep, pos)
            best = max(ep.cache, key=ep.cache.get)
            if best != pos:                      # a better point was seen earlier: restart there
                pos = best; continue
            if m2 is None:
                break
            vs = [ep.val(tuple(p + d for p, d in zip(pos, dd))) for dd in star2]
            a = tuple(s + p for s, p in zip(ep.start, pos))
            off = tabs[id(ep.T)][1][a] if tabs is not None and a in tabs[id(ep.T)][1] else predict(m2, feats(ep.val(pos), vs))
            cand = tuple(p + o for p, o in zip(pos, off))
            if not any(off) or cand in ep.cache:
                break
            if ep.val(cand) <= ep.val(pos):
                break
            pos = cand
        ep.goto(max(ep.cache, key=ep.cache.get))
    return policy


def climb(ep, pos):
    """Unit-step steepest ascent without the final move (positions only)."""
    while True:
        best = pos
        for ax in range(3):
            for sg in (-1, 1):
                q = _nb(pos, ax, sg)
                if ep.val(q) > ep.val(best):
                    best = q
        if best == pos:
            return pos
        pos = best


FT, VID_OF, N_LOG = {}, {}, [0]


def use_measures(tables, measures, aux=False):
    """Make dataset/pred_table use several measures (same images, no extra steps); with aux, also
    the directional astigmatism features (absolute centre values are added to the features)."""
    FT.clear(); VID_OF.clear(); N_LOG[0] = 0
    if measures is None:
        return
    multi = [load(m) for m in measures]
    A = np.load("results/aux_tables.npz") if aux else None
    for v in tables:
        F = np.stack([mt[v][0] for mt in multi], -1)
        if aux:
            F = np.concatenate([F, A[v]], -1); N_LOG[0] = len(measures)
        FT[v] = F; VID_OF[id(tables[v][0])] = v


if __name__ == "__main__":
    import sys, time
    tables = load("lmin_s2")
    if len(sys.argv) > 1:
        use_measures(tables, sys.argv[1].split(","), aux=len(sys.argv) > 2 and sys.argv[2] == "aux")
    res = {}
    for f in folds():
        t = time.time()
        m1 = fit(tables, f["train"], STAR2)
        m2 = fit(tables, f["train"], STAR1)
        X, Y = dataset(tables, f["val"], STAR2)
        acc = [(np.array([m.predict(X) for m in m1]).T == Y).mean(0)]
        tabs = {id(tables[v][0]): (pred_table(m1, *tables[v], STAR2), pred_table(m2, *tables[v], STAR1)) for v in f["val"]}
        for name, pol in [("star2+star1+hill", make_policy(m1, m2=m2, tabs=tabs)),
                          ("+escape1", make_policy(m1, m2=m2, tabs=tabs, escapes=1)),
                          ("+escape3", make_policy(m1, m2=m2, tabs=tabs, escapes=3))]:
            r = evaluate(pol, tables, f["val"])
            res.setdefault(name, []).append(r)
        print(f"fold {f['fold']}: star2 per-axis acc {np.round(acc[0], 2)}  " +
              "  ".join(f"{k}: {v[-1]['success']:.3f}/{v[-1]['steps']:.1f}" for k, v in res.items()) + f"  {time.time()-t:.0f}s", flush=True)
    if len(sys.argv) > 3:
        caps = [int(c) for c in sys.argv[3].split(",")]
        for f in folds():
            m1 = fit(tables, f["train"], STAR2); m2 = fit(tables, f["train"], STAR1)
            tabs = {id(tables[v][0]): (pred_table(m1, *tables[v], STAR2), pred_table(m2, *tables[v], STAR1)) for v in f["val"]}
            for cap in caps:
                res.setdefault(f"learned cap {cap}", []).append(evaluate(make_policy(m1, m2=m2, tabs=tabs, escapes=1), tables, f["val"], cap=cap))
        from offline import hill
        for cap in caps:
            res[f"hill cap {cap}"] = [evaluate(hill, tables, f["val"], cap=cap) for f in folds()]
    for k, v in res.items():
        print(f"{k:18s} success {np.mean([x['success'] for x in v]):.3f}  steps {np.mean([x['steps'] for x in v]):.1f}")
