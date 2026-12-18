"""Single-measurement triage: normal / physical novelty / artifact, leave-one-dataset-out over the three BEPS samples.
Also a type-holdout run (some generator types never seen in training) and the cAFM real defect.

    python passive.py [--save DIR]   # fit (default); --save also writes every fitted model to DIR
    python passive.py --load DIR     # no fitting: use the models saved in DIR (LightGBM text files);
                                     # features from results/passive_data.npz if present, else regenerated"""
import os, sys, json, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score, f1_score
import bench as B
from features import Ref, NAMES

BEPS = ["PTO_BEPS_1d3um", "PTO_BEPS_1d7um", "PTO_BEPS_3um"]
DONOR = {"PTO_BEPS_1d3um": "PTO_BEPS_3um", "PTO_BEPS_3um": "PTO_BEPS_1d3um", "PTO_BEPS_1d7um": None}


def make(name, seed, n_norm=300, n_art=300, n_survey=150):
    sc = B.Scope(name, seed=seed, donor_name=DONOR.get(name)); R, C = sc.shape; rng = np.random.default_rng(seed + 99)
    surv = [sc.measure(*divmod(int(f), C))[1] for f in rng.choice(R * C, n_survey, replace=False)]   # includes natural artifacts
    ref = Ref(surv, sc.v); X, y, k = [], [], []
    clean = lambda i, j: sc.S[i, j] + rng.normal(0, .5 * sc.noise, sc.S.shape[-1])
    norm = np.flatnonzero(~sc.nov.ravel())
    for f in rng.choice(norm, n_norm, replace=False): X.append(ref.feats(clean(*divmod(int(f), C)))); y.append(0); k.append("normal")
    for i, j in zip(*np.nonzero(sc.nov)): X.append(ref.feats(clean(i, j))); y.append(1); k.append(sc.kind_map[i, j])
    sv = B.Scope(name, seed=seed + 500, donor_name=DONOR.get(name), kinds=B.VAR if DONOR.get(name) else B.VAR[1:])   # control: in-distribution variants
    for i, j in zip(*np.nonzero(sv.nov)): X.append(ref.feats(sv.S[i, j] + rng.normal(0, .5 * sc.noise, sc.S.shape[-1]))); y.append(3); k.append("var:" + sv.kind_map[i, j])
    for t in range(n_art):
        f = int(rng.choice(np.flatnonzero(sc.nov.ravel())) if rng.random() < .2 else rng.choice(norm)); a = B.ART[t % len(B.ART)]
        X.append(ref.feats(B.artifact(a, clean(*divmod(f, C)), rng))); y.append(2); k.append(a)
    return np.array(X), np.array(y), np.array(k)


def fit(X, y):
    X, y = X[y < 3], y[y < 3]
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=15, min_child_samples=10, class_weight="balanced", verbose=-1).fit(X, y)


class Saved:
    """A LightGBM model saved with save_model(); predict_proba as the sklearn wrapper (classes 0/1/2)."""
    def __init__(self, path): self.booster = lgb.Booster(model_file=path)
    def predict_proba(self, X): return self.booster.predict(np.asarray(X, float))


def model_io(argv):
    """-> get(name, fit_fn): fit_fn() by default (saved to DIR with --save), or the model saved in DIR with --load."""
    mode = next((a for a in ("--save", "--load") if a in argv), None); d = argv[argv.index(mode) + 1] if mode else None
    if mode == "--save": os.makedirs(d, exist_ok=True)
    def get(name, fit_fn):
        if mode == "--load": return Saved(f"{d}/{name}.txt")
        m = fit_fn()
        if mode == "--save": m.booster_.save_model(f"{d}/{name}.txt")
        return m
    return get


def report(m, X, y, k):
    pv = m.predict_proba(X[y == 3]); var = {"pred_novelty": float((pv.argmax(1) == 1).mean()), "pred_normal": float((pv.argmax(1) == 0).mean())}
    X, y, k = X[y < 3], y[y < 3], k[y < 3]
    p = m.predict_proba(X); pred = p.argmax(1); out = {"macroF1": f1_score(y, pred, average="macro")}
    o = y > 0; out["outlier_auc_unsup_pca"] = roc_auc_score(o, X[:, NAMES.index("pca_err")]); out["outlier_auc"] = roc_auc_score(o, 1 - p[:, 0])
    out["nov_vs_art_auc"] = roc_auc_score(y[o] == 1, p[o, 1] / (p[o, 1] + p[o, 2]))
    out["outlier_auc_unsup_knn"] = roc_auc_score(o, X[:, NAMES.index("knn")])
    g = X[:, NAMES.index("knn")] > 1; out["gate_rate"] = {c: float(g[y == c].mean()) for c in (0, 1, 2)}
    out["nov_vs_art_auc_gated"] = roc_auc_score(y[g & o] == 1, p[g & o, 1] / (p[g & o, 1] + p[g & o, 2]))
    out["recall"] = {kk: float((pred[k == kk] == y[k == kk]).mean()) for kk in np.unique(k)}
    out["variants"] = var; return out


if __name__ == "__main__":
    get = model_io(sys.argv)
    if "--load" in sys.argv and (os.path.exists("results/passive_data.npz") or os.path.exists("work/runs/3.14/data/passive_data.npz")):   # features of the saved run: skip the simulator
        z = np.load((p if os.path.exists(p := "results/passive_data.npz") else "work/runs/3.14/data/passive_data.npz")); data = {n: [tuple(z[f"{n}_{i}_{c}"] for c in "Xyk") for i in range(3)] for n in BEPS}
    else:
        data = {n: [make(n, s) for s in range(3)] for n in BEPS}
    cat = lambda L: tuple(np.concatenate(z) for z in zip(*L))
    res = {}
    for test in BEPS:
        Xtr, ytr, _ = cat([d for n in BEPS if n != test for d in data[n]]); Xte, yte, kte = cat(data[test])
        res[test] = report(get(f"loso_{test}", lambda: fit(Xtr, ytr)), Xte, yte, kte); print(test, json.dumps(res[test], default=float, indent=0)[:900])
    HOLD = {"pickup", "clip", "coercive"}   # generator types never seen in training
    for test in BEPS:
        Xtr, ytr, ktr = cat([d for n in BEPS if n != test for d in data[n]]); keep = ~np.isin(ktr, list(HOLD))
        Xte, yte, kte = cat(data[test]); r = report(get(f"typeholdout_{test}", lambda: fit(Xtr[keep], ytr[keep])), Xte, yte, kte)
        res[test + "_typeholdout"] = r; print(test, "type-holdout", {kk: round(v, 2) for kk, v in r["recall"].items() if kk in HOLD}, "macroF1 %.3f" % r["macroF1"])
    json.dump(res, open("results/passive.json", "w"), indent=1, default=float)
    np.savez("results/passive_data.npz", **{f"{n}_{i}_{c}": a for n in BEPS for i, d in enumerate(data[n]) for c, a in zip("Xyk", d)})
