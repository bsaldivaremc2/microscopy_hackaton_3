"""Rank the 4 candidates of every image by predicted quality, and score against the key.
Truth per image: proofread is best (target 1), models ordered by mIoU to the proofread map.
Metrics (per image, averaged): top1 = predicted best is the proofread map; worst = predicted worst is the true worst;
rho = Spearman between predicted and true order; exact = whole order right; regret = mIoU lost by picking the
predicted best instead of the proofread map.
Rankers: random; single GT-free scores (consensus, lone-dissent pixels, edge alignment, fragments);
LightGBM lambdarank on all features, leave-one-batch-out (7 batches), so no image of the test batch is seen.
Every fitted fold model is saved to RUNS/models/<features>_b<batch>_s<seed>.txt (LightGBM text format).
python rank.py                                    -> fit, save models, results/rank_eval.json, results/ranking_fib.csv
python rank.py --model-dir work/runs/1.8/models   -> same outputs from the saved models, no fitting"""
import argparse, glob, json, os, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
import common as C

F = pd.read_parquet(f"{C.RUNS}/feat_fib.parquet")
FEATS = [c for c in F.columns if c not in ("image_id", "batch", "slot", "who", "target_miou")]
LOAD = None                      # set to a model directory to load the fold models instead of fitting them


def metrics(F, score):
    out = []
    for iid, g in F.assign(s=score).groupby("image_id"):
        t = g.target_miou.values; s = g.s.values
        out.append(dict(top1=float(g.who.values[s.argmax()] == "proofread"), worst=float(t[s.argmin()] == t.min()),
                        rho=spearmanr(s, t)[0] if np.ptp(s) > 0 else 0.0, exact=float((np.argsort(-s) == np.argsort(-t)).all()),
                        regret=float(t.max() - t[s.argmax()])))
    return pd.DataFrame(out).mean().round(4).to_dict()


def lobo(F, feats, params=None, seed=0, tag="all"):
    score = np.zeros(len(F))
    rel = (F.groupby("image_id").target_miou.rank(method="first") - 1).astype(int)       # 0..3 relevance, proofread = 3
    for b in sorted(F.batch.unique()):
        tr, te = F.batch != b, F.batch == b; Ft = F[tr].sort_values("image_id")
        path = f"{LOAD or C.RUNS + '/models'}/{tag}_b{b}_s{seed}.txt"
        if LOAD:
            m = lgb.Booster(model_file=path); assert m.feature_name() == feats, path
            score[te.values] = m.predict(F.loc[te, feats]); continue
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, **(params or {}))
        m.fit(Ft[feats], rel[Ft.index], group=Ft.groupby("image_id", sort=True).size().values)
        score[te.values] = m.predict(F.loc[te, feats])
        os.makedirs(os.path.dirname(path), exist_ok=True); m.booster_.save_model(path)
    return score, m


def score_new(Fnew, model_dir="work/runs/1.8/models"):
    """Rank candidates of new images (features from features.py, no key needed): average of the 21 saved full-feature
    fold models (7 held-out batches x 3 seeds), then the two-stage rule. Returns (ranker score, final score)."""
    ms = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f"{model_dir}/all_b*_s*.txt"))]
    ens = np.mean([m.predict(Fnew[FEATS]) for m in ms], 0)
    two = Fnew.cons_miou.values.copy(); best = pd.Series(ens, index=Fnew.index).groupby(Fnew.image_id).idxmax()
    two[Fnew.index.get_indexer(best.values)] = 10.0
    return ens, two


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", help="load saved fold models from here instead of fitting")
    LOAD = ap.parse_args().model_dir
    rng = np.random.default_rng(0); res = {}
    res["random (mean of 20)"] = pd.DataFrame([metrics(F, rng.random(len(F))) for _ in range(20)]).mean().round(4).to_dict()
    for name, s in [("consensus mIoU", F.cons_miou), ("fewest lone-dissent pixels", -F.lone), ("fewest minority pixels", -F.minority),
                    ("edge alignment", F.edge_on_bnd), ("fewest tiny fragments", -F[[f"tiny_{c}" for c in C.CLASSES]].sum(1))]:
        res[name] = metrics(F, s.values)
    ens = np.mean([lobo(F, FEATS, seed=s)[0] for s in range(3)], 0); res["LightGBM ranker, LOBO (3 seeds)"] = metrics(F, ens)
    # two-stage: the ranker picks the best candidate (proofread-like); the rest are ordered by consensus
    two = F.cons_miou.values.copy(); best = pd.Series(ens, index=F.index).groupby(F.image_id).idxmax()
    two[F.index.get_indexer(best.values)] = 10.0; res["two-stage: ranker top-1, consensus for the rest"] = metrics(F, two)
    no_cons = [c for c in FEATS if not c.startswith(("cons_", "lone", "minority"))]
    res["ranker without consensus features"] = metrics(F, np.mean([lobo(F, no_cons, seed=s, tag="nocons")[0] for s in range(3)], 0))
    only_cons = [c for c in FEATS if c.startswith(("cons_", "lone", "minority"))]
    res["ranker with consensus features only"] = metrics(F, np.mean([lobo(F, only_cons, seed=s, tag="conly")[0] for s in range(3)], 0))
    for k, v in res.items(): print(f"{k:38s}", v)
    json.dump(res, open("results/rank_eval.json", "w"), indent=1)
    F.assign(score=ens, final_score=two)[["image_id", "batch", "slot", "who", "target_miou", "score", "final_score"]].to_csv("results/ranking_fib.csv", index=False)
    _, m = lobo(F, FEATS); imp = pd.Series(getattr(m, "booster_", m).feature_importance("gain"), FEATS).sort_values(ascending=False)
    print("top features (gain, last fold):", imp.head(12).round(0).to_dict())
