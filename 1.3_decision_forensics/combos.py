"""Two-feature rank combinations (z-score sum, product, ratio) selected on steps 0-69, scored on 70-99, plus a
LightGBM lambdarank model as a non-linear upper reference. GPT locality rules (nearest to last / any previous)."""
import numpy as np, pandas as pd, json, itertools, sys, os, lightgbm as lgb
SAVE = sys.argv[sys.argv.index("--save-models") + 1] if "--save-models" in sys.argv else None   # e.g. work/runs/1.3/models
df = pd.read_parquet("work/runs/1.3_features_full.parquet")
FE = [c for c in df.columns if c.startswith("p_")] + ["d_prev_min", "d_last", "n_visited_30", "r_centre"]


def acc(g, v): g = g.assign(v=v); return g.loc[g.groupby("step")["v"].idxmax(), "chosen"].mean()


out, pairs = {}, {}
if SAVE: os.makedirs(SAVE, exist_ok=True)
for k, g in df.groupby("trace"):
    g = g.sort_values(["step", "cand"]).reset_index(drop=True); tr, te = g.step < 70, g.step >= 70
    Z = (g[FE] - g.loc[tr, FE].mean()) / g.loc[tr, FE].std().replace(0, 1)
    best = (0, None)
    for a, b in itertools.combinations(FE, 2):
        for sa in (1, -1):
            for sb in (1, -1):
                for op in ("sum", "prod"):
                    v = sa * Z[a] + sb * Z[b] if op == "sum" else (sa * Z[a] + 3) * (sb * Z[b] + 3)
                    s = acc(g[tr], v[tr])
                    if s > best[0]: best = (s, (a, sa, b, sb, op), v)
    s, spec, v = best
    m = lgb.LGBMRanker(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=10, verbose=-1)
    m.fit(g.loc[tr, FE], g.loc[tr, "chosen"], group=[20] * 70)
    gb = acc(g[te], m.predict(g.loc[te, FE]))
    imp = sorted(zip(FE, m.booster_.feature_importance("gain")), key=lambda z: -z[1])[:4]
    out[k] = dict(pair=f"{'+' if spec[1]>0 else '-'}{spec[0]} {spec[4]} {'+' if spec[3]>0 else '-'}{spec[2]}", pair_train=round(s, 3), pair_test=round(acc(g[te], v[te]), 3),
                  lgbm_test=round(gb, 3), lgbm_top=[(a, round(float(b), 1)) for a, b in imp],
                  nearest_last_test=round(acc(g[te], -g.loc[te, "d_last"]), 3), nearest_any_test=round(acc(g[te], -g.loc[te, "d_prev_min"]), 3))
    print(k, out[k], flush=True)
    if SAVE:   # pair rule with its training standardisation, and the LightGBM ranker
        mu, sd = g.loc[tr, FE].mean(), g.loc[tr, FE].std().replace(0, 1)
        pairs[k] = dict(a=spec[0], sa=spec[1], b=spec[2], sb=spec[3], op=spec[4], mu=[float(mu[spec[0]]), float(mu[spec[2]])], sd=[float(sd[spec[0]]), float(sd[spec[2]])])
        m.booster_.save_model(f"{SAVE}/lgbm_{k}.txt")
json.dump(out, open("results/combos.json", "w"), indent=1)
if SAVE: json.dump(dict(lgbm_features=FE, pairs=pairs), open(f"{SAVE}/combos_models.json", "w"), indent=1)
