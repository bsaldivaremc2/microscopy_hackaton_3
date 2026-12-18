"""Inference with the saved fitted models (no refitting): scores the rules, pair rules, conditional-logit rewards and
LightGBM rankers saved by `analyse.py --save-models DIR` and `combos.py --save-models DIR` on the held-out steps
70-99 (cross-run GPT models on the whole held-out run) and compares with results/analysis.json and results/combos.json.
Usage: python infer.py --model-dir work/runs/1.3/models"""
import sys, json
import numpy as np, pandas as pd, lightgbm as lgb

M = sys.argv[sys.argv.index("--model-dir") + 1] if "--model-dir" in sys.argv else "work/runs/1.3/models"
A, B = json.load(open(f"{M}/analyse_models.json")), json.load(open(f"{M}/combos_models.json"))
RA, RB = json.load(open("results/analysis.json")), json.load(open("results/combos.json"))
df = pd.read_parquet("work/runs/1.3_features_full.parquet")


def acc(g, v): g = g.assign(v=np.asarray(v)); return g.loc[g.groupby("step")["v"].idxmax(), "chosen"].mean()


def clogit_score(g, m):
    g = g.sort_values(["step", "cand"]); X = ((g[m["feats"]] - m["mu"]) / m["sd"]).fillna(0).values.reshape(-1, 20, len(m["feats"]))
    s = X @ np.array(m["w"]); y = g.chosen.values.reshape(-1, 20).argmax(1); top3 = np.argsort(-s, 1, kind="stable")[:, :3]
    ls = s - s.max(1, keepdims=True); nll = -(ls[np.arange(len(y)), y] - np.log(np.exp(ls).sum(1))).mean()
    return (s.argmax(1) == y).mean(), (top3 == y[:, None]).any(1).mean(), nll


rows, ok = [], True
for k, g in df.groupby("trace"):
    g = g.sort_values(["step", "cand"]).reset_index(drop=True); te = g.step >= 70
    r = A[f"rule_{k}"]; rule = acc(g[te], r["sign"] * g.loc[te, r["feature"]])
    c1, c3, nll = clogit_score(g[te], A[f"clogit_{k}"])
    p = B["pairs"][k]; za, zb = [(p["s" + n] * (g.loc[te, p[n]] - p["mu"][i]) / p["sd"][i]) for i, n in enumerate("ab")]
    pair = acc(g[te], za + zb if p["op"] == "sum" else (za + 3) * (zb + 3))
    gb = acc(g[te], lgb.Booster(model_file=f"{M}/lgbm_{k}.txt").predict(g.loc[te, B["lgbm_features"]]))
    new = dict(rule_test=rule, clogit_test_top1=c1, clogit_test_top3=c3, clogit_test_nll=nll, pair_test=pair, lgbm_test=gb)
    ref = {**{a: RA[k][a] for a in ("rule_test", "clogit_test_top1", "clogit_test_top3", "clogit_test_nll")}, **{a: RB[k][a] for a in ("pair_test", "lgbm_test")}}
    best = rule if RA[k]["rule_train"] >= RB[k]["pair_train"] else pair   # the README "Rule" column: rule or pair, picked on training steps
    rows.append(dict(trace=k, readme_rule=round(best, 3), **{a: round(v, 3) for a, v in new.items()}))
    ok &= all(abs(round(new[a], 3) - ref[a]) < 1e-9 for a in ref)
for k in [k for k in A if k.startswith("clogit_crossGPT_")]:
    held = k[len("clogit_crossGPT_"):]; c1, c3, nll = clogit_score(df[df.trace == held], A[k]); ref = RA[f"crossGPT_{held}"]
    rows.append(dict(trace="cross " + held, clogit_test_top1=round(c1, 3), clogit_test_top3=round(c3, 3), clogit_test_nll=round(nll, 3)))
    ok &= all(abs(round(v, 3) - ref[a]) < 1e-9 for v, a in [(c1, "top1"), (c3, "top3"), (nll, "nll")])
print(pd.DataFrame(rows).to_string(index=False))
print("matches results/analysis.json and results/combos.json:", ok)
