"""(1) Single-feature argmax/argmin rule search per trace on the full patch-feature + context library (rules are
selected on steps 0-69 and scored on 70-99); (2) conditional-logit reward models (softmax over the 20 candidates,
L2, standardised features) with the same temporal split; (3) cross-trace GPT generalisation (fit on two GPT traces,
test on the third)."""
import numpy as np, pandas as pd, json, torch, sys, os
import common as C
from patchfeats import pf

R = "work/runs"
SAVE = sys.argv[sys.argv.index("--save-models") + 1] if "--save-models" in sys.argv else None   # e.g. work/runs/1.3/models
df = pd.read_parquet(f"{R}/1.3_features.parquet"); T = C.traces(); k0 = list(T)[0]
P = np.array([np.array(T[k0][s]["patches"]) for s in range(100)])
pfd = pd.DataFrame([dict(step=s, cand=c, **{"p_" + a: b for a, b in pf(P[s, c]).items()}) for s in range(100) for c in range(20)])
df = df.merge(pfd, on=["step", "cand"]); df["d_prev_min"] = df["d_prev_min"].fillna(df["d_prev_min"].max()); df["d_last"] = df["d_last"].fillna(df["d_last"].max())
df.to_parquet(f"{R}/1.3_features_full.parquet")
FE = [c for c in df.columns if c not in ("trace", "step", "cand", "chosen", "x", "y", "cand_index")] + ["x", "y", "cand_index"]
TR, TE = df.step < 70, df.step >= 70


def acc_rule(g, f, s):
    v = g.assign(v=s * g[f]); return v.loc[v.groupby("step")["v"].idxmax(), "chosen"].mean()


def clogit(tr, te, feats, l2=1e-2, iters=400):
    mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
    def tens(g): X = ((g[feats] - mu) / sd).fillna(0).values.reshape(-1, 20, len(feats)); y = g.chosen.values.reshape(-1, 20).argmax(1); return torch.tensor(X, dtype=torch.float64), torch.tensor(y)
    Xt, yt = tens(tr.sort_values(["step", "cand"])); Xe, ye = tens(te.sort_values(["step", "cand"]))
    w = torch.zeros(len(feats), dtype=torch.float64, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=iters, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(Xt @ w, yt) + l2 * (w ** 2).sum(); l.backward(); return l
    opt.step(closure)
    with torch.no_grad():
        se = Xe @ w; acc = (se.argmax(1) == ye).float().mean().item(); top3 = (se.topk(3, 1).indices == ye[:, None]).any(1).float().mean().item()
        nll = torch.nn.functional.cross_entropy(se, ye).item()
    model = dict(feats=list(feats), mu=[float(v) for v in mu], sd=[float(v) for v in sd], w=[float(v) for v in w.detach().numpy()])
    return acc, top3, nll, dict(zip(feats, w.detach().numpy().round(3))), model


out, models = {}, {}
for k, g in df.groupby("trace"):
    tr, te = g[g.step < 70], g[g.step >= 70]
    rules = sorted(((acc_rule(tr, f, s), f, s) for f in FE for s in (1, -1)), reverse=True)
    best_tr, f, s = rules[0]; best_te = acc_rule(te, f, s)
    a, t3, nll, w, models[f"clogit_{k}"] = clogit(tr, te, FE)
    models[f"rule_{k}"] = dict(feature=f, sign=s)
    top = sorted(w.items(), key=lambda z: -abs(z[1]))[:6]
    out[k] = dict(rule=f"{'max' if s > 0 else 'min'} {f}", rule_train=round(best_tr, 3), rule_test=round(best_te, 3),
                  clogit_test_top1=round(a, 3), clogit_test_top3=round(t3, 3), clogit_test_nll=round(nll, 3), uniform_nll=round(np.log(20), 3), top_weights=top)
    print(k, json.dumps(out[k], default=float))

# cross-trace GPT: fit on two traces (all steps), test on the third
gpt = [k for k in T if k.startswith("gpt")]
for held in gpt:
    tr = df[df.trace.isin([k for k in gpt if k != held])].copy(); tr["step"] = tr["step"] + 100 * tr.trace.map({k: i for i, k in enumerate(gpt)})
    a, t3, nll, w, models[f"clogit_crossGPT_{held}"] = clogit(tr, df[df.trace == held], FE, l2=5e-2)
    out[f"crossGPT_{held}"] = dict(top1=round(a, 3), top3=round(t3, 3), nll=round(nll, 3), top_weights=sorted(w.items(), key=lambda z: -abs(z[1]))[:6])
    print("cross", held, out[f"crossGPT_{held}"])
json.dump(out, open("results/analysis.json", "w"), indent=1, default=float)
if SAVE:   # fitted rules and conditional-logit rewards (feature order, standardisation, weights), for infer.py
    os.makedirs(SAVE, exist_ok=True); json.dump(models, open(f"{SAVE}/analyse_models.json", "w"), indent=1)
