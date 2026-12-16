"""Combine retrieval candidates with CNN image predictions; evaluate variants on the validation split."""
import sys, json
import numpy as np
import data as S
from retrieval import Retriever, split
from cnn import RUNS, TGT

W = dict(a=1 / 0.15, b=1 / 0.15, gamma=1 / 3.0, nat=1 / 0.5)   # inverse of typical CNN errors


LAM = 1.0   # weight of the prototype log-probability


def choose(R, formula, p, w_cost=0.3, k=50, lam=None):
    lam = LAM if lam is None else lam
    cands = R.candidates(formula, k=k)
    best, bc = None, 1e9
    for i, m, cost in cands:
        s = R.df.s[i]
        d = (W["a"] * abs(s["abc"][0] - p[0]) + W["b"] * abs(s["abc"][1] - p[1]) + W["gamma"] * abs(s["angles"][2] - p[3])
             + W["nat"] * abs(len(s["species"]) - p[4]) + w_cost * cost)
        if len(p) > len(TGT) and "pid" in R.df:
            d -= lam * p[len(TGT) + int(R.df.pid[i])]
        if d < bc:
            bc, best = d, (i, m, cost)
    return best


def variants(R, df, P):
    out = {k: [] for k in ("first", "img_select", "img_select+cnn_ab", "img_select+cnn_abc")}
    for f, p in zip(df.formula, P):
        c0 = R.candidates(f, k=1)[0]
        out["first"].append(R.build(f, *c0[:2]))
        i, m, _ = choose(R, f, p)
        base = R.build(f, i, m)
        out["img_select"].append(base)
        s = R.df.s[i]
        sq = abs(s["abc"][0] - s["abc"][1]) < 1e-3     # keep a = b symmetry of the template
        a_, b_ = (0.5 * (p[0] + p[1]),) * 2 if sq else (p[0], p[1])
        out["img_select+cnn_ab"].append(dict(base, abc=(float(a_), float(b_), s["abc"][2])))
        out["img_select+cnn_abc"].append(dict(base, abc=(float(a_), float(b_), float(p[2]))))
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "resnet34_s0"
    tr = S.load("train"); tr["pid"] = np.load("results/proto_ids_train.npy"); fit, val = split(tr); R = Retriever(fit)
    P = np.mean([np.load(f"{RUNS}/pred_val_{t}.npy") for t in tag.split(",")], 0)
    Y = np.array([[s["abc"][0], s["abc"][1], s["abc"][2], s["angles"][2], len(s["species"])] for s in val.s])
    print("CNN val MAE", dict(zip(TGT, np.abs(P[:, :5] - Y).mean(0).round(3))))
    res = {}
    lams = [0.0, 0.5, 1.0, 2.0, 4.0] if P.shape[1] > 5 else [0.0]
    for lam in lams:
        LAM = lam
        globals()["LAM"] = lam
        for k, preds in variants(R, val, P).items():
            if k == "first" and lam != lams[0]:
                continue
            m, per = S.metrics(list(val.s), preds); res[f"{k}@{lam}"] = m; print(lam, k, {a: round(b, 4) for a, b in m.items()}, flush=True)
    with open("results/select_eval.jsonl", "a") as f:
        f.write(json.dumps(dict(tag=tag, **res)) + "\n")
