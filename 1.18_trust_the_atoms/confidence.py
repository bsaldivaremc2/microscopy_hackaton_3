"""Learned image confidence + official scoring.
The confidence model (gradient boosting, predicts image F1 from trust features) is fit on ladder VALIDATION scenes
only and frozen; then test-ladder and experimental predictions are written in the prediction-CSV contract and scored
by the starter's evaluator (full coverage + selective 25/50/75/100 %, reliable yield).
The fitted models are saved as plain arrays (no pickle) to RUNS/models/conf_<method>.npz and can be reloaded:
python confidence.py                                     -> fit on validation, save models, score
python confidence.py --model-dir work/runs/1.18/models   -> load the saved models, no fitting, score"""
import argparse, json, os, subprocess, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import common as C

FEAT = ["n_direct", "n_gauss", "agree_f1", "agree_err", "weak_frac", "conf_min", "conf_med", "conf_q10", "noise", "hmax"]
PY = sys.executable


def save_trees(m, path):
    """Store a fitted HistGradientBoostingRegressor (numeric features, squared error) as its tree node tables."""
    assert m.n_trees_per_iteration_ == 1 and m.is_categorical_ is None
    np.savez(path, baseline=np.ravel(m._baseline_prediction), features=np.array(FEAT),
             **{f"tree{i:04d}": p[0].nodes for i, p in enumerate(m._predictors)})


class Trees:
    """Loads save_trees output; predict() walks the trees exactly as sklearn does (x <= threshold -> left)."""
    def __init__(self, path):
        z = np.load(path, allow_pickle=False); assert list(z["features"]) == FEAT, path
        self.base = float(z["baseline"][0]); self.trees = [z[k] for k in sorted(z.files) if k.startswith("tree")]

    def predict(self, X):
        X = np.asarray(X, np.float64); out = np.full(len(X), self.base); r = np.arange(len(X))
        for t in self.trees:
            i = np.zeros(len(X), np.int64)
            for _ in range(int(t["depth"].max())):
                x = X[r, t["feature_idx"][i]]
                left = np.where(np.isnan(x), t["missing_go_to_left"][i] == 1, x <= t["num_threshold"][i])
                i = np.where(t["is_leaf"][i] == 1, i, np.where(left, t["left"][i], t["right"][i]))
            out += t["value"][i]
        return out


def write_csv(df, path, conf_col):
    out = []
    for r in df.itertuples():
        ic = float(getattr(r, conf_col))
        if len(r.xy) == 0: out.append(dict(image_id=r.image_id, x="", y="", confidence="", image_confidence=ic, method=r.method))
        for (x, y), c in zip(r.xy, r.conf if len(r.conf) == len(r.xy) else [""] * len(r.xy)):
            out.append(dict(image_id=r.image_id, x=x, y=y, confidence=c, image_confidence=ic, method=r.method))
    pd.DataFrame(out).to_csv(path, index=False)


def evaluate(data, csv, method, out):
    ab = os.path.abspath                                    # the evaluator runs from the starter repo: pass absolute paths
    subprocess.run([PY, "-m", "atoms_challenge.cli", "evaluate", "--data", ab(f"{C.P}/{data}"), "--predictions", ab(csv), "--method", method, "--out", ab(out)],
                   check=True, capture_output=True, cwd=C.R)
    return json.load(open(f"{out}/summary.json"))


if __name__ == "__main__":
    def preds(name):   # results/<name>.pkl from run.py, else the parquet copy shipped with the weights zip
        pkl, pq = f"results/{name}.pkl", f"{C.RUNS}/preds/{name}.parquet"
        return pd.read_pickle(pkl) if os.path.exists(pkl) else pd.read_parquet(pq)
    V, T, E = preds("pred_ladder_validation"), preds("pred_ladder_test"), preds("pred_experimental_None")
    ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", help="load saved confidence models from here instead of fitting")
    load = ap.parse_args().model_dir; models = {}
    for meth in ("unet_enh", "unet_direct", "gaussian"):
        if load: models[meth] = Trees(f"{load}/conf_{meth}.npz"); continue
        v = V[V.method == meth]
        models[meth] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(v[FEAT], v.f1)
        os.makedirs(f"{C.RUNS}/models", exist_ok=True); save_trees(models[meth], f"{C.RUNS}/models/conf_{meth}.npz")
    res = {}
    for name, df, data in (("ladder_test", T, "ladder"), ("experimental", E, "experimental")):
        df = df.copy(); df["learned_conf"] = np.nan
        for meth, m in models.items():
            k = df.method == meth; df.loc[k, "learned_conf"] = m.predict(df.loc[k, FEAT])
        for meth in ("raw", "gaussian", "unet_enh", "unet_direct"):
            d = df[df.method == meth]
            for cname in (["base_conf"] + (["learned_conf"] if meth in models else [])):
                p = f"{C.RUNS}/{name}_{meth}_{cname}.csv"; write_csv(d, p, cname)
                s = evaluate(data, p, meth, f"{C.RUNS}/eval_{name}_{meth}_{cname}")
                mm = s["methods"][meth]; a = mm["all_images"]
                sel = {f'{x["requested_coverage"]}': dict(fail=round(x["accepted_failure_rate"], 4), yield_=round(x["reliable_yield"], 4), f1=round(x["f1"], 4)) for x in mm["selective"]}
                res[f"{name}|{meth}|{cname}"] = dict(f1=round(a["f1"], 4), precision=round(a["precision"], 4), recall=round(a["recall"], 4), err=round(a["mean_error_px"], 4), selective=sel)
                print(name, meth, cname, res[f"{name}|{meth}|{cname}"], flush=True)
        df.drop(columns=["xy", "conf"]).to_csv(f"results/per_image_{name}.csv", index=False)
    json.dump(res, open("results/eval_summary.json", "w"), indent=1)
