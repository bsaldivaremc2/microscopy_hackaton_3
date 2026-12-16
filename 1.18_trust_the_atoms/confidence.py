"""Learned image confidence + official scoring.
The confidence model (gradient boosting, predicts image F1 from trust features) is fit on ladder VALIDATION scenes
only and frozen; then test-ladder and experimental predictions are written in the prediction-CSV contract and scored
by the starter's evaluator (full coverage + selective 25/50/75/100 %, reliable yield)."""
import json, subprocess, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import common as C

FEAT = ["n_direct", "n_gauss", "agree_f1", "agree_err", "weak_frac", "conf_min", "conf_med", "conf_q10", "noise", "hmax"]
PY = sys.executable


def write_csv(df, path, conf_col):
    out = []
    for r in df.itertuples():
        ic = float(getattr(r, conf_col))
        if len(r.xy) == 0: out.append(dict(image_id=r.image_id, x="", y="", confidence="", image_confidence=ic, method=r.method))
        for (x, y), c in zip(r.xy, r.conf if len(r.conf) == len(r.xy) else [""] * len(r.xy)):
            out.append(dict(image_id=r.image_id, x=x, y=y, confidence=c, image_confidence=ic, method=r.method))
    pd.DataFrame(out).to_csv(path, index=False)


def evaluate(data, csv, method, out):
    subprocess.run([PY, "-m", "atoms_challenge.cli", "evaluate", "--data", f"{C.P}/{data}", "--predictions", csv, "--method", method, "--out", out],
                   check=True, capture_output=True, cwd=C.R)
    return json.load(open(f"{out}/summary.json"))


if __name__ == "__main__":
    V = pd.read_pickle("results/pred_ladder_validation.pkl"); T = pd.read_pickle("results/pred_ladder_test.pkl"); E = pd.read_pickle("results/pred_experimental_None.pkl")
    models = {}
    for meth in ("unet_enh", "unet_direct", "gaussian"):
        v = V[V.method == meth]
        models[meth] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(v[FEAT], v.f1)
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
