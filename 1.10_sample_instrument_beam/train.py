"""Sample vs instrument on the non-beam cases: gradient boosting on the physics features, trained on twin
series; beam from the specimen/kV/dose rule. Dev evaluation uses the official macro-F1 (all + contested)/2.
Options: --save-models DIR saves the twin-only model (hgb_io .npz, no pickle); --model-dir DIR loads it and only
scores dev (no CV, no refit, results/train_eval.json not rewritten)."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, GroupKFold
import common as C
from score_origin import score

DROP = {"kind", "specimen", "y", "src", "case", "split", "beam", "label"}


def Xy(df, cols):
    X = df[cols].copy()
    for s in ("au", "si", "sto", "gr", "bio"): X["sp_" + s] = (df.specimen == s).astype(float)
    return X.values


def main():
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    SAVE, LOAD = arg("--save-models"), arg("--model-dir")   # e.g. work/runs/1.10/models
    K = pd.read_parquet("results/feat_cases.parquet" if os.path.exists("results/feat_cases.parquet") or not LOAD else f"{LOAD}/feat_cases.parquet"); nb = ~K.beam; K["p_instr"] = np.nan
    if LOAD:
        import hgb_io
        cols = json.load(open(f"{LOAD}/features.json"))["columns"]
        K.loc[nb, "p_instr"] = hgb_io.predict_proba(hgb_io.load(f"{LOAD}/twin_only.npz"), Xy(K[nb], cols))[:, 1]
    else:
        S = pd.read_parquet("results/feat_synth.parquet")
        cols = [c for c in S.columns if c not in DROP]
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
        # synthetic CV, grouped by source file
        p = cross_val_predict(clf, Xy(S, cols), S.y, cv=GroupKFold(5), groups=S.src, method="predict_proba")[:, 1]
        S["p"] = p; cvacc = {k: round(float(((g.p > 0.5) == g.y).mean()), 3) for k, g in S.groupby("kind")}
        cvsp = {k: round(float(((g.p > 0.5) == g.y).mean()), 3) for k, g in S.groupby("specimen")}
        clf.fit(Xy(S, cols), S.y)
        K.loc[nb, "p_instr"] = clf.predict_proba(Xy(K[nb], cols))[:, 1]
        if SAVE:
            import hgb_io; os.makedirs(SAVE, exist_ok=True); hgb_io.save(clf, f"{SAVE}/twin_only.npz")
    thr = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 0.5
    K["pred"] = np.where(K.beam, "beam", np.where(K.p_instr > thr, "instrument", "sample"))
    dev = K[K.label != ""]
    truth = [dict(case=r.case, origin=r.label, specimen=r.specimen, split="test") for r in dev.itertuples()]
    sc = score({r.case: r.pred for r in dev.itertuples()}, truth)
    print("dev:", sc, "non-beam acc", round(float((dev[~dev.beam].pred == dev[~dev.beam].label).mean()), 3))
    print(dev[~dev.beam][["case", "specimen", "label", "pred", "p_instr"]].round(2).to_string())
    if LOAD: return
    print("synthetic CV acc by kind", cvacc, "by specimen", cvsp)
    K.to_parquet("results/pred_cases.parquet"); json.dump(dict(cv_by_kind=cvacc, cv_by_specimen=cvsp, dev=sc), open("results/train_eval.json", "w"), indent=1)
    return clf, cols


if __name__ == "__main__":
    main()
