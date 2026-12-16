"""Sample vs instrument on the non-beam cases: gradient boosting on the physics features, trained on twin
series; beam from the specimen/kV/dose rule. Dev evaluation uses the official macro-F1 (all + contested)/2."""
import json, sys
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
    S = pd.read_parquet("results/feat_synth.parquet"); K = pd.read_parquet("results/feat_cases.parquet")
    cols = [c for c in S.columns if c not in DROP]
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    # synthetic CV, grouped by source file
    p = cross_val_predict(clf, Xy(S, cols), S.y, cv=GroupKFold(5), groups=S.src, method="predict_proba")[:, 1]
    S["p"] = p; cvacc = {k: round(float(((g.p > 0.5) == g.y).mean()), 3) for k, g in S.groupby("kind")}
    cvsp = {k: round(float(((g.p > 0.5) == g.y).mean()), 3) for k, g in S.groupby("specimen")}
    clf.fit(Xy(S, cols), S.y)
    nb = ~K.beam; K["p_instr"] = np.nan; K.loc[nb, "p_instr"] = clf.predict_proba(Xy(K[nb], cols))[:, 1]
    thr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    K["pred"] = np.where(K.beam, "beam", np.where(K.p_instr > thr, "instrument", "sample"))
    dev = K[K.label != ""]
    truth = [dict(case=r.case, origin=r.label, specimen=r.specimen, split="test") for r in dev.itertuples()]
    sc = score({r.case: r.pred for r in dev.itertuples()}, truth)
    print("synthetic CV acc by kind", cvacc, "by specimen", cvsp)
    print("dev:", sc, "non-beam acc", round(float((dev[~dev.beam].pred == dev[~dev.beam].label).mean()), 3))
    print(dev[~dev.beam][["case", "specimen", "label", "pred", "p_instr"]].round(2).to_string())
    K.to_parquet("results/pred_cases.parquet"); json.dump(dict(cv_by_kind=cvacc, cv_by_specimen=cvsp, dev=sc), open("results/train_eval.json", "w"), indent=1)
    return clf, cols


if __name__ == "__main__":
    main()
