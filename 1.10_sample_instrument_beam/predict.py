"""Final 1.10 predictions: beam from the specimen/kV/dose rule; sample vs instrument from gradient boosting on the
physics features (twin series + the 20 labelled non-beam dev cases at weight 20); for instrument calls, the
artifact kind (focus, astig, drift, detector) from a second model trained on the twin series (bonus, judged).
Options: --save-models DIR saves the fitted models (hgb_io .npz, no pickle) and feature order;
--model-dir DIR loads them instead of refitting (needs only results/feat_cases.parquet)."""
import csv, json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train as T, common as C, hgb_io

arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
SAVE, LOAD = arg("--save-models"), arg("--model-dir")   # e.g. work/runs/1.10/models
K = pd.read_parquet("results/feat_cases.parquet" if os.path.exists("results/feat_cases.parquet") or not LOAD else f"{LOAD}/feat_cases.parquet"); P = np.zeros(len(K)); nb = ~K.beam.values
kind = np.full(len(K), "", dtype=object)
if LOAD:
    cols = json.load(open(f"{LOAD}/features.json"))["columns"]
    for seed in range(5): P[nb] += hgb_io.predict_proba(hgb_io.load(f"{LOAD}/final_seed{seed}.npz"), T.Xy(K[nb], cols))[:, 1] / 5
    kind[nb] = hgb_io.predict(hgb_io.load(f"{LOAD}/kind.npz"), T.Xy(K[nb], cols))
else:
    S = pd.read_parquet("results/feat_synth.parquet")
    cols = [c for c in S.columns if c not in T.DROP]
    D = K[(K.label != "") & (~K.beam)].copy(); D["y"] = (D.label == "instrument").astype(int)
    X = np.vstack([T.Xy(S, cols), T.Xy(D, cols)]); y = np.r_[S.y.values, D.y.values]; w = np.r_[np.ones(len(S)), np.full(len(D), 20.0)]
    if SAVE: os.makedirs(SAVE, exist_ok=True)
    for seed in range(5):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=seed).fit(X, y, sample_weight=w)
        P[nb] += m.predict_proba(T.Xy(K[nb], cols))[:, 1] / 5
        if SAVE: hgb_io.save(m, f"{SAVE}/final_seed{seed}.npz")
    SI = S[S.kind != "sample"]
    km = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(T.Xy(SI, cols), SI.kind)
    kind[nb] = km.predict(T.Xy(K[nb], cols))
    if SAVE:
        hgb_io.save(km, f"{SAVE}/kind.npz")
        json.dump(dict(columns=cols, specimen_onehot=["sp_" + s for s in ("au", "si", "sto", "gr", "bio")], seeds=list(range(5)), threshold=0.5,
                       dev_weight=20.0), open(f"{SAVE}/features.json", "w"), indent=1)
K["p_instrument"] = np.where(nb, P, np.nan)
K["origin"] = np.where(K.beam, "beam", np.where(P > 0.5, "instrument", "sample"))
K["artifact_kind"] = np.where(K.origin == "instrument", kind, "")
K["confidence"] = np.where(K.beam, 1.0, np.abs(P - 0.5) * 2)
K["unsure"] = (~K.beam) & (np.abs(P - 0.5) < 0.2)
K[["case", "origin"]].to_csv("results/predictions.csv", index=False)
K[["case", "split", "specimen", "origin", "p_instrument", "artifact_kind", "unsure", "label"]].to_csv("results/predictions_detail.csv", index=False)
t = K[K.split == "test"]
print(t.origin.value_counts().to_dict(), "| test unsure:", int(t.unsure.sum()))
print(pd.crosstab(t.specimen, t.origin))
print("dev agreement (in-sample, dev used in training):", float((K[K.label != ""].origin == K[K.label != ""].label).mean()))
