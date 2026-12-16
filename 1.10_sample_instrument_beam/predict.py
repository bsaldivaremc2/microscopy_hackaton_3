"""Final 1.10 predictions: beam from the specimen/kV/dose rule; sample vs instrument from gradient boosting on the
physics features (twin series + the 20 labelled non-beam dev cases at weight 20); for instrument calls, the
artifact kind (focus, astig, drift, detector) from a second model trained on the twin series (bonus, judged)."""
import csv, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train as T, common as C

S = pd.read_parquet("results/feat_synth.parquet"); K = pd.read_parquet("results/feat_cases.parquet")
cols = [c for c in S.columns if c not in T.DROP]
D = K[(K.label != "") & (~K.beam)].copy(); D["y"] = (D.label == "instrument").astype(int)
X = np.vstack([T.Xy(S, cols), T.Xy(D, cols)]); y = np.r_[S.y.values, D.y.values]; w = np.r_[np.ones(len(S)), np.full(len(D), 20.0)]
P = np.zeros(len(K)); nb = ~K.beam.values
for seed in range(5):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=seed).fit(X, y, sample_weight=w)
    P[nb] += m.predict_proba(T.Xy(K[nb], cols))[:, 1] / 5
SI = S[S.kind != "sample"]
km = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(T.Xy(SI, cols), SI.kind)
kind = np.full(len(K), "", dtype=object); kind[nb] = km.predict(T.Xy(K[nb], cols))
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
