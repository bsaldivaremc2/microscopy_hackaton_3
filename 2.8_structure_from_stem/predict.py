"""Final 2.8 pipeline: CNN ensemble (regression-only models for a, b, c, gamma, n_atoms; prototype-head models
for prototype log-probabilities) -> formula/prototype candidate retrieval from the training set ->
image-guided template choice -> species substitution + per-atom covalent-radius z adaptation.
Writes the jarvis-leaderboard csv.zip (id, target, prediction as POSCAR strings) and local metrics.
Training uses the train split only; test answers are used only for scoring."""
import glob, json, sys, zipfile
import numpy as np, pandas as pd
import data as S
import select_eval as SE
from retrieval import Retriever
from refine_z import adapt
from cnn import RUNS

OUT = "results/AI-AtomGen-c2db_stem_structure-test-rmse.csv"


def ensemble(split):
    reg = [np.load(f) for f in sorted(glob.glob(f"{RUNS}/pred_{split}_resnet34_w0.0_s*.npy"))]
    cls = [np.load(f) for f in sorted(glob.glob(f"{RUNS}/pred_{split}_resnet34_w0.5_s*.npy"))]
    print(f"{split}: {len(reg)} regression models, {len(cls)} prototype models")
    return np.concatenate([np.mean(reg, 0)[:, :5], np.mean(cls, 0)[:, 5:]], 1)


def run(train_df, df, P, lam=3.0):
    R = Retriever(train_df); SE.LAM = lam; preds = []
    for f, p in zip(df.formula, P):
        i, m, _ = SE.choose(R, f, p)
        preds.append(adapt(R.df.s[i]["species"], R.build(f, i, m), "atom"))
    return preds


if __name__ == "__main__":
    tr = S.load("train"); tr["pid"] = np.load("results/proto_ids_train.npy"); te = S.load("test")
    P = ensemble("test")
    preds = run(tr, te, P)
    df = pd.DataFrame(dict(id=te.id, target=[S.to_poscar(s).replace("\n", "\\n") for s in te.s],
                           prediction=[S.to_poscar(s).replace("\n", "\\n") for s in preds]))
    df.to_csv(OUT, index=False)
    with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT, arcname=OUT.split("/")[-1])
    pd.DataFrame(dict(id=te.id, target=[s["abc"][0] for s in te.s], prediction=[s["abc"][0] for s in preds])).to_csv(
        "results/AI-AtomGen-c2db_stem_structure_a-test-mae.csv", index=False)
    m, per = S.metrics(list(te.s), preds)
    print("TEST", m)
    json.dump(m, open("results/test_metrics.json", "w"), indent=1)
