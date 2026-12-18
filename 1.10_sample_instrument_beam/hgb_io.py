"""Save / load a fitted scikit-learn HistGradientBoostingClassifier as plain arrays in an .npz (no pickle), and
predict probabilities from them. Only numeric features are supported (no categorical splits), which is what 1.10 uses.
A tree node goes left when the value is <= its threshold, or when the value is NaN and missing_go_to_left is set;
the raw score is the baseline plus the sum of the reached leaf values, then sigmoid (binary) or softmax (multiclass)."""
import numpy as np

F = ["value", "feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf"]


def save(m, path):
    trees = [t for it in m._predictors for t in it]   # iteration-major, one tree per class per iteration
    assert not any(t.nodes["is_categorical"].any() for t in trees)
    nodes = np.concatenate([t.nodes for t in trees]); start = np.cumsum([0] + [len(t.nodes) for t in trees])
    np.savez(path, start=start, baseline=np.asarray(m._baseline_prediction, np.float64).ravel(), classes=np.asarray(m.classes_).astype(str),
             n_features=m.n_features_in_, **{f: nodes[f] for f in F})


def load(path):
    return dict(np.load(path, allow_pickle=False))


def predict_proba(z, X):
    X = np.asarray(X, np.float64); K = len(z["baseline"]); raw = np.tile(z["baseline"], (len(X), 1))
    assert X.shape[1] == int(z["n_features"])
    for t in range(len(z["start"]) - 1):
        o = z["start"][t]; out = np.empty(len(X))
        for i, x in enumerate(X):
            n = 0
            while not z["is_leaf"][o + n]:
                v = x[z["feature_idx"][o + n]]
                left = z["missing_go_to_left"][o + n] if np.isnan(v) else v <= z["num_threshold"][o + n]
                n = z["left"][o + n] if left else z["right"][o + n]
            out[i] = z["value"][o + n]
        raw[:, t % K] += out
    if K == 1:
        p = 1 / (1 + np.exp(-raw[:, 0])); return np.c_[1 - p, p]
    e = np.exp(raw - raw.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def predict(z, X):
    return z["classes"][predict_proba(z, X).argmax(1)]
