"""Features of one spectrum relative to a reference of spectra already measured on the same sample.
No labels are needed to build the reference: it is just the survey measured so far."""
import numpy as np
from bench import period

NAMES = ["pca_err", "maha", "cyc_max", "cyc_rms", "cyc_frac", "hf", "flat_run", "flat_ext", "jump", "trend", "amp", "corr", "pickup", "knn", "knn_cm"]


def cyc(y, P):
    n = len(y) // P
    if n < 2: return y[None], np.zeros_like(y)
    Y = y[:n * P].reshape(n, P); m = Y.mean(0); r = np.zeros_like(y); r[:n * P] = (Y - m).ravel(); return Y, r


class Ref:
    def __init__(self, spectra, v, k=5):
        X = np.asarray(spectra, np.float64); self.v = v; self.P = period(v); self.T = X.shape[1]
        self.med = np.median(X, 0); self.scale = float(np.median(np.abs(X - self.med)) * 1.4826 + 1e-30)
        Z = (X - self.med) / self.scale; _, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        self.mu, self.V = Z.mean(0), Vt[:k]
        sc = (Z - self.mu) @ self.V.T; self.sc_med = np.median(sc, 0); self.sc_mad = np.median(np.abs(sc - self.sc_med), 0) * 1.4826 + 1e-9
        err = np.linalg.norm((Z - self.mu) - sc @ self.V, axis=1); self.err_med = np.median(err) + 1e-9
        res = np.array([cyc(x, self.P)[1] for x in X]); self.noise = float(np.median(res.std(1))) if self.P < self.T else float(np.median(np.diff(X, axis=1).std(1)))
        self.noise = self.noise + 1e-30
        self.Z = Z; D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
        self.kk = min(5, len(Z) - 1); self.knn_thr = float(np.quantile(np.sort(D, 1)[:, self.kk - 1], 0.95)) + 1e-9
        CM = np.array([cyc(z, self.P)[0].mean(0) for z in Z]); self.CM = CM; D = np.sqrt(((CM[:, None] - CM[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
        self.knn_cm_thr = float(np.quantile(np.sort(D, 1)[:, self.kk - 1], 0.95)) + 1e-9
        self.hf_med = float(np.median(np.diff(X, 2, axis=1).std(1))) + 1e-30
        cm = np.array([cyc(x, self.P)[0].mean(0) for x in X]); self.amp_med = float(np.median(cm.std(1))) + 1e-30; self.cm_med = np.median(cm, 0)

    def feats(self, y):
        y = np.asarray(y, np.float64); z = (y - self.med) / self.scale; s = (z - self.mu) @ self.V.T
        f = {"pca_err": np.linalg.norm((z - self.mu) - s @ self.V) / self.err_med, "maha": float(np.sqrt((((s - self.sc_med) / self.sc_mad) ** 2).mean()))}
        Y, r = cyc(y, self.P); cm = Y.mean(0); rn = r / self.noise
        f["cyc_max"] = float(np.abs(rn).max()); f["cyc_rms"] = float(np.sqrt((rn ** 2).mean())); f["cyc_frac"] = float((np.abs(rn) > 4).mean())
        f["hf"] = float(np.diff(y, 2).std() / self.hf_med)
        d = np.abs(np.diff(y)) < 1e-3 * self.scale; run = best = 0
        for b in d: run = run + 1 if b else 0; best = max(best, run)
        f["flat_run"] = best / len(y)
        tol = 1e-4 * (y.max() - y.min() + 1e-30); f["flat_ext"] = float(((y > y.max() - tol) | (y < y.min() + tol)).mean())
        c = np.cumsum(r - r.mean()); f["jump"] = float(np.abs(c).max() / (self.noise * np.sqrt(len(y))))
        f["trend"] = float(np.polyfit(np.arange(len(Y)), Y.mean(1), 1)[0] / self.noise) if len(Y) > 1 else 0.0
        f["amp"] = float(cm.std() / self.amp_med); f["corr"] = float(np.corrcoef(cm, self.cm_med)[0, 1])
        ps = np.abs(np.fft.rfft(r if len(Y) > 1 else np.diff(y))) ** 2; f["pickup"] = float(ps[1:].max() / (ps[1:].sum() + 1e-30))
        f["knn"] = float(np.sort(np.sqrt(((self.Z - z) ** 2).sum(1)))[self.kk - 1] / self.knn_thr)
        f["knn_cm"] = float(np.sort(np.sqrt(((self.CM - cyc(z, self.P)[0].mean(0)) ** 2).sum(1)))[self.kk - 1] / self.knn_cm_thr)
        return np.array([f[n] for n in NAMES], np.float32)
