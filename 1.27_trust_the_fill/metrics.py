"""Local copies of the 1.27 server metrics (on missing pixels, normalised by data range)."""
import numpy as np
from scipy.stats import norm


def gaussian_crps(y, mu, sd):
    sd = np.maximum(sd, 1e-12)
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def metrics(gt, mean, std, mask):
    r = float(gt.max() - gt.min()) or 1.0
    y, mu, sd = gt[mask], mean[mask], std[mask]
    e = mu - y
    out = dict(nrmse=np.sqrt(np.mean(e ** 2)) / r, nmae=np.mean(np.abs(e)) / r,
               crps=np.mean(gaussian_crps(y, mu, sd)) / r)
    z = np.abs(e) / np.maximum(sd, 1e-12)
    cov = {p: np.mean(z <= norm.ppf(0.5 + p / 2)) for p in (0.5, 0.8, 0.9, 0.95)}
    out["calib_error"] = float(np.mean([abs(cov[p] - p) for p in cov]))
    out["coverage_90"] = float(cov[0.9])
    out["pearson"] = float(np.corrcoef(y, mu)[0, 1]) if y.std() > 0 and mu.std() > 0 else 0.0
    return out
