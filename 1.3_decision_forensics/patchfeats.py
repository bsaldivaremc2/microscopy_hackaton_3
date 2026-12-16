"""Texture/statistics library on the 20x20 patch the agent actually saw (normalised Amplitude2)."""
import numpy as np
from scipy import ndimage, stats


def pf(p):
    p = p.astype(np.float64); gy, gx = np.gradient(p); g = np.hypot(gx, gy); lap = ndimage.laplace(p)
    sob = np.hypot(ndimage.sobel(p, 0), ndimage.sobel(p, 1)); F = np.abs(np.fft.fftshift(np.fft.fft2(p - p.mean()))) ** 2
    yy, xx = np.indices(p.shape); r = np.hypot(yy - 10, xx - 10); Ft = F.sum() + 1e-12
    h, _ = np.histogram(p, 16, (0, 1)); hh = h[h > 0] / p.size
    c = p[5:15, 5:15]; ring = np.ones_like(p, bool); ring[5:15, 5:15] = False
    lm = (p == ndimage.maximum_filter(p, 3)).sum()
    f = dict(mean=p.mean(), std=p.std(), var=p.var(), mx=p.max(), mn=p.min(), med=np.median(p), p10=np.percentile(p, 10), p90=np.percentile(p, 90),
             range=np.ptp(p), iqr=np.subtract(*np.percentile(p, [75, 25])), skew=stats.skew(p.ravel()), kurt=stats.kurtosis(p.ravel()),
             grad_mean=g.mean(), grad_max=g.max(), lap_var=lap.var(), lap_abs=np.abs(lap).mean(), sobel_mean=sob.mean(),
             edge_frac=(sob > np.percentile(sob, 0) + 0.5 * sob.max()).mean(), hf_frac=F[r > 5].sum() / Ft, lf_frac=F[r <= 2].sum() / Ft,
             entropy=-(hh * np.log(hh)).sum(), frac_bright=(p > 0.5).mean(), centre_minus_ring=c.mean() - p[ring].mean(),
             n_localmax=lm, gx_abs=np.abs(gx).mean(), gy_abs=np.abs(gy).mean(), anisotropy=np.abs(gx).mean() - np.abs(gy).mean(),
             michelson=(p.max() - p.min()) / (p.max() + p.min() + 1e-9), cv=p.std() / (p.mean() + 1e-9), tv=np.abs(np.diff(p, axis=0)).sum() + np.abs(np.diff(p, axis=1)).sum(),
             mean_abs_dev=np.abs(p - p.mean()).mean(), autocorr1=np.corrcoef(p[:, :-1].ravel(), p[:, 1:].ravel())[0, 1])
    return f
