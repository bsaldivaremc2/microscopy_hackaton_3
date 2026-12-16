"""Fourier (Papoulis-Gerchberg) inpainting for periodic images such as STEM lattices:
alternately keep the strongest Fourier coefficients and re-impose the observed pixels."""
import numpy as np


def pg_fill(masked, mask, init=None, keep=0.002, iters=300):
    obs = ~mask
    f = init.copy() if init is not None else np.where(obs, masked, np.nanmean(masked))
    f = f.astype(np.float64)
    n_keep = max(8, int(keep * f.size))
    for i in range(iters):
        F = np.fft.fft2(f)
        mag = np.abs(F).ravel()
        k = n_keep if i > iters // 3 else max(8, n_keep * (i + 1) // (iters // 3))   # grow support
        thr = np.partition(mag, -k)[-k]
        F[np.abs(F) < thr] = 0
        g = np.real(np.fft.ifft2(F))
        f = np.where(obs, masked, g)
    return np.where(obs, masked, g).astype(np.float32)
