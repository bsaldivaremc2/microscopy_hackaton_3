"""Simple HAADF-STEM forward model: Gaussian probes at projected atom columns, intensity ~ Z^1.7.
Scored against the observed image by normalised cross-correlation maximised over translations."""
import numpy as np, torch
from pymatgen.core import Element
import data as S

N = 256


def render(s, px=0.1, sigma=0.45, flipy=False, rot=0.0, size=N, zexp=1.7, dev="cuda"):
    """s: structure dict. px: Angstrom per pixel. Returns size x size image (torch)."""
    M = S.lattice_matrix(s["abc"], s["angles"])
    a2, b2 = M[0, :2], M[1, :2]
    if rot:
        c, si = np.cos(rot), np.sin(rot); Rm = np.array([[c, -si], [si, c]]); a2, b2 = Rm @ a2, Rm @ b2
    cart = s["frac"][:, 0:1] * a2 + s["frac"][:, 1:2] * b2
    Z = np.array([Element(e).Z for e in s["species"]], float) ** zexp
    L = size * px
    # tile enough cells to cover [0, L]^2
    B = np.stack([a2, b2], 1); inv = np.linalg.inv(B)
    corners = np.array([[0, 0], [L, 0], [0, L], [L, L]]) @ inv.T
    lo, hi = np.floor(corners.min(0)) - 1, np.ceil(corners.max(0)) + 1
    ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    T = np.stack([ii.ravel(), jj.ravel()], 1) @ B.T
    P = (T[:, None, :] + cart[None]).reshape(-1, 2); W = np.tile(Z, len(T))
    keep = (P[:, 0] > -3) & (P[:, 0] < L + 3) & (P[:, 1] > -3) & (P[:, 1] < L + 3)
    P, W = torch.tensor(P[keep] / px, device=dev, dtype=torch.float32), torch.tensor(W[keep], device=dev, dtype=torch.float32)
    g = torch.arange(size, device=dev, dtype=torch.float32)
    sg = sigma / px
    gx = torch.exp(-(g[None, :] - P[:, 0:1]) ** 2 / (2 * sg ** 2))   # atoms x X
    gy = torch.exp(-(g[None, :] - P[:, 1:2]) ** 2 / (2 * sg ** 2))   # atoms x Y
    img = (gy * W[:, None]).T @ gx                                     # Y x X
    return img.flip(0) if flipy else img


def ncc_max(obs, sim):
    """max over circular shifts of normalised cross-correlation (both torch, same size)."""
    o = (obs - obs.mean()) / (obs.std() + 1e-8); s = (sim - sim.mean()) / (sim.std() + 1e-8)
    c = torch.fft.irfft2(torch.fft.rfft2(o) * torch.conj(torch.fft.rfft2(s)), s=o.shape) / o.numel()
    return float(c.max())
