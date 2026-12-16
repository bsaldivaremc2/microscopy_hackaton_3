"""Causal tip-degradation detector: per-line 1D-CNN over a window of the K most recent lines, then a GRU over
lines. Heads: degradation logit, class logits (classes 1-4), log apex radius."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

K = 4          # lines in the causal window (current + K-1 previous)


def prep_lines(T, R, px):
    """T, R: (..., ny, nx) torch float. Per-line (causal) features -> (..., 3, ny, nx)."""
    m = torch.minimum(T, R)
    h = m - m.median(-1, keepdim=True).values
    d = T - R; d = d - d.median(-1, keepdim=True).values
    g = F.pad(h[..., 1:] - h[..., :-1], (0, 1))
    s = 1.0 if px < 2 else 2.0
    return torch.stack([torch.asinh(h / s), torch.asinh(d / s), torch.asinh(g / s)], -3)


NLAG = 64


def autocorr(h):
    """normalised autocorrelation of each (high-passed) line at lags 1..NLAG px. h: (..., nx) -> (..., NLAG)"""
    h = h - F.avg_pool1d(h.reshape(-1, 1, h.shape[-1]), 31, 1, 15, count_include_pad=False).reshape(h.shape)
    n = h.shape[-1]; Fh = torch.fft.rfft(h, n=2 * n)
    ac = torch.fft.irfft(Fh * Fh.conj(), n=2 * n)[..., :NLAG + 1]
    return ac[..., 1:] / (ac[..., :1] + 1e-6)


class Det(nn.Module):
    def __init__(self, width=192, use_ac=False):
        super().__init__()
        self.use_ac = use_ac
        c = 3 * K
        self.enc = nn.Sequential(
            nn.Conv1d(c, 48, 7, padding=3), nn.GELU(),
            nn.Conv1d(48, 64, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(64, 96, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(96, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(128, 128, 3, stride=2, padding=1), nn.GELU())
        self.proj = nn.Linear(3 * 128 + 1 + (NLAG if use_ac else 0), width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, 1 + 4 + 1)

    def encode(self, X, px):
        """X: (B, 3, ny, nx) prepped lines -> (B, ny, width) per-line embeddings using lines y-K+1..y."""
        B, C, ny, nx = X.shape
        Xp = F.pad(X, (0, 0, K - 1, 0))                          # pad past lines at the top
        W = Xp.unfold(2, K, 1)                                   # (B, C, ny, nx, K)
        W = W.permute(0, 2, 1, 4, 3).reshape(B * ny, C * K, nx)  # (B*ny, C*K, nx)
        f = self.enc(W)
        f = torch.cat([f.mean(-1), f.amax(-1), f.std(-1)], -1).view(B, ny, -1)
        pxf = torch.full((B, ny, 1), float(px > 2), device=X.device, dtype=f.dtype)
        parts = [f, pxf]
        if self.use_ac:
            parts.append(autocorr(X[:, 0].float()).to(f.dtype))   # channel 0 = asinh height of the current line
        return self.proj(torch.cat(parts, -1))

    def forward(self, X, px, h0=None):
        z, h = self.gru(self.encode(X, px), h0)
        return self.head(z), h
