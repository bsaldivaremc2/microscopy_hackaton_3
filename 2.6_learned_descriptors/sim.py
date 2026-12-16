"""Binary lattice (FeSe_xTe_1-x-like) with Kawasaki (composition-conserving) Monte Carlo, as in the organisers' notebook,
extended with a next-nearest-neighbour (diagonal) unlike-pair energy w1. Energies in units of kT:
E = w0 * #unlike NN pairs + w1 * #unlike NNN pairs. STM rendering identical to the notebook's render_stm (vectorised)."""
import numpy as np
from numba import njit

NB = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)]); NNB = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)])


@njit(cache=True)
def _site_e(s, r, c, w0, w1, n):
    v = s[r, c]; e = 0.0
    e += w0 * ((s[(r - 1) % n, c] != v) + (s[(r + 1) % n, c] != v) + (s[r, (c - 1) % n] != v) + (s[r, (c + 1) % n] != v))
    e += w1 * ((s[(r - 1) % n, (c - 1) % n] != v) + (s[(r - 1) % n, (c + 1) % n] != v) + (s[(r + 1) % n, (c - 1) % n] != v) + (s[(r + 1) % n, (c + 1) % n] != v))
    return e


@njit(cache=True)
def kawasaki(s, w0, w1, sweeps, seed):
    """Swap random NN pairs of unlike atoms with Metropolis acceptance (local swap moves conserve composition)."""
    np.random.seed(seed); n = s.shape[0]
    for _ in range(sweeps * n * n):
        r = np.random.randint(n); c = np.random.randint(n); k = np.random.randint(4)
        if k == 0: r2, c2 = (r - 1) % n, c
        elif k == 1: r2, c2 = (r + 1) % n, c
        elif k == 2: r2, c2 = r, (c - 1) % n
        else: r2, c2 = r, (c + 1) % n
        if s[r, c] == s[r2, c2]: continue
        e0 = _site_e(s, r, c, w0, w1, n) + _site_e(s, r2, c2, w0, w1, n)
        s[r, c], s[r2, c2] = s[r2, c2], s[r, c]
        e1 = _site_e(s, r, c, w0, w1, n) + _site_e(s, r2, c2, w0, w1, n)
        if e1 > e0 and np.random.random() >= np.exp(-(e1 - e0)):
            s[r, c], s[r2, c2] = s[r2, c2], s[r, c]
    return s


def lattice(n=48, x=0.45, w0=0.55, w1=0.0, sweeps=300, seed=0):
    rng = np.random.default_rng(seed); f = np.zeros(n * n, np.int8); f[:int(round(x * n * n))] = 1; rng.shuffle(f)
    return kawasaki(f.reshape(n, n), float(w0), float(w1), sweeps, seed)


def render(s, pitch=8, sigma=1.25, noise=0.12, background=0.12, seed=0):
    """Same image model as the notebook: Gaussian atoms (Se 1.25, Te 0.70, 4 % amplitude jitter), slow background, noise."""
    rng = np.random.default_rng(seed); n = s.shape[0]; h = n * pitch
    amp = np.where(s == 1, 1.25, 0.70) * rng.normal(1, .04, s.shape)
    k = np.arange(pitch) - pitch / 2 + .5; g = np.exp(-(k[:, None] ** 2 + k[None] ** 2) / (2 * sigma ** 2))
    img = np.kron(amp, g)                                   # atoms centred in their pitch cell (tails of neighbours ignored: < 0.1 %)
    yy, xx = np.mgrid[:h, :h]; img = img + background * (np.sin(2 * np.pi * xx / h * 1.1) + .7 * np.cos(2 * np.pi * yy / h * .8)) + rng.normal(0, noise, img.shape)
    img = img - img.min(); return img / img.max()
