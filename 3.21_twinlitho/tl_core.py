"""Verbatim copy of the TwinLitho_Challenge.ipynb simulator, geometry, metrics and benchmark split definitions
(KenanElibol/TwinLitho). Do not edit: the benchmark protocol depends on it."""
import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

SEED = 2026
SIZE = 80

"""Reduced-order electron-beam lithography model for synthetic benchmarks."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import convolve1d, distance_transform_edt, binary_erosion
from scipy.optimize import least_squares
from scipy.special import expit


@dataclass(frozen=True)
class Process:
    pitch: float = 0.5
    core: float = 1.1
    halo: float = 13.0
    fraction: float = 0.18
    gain: float = 1.0
    contrast: float = 12.0
    dx: int = 0
    dy: int = 0
    cap: float = 4.0


# Synthetic teaching presets. Each parameter must be calibrated for real use.
PRESETS = {
    ('SEM', 'PMMA/Si'): Process(),
    ('SEM', 'HSQ/Si'): Process(core=0.85, halo=15, fraction=0.22, contrast=16),
    ('STEM', 'PMMA/Si'): Process(core=0.65, halo=18, fraction=0.09),
    ('STEM', 'HSQ/Si'): Process(core=0.55, halo=20, fraction=0.11, contrast=16),
}


def shift(a, dx, dy):
    """Translate an array with zero outside the field."""
    h, w = a.shape
    out = np.zeros_like(a)
    if abs(dx) < w and abs(dy) < h:
        out[max(0,dy):min(h,h+dy), max(0,dx):min(w,w+dx)] = (
            a[max(0,-dy):min(h,h-dy), max(0,-dx):min(w,w-dx)])
    return out


def gaussian(sigma_pixels):
    radius = int(np.ceil(4 * sigma_pixels))
    x = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (x / sigma_pixels)**2)
    return weights / weights.sum()


class TwinLitho:
    def __init__(self, process):
        self.process = process
        self.core = gaussian(process.core / process.pitch)
        self.halo = gaussian(process.halo / process.pitch)

    def blur(self, a):
        def separable(k):
            return convolve1d(convolve1d(a, k, axis=0, mode='constant'),
                              k, axis=1, mode='constant')
        f = self.process.fraction
        return (1 - f) * separable(self.core) + f * separable(self.halo)

    def forward(self, dose):
        p = self.process
        return p.gain * shift(self.blur(np.asarray(dose, dtype=float)), p.dx, p.dy)

    def adjoint(self, signal):
        p = self.process
        return p.gain * self.blur(shift(np.asarray(signal, dtype=float), -p.dx, -p.dy))

    def develop(self, exposure):
        """Soft exposed-region response. Hard development thresholds at 0.5."""
        return expit(self.process.contrast * (exposure - 1))

    def inverse(self, target, steps=35, initial=None, penalty=0.008):
        """Projected gradient descent on exposure squared error plus dose cost."""
        target_exposure = 1.4 * target
        cap = self.process.cap
        dose = np.clip(1.6 * target if initial is None else initial, 0, cap)
        rate = 0.95 / self.process.gain**2
        trace = []
        for _ in range(steps):
            residual = self.forward(dose) - target_exposure
            trace.append(float(np.mean(0.5 * residual**2 + penalty * dose)))
            dose = np.clip(dose - rate * (self.adjoint(residual) + penalty), 0, cap)
        return dose, np.array(trace)


def geometry(family, seed, size=80, pitch=0.5):
    rng = np.random.default_rng(seed)
    y, x = (np.indices((size, size)) - (size - 1) / 2) * pitch
    x, y = x - rng.uniform(-2, 2), y - rng.uniform(-2, 2)
    width, period = rng.uniform(1.3, 4.2), rng.uniform(6, 10)
    gx = np.abs(x - period * np.round(x / period))
    gy = np.abs(y - period * np.round(y / period))
    if family == 'lines':
        mask = gx < width / 2
    elif family == 'dots':
        mask = np.hypot(gx, gy) < width / 2
    elif family == 'rings':
        mask = np.abs(np.hypot(gx, gy) - period * 0.28) < width / 3
    elif family == 'bowtie':
        u = np.abs(x) - width / 2
        mask = (u > 0) & (u < 13) & (np.abs(y) < 0.65 * u)
    else:
        raise ValueError(f'Unknown family: {family}')
    if size * pitch < 20:
        raise ValueError('Geometry requires a field of view of at least 20 nm')
    edge = size * pitch * 0.39
    return (mask & (np.abs(x) < edge) & (np.abs(y) < edge)).astype(float)


def metrics(mask, target, pitch):
    mask, target = np.asarray(mask, bool), np.asarray(target, bool)
    union = np.count_nonzero(mask | target)
    overlap = np.count_nonzero(mask & target)
    total = mask.sum() + target.sum()
    a = mask ^ binary_erosion(mask)
    b = target ^ binary_erosion(target)
    # Undefined when either contour is absent. Report missing scores explicitly.
    cd = np.nan
    if a.any() and b.any():
        cd = pitch * (distance_transform_edt(~a)[b].mean()
                      + distance_transform_edt(~b)[a].mean()) * 0.5
    return {'IoU': overlap / union if union else 1.0,
            'Dice': 2 * overlap / total if total else 1.0,
            'edge_nm': float(cd)}


def calibrate_psf(radius_nm, radial_density, process):
    """Fit a unit-integral, circular two-Gaussian PSF to radial density samples."""
    r = np.asarray(radius_nm)
    def density(sigma):
        return np.exp(-0.5 * (r / sigma)**2) / (2 * np.pi * sigma**2)
    def residual(v):
        core, ratio, fraction = v
        model = (1 - fraction) * density(core) + fraction * density(core * ratio)
        floor = 1e-12
        return np.log(np.maximum(model, floor)) - np.log(np.maximum(radial_density, floor))
    x = least_squares(residual, [1, 10, 0.15], bounds=([0.1, 2, 0], [8, 80, 0.8])).x
    return replace(process, core=x[0], halo=x[0] * x[1], fraction=x[2])


process = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1)
twin = TwinLitho(process)
shifted = TwinLitho(replace(process, dx=4, dy=0, gain=0.87, core=1.35))
train_cases = [(family, seed) for family in ('lines', 'dots', 'rings') for seed in range(12)]
test_cases = [(family, seed) for family in ('lines', 'dots', 'rings') for seed in range(100, 104)]
unseen_cases = [('bowtie', seed) for seed in range(200, 208)]
