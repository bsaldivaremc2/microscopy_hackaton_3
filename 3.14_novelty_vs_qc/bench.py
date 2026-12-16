"""3.14 benchmark: a mexpsimu scope with injected ground truth.

Physical novelty (spatially coherent, repeatable, identical in every voltage cycle):
  xsample  - loops of a different real PTO sample (1d3um <-> 3um share the waveform)
  imprint  - voltage shift of the loop (within each monotone voltage segment)
  coercive - voltage scaling (wider / narrower loop)
  amp      - amplitude change + offset (different domain variant)
  reverse  - polarisation reversal (loop mirrored in v)
  cafm     - the real localized defect of artificial_defect_cAFM (labelled by its radius)
Artifacts (transient: redrawn on every measurement, unless the pixel is a persistent bad pixel):
  spike, dropout, jump, burst, pickup, clip, drift, contact (whole-spectrum gain loss)
The scope returns (v, y) like mexpsimu, plus a hidden truth: 0 normal, 1 novelty, 2 artifact.
"""
import os, numpy as np, mexpsimu

DATA = os.path.join(os.path.dirname(mexpsimu.__file__), "data")
NOV = ["pinch", "leak", "step2", "imprint", "coercive"]      # physics not present in the sample
VAR = ["xsample", "amp", "reverse"]                          # in-distribution variants (control: not novel)
ART = ["spike", "dropout", "jump", "burst", "pickup", "clip", "drift", "contact"]


def load(name):
    z = np.load(os.path.join(DATA, name + ".npz"), allow_pickle=False)
    return z["spectra"].astype(np.float32), z["vstep"].astype(np.float32)


def segments(v):
    """Indices of monotone voltage segments (split at turning points)."""
    d = np.sign(np.diff(v)); cut = [0] + [i + 1 for i in range(1, len(d)) if d[i] != d[i - 1] and d[i] != 0] + [len(v)]
    return [np.arange(a, b) for a, b in zip(cut[:-1], cut[1:])]


def vwarp(y, v, f):
    """Re-evaluate a loop at warped voltages f(v) inside each monotone segment (imprint / coercive changes)."""
    out = y.copy()
    for s in segments(v):
        if len(s) < 3: continue
        vs, ys = v[s], y[s]; o = np.argsort(vs)
        out[s] = np.interp(np.clip(f(vs), vs.min(), vs.max()), vs[o], ys[o])
    return out


def novelty(kind, y, v, rng, donor=None):
    if kind == "xsample": return donor
    m, sd = y.mean(), y.std() + 1e-12; vm = np.abs(v).max(); dr = np.sign(np.gradient(v)); dr[dr == 0] = 1
    if kind == "pinch": w = rng.uniform(.3, .45) * vm; return m + (y - m) * (1 - np.exp(-(v / w) ** 2))
    if kind == "leak": v0 = rng.uniform(.2, .3) * vm; return y + rng.choice([-1, 1]) * rng.uniform(2, 4) * sd * np.sinh(v / v0) / np.sinh(vm / v0)
    if kind == "step2": v2 = rng.uniform(.5, .75) * vm; return y + rng.uniform(1.5, 3) * sd * np.tanh((v - dr * v2) / (.06 * vm))
    if kind == "imprint": dv = rng.choice([-1, 1]) * rng.uniform(.4, .6) * vm; return vwarp(y, v, lambda x: x - dv)
    if kind == "coercive": s = rng.choice([rng.uniform(.3, .45), rng.uniform(2, 3)]); return vwarp(y, v, lambda x: x / s)
    if kind == "amp": m = y.mean(); return m + (y - m) * rng.choice([rng.uniform(.2, .45), rng.uniform(1.8, 2.5)]) + rng.uniform(-1, 1) * y.std()
    if kind == "reverse": m = y.mean(); return 2 * m - y
    raise ValueError(kind)


def artifact(kind, y, rng):
    y = y.copy(); T = len(y); sd = y.std() + 1e-12
    if kind == "spike":
        for _ in range(rng.integers(1, 4)): y[rng.integers(T)] += rng.choice([-1, 1]) * rng.uniform(4, 10) * sd
    elif kind == "dropout": a = rng.integers(0, T - 8); y[a:a + rng.integers(4, T // 4)] = rng.choice([0.0, y[a]])
    elif kind == "jump": a = rng.integers(T // 8, 7 * T // 8); y[a:] += rng.choice([-1, 1]) * rng.uniform(1, 3) * sd
    elif kind == "burst": a = rng.integers(0, T - 10); b = min(T, a + rng.integers(8, T // 3)); y[a:b] += rng.normal(0, rng.uniform(1, 3) * sd, b - a)
    elif kind == "pickup": t = np.arange(T); y += rng.uniform(.6, 1.5) * sd * np.sin(2 * np.pi * t / rng.uniform(3, 12) + rng.uniform(0, 6))
    elif kind == "clip": lo, hi = np.quantile(y, [rng.uniform(.2, .35), rng.uniform(.65, .8)]); y = np.clip(y, lo, hi)
    elif kind == "drift": t = np.linspace(0, 1, T); y += rng.choice([-1, 1]) * rng.uniform(1.5, 4) * sd * t ** rng.uniform(1, 2)
    elif kind == "contact": y = y * rng.uniform(.05, .3) + rng.normal(0, .1 * sd, T)
    return y


def period(v):
    """Steps per voltage cycle (len(v) if the sweep is not periodic)."""
    pk = [i for i in range(1, len(v) - 1) if v[i] >= v[i - 1] and v[i] > v[i + 1]]
    return int(np.median(np.diff(pk))) if len(pk) >= 2 else len(v)


class Scope:
    """Ground-truth scope. p_art = probability that any single measurement is corrupted (transient);
    n_bad = persistent bad pixels (same corruption on every re-measurement); novelty in n_blob blobs."""

    def __init__(self, name, seed=0, p_art=0.04, n_bad=12, n_blob=5, r=(2, 4), kinds=None, donor_name=None):
        self.rng = np.random.default_rng(seed); self.name = name
        self.S, self.v = load(name); R, C, T = self.S.shape; self.shape = (R, C)
        self.base = self.S.copy(); self.nov = np.zeros((R, C), bool); self.kind_map = np.full((R, C), "", object)
        rr, cc = np.mgrid[:R, :C]
        if name == "artificial_defect_cAFM":
            m = self.S.mean(-1); r0, c0 = np.unravel_index(np.argmax(m), m.shape)
            self.nov = (rr - r0) ** 2 + (cc - c0) ** 2 <= 9; self.kind_map[self.nov] = "cafm"
        else:
            donor = load(donor_name)[0] if donor_name else None
            kinds = kinds or NOV
            for b in range(n_blob):
                k = kinds[b % len(kinds)]; rad = self.rng.uniform(*r)
                r0, c0 = self.rng.integers(rad + 1, R - rad - 1), self.rng.integers(rad + 1, C - rad - 1)
                m = ((rr - r0) ** 2 + (cc - c0) ** 2 <= rad ** 2) & ~self.nov
                sub = np.random.default_rng(self.rng.integers(1 << 30))
                if k == "xsample":   # a contiguous patch of the other sample
                    dr, dc = self.rng.integers(10, donor.shape[0] - 10), self.rng.integers(10, donor.shape[1] - 10)
                seed_b = int(sub.integers(1 << 30))
                for i, j in zip(*np.nonzero(m)):
                    dn = donor[dr + i - r0, dc + j - c0] if k == "xsample" else None
                    self.S[i, j] = novelty(k, self.base[i, j], self.v, np.random.default_rng(seed_b), dn)   # same parameters within a blob
                self.nov |= m; self.kind_map[m] = k
        self.p_art = p_art
        flat = self.rng.permutation(np.flatnonzero(~self.nov.ravel()))[:n_bad]
        self.bad = {(int(f // C), int(f % C)): (ART[self.rng.integers(len(ART))], int(self.rng.integers(1 << 30))) for f in flat}
        self.n_meas = 0
        P = period(self.v); X = self.base.reshape(R * C, -1)
        if P < len(self.v): Xc = X[:, :len(self.v) // P * P].reshape(len(X), -1, P); self.noise = float(np.median((Xc - Xc.mean(1, keepdims=True)).std((1, 2))))
        else: self.noise = float(np.median(np.abs(np.diff(X, axis=1)).std(1)) / 2)

    def measure(self, i, j):
        """Returns (v, y, truth, kind). truth: 0 normal, 1 novelty, 2 artifact (artifact wins when both)."""
        self.n_meas += 1; y = self.S[i, j] + self.rng.normal(0, 0.5 * self.noise, self.S.shape[-1]).astype(np.float32)   # re-measurement noise
        if (i, j) in self.bad:
            k, s = self.bad[(i, j)]; return self.v, artifact(k, y, np.random.default_rng(s)), 2, "bad:" + k
        if self.rng.random() < self.p_art:
            k = ART[self.rng.integers(len(ART))]; return self.v, artifact(k, y, self.rng), 2, k
        return self.v, y, int(self.nov[i, j]), self.kind_map[i, j] or "normal"
