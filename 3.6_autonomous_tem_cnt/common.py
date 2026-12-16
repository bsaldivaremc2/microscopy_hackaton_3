import os, tomllib, pathlib, numpy as np
import temtwin
DATA = pathlib.Path("work/repos/tem_cnt_data")
RUNS = "work/runs/3.6"
os.makedirs(RUNS, exist_ok=True)


def sample_text(split, s): return (DATA / split / f"{s}.toml").read_text()


def reactor(split, s):
    line = sample_text(split, s).splitlines()[0]; kv = dict(p.split("=") for p in line.replace("# reactor:", "").split(","))
    return {k.strip(): float(v) for k, v in kv.items()}


def open_sample(split, s, seed=0):
    return temtwin.open(f"{split}-{s}", samples=[sample_text(split, s)], seed=seed)


def samples(split): return sorted((f.stem for f in (DATA / split).glob("*.toml")), key=lambda x: int(x[1:]))


_q = (np.arange(1000) + 0.5) / 1000


def truth_q(split, s, n=200_000, seed=0):
    """Exactly score.py's truth (same RNG use per file is not reproducible across files, so we use our own seed;
    the quantiles are converged at n=200k)."""
    rng = np.random.default_rng(seed)
    kinds = [k for c in tomllib.loads(sample_text(split, s))["cnt"] for k in c["kind"]]
    w, (med, sig) = np.array([k["weight"] for k in kinds]), np.array([k["d"] for k in kinds]).T
    i = rng.choice(len(w), n, p=w / w.sum())
    return np.quantile(np.maximum(med[i] * np.exp(sig[i] * rng.standard_normal(n)), 0.4), _q)


def w1(est, split, s): return float(np.abs(np.quantile(est, _q) - truth_q(split, s)).mean())


def goto(scope, x, y):
    """Stage move (has ~25 nm play) followed by an image-shift correction from the console's stage readout (~1 nm)."""
    c = scope.move_to(x, y)
    scope.set({"image.shift_x": x - c["obs.stage_x"], "image.shift_y": y - c["obs.stage_y"]})
    return c
