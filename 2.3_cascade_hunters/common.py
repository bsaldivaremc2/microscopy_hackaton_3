"""2.3 Cascade hunters: on-the-fly pseudo-experiment generation with the organisers' own generator
(pseudo_set.params_for + make_pseudo, all profiles x levels, jitter 0.7-1.3), fixed-grid input encoding,
near-hit-optimal decision rule, official scoring."""
import os
os.environ.setdefault("CASCADE_HUNTERS_DATA", "work/data/2.3_cascade/hf")
import numpy as np, torch
import cascade_hunters as ch
from cascade_hunters import io
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS
from cascade_hunters._pseudoexp import make_pseudo, Grid

GRID = Grid.like("wong2020-low")          # 188 bias x 101 gate (-50..50 V)
INDEX = io.theory_index()
NAMES = [r["name"] for r in INDEX]
LAB = np.array([[r["theta"], r["eps"], r["w0w1"]] for r in INDEX])
_CAS = {}


def cascade(i):
    if i not in _CAS:
        _CAS[i] = io.load_theory(NAMES[i])
    return _CAS[i]


def sample(rng, level=None, profile=None):
    """-> (didv (n_bias, n_gate_kept), gate, class index, level, profile)"""
    i = int(rng.integers(len(NAMES)))
    level = level or list(LEVELS)[int(rng.integers(3))]
    profile = profile or list(PROFILES)[int(rng.integers(4))]
    r = np.random.default_rng(int(rng.integers(2**31)))
    p = params_for(PROFILES[profile], LEVELS[level], r, jitter=(0.7, 1.3))
    pe = make_pseudo(cascade(i), p, GRID, r, max_nu_gap=0.151)
    return pe["didv"], pe["gate"], i, level, profile


def encode(didv, gate):
    """place the kept gate columns on the full 101-column grid; channels: normalised dI/dV, log version, mask."""
    X = np.zeros((3, len(GRID.bias), len(GRID.gate)), np.float32)
    j = np.clip(np.round((np.asarray(gate) - GRID.gate[0]) / (GRID.gate[1] - GRID.gate[0])).astype(int), 0, len(GRID.gate) - 1)
    M = np.clip(np.asarray(didv, np.float32), 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-9)
    X[0][:, j] = M; X[1][:, j] = np.log1p(M); X[2][:, j] = 1.0
    return X


def near_matrix():
    """A[k, j] = 1 if predicting grid point k is a near hit when the truth is j."""
    t, e, w = LAB.T
    return ((np.abs(t[:, None] - t[None]) <= 0.021) & (np.abs(e[:, None] - e[None]) <= 1.0001)
            & (np.abs(w[:, None] - w[None]) < 1e-6)).astype(np.float32)


def decide(prob, A=None):
    """near-hit-optimal choice argmax_k sum_j A[k, j] p_j, ties broken towards the most probable point itself
    (with a peaked posterior every near neighbour ties; without the + p term exact hits collapse)."""
    A = near_matrix() if A is None else A
    return (prob @ A.T + prob).argmax(-1)


def submission_rows(ids, cls, prob=None):
    rows = []
    for k, (pid, c) in enumerate(zip(ids, cls)):
        r = dict(id=pid, theta=LAB[c, 0], eps=LAB[c, 1], w0w1=LAB[c, 2])
        if prob is not None:
            p = prob[k]; mt = p @ LAB[:, 0]; me = p @ LAB[:, 1]
            r.update(theta_sigma=max(float(np.sqrt(p @ (LAB[:, 0] - mt) ** 2)), 0.005),
                     eps_sigma=max(float(np.sqrt(p @ (LAB[:, 1] - me) ** 2)), 0.25),
                     w0w1_sigma=max(float(np.sqrt(p @ (LAB[:, 2] - p @ LAB[:, 2]) ** 2)), 0.01))
        rows.append(r)
    return rows
