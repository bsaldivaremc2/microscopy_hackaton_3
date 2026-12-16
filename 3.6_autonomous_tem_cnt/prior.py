"""Zero-acquisition baselines: (a) pooled training distribution; (b) reactor-log regression. The truth quantile
function (log diameter, 1000 quantiles) of each training sample is regressed on the standardised reactor log
(catalyst_nm, temperature_C, feed, time_min) with kernel-weighted nearest neighbours (bandwidth chosen by
leave-one-out on train). Scored with the organisers' score.py on eval."""
import numpy as np, subprocess, json, sys
import common as C

tr, ev = C.samples("train"), C.samples("eval")
keys = ["catalyst_nm", "temperature_C", "feed", "time_min"]
Xtr = np.array([[C.reactor("train", s)[k] for k in keys] for s in tr]); Xev = np.array([[C.reactor("eval", s)[k] for k in keys] for s in ev])
Qtr = np.log(np.array([C.truth_q("train", s) for s in tr]))
mu, sd = Xtr.mean(0), Xtr.std(0)


def predict(X, Xs, Qs, bw, excl=None):
    d = (((X - mu) / sd)[:, None] - ((Xs - mu) / sd)[None]) ** 2
    w = np.exp(-d.sum(-1) / (2 * bw ** 2))
    if excl is not None: np.fill_diagonal(w, 0)
    w /= w.sum(1, keepdims=True); return np.exp(w @ Qs)


def loo(bw): P = predict(Xtr, Xtr, Qtr, bw, excl=True); return np.mean(np.abs(P - np.exp(Qtr)).mean(1))


bws = [0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 3.0, 100.0]; L = {b: loo(b) for b in bws}; bw = min(L, key=L.get); print("LOO W1 by bandwidth", {k: round(v, 3) for k, v in L.items()}, "->", bw)
# correlation of reactor variables with median diameter (interpretation)
med = np.exp(Qtr[:, 500]); print("corr(reactor, median d):", {k: round(np.corrcoef(Xtr[:, i], med)[0, 1], 2) for i, k in enumerate(keys)})
pooled = np.exp(Qtr).ravel(); P = predict(Xev, Xtr, Qtr, bw)
np.savez(f"{C.RUNS}/prior_pooled.npz", **{s: pooled for s in ev}); np.savez(f"{C.RUNS}/prior_reactor.npz", **{s: P[i] for i, s in enumerate(ev)})
np.savez(f"{C.RUNS}/prior_reactor_quantiles.npz", **{s: P[i] for i, s in enumerate(ev)})
for n in ("pooled", "reactor"):
    out = subprocess.run([sys.executable, "-I", str(C.DATA / "score.py"), f"{C.RUNS}/prior_{n}.npz", str(C.DATA / "eval")], capture_output=True, text=True, cwd="/tmp").stdout
    print(n, out.strip().splitlines()[-1])
