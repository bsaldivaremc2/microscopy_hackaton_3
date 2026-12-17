"""Pole offset (pole - disc centre, px) -> stage tilt. Model: [dx, dy] = M ([alpha, beta] - [alpha0, beta0]),
an affine map (camera rotation, tilt-axis skew and scale in one 2x2 M) with the zone-axis tilt (alpha0, beta0)
as its zero. Inverse for a new pattern: tilt = (alpha0, beta0) + M^-1 [dx, dy]; correction to the zone axis =
(alpha0, beta0) - tilt = -M^-1 [dx, dy].
Validation: leave-one-tilt-out (patterns at the same tilt leave together). Patterns with pole residual > RES_MAX
(bands hidden by the HAADF detector) are flagged unreliable and not used for fitting.
Uncertainty: bootstrap over tilt positions (refit M, alpha0, beta0) + the leave-one-out error scale.
python fit.py -> results/loo.csv, results/fit.json, results/unknown.csv"""
import json, numpy as np, pandas as pd

RES_MAX = 10.0


def fit(T, O):
    """T: tilts (n,2), O: offsets (n,2). Least squares for O = T M^T + c, then alpha0 = -M^-1 c."""
    X = np.c_[T, np.ones(len(T))]; W, *_ = np.linalg.lstsq(X, O, rcond=None)
    M, c = W[:2].T, W[2]; z = -np.linalg.solve(M, c); return M, z


def predict(M, z, O):
    return z + np.linalg.solve(M, O.T).T


if __name__ == "__main__":
    D = pd.read_csv("results/poles.csv"); K = D[D.alpha.notna()].copy(); U = D[D.alpha.isna()].copy()
    K["ok"] = K.resid <= RES_MAX; K["grp"] = K.alpha.astype(str) + "/" + K.beta.astype(str)
    good = K[K.ok]; T, O = good[["alpha", "beta"]].values, good[["dx", "dy"]].values
    M, z = fit(T, O); print("M (px per deg):\n", M.round(2), "\nzone axis at alpha, beta =", z.round(3))
    rows = []
    for g in K.grp.unique():
        tr = good[good.grp != g]; Mg, zg = fit(tr[["alpha", "beta"]].values, tr[["dx", "dy"]].values)
        for _, r in K[K.grp == g].iterrows():
            pa, pb = predict(Mg, zg, np.array([[r.dx, r.dy]]))[0]
            rows.append(dict(name=r["name"], alpha=r.alpha, beta=r.beta, ok=r.ok, resid=r.resid, pred_alpha=pa, pred_beta=pb,
                             err_alpha=pa - r.alpha, err_beta=pb - r.beta,
                             true_corr_alpha=zg[0] - r.alpha, true_corr_beta=zg[1] - r.beta, pred_corr_alpha=zg[0] - pa, pred_corr_beta=zg[1] - pb))
    L = pd.DataFrame(rows); L.to_csv("results/loo.csv", index=False)
    ok = L[L.ok]; e = np.hypot(ok.err_alpha, ok.err_beta)
    # baseline: always predict the mean tilt of the training patterns (no image information)
    base = []
    for g in K.grp.unique():
        tr = good[good.grp != g]; m = tr[["alpha", "beta"]].mean().values
        for _, r in K[(K.grp == g) & K.ok].iterrows(): base.append(np.hypot(m[0] - r.alpha, m[1] - r.beta))
    # direction: is the sign of the correction right (the way to tilt), where the correction is larger than 0.2 deg?
    dirok = [np.sign(a) == np.sign(b) for a, b in zip(list(ok.pred_corr_alpha) + list(ok.pred_corr_beta), list(ok.true_corr_alpha) + list(ok.true_corr_beta))
             if abs(b) > .2]
    # bootstrap over tilt groups for the uncertainty of (alpha0, beta0) and M
    rng = np.random.default_rng(0); gs = good.grp.unique(); Z = []
    for _ in range(500):
        pick = rng.choice(gs, len(gs)); S = pd.concat([good[good.grp == g] for g in pick])
        if S.grp.nunique() < 4: continue
        try: Mb, zb = fit(S[["alpha", "beta"]].values, S[["dx", "dy"]].values); Z.append(zb)
        except np.linalg.LinAlgError: pass
    Z = np.array(Z)
    res = dict(n_patterns=len(K), n_reliable=int(K.ok.sum()), n_tilts=int(K.grp.nunique()), M_px_per_deg=M.round(3).tolist(), zone_axis=z.round(3).tolist(),
               zone_axis_sd=Z.std(0).round(3).tolist(),
               loo_mae_alpha=float(ok.err_alpha.abs().mean()), loo_mae_beta=float(ok.err_beta.abs().mean()), loo_median_err=float(np.median(e)),
               loo_rmse=float(np.sqrt((e ** 2).mean())), loo_max_err=float(e.max()), baseline_mean_tilt_median_err=float(np.median(base)),
               baseline_mean_tilt_rmse=float(np.sqrt(np.mean(np.square(base)))), direction_correct=float(np.mean(dirok)), n_direction=len(dirok))
    print(json.dumps(res, indent=1)); json.dump(res, open("results/fit.json", "w"), indent=1)
    print(L[["name", "ok", "alpha", "beta", "pred_alpha", "pred_beta"]].round(2).to_string(index=False))
    # unknowns: tilt estimate, correction, uncertainty = LOO rmse per axis (+ flag)
    sa, sb = np.sqrt((ok.err_alpha ** 2).mean()), np.sqrt((ok.err_beta ** 2).mean())
    P = predict(M, z, U[["dx", "dy"]].values)
    U = U.assign(est_alpha=P[:, 0], est_beta=P[:, 1], corr_alpha=z[0] - P[:, 0], corr_beta=z[1] - P[:, 1], unc_alpha=sa, unc_beta=sb, reliable=U.resid <= RES_MAX)
    print(U[["name", "resid", "reliable", "est_alpha", "est_beta", "corr_alpha", "corr_beta", "unc_alpha", "unc_beta"]].round(2).to_string(index=False))
    U.to_csv("results/unknown.csv", index=False)
