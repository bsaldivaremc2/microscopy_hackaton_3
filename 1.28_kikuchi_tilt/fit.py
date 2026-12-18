"""Pole offset (pole - disc centre, px) -> stage tilt. Model: [dx, dy] = M ([alpha, beta] - [alpha0, beta0]),
an affine map (camera rotation, tilt-axis skew and scale in one 2x2 M) with the zone-axis tilt (alpha0, beta0)
as its zero. Inverse for a new pattern: tilt = (alpha0, beta0) + M^-1 [dx, dy]; correction to the zone axis =
(alpha0, beta0) - tilt = -M^-1 [dx, dy].
Validation: leave-one-tilt-out (patterns at the same tilt leave together). Patterns with pole residual > RES_MAX
(bands hidden by the HAADF detector) are flagged unreliable and not used for fitting.
Uncertainty: bootstrap over tilt positions (refit M, alpha0, beta0) + the leave-one-out error scale.
python fit.py -> results/loo.csv, results/fit.json, results/unknown.csv
python fit.py --save-model work/runs/1.28/models          also writes the fitted calibration to <dir>/calibration.json
python fit.py --model-dir work/runs/1.28/models [--tif F ...] [--out CSV]
    inference only: loads calibration.json (no fitting) and predicts the unknowns of results/poles.csv, or the given TIFs"""
import argparse, json, os, numpy as np, pandas as pd

RES_MAX = 10.0


def fit(T, O):
    """T: tilts (n,2), O: offsets (n,2). Least squares for O = T M^T + c, then alpha0 = -M^-1 c."""
    X = np.c_[T, np.ones(len(T))]; W, *_ = np.linalg.lstsq(X, O, rcond=None)
    M, c = W[:2].T, W[2]; z = -np.linalg.solve(M, c); return M, z


def predict(M, z, O):
    return z + np.linalg.solve(M, O.T).T


def infer(model_dir, tifs=None, out=None):
    """Tilt + correction for new patterns from the saved calibration (no refit)."""
    C = json.load(open(f"{model_dir}/calibration.json")); M, z = np.array(C["M_px_per_deg"]), np.array(C["zone_axis_deg"])
    if tifs:
        import common, pole
        U = pd.DataFrame([dict(name=os.path.basename(f)[:-4], **pole.pole(common.load(f))) for f in tifs])
        U["dx"] = U.pole_x - U.disc_x; U["dy"] = U.pole_y - U.disc_y
    else:
        D = pd.read_csv("results/poles.csv"); U = D[D.alpha.isna()].copy()
    P = predict(M, z, U[["dx", "dy"]].values); sa, sb = C["uncertainty_deg"]
    U = U.assign(est_alpha=P[:, 0], est_beta=P[:, 1], corr_alpha=z[0] - P[:, 0], corr_beta=z[1] - P[:, 1], unc_alpha=sa, unc_beta=sb, reliable=U.resid <= C["res_max_px"])
    print(U[["name", "resid", "reliable", "est_alpha", "est_beta", "corr_alpha", "corr_beta", "unc_alpha", "unc_beta"]].round(2).to_string(index=False))
    if out: U.to_csv(out, index=False)
    return U


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", help="inference only: load <dir>/calibration.json instead of fitting")
    ap.add_argument("--save-model", help="write the fitted calibration to <dir>/calibration.json"); ap.add_argument("--tif", nargs="+", help="patterns to predict (with --model-dir)")
    ap.add_argument("--out", help="CSV for the --model-dir predictions"); a = ap.parse_args()
    if a.model_dir: infer(a.model_dir, a.tif, a.out); raise SystemExit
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
    base, base_ax = [], []
    for g in K.grp.unique():
        tr = good[good.grp != g]; m = tr[["alpha", "beta"]].mean().values
        for _, r in K[(K.grp == g) & K.ok].iterrows(): base.append(np.hypot(m[0] - r.alpha, m[1] - r.beta)); base_ax.append(np.abs(m - [r.alpha, r.beta]))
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
    Z = np.array(Z); okr = pd.read_csv("results/loo.csv").query("ok")       # figure metrics, from the saved table (as figures.py reads it)
    res = dict(n_patterns=len(K), n_reliable=int(K.ok.sum()), n_tilts=int(K.grp.nunique()), M_px_per_deg=M.round(3).tolist(), zone_axis=z.round(3).tolist(),
               zone_axis_sd=Z.std(0).round(3).tolist(),
               loo_mae_alpha=float(ok.err_alpha.abs().mean()), loo_mae_beta=float(ok.err_beta.abs().mean()), loo_median_err=float(np.median(e)),
               loo_rmse=float(np.sqrt((e ** 2).mean())), loo_max_err=float(e.max()), baseline_mean_tilt_median_err=float(np.median(base)),
               baseline_mean_tilt_rmse=float(np.sqrt(np.mean(np.square(base)))), direction_correct=float(np.mean(dirok)), n_direction=len(dirok),
               mae_alpha=float(okr.err_alpha.abs().mean()), base_mae_alpha=float(np.mean(base_ax, 0)[0]), mae_beta=float(okr.err_beta.abs().mean()),
               base_mae_beta=float(np.mean(base_ax, 0)[1]), alpha_range=[float(K.alpha.min()), float(K.alpha.max())], beta_range=[float(K.beta.min()), float(K.beta.max())],
               corr_pred_true_alpha=float(np.corrcoef(okr.alpha, okr.pred_alpha)[0, 1]), corr_pred_true_beta=float(np.corrcoef(okr.beta, okr.pred_beta)[0, 1]))
    print(json.dumps(res, indent=1)); json.dump(res, open("results/fit.json", "w"), indent=1)
    print(L[["name", "ok", "alpha", "beta", "pred_alpha", "pred_beta"]].round(2).to_string(index=False))
    # unknowns: tilt estimate, correction, uncertainty = LOO rmse per axis (+ flag)
    sa, sb = np.sqrt((ok.err_alpha ** 2).mean()), np.sqrt((ok.err_beta ** 2).mean())
    P = predict(M, z, U[["dx", "dy"]].values)
    U = U.assign(est_alpha=P[:, 0], est_beta=P[:, 1], corr_alpha=z[0] - P[:, 0], corr_beta=z[1] - P[:, 1], unc_alpha=sa, unc_beta=sb, reliable=U.resid <= RES_MAX)
    print(U[["name", "resid", "reliable", "est_alpha", "est_beta", "corr_alpha", "corr_beta", "unc_alpha", "unc_beta"]].round(2).to_string(index=False))
    U.to_csv("results/unknown.csv", index=False)
    if a.save_model:
        os.makedirs(a.save_model, exist_ok=True)
        json.dump(dict(model="[dx, dy] = M ([alpha, beta] - zone_axis); tilt = zone_axis + M^-1 [dx, dy]; correction = -M^-1 [dx, dy]",
                       offset="dx, dy = pole - disc centre in px (pole.py on the 512-row frame, info bar cropped); x = column, y = row",
                       M_px_per_deg=M.tolist(), zone_axis_deg=z.tolist(), zone_axis_sd_deg=Z.std(0).tolist(), uncertainty_deg=[float(sa), float(sb)],
                       uncertainty_def="leave-one-tilt-out RMSE per axis (alpha, beta)", res_max_px=RES_MAX,
                       reliable_def="pole residual <= res_max_px; else bands hidden (HAADF), do not trust",
                       fitted_on=good["name"].tolist(), alpha_range_deg=[float(T[:, 0].min()), float(T[:, 0].max())],
                       beta_range_deg=[float(T[:, 1].min()), float(T[:, 1].max())], bootstrap=dict(n=500, seed=0)),
                  open(f"{a.save_model}/calibration.json", "w"), indent=1)
