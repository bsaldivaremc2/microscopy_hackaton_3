"""Leave-one-tilt-out predictions vs known tilts, and tilt-space map of corrections to the zone axis."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = pd.read_csv("results/loo.csv"); F = json.load(open("results/fit.json")); U = pd.read_csv("results/unknown.csv")
ok, bad = L[L.ok], L[~L.ok]; B, O = "#257de0", "#f47230"
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
for a, c, lab in ((ax[0], "alpha", "α"), (ax[1], "beta", "β")):
    lo, hi = min(L[c].min(), L["pred_" + c].min()) - .3, max(L[c].max(), L["pred_" + c].max()) + .3
    a.plot([lo, hi], [lo, hi], color="#999", lw=1); a.scatter(ok[c], ok["pred_" + c], s=60, color=B, label="reliable pole (15)", zorder=3)
    a.scatter(bad[c], bad["pred_" + c], s=60, facecolors="none", edgecolors=O, lw=2, label="flagged: bands hidden (3)", zorder=3)
    a.set_xlabel(f"known {lab} (deg)"); a.set_ylabel(f"predicted {lab} (deg), leave-one-tilt-out"); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    a.set_title(f"{lab}: MAE {F['mae_' + c]:.2f}° (mean-tilt baseline {F['base_mae_' + c]:.2f}°)"); a.legend(frameon=False, fontsize=9)
a = ax[2]; z = F["zone_axis"]
a.quiver(ok.alpha, ok.beta, ok.pred_corr_alpha, ok.pred_corr_beta, angles="xy", scale_units="xy", scale=1, color=B, width=.003, alpha=.7, label="predicted correction")
a.scatter(ok.alpha, ok.beta, s=30, color=B); a.scatter(*z, marker="*", s=300, color=O, zorder=4, label=f"zone axis α {z[0]:.2f}±{F['zone_axis_sd'][0]:.2f}, β {z[1]:.2f}±{F['zone_axis_sd'][1]:.2f}")
r = U[U.reliable]
a.scatter(r.est_alpha, r.est_beta, marker="D", s=70, color="#2ca02c", zorder=4, label="unknown pattern (estimated)")
a.set_xlabel("α (deg)"); a.set_ylabel("β (deg)"); a.set_title("predicted correction from each known tilt\n(perfect = arrow ends on the star)"); a.legend(frameon=False, fontsize=8, loc="lower left")
for x in ax: x.spines[["top", "right"]].set_visible(False); x.grid(color="#eee")
plt.tight_layout(); plt.savefig("results/tilt_eval.png", dpi=70)
