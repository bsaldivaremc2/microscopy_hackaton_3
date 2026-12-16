"""I-V of each defect vs its local background in both sweep directions; contrast with flagged bias ranges; dI/dV."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {i: json.load(open(f"results/iv_ds{i}.json")) for i in (1, 2)}
# match defects across datasets by radius / position order (ds1 defect 0 <-> ds2 defect 1, both r=2.7 nm)
pairs = {}
for D in R[1]["defects"]:
    o = min(R[2]["defects"], key=lambda E: np.hypot(*(np.array(E["mean_pos_px"]) - D["mean_pos_px"])))
    pairs["A" if D["radius_nm"] < 3 else "B"] = (D, o)
C1, C2, G = "#257de0", "#f47230", "#666666"
fig, ax = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
for c, (name, (D1, D2)) in enumerate(sorted(pairs.items())):
    for D, col, lab in ((D1, C1, "+2 → −2 V (ds1)"), (D2, C2, "−2 → +2 V (ds2)")):
        a = D["per_bias"]; b = np.array([x["bias"] for x in a]); Id = np.array([x["I_def"] for x in a]) * 1e9; Ib = np.array([x["I_bg"] for x in a]) * 1e9
        ax[0, c].plot(b, Id, "-", color=col, lw=2, label="defect, " + lab); ax[0, c].plot(b, Ib, "--", color=col, lw=1.2, label="background, " + lab)
        snr = np.array([np.mean(x["snr"]) for x in a]); ax[1, c].plot(b, snr, "-o", color=col, ms=3, lw=1.5, label=lab)
        for x in a:
            if x["indistinguishable"]: ax[1, c].axvspan(x["bias"] - .05, x["bias"] + .05, color=col, alpha=.12, lw=0)
        ax[2, c].plot(b, [x["dIdV_def"] * 1e9 for x in a], "-", color=col, lw=2, label="defect, " + lab); ax[2, c].plot(b, [x["dIdV_bg"] * 1e9 for x in a], "--", color=col, lw=1.2)
    ax[0, c].set_title(f"defect {name} (radius {D1['radius_nm']:.1f} nm)"); ax[0, c].set_ylabel("current (nA)"); ax[0, c].legend(fontsize=8, frameon=False)
    ax[1, c].axhline(3, color=G, lw=.8, ls=":"); ax[1, c].axhline(-3, color=G, lw=.8, ls=":"); ax[1, c].set_ylabel("contrast SNR (defect − background)")
    ax[1, c].set_yscale("symlog", linthresh=3); ax[1, c].legend(fontsize=8, frameon=False); ax[1, c].text(.01, .02, "shaded: |SNR| < 3 in both scans (indistinguishable)", transform=ax[1, c].transAxes, fontsize=8, color=G)
    ax[2, c].set_ylabel("dI/dV (nA/V)"); ax[2, c].set_xlabel("sample bias (V)")
    for a_ in ax[:, c]: a_.spines[["top", "right"]].set_visible(False); a_.grid(color="#e5e5e5")
plt.tight_layout(); plt.savefig("results/iv.png", dpi=75)
json.dump({k: [v[0]["id"], v[1]["id"]] for k, v in pairs.items()}, open("results/defect_match.json", "w"))
