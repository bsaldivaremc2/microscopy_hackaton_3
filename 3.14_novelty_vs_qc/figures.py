"""Figure: wasted follow-up measurements (split by trigger) and blobs found, per policy and sample."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("results/active.json")); S = ["PTO_BEPS_1d3um", "PTO_BEPS_1d7um", "PTO_BEPS_3um", "artificial_defect_cAFM"]
P = ["chase_all", "gate_conf", "clf", "clf_conf"]; C = ["#257de0", "#f47230", "#00b894"]; T1, T2 = "#191919", "#666666"
fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
for c, s in enumerate(S):
    a = ax[0, c]; x = np.arange(len(P)); v = [r[f"{s}|{p}"] for p in P]
    art = np.array([q["wasted_art"] for q in v]); fal = np.array([q["wasted_false"] for q in v]); oth = np.array([q["wasted"] for q in v]) - art - fal
    for b, (h, lab, col) in enumerate([(art, "triggered by artifact", C[1]), (fal, "triggered by false alarm on normal", C[0]), (oth, "overshoot past a real blob", C[2])]):
        a.bar(x, h, .6, bottom=art * (b > 0) + fal * (b > 1), color=col, edgecolor="white", linewidth=2, label=lab)
    a.errorbar(x, [q["wasted"] for q in v], [q["wasted_se"] for q in v], fmt="none", color=T2, capsize=3)
    a.set_title(s.replace("PTO_BEPS_", "BEPS ").replace("artificial_defect_cAFM", "cAFM (real defect)"), color=T1); a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e5e5"); a.set_axisbelow(True)
    b = ax[1, c]; b.bar(x, [q["blobs_found"] for q in v], .6, color=C[0], yerr=[q["blobs_found_se"] for q in v], ecolor=T2, capsize=3)
    for xi, q in zip(x, v): b.text(xi, q["blobs_found"] + q["blobs_found_se"] + .03, "prec %.2f" % q["precision"], ha="center", fontsize=8, color=T2)
    b.set_xticks(x, P, rotation=20); b.spines[["top", "right"]].set_visible(False); b.grid(axis="y", color="#e5e5e5"); b.set_axisbelow(True)
    b.set_ylim(0, max(q["blobs_found"] + q["blobs_found_se"] for q in v) * 1.25 + .1)
ax[0, 0].set_ylabel("wasted follow-up measurements"); ax[1, 0].set_ylabel("novel blobs found (of 5; cAFM of 1)")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3)
fig.suptitle("3.14: same budget, 20 seeds, classifier never trained on the test sample (mean ± s.e.)", color=T1)
plt.tight_layout(rect=(0, .04, 1, 1)); plt.savefig("results/active.png", dpi=90)
