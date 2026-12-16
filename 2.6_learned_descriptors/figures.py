"""Exact-match accuracy of parameter identification per descriptor, scenario A (NN only) and B (NN + NNN, new situation)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("results/eval.json"))
names = [("physics_true", "physics codebook,\ntrue lattice (oracle)"), ("physics_img", "physics codebook,\nfrom image"), ("kmeans_pix", "k-means on pixel\nwindows (notebook)"),
         ("ours_codebook", "k-means on 5×5\nsite neighbourhoods"), ("ours_corr", "site 2-point\ncorrelations"), ("ours_3x3", "raw 3×3 patterns\n(512 bins)"),
         ("ours_cross", "raw NN-cross patterns\n(32 bins)"), ("ours_3x3_learned", "3×3 patterns, learned\nmerge (14–16 groups)")]
fig, ax = plt.subplots(figsize=(13, 4.6)); x = np.arange(len(names)); w = .38
for k, (sc, col, lab) in enumerate((("A_nn", "#257de0", "A: NN model, 13 values of w0"), ("B_nnn", "#f47230", "B: NN + NNN model, 3 × 5 grid (w0, w1)"))):
    v = [R[sc][n]["acc"] for n, _ in names]; b = ax.bar(x + (k - .5) * w, v, w * .92, color=col, label=lab)
    for xi, vi in zip(x + (k - .5) * w, v): ax.text(xi, vi + .01, f"{vi:.2f}", ha="center", fontsize=8, color="#333")
ax.axvspan(2.5, 7.5, color="#f2f2f2", zorder=-1); ax.text(5, 1.06, "this work: no symmetry prior imposed", ha="center", fontsize=9, color="#555")
ax.set_xticks(x); ax.set_xticklabels([l for _, l in names], fontsize=8.5); ax.set_ylim(0, 1.12); ax.set_ylabel("exact parameter identification")
ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("results/accuracy.png", dpi=80)
