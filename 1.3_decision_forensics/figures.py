"""Static figures: (1) held-out top-1 accuracy per trace, best interpretable model, vs random 5 %; (2) one held-out
step of sim4 and GPT 0 showing actual vs predicted candidate."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import common as C
A = json.load(open("results/analysis.json")); B = json.load(open("results/combos.json"))
names = [k for k in A if not k.startswith("cross")]
best = {k: (A[k]["rule_test"] if A[k]["rule_train"] >= B[k]["pair_train"] else B[k]["pair_test"]) for k in names}   # model chosen on TRAINING accuracy
lab = [k.replace("gpt_decision_trace_", "GPT ").replace("simulated_decision_trace_", "sim ") for k in names]
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(lab, [100 * best[k] for k in names], color="#257de0", width=0.6)
ax.axhline(5, color="#666666", lw=1, ls="--"); ax.text(len(names) - 0.5, 6.5, "random 5 %", ha="right", color="#666666", fontsize=9)
for i, k in enumerate(names): ax.text(i, 100 * best[k] + 1.5, f"{100*best[k]:.0f}", ha="center", fontsize=9, color="#191919")
ax.set_ylabel("Held-out top-1 accuracy (%)\nsteps 70–99\n(rule chosen on steps 0–69)"); ax.set_ylim(0, 110); ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True); plt.tight_layout(); plt.savefig("results/accuracy.png", dpi=130)

T = C.traces(); df = pd.read_parquet("work/runs/1.3_features_full.parquet")
fig, axs = plt.subplots(2, 20, figsize=(20, 2.6))
for r, (k, f, s, title) in enumerate([("simulated_decision_trace_4", "p_anisotropy", 1, "sim 4: max(|∂x| − |∂y|)"), ("gpt_decision_trace_0", "d_prev_min", -1, "GPT 0: nearest to earlier visits")]):
    step = 75; g = df[(df.trace == k) & (df.step == step)].sort_values("cand"); pred = int(np.argmax(s * g[f].values)); act = T[k][step]["selected_candidate"]
    for c in range(20):
        a = axs[r, c]; a.imshow(T[k][step]["patches"][c], cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
        col = "#257de0" if c == act else ("#f47230" if c == pred else None)
        if c == act and c == pred: a.set_title("actual = pred", fontsize=7, color="#191919")
        elif c == act: a.set_title("actual", fontsize=7, color="#191919")
        elif c == pred: a.set_title("predicted", fontsize=7, color="#191919")
        if col:
            for sp in a.spines.values(): sp.set_edgecolor(col); sp.set_linewidth(3)
    axs[r, 0].set_ylabel(title, rotation=0, ha="right", fontsize=9)
plt.suptitle("Held-out step 76: actual (blue frame) vs predicted (orange frame)", fontsize=10); plt.tight_layout(); plt.savefig("results/decision_examples.png", dpi=110)
print(best)
