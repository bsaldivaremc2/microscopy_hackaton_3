"""Example 2D FIB-SEM case: image, the 4 candidates with true / predicted rank, and the disagreement map."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import common as C
R = pd.read_csv("results/ranking_fib.csv"); d = C.table().set_index("image_id")
I = pd.read_csv("results/review_priority_fib.csv").sort_values("mean_dis", ascending=False)
cm = ListedColormap(["#000000", "#257de0", "#f47230", "#2ca02c", "#d62728"])
for tag, iid in (("hard", I.image_id.iloc[3]), ("easy", I.image_id.iloc[-3])):
    r = d.loc[iid]; r.name = iid; im, L = C.load(r.rename(iid).to_frame().T.assign(image_id=iid).iloc[0]); g = R[R.image_id == iid].set_index("slot")
    tr = g.target_miou.rank(ascending=False, method="first").astype(int); pr = g.final_score.rank(ascending=False, method="first").astype(int)
    fig, ax = plt.subplots(1, 6, figsize=(24, 3.6))
    ax[0].imshow(im, cmap="gray"); ax[0].set_title(f"{iid} (batch {r.batch})")
    for k, s in enumerate(C.SLOTS):
        ax[k + 1].imshow(im, cmap="gray"); ax[k + 1].imshow(np.ma.masked_equal(L[k], 0), cmap=cm, vmin=0, vmax=4, alpha=.5, interpolation="nearest")
        ax[k + 1].set_title(f"{s}: {g.loc[s, 'who']}, mIoU {g.loc[s, 'target_miou']:.3f}\ntrue rank {tr[s]} | predicted rank {pr[s]}", fontsize=9)
    dis = np.load(f"{C.RUNS}/maps/{iid}.npz")["dis"].astype(float)
    h = ax[5].imshow(dis, cmap="magma", vmin=0, vmax=.75); ax[5].set_title(f"candidate disagreement (mean {dis.mean():.4f})"); plt.colorbar(h, ax=ax[5], fraction=.03)
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(f"results/example_{tag}.png", dpi=55); plt.close()
