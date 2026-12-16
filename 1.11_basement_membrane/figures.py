"""Held-out examples: annotation (orange) vs prediction (blue) contours on 7 nm/px crops."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import labelled, RUNS
from train import prep
P = {**np.load(f"{RUNS}/pred_f1raw.npz"), **np.load(f"{RUNS}/pred_f0raw.npz")}   # models trained on raw TIF pixels
L = {n: (im, m, px) for n, im, m, px in labelled()}
cases = [("Os80_IIb_26", "held-out TEM, Dice 0.83 (best)"), ("Os80_IIb_28", "held-out TEM, Dice 0.47"), ("Os80_IIb_17", "held-out TEM, Dice 0.43 (worst at 3.38 nm/px)")]
fig, ax = plt.subplots(1, 3, figsize=(21, 7.5))
for a, (n, t) in zip(ax, cases):
    im, m, px = L[n]; x, g = prep(im, m, px); p = P[n].astype(np.float32) > .5
    ys, xs = np.nonzero(g); cy, cx = int(np.median(ys)), int(np.median(xs)); h = 450
    s = (slice(max(0, cy - h), cy + h), slice(max(0, cx - h), cx + h))
    a.imshow(x[s], cmap="gray"); a.contour(g[s], [.5], colors="#f47230", linewidths=1.2); a.contour(p[s], [.5], colors="#257de0", linewidths=1.0)
    a.set_title(f"{n}\n{t}", fontsize=10); a.axis("off")
ax[0].plot([], [], color="#f47230", label="annotation"); ax[0].plot([], [], color="#257de0", label="U-Net (held out)"); ax[0].legend(loc="lower left", fontsize=9)
plt.tight_layout(); plt.savefig("results/cv_examples.png", dpi=70)
