"""Training labels for the learned planner: nominal IoU-optimised doses (300 steps) for random layouts of the
training families (lines, dots, rings) with seeds 1000-1299, disjoint from the benchmark seeds (0-11 notebook
training, 100-103 held-out, 200-207 bowties)."""
import numpy as np, tl_core as T, opt as O
X, Y = [], []
for fam in ("lines", "dots", "rings"):
    for s in range(1000, 1300):
        m = T.geometry(fam, s); X.append(m); Y.append(O.optimise(m, [T.twin.process]))
np.savez_compressed("work/runs/3.21_labels.npz", X=np.array(X, np.float32), Y=np.array(Y, np.float32))
print("done", len(X))
