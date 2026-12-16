"""Self-supervised validation: hide extra *visible* pixels of the challenge images with a
synthetic mask of the same kind, predict, and score on those pixels (ground truth known)."""
import numpy as np
from data import load_127, DATASETS
from masks import make
from metrics import metrics


def make_tasks(seed=0, datasets=DATASETS):
    rng = np.random.default_rng(seed)
    tasks = []
    for ds in datasets:
        for sid, s in load_127(ds).items():
            obs = ~s["mask"]
            if s["kind"] == "cutoff":                 # hide 77 more rows above the real cut
                last = np.where(obs.any(1))[0].max()
                m2 = np.zeros_like(obs); m2[max(0, last - 76):last + 1] = True
            else:
                m2 = make(s["kind"], rng) & obs
            gt = np.where(obs, s["masked"], np.nan).astype(np.float32)
            inp_mask = s["mask"] | m2
            tasks.append(dict(id=sid, ds=ds, kind=s["kind"], gt=gt, eval=m2,
                              mask=inp_mask, masked=np.where(inp_mask, np.nan, gt)))
    return tasks


def evaluate(tasks, predict):
    """predict(masked, mask, kind, ds) -> (mean, std). Returns per-task metric rows."""
    rows = []
    for t in tasks:
        mu, sd = predict(t["masked"], t["mask"], t["kind"], t["ds"])
        r = task_metrics(t, mu, sd)
        rows.append(dict(id=t["id"], ds=t["ds"], kind=t["kind"], **r))
    return rows


def task_metrics(t, mu, sd):
    """Metrics on the hidden pixels, normalised by the range of the visible ground truth
    (the server uses the range of the full true image)."""
    g = np.nan_to_num(t["gt"])
    r = metrics(g, mu, sd, t["eval"])
    rng_ = np.nanmax(t["gt"]) - np.nanmin(t["gt"])
    scale = (g.max() - g.min()) / rng_ if rng_ > 0 else 1.0
    for k in ("nrmse", "nmae", "crps"):
        r[k] *= scale
    return r


def summary(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    by_kind = df.groupby("kind")[["nrmse", "crps", "coverage_90", "calib_error"]].mean()
    return df, by_kind, by_kind.mean()
