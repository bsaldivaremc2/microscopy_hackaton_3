"""Classical baseline: biharmonic inpainting + distance-based std, calibrated self-supervised."""
import sys, time
import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import inpaint_biharmonic


def predict_raw(masked, mask, kind=None, ds=None):
    img = np.where(mask, np.nanmean(masked), masked)
    mu = inpaint_biharmonic(img, mask)
    d = ndi.distance_transform_edt(mask)
    noise = np.nanstd(np.diff(masked, axis=1)) / np.sqrt(2)      # pixel noise from row differences
    if not np.isfinite(noise) or noise == 0:
        noise = np.nanstd(masked) * 0.1
    sd = noise * np.sqrt(1.0 + d)
    return mu.astype(np.float32), sd.astype(np.float32)


def fit_std_scales(tasks, preds, grid=np.geomspace(0.1, 30, 60)):
    """Per-mask-kind multiplier on std that minimises mean CRPS on self-supervised tasks."""
    from selfsup import task_metrics
    scales = {}
    for kind in sorted({t["kind"] for t in tasks}):
        tk = [t for t in tasks if t["kind"] == kind]
        crps = [np.mean([task_metrics(t, preds[t["id"]][0], preds[t["id"]][1] * s)["crps"] for t in tk])
                for s in grid]
        scales[kind] = float(grid[int(np.argmin(crps))])
    return scales


if __name__ == "__main__":
    from selfsup import make_tasks, evaluate, summary
    tasks = make_tasks(seed=0)
    t0 = time.time()
    preds = {t["id"]: predict_raw(t["masked"], t["mask"]) for t in tasks}
    print(f"{len(tasks)} tasks in {time.time()-t0:.0f}s")
    scales = fit_std_scales(tasks, preds)
    print("std scales", {k: round(v, 2) for k, v in scales.items()})
    rows = evaluate(tasks, lambda m, k, kind, ds: (lambda p: (p[0], p[1] * scales[kind]))(predict_raw(m, k)))
    df, by_kind, overall = summary(rows)
    print(by_kind.round(4)); print("mean over kinds\n", overall.round(4))
    np.save("results/baseline_scales.npy", scales)

    if "--submit" in sys.argv:
        import json
        from data import load_127, DATASETS
        from score import check
        for ds in DATASETS:
            preds = {}
            for sid, s in load_127(ds).items():
                mu, sd = predict_raw(s["masked"], s["mask"])
                preds[sid] = {"mean": mu, "std": sd * scales[s["kind"]]}
            check(preds, ds, tag="baseline_biharmonic")
