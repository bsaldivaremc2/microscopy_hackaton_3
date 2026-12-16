"""End-to-end envelope-integrity quantification on the TileBac 1024p test split.

1. Segment IM/OM regions with the organisers' YOLO26 model (or use GT polygons).
2. envelope.analyse_cell for every cell -> per-cell table (results/cells_<src>.csv).
3. Reliability: match predicted cells to GT cells (OM IoU > 0.5) and compare the measurements
   obtained from predicted vs GT masks.
4. Population statistics: break density at poles vs sides, IM/OM co-localisation, separation,
   curvature; overlays for the cells with the most missing membrane.
"""
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import data as T, envelope as E


def table(source, model=None):
    rows, store = [], []
    paths = T.images("test")
    preds = T.predict(model, paths) if source == "pred" else None
    for i, p in enumerate(paths):
        img = T.read(p)
        items = preds[i] if source == "pred" else [(c, T.poly_mask(q, img.shape), 1.0) for c, q in T.labels(p)]
        for j, cell in enumerate(E.pair_cells(items)):
            r = E.analyse_cell(img, cell)
            if r is None:
                continue
            om, im = r["om"], r.get("im")
            pol_len = int((np.abs(om["tpos"]) > 0.7).sum()); lat_len = len(om["tpos"]) - pol_len
            row = dict(image=i, cell=j, area_px=int(cell["om"].sum()), length_px=r["length_px"], width_px=r["width_px"],
                       touches_border=r["flags"]["touches_border"], om_detectable=om["detectable"], om_z=om["z_median"],
                       om_breaks=len(om["breaks"]), om_missing_px=om["missing_px"], om_continuity=om["continuity_frac"],
                       om_breaks_polar=sum(b["polar"] for b in om["breaks"]), om_polar_len=pol_len, om_lateral_len=lat_len,
                       im_detectable=bool(im and im["detectable"]), im_z=im["z_median"] if im else np.nan,
                       im_breaks=len(im["breaks"]) if im else np.nan, im_missing_px=im["missing_px"] if im else np.nan,
                       coloc_breaks=r.get("colocalised_breaks", np.nan),
                       sep_median_px=r["separation"]["median"] if "separation" in r else np.nan,
                       sep_p90_px=r["separation"]["p90"] if "separation" in r else np.nan,
                       sep_cv=r["separation"]["cv"] if "separation" in r else np.nan,
                       curv_mean=r["curvature"]["mean_abs"], curv_p95=r["curvature"]["p95"], concave_frac=r["curvature"]["concave_frac"])
            rows.append(row); store.append((p, cell, r))
    df = pd.DataFrame(rows)
    df.to_csv(f"results/cells_{source}.csv", index=False)
    return df, store


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def main():
    from ultralytics import YOLO
    model = YOLO(f"{T.W}/1024-YOLO26-ULDM/1024-YOLO26-ULDM.pt")
    E.REJECTED.clear(); gt, gs = table("gt"); rej_gt = len(E.REJECTED)
    E.REJECTED.clear(); pr, ps = table("pred", model); rej_pr = len(E.REJECTED)
    out = {"n_cells_gt": len(gt), "n_cells_pred": len(pr), "rejected_non_cell_shaped": dict(gt=rej_gt, pred=rej_pr)}
    # --- match predicted to GT cells
    pairs = []
    for i, (p, cg, rg) in enumerate(gs):
        best, bj = 0, None
        for j, (p2, cp, rp) in enumerate(ps):
            if p2 != p:
                continue
            v = iou(cg["om"], cp["om"])
            if v > best:
                best, bj = v, j
        if bj is not None and best > 0.5:
            pairs.append((i, bj, best))
    out["matched"] = len(pairs); out["om_iou_mean"] = float(np.mean([x[2] for x in pairs]))
    cols = ["om_breaks", "om_missing_px", "om_continuity", "sep_median_px", "curv_mean", "om_z", "length_px"]
    agree = {}
    for c in cols:
        a = gt.iloc[[x[0] for x in pairs]][c].to_numpy(float); b = pr.iloc[[x[1] for x in pairs]][c].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        agree[c] = dict(gt_mean=float(a[ok].mean()), pred_mean=float(b[ok].mean()), mae=float(np.abs(a[ok] - b[ok]).mean()),
                        pearson=float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0 else None)
    out["gt_vs_pred_measurements"] = agree
    # --- population statistics (predicted masks, reliable cells only)
    rel = pr[(~pr.touches_border) & pr.om_detectable]
    out["reliable_cells"] = int(len(rel))
    out["om_breaks_per_cell"] = float(rel.om_breaks.mean())
    out["om_missing_frac_mean"] = float(1 - rel.om_continuity.mean())
    out["cells_with_om_break"] = float((rel.om_breaks > 0).mean())
    pol_b = rel.om_breaks_polar.sum(); lat_b = rel.om_breaks.sum() - pol_b
    out["om_break_density_per_1000px"] = dict(polar=float(1000 * pol_b / max(rel.om_polar_len.sum(), 1)),
                                              lateral=float(1000 * lat_b / max(rel.om_lateral_len.sum(), 1)))
    out["im_detectable_frac"] = float(pr.im_detectable.mean())
    out["im_paired_frac"] = float(np.isfinite(pr.sep_median_px).mean())
    out["gt_reference"] = dict(reliable=int(((~gt.touches_border) & gt.om_detectable).sum()),
                               om_breaks_per_cell=float(gt[(~gt.touches_border) & gt.om_detectable].om_breaks.mean()),
                               om_missing_frac=float(1 - gt[(~gt.touches_border) & gt.om_detectable].om_continuity.mean()))
    out["coloc_breaks_total"] = float(np.nansum(rel.coloc_breaks))
    out["separation_px"] = dict(median=float(rel.sep_median_px.median()), cv_median=float(rel.sep_cv.median()))
    print(json.dumps(out, indent=1))
    json.dump(out, open("results/summary.json", "w"), indent=1)
    # --- overlays: reliable cells with most missing OM
    order = rel.sort_values("om_missing_px", ascending=False).index[:6]
    fig, ax = plt.subplots(2, 3, figsize=(18, 12))
    for a, k in zip(ax.ravel(), order):
        p, cell, r = ps[k]
        img = T.read(p); ys, xs = np.nonzero(cell["om"]); pad = 25
        y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
        a.imshow(cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)[y0:y1, x0:x1], cmap="gray")
        for name, col in (("om", "lime"), ("im", "cyan")):
            if name not in r:
                continue
            xy = r[name]["xy"] - [x0, y0]
            a.scatter(xy[:, 0], xy[:, 1], c=np.clip(r[name]["z"], -2, 12), cmap="RdYlGn", s=2 if name == "om" else 1, vmin=-2, vmax=12)
            for b in r[name]["breaks"]:
                idx = (b["start"] + np.arange(b["length"])) % len(xy)
                a.plot(xy[idx, 0], xy[idx, 1], c="red" if name == "om" else "orange", lw=3)
        rr = pr.loc[k]
        a.set_title(f"OM breaks {int(rr.om_breaks)}, missing {int(rr.om_missing_px)} px ({100*(1-rr.om_continuity):.0f}%), sep {rr.sep_median_px:.1f}px")
        a.axis("off")
    plt.suptitle("Membrane signal z along the contour (green strong, red absent); red = OM break, orange = IM break (low confidence)")
    plt.tight_layout(); plt.savefig("results/overlays.png", dpi=50)


if __name__ == "__main__":
    main()
