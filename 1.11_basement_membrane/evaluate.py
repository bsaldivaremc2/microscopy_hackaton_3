"""Evaluate the CV predictions (held-out images only) against the annotations, on the common 7 nm grid.
Segmentation: Dice, IoU, centreline precision/recall/F1 within 35 nm (5 px).
Morphometry: each quantity computed on the predicted mask vs on the annotated mask; paired local thickness along the
annotated centreline. Baseline: Sato ridge filter (dark lines), sigma and threshold tuned on the training images of each fold.
Note: the annotations are partial in some images (not every visible membrane is marked), so precision is a lower bound."""
import json, warnings, numpy as np
from scipy import ndimage as ndi
from skimage.filters import sato
from skimage.morphology import skeletonize
from common import labelled, RUNS
from train import FOLDS, SBF, prep, VER, grid, net, predict, NM as NMg
import torch
from quant import analyse
warnings.filterwarnings("ignore")
TOL = 5


def seg_metrics(p, g):
    i = (p & g).sum(); dice = 2 * i / (p.sum() + g.sum() + 1e-9); iou = i / ((p | g).sum() + 1e-9)
    sp, sg = skeletonize(p), skeletonize(g); dp, dg = ndi.distance_transform_edt(~sp), ndi.distance_transform_edt(~sg)
    P = (dg[sp] <= TOL).mean() if sp.any() else 0.; R = (dp[sg] <= TOL).mean() if sg.any() else 0.
    return dict(dice=dice, iou=iou, cl_precision=P, cl_recall=R, cl_f1=2 * P * R / (P + R + 1e-9))


def paired_thickness(qp, qg, soft=None):
    """Thickness on the predicted centreline at the nearest point of each annotated centreline point (<= TOL px)."""
    Sp, Sg = qp["_skel"], qg["_skel"]; tp = np.zeros(Sp.shape); tp[Sp] = qp["_thick"]; tg = np.zeros(Sg.shape); tg[Sg] = qg["_thick"]
    d, (iy, ix) = ndi.distance_transform_edt(~Sp, return_indices=True); ok = Sg & (d <= TOL)
    return tg[ok], tp[iy[ok], ix[ok]]


def ridge(im, sig):
    return sato(im, sigmas=sig, black_ridges=True)


if __name__ == "__main__":
    LL = labelled(); G = {n: grid(px) for n, _, _, px in LL}; L = {n: prep(im, m, px, G[n]) for n, im, m, px in LL}; res = {}; pairs = {"unet": [], "ridge": []}
    for f in range(3):
        P = np.load(f"{RUNS}/pred_f{f}{VER}.npz")
        tr = [n for n in L if n != SBF and n not in FOLDS[f]]; best = (-1, None)
        for sig in ([2, 3, 4], [3, 5, 7], [4, 6, 8, 10]):            # tune the baseline on the training images only
            R = {n: ridge(L[n][0], sig) for n in tr}
            for q in (90, 93, 95, 97, 98):
                t = np.mean([np.percentile(R[n], q) for n in tr]); d = np.mean([seg_metrics(R[n] > t, L[n][1])["dice"] for n in tr])
                if d > best[0]: best = (d, (sig, q))
        sig, q = best[1]
        for n in FOLDS[f] + ([SBF] if f == 0 else []):
            if G[n] > NMg:   # low-mag image: re-predict at its native grid with this fold's model
                mdl = net().cuda(); mdl.load_state_dict(torch.load(f"{RUNS}/unet_f{f}{VER}.pt", weights_only=True)); P = dict(P); P[n] = predict(mdl, L[n][0])
            g = L[n][1]; prob = P[n].astype(np.float32); pm = prob > .5; rb = ridge(L[n][0], sig); rm = rb > np.percentile(rb, q)
            qg, qp, qr = analyse(g, max(G[n], NMg)), analyse(pm, max(G[n], NMg)), analyse(rm, max(G[n], NMg))
            r = {"unet": seg_metrics(pm, g), "ridge": seg_metrics(rm, g) | {"sigmas": sig, "pct": q}}
            keys = ["length_um", "segments", "thickness_med_nm", "thickness_cv", "n_interruptions", "continuity", "frac_thickened", "tortuosity_med"]
            r["morph"] = {k: {"gt": qg[k], "unet": qp[k], "ridge": qr[k]} for k in keys}
            a, b = paired_thickness(qp, qg); r["thick_pair_unet"] = dict(n=len(a), mae_nm=float(np.abs(a - b).mean()) if len(a) else None, bias_nm=float((b - a).mean()) if len(a) else None,
                                                                         r=float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None)
            if n != SBF: pairs["unet"].append((a, b))
            if n == SBF: h = g.shape[0] // 2; r["unet_bottom_half"] = seg_metrics(pm[h:], g[h:]); r["ridge_bottom_half"] = seg_metrics(rm[h:], g[h:])
            res[n] = r
            print("%-40s U-Net Dice %.3f clF1 %.3f (P %.2f R %.2f) | ridge Dice %.3f clF1 %.3f | thick gt %.0f unet %.0f nm, paired MAE %.1f nm" % (
                n, r["unet"]["dice"], r["unet"]["cl_f1"], r["unet"]["cl_precision"], r["unet"]["cl_recall"], r["ridge"]["dice"], r["ridge"]["cl_f1"],
                qg["thickness_med_nm"], qp["thickness_med_nm"], r["thick_pair_unet"]["mae_nm"] or np.nan), flush=True)
    tem = [n for n in res if n != SBF]
    summ = {m: {k: float(np.mean([res[n][m][k] for n in tem])) for k in ["dice", "iou", "cl_precision", "cl_recall", "cl_f1"]} for m in ("unet", "ridge")}
    a = np.concatenate([p[0] for p in pairs["unet"]]); b = np.concatenate([p[1] for p in pairs["unet"]])
    summ["thick_pair_unet_all"] = dict(n=len(a), mae_nm=float(np.abs(a - b).mean()), bias_nm=float((b - a).mean()), r=float(np.corrcoef(a, b)[0, 1]))
    summ["thick_med_per_image"] = {n: (res[n]["morph"]["thickness_med_nm"]["gt"], res[n]["morph"]["thickness_med_nm"]["unet"]) for n in res}
    print(json.dumps(summ, indent=1, default=float))
    json.dump(dict(per_image=res, summary=summ), open(f"results/eval{VER}.json", "w"), indent=1, default=float)
