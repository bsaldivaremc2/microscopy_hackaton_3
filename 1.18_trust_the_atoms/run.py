"""Predictions for every image of the ladder (validation/test) and experimental sets, for four methods:
  raw, gaussian        : the starter's fixed finder on raw / Gaussian(1 px) images (the starter baseline)
  unet_enh             : the SAME fixed finder (same settings) on the U-Net heatmap = learned enhancement
  unet_direct          : heatmap peaks (threshold 0.3, NMS 4 px) + intensity-weighted centroid = direct model
Image confidence for unet_*: a gradient-boosting model of the image F1 trained on the ladder VALIDATION scenes only,
from trust features: disagreement between raw-Gaussian and U-Net columns (counts, mean shift), heatmap peak
statistics (weak/ambiguous peaks), image noise. Column confidence: heatmap peak height."""
import json, sys
import numpy as np, pandas as pd, torch
from scipy.ndimage import maximum_filter, gaussian_filter
import common as C, train as T

net = T.net().cuda(); net.load_state_dict(torch.load(f"{C.RUNS}/unet_heat.pt")); net.eval()


@torch.no_grad()
def heatmap(im):
    x = torch.tensor(C.norm(im))[None, None].cuda(); outs = []
    for r in range(4):                                         # 8-fold TTA
        for fl in (False, True):
            xx = torch.rot90(x, r, (2, 3)); xx = torch.flip(xx, (3,)) if fl else xx
            o = torch.sigmoid(net(xx).float()); o = torch.flip(o, (3,)) if fl else o; outs.append(torch.rot90(o, -r, (2, 3)))
    return torch.stack(outs).mean(0)[0, 0].cpu().numpy()


def direct(h, thr=0.3, nms=4):
    m = (h == maximum_filter(h, 2 * nms + 1)) & (h > thr); ys, xs = np.nonzero(m); pts, conf = [], []
    for y, x in sorted(zip(ys, xs), key=lambda p: -h[p]):
        if any((y - a) ** 2 + (x - b) ** 2 < nms ** 2 for a, b in [(p[1], p[0]) for p in pts]): continue
        y0, y1, x0, x1 = max(y - 2, 0), min(y + 3, h.shape[0]), max(x - 2, 0), min(x + 3, h.shape[1])
        w = h[y0:y1, x0:x1]; gy, gx = np.mgrid[y0:y1, x0:x1]; pts.append(((w * gx).sum() / w.sum(), (w * gy).sum() / w.sum())); conf.append(float(h[y, x]))
    return np.array(pts).reshape(-1, 2), np.array(conf)


def feats(im, h, xy_d, conf_d, xy_g):
    lm = C.AM.localization_metrics(xy_d, xy_g, 2.0)
    s = C.norm(im); res = s - gaussian_filter(s, 1); noise = np.median(np.abs(res - np.median(res))) / 0.6745
    pk = h[(h == maximum_filter(h, 9)) & (h > 0.05)]
    return dict(n_direct=len(xy_d), n_gauss=len(xy_g), agree_f1=lm["f1"], agree_err=lm["mean_error_px"] if lm["mean_error_px"] is not None else 2.0,
                weak_frac=float(((pk > 0.05) & (pk < 0.5)).sum() / max(len(pk), 1)), conf_min=float(conf_d.min()) if len(conf_d) else 0,
                conf_med=float(np.median(conf_d)) if len(conf_d) else 0, conf_q10=float(np.quantile(conf_d, 0.1)) if len(conf_d) else 0,
                noise=float(noise), hmax=float(h.max()))


def run(ds, split=None):
    out = []
    for r in C.rows(ds, split):
        im, xy = C.sample(ds, r); h = heatmap(im)
        g = C.AB.predict(im, sigma=1.0); raw = C.AB.predict(im, sigma=0.0)
        enh = C.AB.predict(h, sigma=0.0)                      # fixed finder, unchanged settings, on the enhanced image
        xd, cd = direct(h)
        f = feats(im, h, xd, cd, g["xy"])
        for meth, P, cc in (("raw", raw["xy"], raw["confidence"]), ("gaussian", g["xy"], g["confidence"]), ("unet_enh", enh["xy"], enh["confidence"]), ("unet_direct", xd, cd)):
            lm = C.AM.localization_metrics(P, xy, 2.0)
            out.append(dict(image_id=r["image_id"], group_id=r["group_id"], noise_level=r.get("noise_level", ""), method=meth,
                            f1=lm["f1"], tp=lm["tp"], fp=lm["fp"], fn=lm["fn"], err=lm["mean_error_px"], xy=P.tolist(), conf=list(map(float, cc)),
                            base_conf={"raw": raw["image_confidence"], "gaussian": g["image_confidence"]}.get(meth, float(np.median(cc)) if len(cc) else 0.0), **f))
    return pd.DataFrame(out)


if __name__ == "__main__":
    for ds, sp in (("ladder", "validation"), ("ladder", "test"), ("experimental", None)):
        df = run(ds, sp); df.to_pickle(f"results/pred_{ds}_{sp}.pkl"); print(ds, sp, len(df), flush=True)
