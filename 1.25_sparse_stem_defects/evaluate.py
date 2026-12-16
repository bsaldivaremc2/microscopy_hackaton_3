"""Evaluate on the 17 test images (ids 91-107) at each sampling fraction, with the same predefined masks for
every pipeline:
  direct     : sparse observations -> heatmap (no reconstruction)
  interp+det : push-pull interpolation of the observed pixels -> full-image detector
  recon+det  : learned U-Net reconstruction -> full-image detector
Detection threshold per pipeline and fraction is chosen on the 15 validation images (max F1). Reports precision,
recall, F1 (match radius 3 px, Hungarian), localisation error, GPU time per 1024^2 image, and reconstruction PSNR."""
import json, os, sys, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../1.2_fill_the_gaps")
import numpy as np, torch
from model import push_pull_fill
import common as C, train as T

dev = "cuda"
NET = {}
for k in ("direct", "recon", "det", "directpp", "detft"):
    n = T.net().to(dev); n.load_state_dict(torch.load(f"{C.RUNS}/{k}.pt")); n.eval(); NET[k] = n


@torch.no_grad()
def run(pipe, im, m):
    x = torch.tensor(np.where(m, im, 0)[None, None], dtype=torch.float32, device=dev); mk = torch.tensor(m[None, None], dtype=torch.float32, device=dev)
    torch.cuda.synchronize(); t0 = time.time(); rec = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if pipe == "direct":
            hm = NET["direct"](torch.cat([x * 2 - mk, mk], 1))
        elif pipe == "direct+pp":      # fixed push-pull interpolation as an input channel, no learned reconstruction
            hm = NET["directpp"](torch.cat([push_pull_fill(x, mk) * 2 - 1, mk], 1))
        else:
            if pipe == "interp+det": rec = push_pull_fill(x, mk)
            else: rec = torch.where(mk > 0, x, NET["recon"](torch.cat([x * 2 - mk, mk], 1)).float())
            hm = NET["detft" if pipe == "recon+det_ft" else "det"](torch.cat([rec * 2 - 1, torch.ones_like(mk)], 1))
    hm = torch.sigmoid(hm.float()); torch.cuda.synchronize(); dt = time.time() - t0
    return hm[0, 0].cpu().numpy(), (None if rec is None else rec[0, 0].float().cpu().numpy()), dt


def collect(ids, pipe, f):
    out = []
    for i in ids:
        im, pts = C.load(i); m = C.mask(im.shape, f, C.mask_seed(i, f)); hm, rec, dt = run(pipe, im, m)
        psnr = None if (rec is None or f >= 1) else float(10 * np.log10(1 / np.mean((rec - im) ** 2)))
        out.append((hm, pts, dt, psnr))
    return out


def score(res, thr):
    tp = fp = fn = 0; d = []
    for hm, pts, _, _ in res:
        p, _ = C.peaks(hm, thr); a, b, c, dd = C.match(p, pts); tp += a; fp += b; fn += c; d += dd
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); F1 = 2 * P * R / max(P + R, 1e-9)
    return dict(precision=round(P, 3), recall=round(R, 3), f1=round(F1, 3), loc_err_px=round(float(np.mean(d)) if d else float("nan"), 3))


if __name__ == "__main__":
    pipes = ["direct", "direct+pp", "interp+det", "recon+det", "recon+det_ft"]; table = {}
    _ = run("direct", *(lambda im: (im, np.ones_like(im, bool)))(C.load(C.IDS[0])[0]))   # warm-up
    for f in C.FRACS:
        for pipe in pipes:
            v = collect(C.SPLIT["val"], pipe, f); thrs = np.geomspace(0.002, 0.9, 40)
            best = max(thrs, key=lambda t: score(v, t)["f1"])
            t = collect(C.SPLIT["test"], pipe, f); s = score(t, best)
            s.update(thr=round(float(best), 3), ms_per_image=round(1000 * float(np.mean([r[2] for r in t])), 1))
            ps = [r[3] for r in t if r[3] is not None]
            if ps: s["recon_psnr_db"] = round(float(np.mean(ps)), 2)
            table[f"{f}|{pipe}"] = s; print(f, pipe, s, flush=True)
    json.dump(table, open("results/eval_test.json", "w"), indent=1)
