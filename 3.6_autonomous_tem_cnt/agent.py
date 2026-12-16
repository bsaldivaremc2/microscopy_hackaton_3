"""Autonomous CNT diameter agent on tem_sim. Only Instrument (operator) calls are used for decisions; Truth is used
solely to score afterwards (score.py's quantile W1 at instrument-time checkpoints).
  t=0     reactor-log prior (kernel regression on training samples, prior.py)
  loop    survey frame (1e4x, -5 um, 0.5 s) on a spiral grid of non-overlapping 1.1 um steps
          -> U-Net centre-line map -> skeleton components >= MINLEN px -> one zoom point per component (its
             middle skeleton pixel) -> goto (stage + image-shift correction) -> 1.2e5x frame (1 s)
          -> ResNet18 log-diameter mean and sigma; keep if sigma < TAU
  estimate: blend of prior and kept measurements, weights K/(K+n) and n/(K+n)."""
import sys, json, time, numpy as np, torch
from skimage.morphology import skeletonize
from scipy import ndimage
import common as C, models as Mo, gen as G

CHECK = [0, 15, 30, 60, 120, 240, 480]
NS, NZ = 512, 256


def prior_q(split, s):
    import prior as P   # noqa: kernel prior defined at import (training data only)
    x = np.array([[C.reactor(split, s)[k] for k in P.keys]]); return P.predict(x, P.Xtr, P.Qtr, P.bw)[0]


class Nets:
    def __init__(s):
        s.surv = Mo.surv_net().cuda(); s.surv.load_state_dict(torch.load(f"{C.RUNS}/surv.pt")); s.surv.eval()
        import os
        s.v2 = os.path.exists(f"{C.RUNS}/diam2.pt")
        s.diam = (Mo.Diam2 if s.v2 else Mo.Diam)(False).cuda(); s.diam.load_state_dict(torch.load(f"{C.RUNS}/diam2.pt" if s.v2 else f"{C.RUNS}/diam.pt")); s.diam.eval()

    @torch.no_grad()
    def detect(s, img): return torch.sigmoid(s.surv(torch.tensor(Mo.nz(img))[None, None].cuda())).cpu().numpy()[0, 0]

    @torch.no_grad()
    def measure(s, img):
        x = torch.tensor(Mo.nz(img))[None, None].cuda(); xs = torch.cat([torch.rot90(x, k, (2, 3)) for k in range(4)])
        o = s.diam(xs); mu, lv = o[0], o[1]; pr = float(torch.sigmoid(o[2]).mean()) if s.v2 else 1.0
        return float(np.exp(mu.mean().item())), float(np.exp(0.5 * lv.mean().item()) + mu.std().item()), pr


def spiral(step):
    yield (0.0, 0.0); r = 1
    while True:
        for i in range(-r, r + 1):
            for j in (-r, r): yield (i * step, j * step)
        for j in range(-r + 1, r): 
            for i in (-r, r): yield (i * step, j * step)
        r += 1


def estimate(prior, meas, K):
    n = len(meas)
    if n == 0: return prior
    wp = K / (K + n); m = np.array(meas)
    return np.concatenate([np.quantile(prior, np.linspace(0, 1, max(1, int(round(2000 * wp))))), np.quantile(m, np.linspace(0, 1, max(2, int(round(2000 * (1 - wp))))))])


def run(split, s, nets, T_max=480, TAU=0.25, PMIN=0.5, MINLEN=12, Ks=(2, 5, 10, 20), seed=0, log=None):
    prior = prior_q(split, s)
    sc_s, _ = __import__("temtwin").open(f"{split}-{s}", samples=[C.sample_text(split, s)], n=NS, seed=seed)
    sc_z = sc_s   # one instrument; zoom frames are 512^2 and the central 256^2 crop is measured (same pixel size)
    meas, trace = [], []; t_extra = 0.0; ck = list(CHECK); res = {}
    def clock(): return sc_s.t
    def record():
        while ck and clock() >= ck[0]:
            res[ck.pop(0)] = {K: C.w1(estimate(prior, meas, K), split, s) for K in Ks} | {"n": len(meas)}
    record()
    for (gx, gy) in spiral(1.1e-6):
        if clock() >= T_max: break
        C.goto(sc_s, gx, gy); sc_s.set({"mag": G.SURV["mag"], "obj.focus": G.SURV["foc"], "c2": G.SURV["c2"]}); f = sc_s.acquire(G.SURV["exp"])
        dx = f.dx; p = nets.detect(np.asarray(f.data, np.float32)); sk = skeletonize(p > 0.5); lab, n = ndimage.label(sk, np.ones((3, 3)))
        record()
        for c in range(1, n + 1):
            ys, xs = np.nonzero(lab == c)
            if len(ys) < MINLEN or clock() >= T_max: continue
            k = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
            tx, ty = gx + (xs[k] - NS / 2 + 0.5) * dx, gy + (ys[k] - NS / 2 + 0.5) * dx
            C.goto(sc_z, tx, ty); sc_z.set({"mag": G.ZOOM["mag"], "obj.focus": G.ZOOM["foc"], "c2": G.ZOOM["c2"]}); fz = sc_z.acquire(G.ZOOM["exp"])
            d, sg, pr = nets.measure(np.asarray(fz.data, np.float32)[128:384, 128:384]); ok = sg < TAU and pr > PMIN
            trace.append(dict(t=clock(), x=tx, y=ty, d=d, sigma=sg, present=pr, kept=ok))
            if ok: meas.append(d)
            record()
    while ck: res[ck.pop(0)] = {K: C.w1(estimate(prior, meas, K), split, s) for K in Ks} | {"n": len(meas)}
    return res, trace, meas


if __name__ == "__main__":
    split, ss = sys.argv[1], sys.argv[2].split(","); nets = Nets(); out = {}
    for s in ss:
        t0 = time.time(); r, tr, m = run(split, s, nets); out[s] = dict(res=r, trace=tr)
        print(s, "wall %.0fs" % (time.time() - t0), {t: (v["n"], round(v[5], 2)) for t, v in r.items()}, flush=True)
    json.dump(out, open(f"results/agent_{split}_{ss[0]}.json", "w"), default=float)
