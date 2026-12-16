"""Evaluate one or more trained detectors (logit-averaged ensemble) on the public splits with the official
conventions: tau from pooled train+val clean scans (FAR <= 5 %), latency, macro-F1, per-class latency, and
effective-radius RMSE for classes 1-2 from the true onset (radius rebuilt from the manifest tip parameters)."""
import sys, json
import numpy as np, torch
import train as TR
from model import Det, prep_lines

R = "work/runs/3.10"


def load(tags):
    nets = []
    for t in tags:
        sd = torch.load(f"{R}/{t}.pt"); n = Det(use_ac=sd["proj.weight"].shape[1] > 3 * 128 + 1).cuda(); n.load_state_dict(sd); n.eval(); nets.append(n)
    return nets


@torch.no_grad()
def run(nets, T, Rr, px):
    X = prep_lines(torch.tensor(T).cuda()[None], torch.tensor(Rr).cuda()[None], px)
    os_ = []
    for n in nets:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o, _ = n(X, px)
        os_.append(o[0].float())
    o = torch.stack(os_).mean(0)
    return torch.sigmoid(o[:, 0]).cpu().numpy(), torch.softmax(o[:, 1:5], -1).cpu().numpy(), torch.exp(o[:, 5]).cpu().numpy()


def radius_rmse(preds, items):
    e = []
    for (_, _, r), it in zip(preds, items):
        if it["cls"] in (1, 2):
            y0 = it["onset"]; rr = np.maximum.accumulate(np.maximum(r, 2.0))
            e.append(float(np.sqrt(np.mean((rr[y0:] - it["radius"][y0:]) ** 2))))
    return dict(n=len(e), mean=float(np.mean(e)), median=float(np.median(e)))


if __name__ == "__main__":
    tags = sys.argv[1].split(",")
    nets = load(tags)
    tr, va = TR.real_items("train"), TR.real_items("val")
    ptr = [run(nets, *TR.load_item(it), it["px"]) for it in tr]; pva = [run(nets, *TR.load_item(it), it["px"]) for it in va]
    tau = TR.calibrate(ptr + pva, tr + va)
    out = dict(models=tags, tau_pooled=tau, val=TR.evaluate(pva, va, tau), train=TR.evaluate(ptr, tr, tau),
               val_radius_rmse_cls12=radius_rmse(pva, va), nominal_radius_rmse_cls12=radius_rmse([(p, c, np.full_like(r, 2.0)) for p, c, r in pva], va))
    out["val_by_class"] = {c: {k: v for k, v in TR.evaluate([pva[i] for i in range(len(va)) if va[i]["cls"] in (0, c)],
                                                            [va[i] for i in range(len(va)) if va[i]["cls"] in (0, c)], tau).items()
                               if k in ("lat_mean", "lat_median", "missed")} for c in range(1, 5)}
    print(json.dumps(out, indent=1))
    with open("results/final_eval.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
