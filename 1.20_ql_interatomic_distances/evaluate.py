"""Same evaluation code for every method: Hungarian matching within 0.5 A (columns within 0.5 A of the border
ignored), detection rate, false detections per GT column, position error mean +- std (pm) per column type and
per axis, and errors of in-plane, out-of-plane and vdW-gap distances (pm) computed on matched columns."""
import json, sys
import numpy as np
import common as C


def evaluate(preds, ids):
    E = {t: [] for t in C.TYPES}; Dd = {k: [] for k in ("in_plane", "out_of_plane", "vdw_gap")}; n_gt = tp = fp = 0
    for i in ids:
        lab = C.labels(i); G = np.array([(x, y) for x, y, _, _ in lab]); T = [s for _, _, s, _ in lab]; L = [l for *_, l in lab]
        P = np.array(preds[i]).reshape(-1, 2); pairs = C.match(P, G)
        gi = {b: a for a, b in pairs}
        ins = np.array([C.inside(x, y) for x, y in G]); n_gt += int(ins.sum())
        for a, b in pairs:
            if ins[b]: tp += 1; E[T[b]].append((P[a] - G[b]) * C.PX * 100)
        mp = {a for a, _ in pairs}; fp += sum(1 for a in range(len(P)) if a not in mp and C.inside(*P[a]))
        dp, n = C.distance_pairs(G, L)
        for j, k, kind in dp:
            if j in gi and k in gi and ins[j] and ins[k]:
                Dd[kind].append((C.dist(P[gi[j]], P[gi[k]], kind, n) - C.dist(G[j], G[k], kind, n)) * C.PX * 100)
    out = dict(detection_rate=round(tp / max(n_gt, 1), 4), false_per_gt=round(fp / max(n_gt, 1), 4))
    allE = np.concatenate([np.array(v) for v in E.values() if len(v)])
    out["pos_err_pm"] = dict(mean_abs=round(float(np.hypot(*allE.T).mean()), 3), bias_x=round(float(allE[:, 0].mean()), 3), bias_y=round(float(allE[:, 1].mean()), 3),
                             std_x=round(float(allE[:, 0].std()), 3), std_y=round(float(allE[:, 1].std()), 3))
    for t, v in E.items():
        v = np.array(v); out[f"pos_{t}"] = dict(n=len(v), mean_abs=round(float(np.hypot(*v.T).mean()), 3), std_x=round(float(v[:, 0].std()), 3), std_y=round(float(v[:, 1].std()), 3)) if len(v) else None
    for k, v in Dd.items():
        v = np.array(v); out[f"dist_{k}"] = dict(n=len(v), mean=round(float(v.mean()), 3), std=round(float(v.std()), 3), mae=round(float(np.abs(v).mean()), 3)) if len(v) else None
    return out


if __name__ == "__main__":
    p = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}
    print(json.dumps(evaluate(p, sorted(p)), indent=0))
