"""1.8 cryo-ET synaptic vesicles: 47 tomograms x 8 binary predictions, ground truth for 5.
GT-free features per prediction (no training: 5 labelled tomograms are too few, they are used only to evaluate):
  cons_dice   mean Dice with the other 7 predictions
  lone        fraction of its foreground that no other prediction marks
  minority    fraction of its foreground marked by at most 2 of the 7 others
  tinyfrac    fraction of foreground in components < TINY voxels
  vesicle     fraction of foreground in vesicle-like components: bounding-box fill 0.3-0.75 (a sphere fills 0.52),
              axis ratio < 2.5, equivalent diameter within 0.5-2x the tomogram's consensus median
  fg          foreground fraction relative to the tomogram median (log ratio)
Scores: each feature alone, and a fixed (untuned) rank-average of consensus + shape. Final ranking = consensus Dice.
python cryo.py -> RUNS/feat_cryo.parquet, results/cryo_eval.json, results/cryo_ranking.csv, results/cryo_review.csv"""
import glob, os, json, numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
from scipy import ndimage as ndi
from scipy.stats import spearmanr
import common as C

CRYO = f"{C.D}/cryo/CryoET_Synaptic_Vesicle"
TINY = 200


def dice(a, b):
    s = a.sum() + b.sum(); return float(2 * (a & b).sum() / s) if s else 1.0


def comps(m):
    lab, n = ndi.label(m); objs = ndi.find_objects(lab); vol = np.bincount(lab.ravel())[1:]
    rows = []
    for k, sl in enumerate(objs):
        ext = np.array([s.stop - s.start for s in sl]); rows.append((vol[k], vol[k] / ext.prod(), ext.max() / max(ext.min(), 1), (6 * vol[k] / np.pi) ** (1 / 3)))
    return np.array(rows) if rows else np.zeros((0, 4))


def one(tomo):
    files = sorted(glob.glob(f"{CRYO}/segmentations/{tomo}_pred_*.tif")); P = np.stack([tifffile.imread(f) > 0 for f in files])
    votes = P.sum(0); gtf = f"{CRYO}/sample_groundtruth/{tomo}_gt.tiff"; G = tifffile.imread(gtf) > 0 if os.path.exists(gtf) else None
    cons = votes >= (len(P) + 1) // 2 + 0; cc = comps(cons); med_d = np.median(cc[cc[:, 0] >= TINY, 3]) if (cc[:, 0] >= TINY).any() else 10.0
    fgs = P.reshape(len(P), -1).mean(1); rows = []
    for k, f in enumerate(files):
        p = P[k]; others = votes - p; n = max(p.sum(), 1); c = comps(p)
        big = c[:, 0] >= TINY
        ves = big & (c[:, 1] > .3) & (c[:, 1] < .75) & (c[:, 2] < 2.5) & (c[:, 3] > .5 * med_d) & (c[:, 3] < 2 * med_d)
        r = dict(tomo=tomo, pred=os.path.basename(f).split("_pred_")[1].split(".")[0],
                 cons_dice=np.mean([dice(p, P[j]) for j in range(len(P)) if j != k]),
                 lone=float((p & (others == 0)).sum() / n), minority=float((p & (others <= 2)).sum() / n),
                 tinyfrac=float(c[~big, 0].sum() / n) if len(c) else 0.0, vesicle=float(c[ves, 0].sum() / n) if len(c) else 0.0,
                 n_comp=int(big.sum()), fg=float(np.log((fgs[k] + 1e-6) / (np.median(fgs) + 1e-6))))
        if G is not None: r["true_dice"] = dice(p, G)
        rows.append(r)
    dis = float(((votes > 0) & (votes < len(P))).sum() / max((votes > 0).sum(), 1))    # fraction of any-foreground voxels in dispute
    return rows, dict(tomo=tomo, disagreement=dis, has_gt=G is not None)


def evaluate(F, score):
    out = []
    for t, g in F.assign(s=score).dropna(subset=["true_dice"]).groupby("tomo"):
        d = g.true_dice.values; s = g.s.values
        out.append(dict(tomo=t, rho=spearmanr(s, d)[0], top1=float(d[s.argmax()] == d.max()), regret=float(d.max() - d[s.argmax()]),
                        worst=float(d[s.argmin()] == d.min()), best_dice=d.max(), chosen_dice=d[s.argmax()]))
    return pd.DataFrame(out)


if __name__ == "__main__":
    tomos = sorted({os.path.basename(f).split("_pred_")[0] for f in glob.glob(f"{CRYO}/segmentations/*.tif")})
    with Pool(6) as p: out = p.map(one, tomos)
    F = pd.DataFrame([r for rows, _ in out for r in rows]); T = pd.DataFrame([t for _, t in out])
    F.to_parquet(f"{C.RUNS}/feat_cryo.parquet")
    z = lambda c: F.groupby("tomo")[c].rank(pct=True)
    scores = {"random (mean of 50)": None, "consensus Dice": F.cons_dice, "fewest lone voxels": -F.lone, "fewest minority voxels": -F.minority,
              "fewest tiny fragments": -F.tinyfrac, "vesicle-like fraction": F.vesicle,
              "rank-average: consensus + lone + tiny + vesicle (fixed, untuned)": z("cons_dice") + (1 - z("lone")) + (1 - z("tinyfrac")) + z("vesicle")}
    res = {}; rng = np.random.default_rng(0)
    for name, s in scores.items():
        if s is None: E = pd.concat([evaluate(F, rng.random(len(F))) for _ in range(50)]); res[name] = E.drop(columns="tomo").mean().round(4).to_dict(); continue
        E = evaluate(F, s.values); res[name] = E.drop(columns="tomo").mean().round(4).to_dict(); res[name]["per_tomo_rho"] = E.set_index("tomo").rho.round(3).to_dict()
        print(f"{name:66s} rho {res[name]['rho']:.3f} top1 {res[name]['top1']:.2f} regret {res[name]['regret']:.4f} worst {res[name]['worst']:.2f}")
    print("random:", res["random (mean of 50)"])
    json.dump(res, open("results/cryo_eval.json", "w"), indent=1, default=float)
    final = scores["consensus Dice"]   # best of the pre-declared scores on the 5 GT tomograms (selection on 5 cases: see README)
    F.assign(score=final, rank=final.groupby(F.tomo).rank(ascending=False).astype(int)).sort_values(["tomo", "rank"]).to_csv("results/cryo_ranking.csv", index=False)
    G = F.dropna(subset=["true_dice"]).groupby("tomo").true_dice.agg(["mean", "min", "max"])
    T = T.merge(G, left_on="tomo", right_index=True, how="left").sort_values("disagreement", ascending=False); T.to_csv("results/cryo_review.csv", index=False)
    print(T[T.has_gt][["tomo", "disagreement", "mean", "min", "max"]].round(3).to_string(index=False))
    print("true Dice range on GT tomograms:", F.true_dice.describe().round(3).to_dict())
