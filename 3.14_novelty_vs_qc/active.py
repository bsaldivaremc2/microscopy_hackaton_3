"""Active exploration loop with outlier triage. A coarse grid (stride 6 px; 4 px for cAFM) is visited in random order;
when a measurement is judged novel, its 4 neighbours at 2 px are queued first ("chasing"). Budget = 1.5 x grid points.
Policies (same budget, same grid order):
  grid       - never chase (no waste, but only what the grid happens to hit)
  chase_all  - chase every unsupervised outlier (kNN distance above the 95th percentile of the spectra measured so far)
  gate_conf  - chase_all + confirmation, no classifier: an outlier is re-measured once (a transient artifact does not repeat)
               and is reported only if a measured neighbour is also an outlier (spatial coherence). Works for any modality.
  clf        - chase when the classifier (trained on the other samples only) gives p(novelty) > tau; tau is set on the
               training samples for a 2 % false-alarm rate on normal pixels
  clf_conf   - clf + re-measure readings that look like artifacts (recovers novelty hidden under a transient artifact)
               + report only spatially confirmed points
Metrics: novel pixels measured, blobs found (>= 1 reported pixel inside a blob), wasted follow-ups (follow-up
measurements on non-novel pixels), split by what triggered them (artifact vs false alarm on normal), precision of reports.

    python active.py [--save DIR]   # fit (default); --save also writes the classifiers and thresholds to DIR
    python active.py --load DIR     # no fitting: classifiers and tau from DIR"""
import os, sys, json, numpy as np
from scipy import ndimage
import bench as B
from features import Ref, NAMES
from passive import BEPS, DONOR, fit, model_io

KNN = NAMES.index("knn"); NB = ((2, 0), (-2, 0), (0, 2), (0, -2))


FA = 0.02   # target false-alarm rate on normal pixels, used to set the novelty threshold


def models(argv=()):
    """Per test sample: classifier trained on the other samples, and the novelty threshold tau set by inner
    leave-one-sample-out on those training samples only (FA false alarms on their normal pixels).
    For cAFM the classifier is trained on all three BEPS samples (all_beps)."""
    model = model_io(argv); name = lambda t: "all_beps" if t not in BEPS else f"loso_{t}"
    if "--load" in argv:
        d = argv[argv.index("--load") + 1]; tau = json.load(open(f"{d}/tau.json"))
        return {t: (model(name(t), None), tau[t]) for t in BEPS + ["artificial_defect_cAFM"]}
    z = np.load((p if os.path.exists(p := "results/passive_data.npz") else "work/runs/3.14/data/passive_data.npz")); M = {}
    get = lambda n: [(z[f"{n}_{i}_X"], z[f"{n}_{i}_y"]) for i in range(3)]
    cat = lambda L: (np.concatenate([a for a, _ in L]), np.concatenate([b for _, b in L]))
    for test in BEPS + ["artificial_defect_cAFM"]:
        trn = [n for n in BEPS if n != test]; inner = []
        for v in trn:
            mi = fit(*cat([d for n in trn if n != v for d in get(n)])); Xv, yv = cat(get(v)); inner.append(mi.predict_proba(Xv[yv == 0])[:, 1])
        M[test] = (model(name(test), lambda: fit(*cat([d for n in trn for d in get(n)]))), float(np.quantile(np.concatenate(inner), 1 - FA)))
    if "--save" in argv:
        json.dump({t: m[1] for t, m in M.items()} | {"FA": FA}, open(f"{argv[argv.index('--save') + 1]}/tau.json", "w"), indent=1)
    return M


def episode(name, seed, policy, model, stride=6, ref_n=40):
    model, tau = model
    sc = B.Scope(name, seed=seed, donor_name=DONOR.get(name)); R, C = sc.shape; rng = np.random.default_rng(seed + 7)
    grid = [(i, j) for i in range(stride // 2, R, stride) for j in range(stride // 2, C, stride)]; rng.shuffle(grid)
    budget = int(1.5 * len(grid)); queue, seen, spectra, ref = [], set(), [], None
    flag, claims = {}, set(); wasted = {0: 0, 1: 0, 2: 0}
    blob_id, _ = ndimage.label(sc.nov)
    conf = policy.endswith("_conf"); use_clf = policy.startswith("clf")

    def meas(i, j, trig):
        _, y, t, _ = sc.measure(i, j); spectra.append(y)
        if trig is not None and not sc.nov[i, j]: wasted[trig] += 1
        return y, t

    def judge(y):                                    # -> (is_suspect, is_novel, artifact_prob)
        x = ref.feats(y)
        if use_clf: p = model.predict_proba(x[None])[0]; return p[2] > max(p[0], p[1]), p[1] > tau, p[2]
        o = x[KNN] > 1; return o, o, 0.0

    while sc.n_meas < budget and (queue or grid):
        if queue: (i, j), trig = queue.pop()
        else: (i, j), trig = grid.pop(), None
        if (i, j) in seen: continue
        seen.add((i, j)); y, t = meas(i, j, trig)
        if ref is None:
            if len(spectra) >= ref_n: ref = Ref(spectra, sc.v)
            continue
        sus, nov, pa = judge(y)
        if conf and sus and sc.n_meas < budget:          # re-measure: keep the reading with less artifact evidence
            y2, t2 = meas(i, j, trig if trig is not None else t if not sc.nov[i, j] else None)
            s2, n2, pa2 = judge(y2)
            if use_clf: sus, nov = (s2, n2) if pa2 < pa else (sus, nov)   # artifact-looking reading re-measured
            else: sus, nov = sus and s2, nov and n2      # without a classifier: an outlier must repeat
        if policy == "grid": nov = False
        flag[(i, j)] = nov
        if nov:
            claims.add((i, j)); trig_here = 0 if not sc.nov[i, j] and t == 0 else 2 if t == 2 and not sc.nov[i, j] else 1
            for di, dj in NB:
                a, b = i + di, j + dj
                if 0 <= a < R and 0 <= b < C and (a, b) not in seen: queue.append(((a, b), trig_here))
        if len(spectra) % 100 == 0: ref = Ref(spectra[-400:], sc.v)
    reported = {(i, j) for (i, j) in claims if not conf or any(flag.get((i + di, j + dj)) for di, dj in NB)}
    nov_meas = sum(1 for (i, j) in seen if sc.nov[i, j]); tp = sum(1 for (i, j) in reported if sc.nov[i, j])
    found = len({blob_id[i, j] for (i, j) in reported if sc.nov[i, j]})
    return dict(n_meas=sc.n_meas, budget=budget, nov_measured=nov_meas, nov_total=int(sc.nov.sum()), blobs_found=found, blobs=int(blob_id.max()),
                wasted=sum(wasted.values()), wasted_art=wasted[2], wasted_false=wasted[0], reported=len(reported), tp=tp, precision=tp / max(1, len(reported)))


POL = ["grid", "chase_all", "gate_conf", "clf", "clf_conf"]

if __name__ == "__main__":
    M = models(sys.argv); out = {}; seeds = range(10, 30)
    for name in BEPS + ["artificial_defect_cAFM"]:
        for pol in POL:
            rs = [episode(name, s, pol, M[name], stride=6 if "cAFM" not in name else 4) for s in seeds]
            agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} | {k + "_se": float(np.std([r[k] for r in rs]) / np.sqrt(len(rs))) for k in rs[0]}
            out[f"{name}|{pol}"] = agg
            print("%-24s %-9s nov_meas %5.1f/%3.0f blobs %.2f/%.0f wasted %5.1f (art %4.1f false %5.1f) reported %5.1f tp %5.1f prec %.3f (budget %d)" % (
                name, pol, agg["nov_measured"], agg["nov_total"], agg["blobs_found"], agg["blobs"], agg["wasted"], agg["wasted_art"], agg["wasted_false"],
                agg["reported"], agg["tp"], agg["precision"], agg["budget"]), flush=True)
    json.dump(out, open("results/active.json", "w"), indent=1)
