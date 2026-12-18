"""Distinguishability of model parameters under each descriptor, following the notebook's protocol: a model library
(mean descriptor of L simulated images per parameter value) and test images from other seeds; each test image is assigned
the parameter whose library descriptor is nearest (statistical distance for histograms, standardised Euclidean for
correlations). Scenario A: NN model, w0 in 0..1.2. Scenario B ("new situation"): NN + NNN, w0 x w1 grid.
Also a separation ratio: mean distance between library entries of adjacent parameters / mean distance of a test
image to its own library entry (> 1 means neighbouring parameters are distinguishable).
python evaluate.py [--save-model work/runs/2.6/models]   fit + evaluate (optionally save the fitted state per scenario)
python evaluate.py --model-dir work/runs/2.6/models [--out F]   load codebooks, merge groups and library descriptors; no
    library simulation or fitting, only the test images are simulated and identified"""
import argparse, json, itertools, os, numpy as np
import sim, desc

DESCS = ["physics_true", "physics_img", "kmeans_pix", "ours_codebook", "ours_corr", "ours_cross", "ours_3x3", "ours_3x3_learned"]
L, NT = 3, 5


def sdist(p, q):
    p = p / p.sum(); q = q / q.sum(); return np.arccos(np.clip(np.sqrt(p * q).sum(), 0, 1))


def sym_class(code):
    """True D4 orbit of a 3x3 binary pattern (for checking the learned grouping only)."""
    a = np.array([(code >> k) & 1 for k in range(9)]).reshape(3, 3); orb = []
    for k in range(4):
        r = np.rot90(a, k); orb += [r, r[:, ::-1]]
    return min(int(sum(int(b) << i for i, b in enumerate(o.ravel()))) for o in orb)


def group_purity(groups):
    """Fraction of observed patterns whose learned group contains only patterns of one true symmetry class,
    and fraction of true classes that are split over several learned groups."""
    obs = np.flatnonzero(groups); cls = {c: sym_class(c) for c in obs}
    pure = np.mean([len({cls[c] for c in obs if groups[c] == groups[o]}) == 1 for o in obs])
    split = np.mean([len({groups[c] for c in obs if cls[c] == k}) > 1 for k in set(cls.values())])
    return dict(pure_frac=float(pure), split_classes_frac=float(split), n_true_classes=len(set(cls.values())))


def run(params, tag, model_dir=None, save_dir=None):
    def imgs(par, seeds):
        out = []
        for s in seeds:
            lat = sim.lattice(w0=par[0], w1=par[1], seed=s); out.append((sim.render(lat, seed=s + 7), lat))
        return out
    f = f"{model_dir or save_dir}/descriptors_{tag}.npz"
    test = {p: imgs(p, range(5000 + 10 * k, 5000 + 10 * k + NT)) for k, p in enumerate(params)}
    if model_dir:      # fitted state from disk: k-means codebooks, merge groups, library mean descriptors
        z = np.load(f); assert np.array_equal(z["params"], np.array(params)), "model was saved for another parameter grid"
        cb = desc.Codebooks.from_state(z); groups = z["merge_groups"]
    else:
        lib = {p: imgs(p, range(1000 + 10 * k, 1000 + 10 * k + L)) for k, p in enumerate(params)}
        cb = desc.Codebooks([im for v in lib.values() for im, _ in v])
    D = lambda pairs: [cb.all(im, lat) for im, lat in pairs]
    testD = {p: D(v) for p, v in test.items()}; libD = {} if model_dir else {p: D(v) for p, v in lib.items()}
    if not model_dir: groups = desc.learn_merge([d["ours_3x3"] for v in libD.values() for d in v], n_sites=46 * 46)
    for dd in list(libD.values()) + list(testD.values()):
        for d in dd: d["ours_3x3_learned"] = desc.apply_merge(d["ours_3x3"], groups)
    if model_dir: LIB = {name: dict(zip(params, z["lib_" + name])) for name in DESCS}
    else: LIB = {name: {p: np.mean([d[name] for d in libD[p]], 0) for p in params} for name in DESCS}
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.savez(f, params=np.array(params), merge_groups=groups, **cb.state(), **{"lib_" + n: np.array([LIB[n][p] for p in params]) for n in DESCS})
    res = {"_learned_groups": int(groups.max()), "_group_purity": group_purity(groups)}
    print(tag, "learned groups:", groups.max(), "purity vs true symmetry classes:", res["_group_purity"])
    for name in DESCS:
        M = LIB[name]
        if name == "ours_corr":
            sc = np.std(np.array(list(M.values())), 0) + 1e-9; dist = lambda a, b: np.linalg.norm((a - b) / sc)
        else: dist = sdist
        pred, true = [], []
        for p in params:
            for d in testD[p]:
                pred.append(min(params, key=lambda q: dist(d[name], M[q]))); true.append(p)
        pred, true = np.array(pred), np.array(true)
        own = np.mean([dist(d[name], M[p]) for p in params for d in testD[p]])
        adj = []
        for ax in range(2):
            vals = sorted(set(p[ax] for p in params))
            for p in params:
                k = vals.index(p[ax])
                if k + 1 < len(vals):
                    q = tuple(vals[k + 1] if a == ax else p[a] for a in range(2))
                    if q in M: adj.append((ax, dist(M[p], M[q])))
        r = dict(acc=float((pred == true).all(1).mean()), rmse_w0=float(np.sqrt(((pred[:, 0] - true[:, 0]) ** 2).mean())),
                 rmse_w1=float(np.sqrt(((pred[:, 1] - true[:, 1]) ** 2).mean())))
        for ax in (0, 1):
            a = [x for a_, x in adj if a_ == ax]
            if a: r[f"separation_w{ax}"] = float(np.mean(a) / own)
        res[name] = r
        print(f"{tag:2s} {name:17s} " + " ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
    return res


if __name__ == "__main__":
    A = [(round(w, 2), 0.0) for w in np.linspace(0, 1.2, 13)]
    B = [(w0, w1) for w0 in (0.3, 0.6, 0.9) for w1 in (-0.3, -0.15, 0.0, 0.15, 0.3)]
    ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", help="load the fitted state from <dir>/descriptors_{A,B}.npz instead of fitting")
    ap.add_argument("--save-model", help="save the fitted state to <dir>/descriptors_{A,B}.npz + meta.json"); ap.add_argument("--out", default="results/eval.json")
    a = ap.parse_args()
    out = {"A_nn": run(A, "A", a.model_dir, a.save_model), "B_nnn": run(B, "B", a.model_dir, a.save_model)}
    json.dump(out, open(a.out, "w"), indent=1)
    if a.save_model:
        json.dump(dict(merge_z=float(os.environ.get("MERGE_Z", 1.2)), library_images_per_value=L, library_seeds="1000 + 10*k + i (k = parameter index), render seed + 7",
                       test_seeds="5000 + 10*k + i", lattice=dict(n=48, x=0.45, sweeps=300), n_sites=46 * 46, descriptors=DESCS,
                       files={"descriptors_A.npz": "scenario A (NN), params = (w0, w1) rows", "descriptors_B.npz": "scenario B (NN + NNN)"},
                       arrays=dict(params="parameter grid (w0, w1), row order of every lib_* array", merge_groups="512 ints: learned group of each 3x3 pattern code (bit k = site SQ3[k]); 0 = never seen",
                                   pix_scaler_mean="StandardScaler mean of the 24x24 px windows (notebook k-means baseline)", pix_scaler_scale="its scale",
                                   pix_kmeans_centers="12 k-means centres on scaled pixel windows", site_kmeans_centers="32 k-means centres on 5x5 site neighbourhoods",
                                   lib_NAME="library mean descriptor per parameter value (nearest-library identification)"),
                       distance="statistical distance arccos(sum sqrt(p q)) for histograms; ours_corr: Euclidean scaled by the std of its lib rows"),
                  open(f"{a.save_model}/meta.json", "w"), indent=1)
