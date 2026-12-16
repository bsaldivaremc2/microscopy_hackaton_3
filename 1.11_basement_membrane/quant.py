"""Morphometry of a basal-lamina mask: centreline, local thickness, continuity, interruptions, irregularities.
All lengths in nm (pixel size given). Works the same on predicted and annotated masks, so the two can be compared."""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, remove_small_objects, remove_small_holes

K8 = np.ones((3, 3), int)


def clean(m, nm, min_len_nm=300):
    m = remove_small_holes(m.astype(bool), int((60 / nm) ** 2)); m = ndi.binary_opening(m, iterations=1)
    return remove_small_objects(m, int(min_len_nm / nm * max(2, 40 / nm)))


def length_px(S):
    o = (S[:, 1:] & S[:, :-1]).sum() + (S[1:] & S[:-1]).sum(); d = (S[1:, 1:] & S[:-1, :-1]).sum() + (S[1:, :-1] & S[:-1, 1:]).sum()
    return o + np.sqrt(2) * d


def endpoints(S):
    nb = ndi.convolve(S.astype(int), K8, mode="constant") - S
    return np.argwhere(S & (nb == 1))


def end_dir(S, p, k=8):
    """Unit vector pointing out of a skeleton endpoint (from the point k px back along the branch to the tip)."""
    lab = np.zeros_like(S, bool); fr = [tuple(p)]; seen = {tuple(p)}; path = [tuple(p)]
    while fr and len(path) < k:
        y, x = fr.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (y + dy, x + dx)
                if q not in seen and 0 <= q[0] < S.shape[0] and 0 <= q[1] < S.shape[1] and S[q]: seen.add(q); fr.append(q); path.append(q)
    v = np.array(p, float) - np.array(path[-1], float); n = np.linalg.norm(v); return v / n if n else v


def analyse(mask, nm, gap_max_nm=400, prune_nm=150):
    m = clean(mask, nm); S = skeletonize(m)
    lab, n = ndi.label(S, K8)                                   # drop tiny skeleton pieces (spurs from blobs)
    if n:
        sizes = ndi.sum(S, lab, range(1, n + 1)); S = np.isin(lab, 1 + np.flatnonzero(sizes * nm >= prune_nm))
    edt = ndi.distance_transform_edt(m); th = (2 * edt[S] - 1) * nm   # local thickness at centreline points
    lab, nseg = ndi.label(S, K8); L = length_px(S) * nm
    ep = endpoints(S); el = lab[tuple(ep.T)] if len(ep) else np.array([])
    gaps = []                                                    # interruptions: endpoint pairs of different segments, close and facing each other
    for a in range(len(ep)):
        for b in range(a + 1, len(ep)):
            if el[a] == el[b]: continue
            d = np.linalg.norm(ep[a] - ep[b]) * nm
            if d > gap_max_nm: continue
            u = (ep[b] - ep[a]) / (np.linalg.norm(ep[b] - ep[a]) + 1e-9)
            if end_dir(S, ep[a]) @ u > .5 and end_dir(S, ep[b]) @ -u > .5: gaps.append((tuple(ep[a]), tuple(ep[b]), d))
    used, G = set(), []
    for g in sorted(gaps, key=lambda g: g[2]):                   # each endpoint used once
        if g[0] not in used and g[1] not in used: used |= {g[0], g[1]}; G.append(g)
    med = float(np.median(th)) if len(th) else np.nan; mad = float(np.median(np.abs(th - med)) * 1.4826) if len(th) else np.nan
    thick = th > med + 3 * mad; thin = th < max(nm, med - 3 * mad)
    # tortuosity per segment: path length / end-to-end distance (segments with 2 endpoints)
    tort = []
    for s in range(1, nseg + 1):
        e = ep[el == s] if len(ep) else []
        if len(e) == 2: tort.append(length_px(lab == s) * nm / (np.linalg.norm(e[0] - e[1]) * nm + 1e-9))
    return dict(length_um=L / 1e3, segments=int(nseg), thickness_med_nm=med, thickness_iqr_nm=float(np.subtract(*np.percentile(th, [75, 25]))) if len(th) else np.nan,
                thickness_cv=float(th.std() / th.mean()) if len(th) else np.nan, n_interruptions=len(G), gap_total_nm=float(sum(g[2] for g in G)),
                continuity=float(L / (L + sum(g[2] for g in G))) if L else np.nan, frac_thickened=float(thick.mean()) if len(th) else np.nan,
                frac_thinned=float(thin.mean()) if len(th) else np.nan, tortuosity_med=float(np.median(tort)) if tort else np.nan,
                _skel=S, _thick=th, _gaps=G, _mask=m)
