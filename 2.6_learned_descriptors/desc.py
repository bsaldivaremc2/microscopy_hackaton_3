"""Descriptors of an STM image (all computed from the image; the true lattice is used only for the oracle reference).
physics_img  12-bin symmetry-reduced NN codebook (notebook), atoms classified Se/Te by 2-means on site intensities
physics_true same codebook on the true lattice (oracle, not available in practice)
kmeans_pix   notebook baseline: k-means on standardised 3x3-atom pixel windows (24x24 px), 12 clusters
ours_codebook  lattice from the image's own periodicity (FFT); site intensity = matched-filter value; 5x5-site neighbourhood
               vectors -> k-means codebook (32 words); no symmetry, no neighbour shell, no atom classification imposed
ours_corr    2-point correlation of site intensities for every offset in the 5x5 window (24 offsets, no symmetry imposed)"""
import itertools, numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- physics codebook (as in the notebook) ---
def _t4(v):
    v = tuple(v); rots = [v[i:] + v[:i] for i in range(4)]; refl = (v[0], v[3], v[2], v[1]); return rots + [refl[i:] + refl[:i] for i in range(4)]
CODES = sorted({(c, min(_t4(nb))) for c in (0, 1) for nb in itertools.product((0, 1), repeat=4)}); IDX = {c: i for i, c in enumerate(CODES)}


def physics_hist(s):
    n = s.shape[0]; h = np.zeros(len(CODES))
    N, E, S, W = np.roll(s, 1, 0), np.roll(s, -1, 1), np.roll(s, -1, 0), np.roll(s, 1, 1)
    for r in range(1, n - 1):
        for c in range(1, n - 1): h[IDX[(int(s[r, c]), min(_t4((int(N[r, c]), int(E[r, c]), int(S[r, c]), int(W[r, c])))))]] += 1
    return h / h.sum()


# --- lattice from the image (no prior on pitch or phase) ---
def lattice_sites(img):
    """Pitch from the strongest non-zero FFT peak of the row/column mean profiles, phase from the folded profile;
    site value = mean of the central 3x3 px of each cell (a matched filter for a centred atom)."""
    out = []
    for prof in (img.mean(0), img.mean(1)):
        f = np.abs(np.fft.rfft(prof - prof.mean())); k = np.argmax(f[2:]) + 2; pitch = len(prof) / k; out.append(pitch)
    p = int(round(np.mean(out))); H = img.shape[0] // p * p; im = img[:H, :H]
    fold = im.reshape(H // p, p, H // p, p).mean((0, 2)); oy, ox = np.unravel_index(np.argmax(fold), fold.shape)
    cells = np.roll(np.roll(img, -(oy - p // 2), 0), -(ox - p // 2), 1)[:H, :H].reshape(H // p, p, H // p, p)
    v = cells[:, p // 2 - 1:p // 2 + 2, :, p // 2 - 1:p // 2 + 2].mean((1, 3))
    v = v - _smooth(v); return (v - v.mean()) / (v.std() + 1e-9), p


def _smooth(v, k=7):   # remove the slow background on the site grid
    from scipy.ndimage import uniform_filter
    return uniform_filter(v, k, mode="wrap")


def classify_sites(v):
    km = KMeans(2, n_init=4, random_state=0).fit(v.reshape(-1, 1)); lab = km.labels_.reshape(v.shape)
    return (lab == np.argmax(km.cluster_centers_.ravel())).astype(np.int8)


def neigh(v, R=2):
    n = v.shape[0]; return np.array([v[r - R:r + R + 1, c - R:c + R + 1].ravel() for r in range(R, n - R) for c in range(R, n - R)])


def corr_all(v, R=2):
    """All 24 non-zero offsets of the 5x5 window (offsets d and -d give the same value; kept as half-plane: 12 distinct)."""
    offs = [(dy, dx) for dy in range(0, R + 1) for dx in range(-R, R + 1) if dy > 0 or dx > 0]
    return np.array([(v * np.roll(np.roll(v, -dy, 0), -dx, 1)).mean() for dy, dx in offs])


def pix_windows(img, pitch=8):
    n = img.shape[0] // pitch; w = 3 * pitch
    X = np.array([img[r * pitch:r * pitch + w, c * pitch:c * pitch + w].ravel() for r in range(n - 2) for c in range(n - 2)])
    X = X - X.mean(1, keepdims=True); return X / (X.std(1, keepdims=True) + 1e-9)


CROSS = [(0, 0), (-1, 0), (0, 1), (1, 0), (0, -1)]                      # centre + 4 NN, no symmetry reduction: 32 bins
SQ3 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]              # full 3x3 window, no symmetry reduction: 512 bins


def pattern_hist(s, offs):
    """Histogram of raw binary site patterns (as integers) over interior sites; no symmetry imposed."""
    code = np.zeros(s.shape, np.int64)
    for k, (dy, dx) in enumerate(offs): code |= np.roll(np.roll(s, -dy, 0), -dx, 1).astype(np.int64) << k
    h = np.bincount(code[1:-1, 1:-1].ravel(), minlength=2 ** len(offs)).astype(float); return h / h.sum()


def learn_merge(lib_hists, n_sites, z=None):
    import os; z = z or float(os.environ.get("MERGE_Z", 1.2))
    """Discover equivalent patterns from data: bins whose frequencies agree within counting noise in every library
    simulation are merged (symmetry-related patterns have identical expected frequencies). Agglomerative clustering,
    average linkage, on the RMS over simulations of |f_i - f_j| / sqrt((f_i + f_j) / N)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    F = np.asarray(lib_hists); used = np.flatnonzero(F.sum(0) > 0); G = F[:, used]
    Dm = np.abs(G[:, :, None] - G[:, None, :]) / np.sqrt((G[:, :, None] + G[:, None, :]) / n_sites + 1e-12)
    Dm = np.sqrt((Dm ** 2).mean(0)); iu = np.triu_indices(len(used), 1)   # RMS z over simulations: ~1 if equivalent
    lab = fcluster(linkage(Dm[iu], "average"), z, "distance"); groups = np.zeros(F.shape[1], int); groups[used] = lab
    return groups   # 0 = never observed


def apply_merge(h, groups):
    return np.bincount(groups, weights=h, minlength=groups.max() + 1)[1:]


class _Scaler:      # loaded StandardScaler: (x - mean) / scale
    def __init__(self, mean, scale): self.mean_, self.scale_ = mean, scale
    def transform(self, X): return (X - self.mean_) / self.scale_


class _Nearest:     # loaded KMeans: nearest centre (squared Euclidean)
    def __init__(self, centers): self.cluster_centers_, self.n_clusters = centers, len(centers)
    def predict(self, X): return ((X ** 2).sum(1)[:, None] - 2 * X @ self.cluster_centers_.T + (self.cluster_centers_ ** 2).sum(1)).argmin(1)


class Codebooks:
    """Fitted once on a reference set of images (unlabelled), like the notebook fits its k-means on the target image."""
    def __init__(self, imgs, k_pix=12, k_site=32, seed=0):
        Xp = np.concatenate([pix_windows(im)[::3] for im in imgs]); self.sp = StandardScaler().fit(Xp); self.kp = KMeans(k_pix, n_init=3, random_state=seed).fit(self.sp.transform(Xp))
        Xs = np.concatenate([neigh(lattice_sites(im)[0]) for im in imgs]); self.ks = KMeans(k_site, n_init=3, random_state=seed).fit(Xs)

    def state(self):
        return dict(pix_scaler_mean=self.sp.mean_, pix_scaler_scale=self.sp.scale_, pix_kmeans_centers=self.kp.cluster_centers_, site_kmeans_centers=self.ks.cluster_centers_)

    @classmethod
    def from_state(cls, z):
        cb = cls.__new__(cls); cb.sp = _Scaler(z["pix_scaler_mean"], z["pix_scaler_scale"])
        cb.kp, cb.ks = _Nearest(z["pix_kmeans_centers"]), _Nearest(z["site_kmeans_centers"]); return cb

    def all(self, img, s_true=None):
        v, p = lattice_sites(img); sites = classify_sites(v); hp = np.bincount(self.kp.predict(self.sp.transform(pix_windows(img))), minlength=self.kp.n_clusters)
        hs = np.bincount(self.ks.predict(neigh(v)), minlength=self.ks.n_clusters)
        d = dict(ours_cross=pattern_hist(sites, CROSS), ours_3x3=pattern_hist(sites, SQ3), physics_img=physics_hist(sites), kmeans_pix=hp / hp.sum(), ours_codebook=hs / hs.sum(), ours_corr=corr_all(v), pitch=p)
        if s_true is not None: d["physics_true"] = physics_hist(s_true)
        return d
