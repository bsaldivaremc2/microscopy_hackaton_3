"""Synthetic DIC pairs with exact ground truth, made from crops of the real reference images.

Displacement field (u, v) in pixels, defined on the *reference* grid: a point x of the reference
image is found at x + d(x) in the deformed image.  The deformed image is rendered by inverse
warping (deformed(y) = ref(y - d(x(y))), solved with a few fixed-point iterations), bicubic.

Field = translation (up to +-max_shift px) + homogeneous affine strain (up to +-max_strain)
      + rotation + smooth random field (Gaussian-filtered noise) + optional crack (displacement jump
      along a random line) + optional localized band (shear band).
Photometric: gain/offset, gamma, Gaussian noise, slight blur, optional row jitter (SEM scan).
"""
import os
import numpy as np
import cv2
import tifffile

RAW = "work/data/1.23_dic/raw/AI_DIC"
REFS = {"tif": "Referenz oben.tif", "bmp": "Referenz 2500 oben.bmp"}
PAIRS = {"tif": ("Referenz oben.tif", "Test 1634N oben.tif"), "bmp": ("Referenz 2500 oben.bmp", "Test 78k oben2500.bmp")}
INFO_BAR = {"tif": 2304 - 2072, "bmp": 0}       # SEM data bar at the bottom of the tif images (rows cropped)


def read(name):
    p = os.path.join(RAW, name)
    im = tifffile.imread(p) if p.endswith(".tif") else cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im.astype(np.float32)


def load_ref(key):
    im = read(REFS[key])
    return im[: im.shape[0] - INFO_BAR[key]] if INFO_BAR[key] else im


def load_pair(key):
    a, b = (read(n) for n in PAIRS[key])
    if INFO_BAR[key]:
        a, b = a[: a.shape[0] - INFO_BAR[key]], b[: b.shape[0] - INFO_BAR[key]]
    return a, b


def random_field(rng, H, W, max_shift=8.0, max_strain=0.03, p_crack=0.25, p_band=0.2, smooth_amp=1.5, small_scale=0.3):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xc, yc = xx - W / 2, yy - H / 2
    # affine: displacement gradient
    exx, eyy, exy = rng.uniform(-max_strain, max_strain, 3)
    rot = rng.uniform(-0.01, 0.01)
    G = np.array([[exx, exy - rot], [exy + rot, eyy]], np.float32)
    t = rng.uniform(-max_shift, max_shift, 2)
    u = t[0] + G[0, 0] * xc + G[0, 1] * yc
    v = t[1] + G[1, 0] * xc + G[1, 1] * yc
    # smooth random field
    for amp_scale, sig in ((1.0, rng.uniform(20, 60)), (small_scale, rng.uniform(10, 25))):
        amp = smooth_amp * amp_scale * rng.random()
        for f in (u, v):
            n = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), sig)
            f += amp * n / (n.std() + 1e-9)
    # localized shear band
    if rng.random() < p_band:
        ang = rng.uniform(0, np.pi); nx, ny = np.cos(ang), np.sin(ang)
        s = nx * xc + ny * yc - rng.uniform(-0.3, 0.3) * min(H, W)
        w = rng.uniform(4, 20); jump = rng.uniform(-2, 2)
        prof = jump * 0.5 * (1 + np.tanh(s / w))
        u += prof * -ny; v += prof * nx
    crack = np.zeros((H, W), bool)
    if rng.random() < p_crack:                                  # opening crack: jump in displacement
        ang = rng.uniform(0, np.pi); nx, ny = np.cos(ang), np.sin(ang)
        s = nx * xc + ny * yc - rng.uniform(-0.3, 0.3) * min(H, W)
        open_ = rng.uniform(0.5, 4.0)
        side = (s > 0).astype(np.float32)
        u += open_ * nx * side; v += open_ * ny * side
        crack = np.abs(s) < 2
    return u.astype(np.float32), v.astype(np.float32), crack


def warp_forward(img, u, v, iters=4):
    """Render the deformed image: J(y) = I(X) with X + d(X) = y, X solved by fixed point."""
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X, Y = xx.copy(), yy.copy()
    for _ in range(iters):
        du = cv2.remap(u, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dv = cv2.remap(v, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        X, Y = xx - du, yy - dv
    return cv2.remap(img, X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def photometric(rng, img):
    img = img * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15)
    if rng.random() < 0.5:
        img = 255 * np.clip(img / 255, 0, 1) ** rng.uniform(0.85, 1.15)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    img = img + rng.normal(0, rng.uniform(0, 6), img.shape)
    return np.clip(img, 0, 255).astype(np.float32)


def appearance_change(rng, img):
    """Real loaded images show new surface features (slip lines/bands appear under plastic
    deformation) and local contrast changes. Draw random thin bright/dark line families and a
    smooth multiplicative contrast field."""
    H, W = img.shape
    out = img.copy()
    if rng.random() < 0.7:
        canvas = np.zeros((H, W), np.float32)
        for _ in range(rng.integers(1, 3)):                      # line families
            ang = rng.uniform(0, np.pi); dx, dy = np.cos(ang), np.sin(ang)
            for _ in range(rng.integers(5, 40)):
                cx, cy = rng.uniform(0, W), rng.uniform(0, H); L = rng.uniform(30, 2 * max(H, W))
                p1 = (int(cx - dx * L / 2), int(cy - dy * L / 2)); p2 = (int(cx + dx * L / 2), int(cy + dy * L / 2))
                cv2.line(canvas, p1, p2, float(rng.choice([-1, 1]) * rng.uniform(15, 60)), int(rng.integers(1, 3)))
        out = out + cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.5, 1.2))
    if rng.random() < 0.5:
        n = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), rng.uniform(20, 60))
        out = out * (1 + rng.uniform(0.05, 0.25) * n / (n.std() + 1e-9))
    return out.astype(np.float32)


def make_pair(rng, ref, size=384, appearance=0.0, **kw):
    """Random crop of a reference image -> (I0, I1, u, v, crack_mask). A margin is cropped
    away after warping so that no reflected border enters the deformed image."""
    m = 32
    H, W = ref.shape
    y0 = rng.integers(0, H - size - 2 * m); x0 = rng.integers(0, W - size - 2 * m)
    big = ref[y0:y0 + size + 2 * m, x0:x0 + size + 2 * m]
    if rng.random() < 0.5:                      # scale augmentation: speckle size varies
        s = rng.uniform(0.6, 1.5)
        big = cv2.resize(big, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        if big.shape[0] < size + 2 * m or big.shape[1] < size + 2 * m:
            big = cv2.resize(big, (size + 2 * m, size + 2 * m), interpolation=cv2.INTER_CUBIC)
        big = big[: size + 2 * m, : size + 2 * m]
    u, v, crack = random_field(rng, *big.shape, **kw)
    J = warp_forward(big, u, v)
    sl = (slice(m, m + size), slice(m, m + size))
    J1 = J[sl]
    if appearance and rng.random() < appearance:
        J1 = appearance_change(rng, J1)
    I0 = photometric(rng, big[sl]); I1 = photometric(rng, J1)
    return I0, I1, u[sl], v[sl], crack[sl]
