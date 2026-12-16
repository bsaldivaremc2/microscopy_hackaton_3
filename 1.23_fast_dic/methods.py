"""Displacement-field estimators.

* classical_dic: conventional subset DIC: integer ZNCC search (cv2.matchTemplate per subset), then
  IC-GN sub-pixel refinement with an affine shape function and ZNSSD criterion, bicubic
  interpolation. Vectorised over all subsets (numpy), so it is a *fast* reference implementation.
* dis_flow: OpenCV DIS optical flow (classical dense, very fast baseline).
* RaftFlow: torchvision RAFT (pretrained on FlyingChairs/Things/Sintel/KITTI/HD1K), optionally
  fine-tuned on synthetic speckle pairs; tiled for large images.
* strain(u, v): small-strain tensor from Gaussian-smoothed displacement gradients.
"""
import os
import numpy as np
import cv2
import torch
import torch.nn.functional as F

os.environ.setdefault("TORCH_HOME", "work/weights/torch")


# ----------------------------------------------------------------------------- classical DIC
def classical_dic(I0, I1, step=8, subset=31, search=12, iters=20, init=None, prefilter=1.0):
    """Returns u, v on the grid (gy, gx) and the grid coordinates. init: optional dense (u0, v0)
    initial guess (e.g. previous result); else integer ZNCC search within +-search px."""
    I0 = I0.astype(np.float32); I1 = I1.astype(np.float32)
    if prefilter:   # band-limit: Sobel gradients and bicubic interpolation are inconsistent on pixel-scale texture
        I0 = cv2.GaussianBlur(I0, (0, 0), prefilter); I1 = cv2.GaussianBlur(I1, (0, 0), prefilter)
    H, W = I0.shape; r = subset // 2
    m = r + search + 2
    gy, gx = np.mgrid[m:H - m:step, m:W - m:step]
    py, px = gy.ravel().astype(np.float32), gx.ravel().astype(np.float32)
    N = len(px)
    # --- integer initial guess
    u0 = np.zeros(N, np.float32); v0 = np.zeros(N, np.float32)
    for i in range(N):
        y, x = int(py[i]), int(px[i])
        if init is not None:
            du, dv = int(round(init[0][y, x])), int(round(init[1][y, x]))
            s = 3
        else:
            du = dv = 0; s = search
        tpl = I0[y - r:y + r + 1, x - r:x + r + 1]
        y0, x0 = y - r - s + dv, x - r - s + du
        if y0 < 0 or x0 < 0 or y0 + subset + 2 * s > H or x0 + subset + 2 * s > W:
            continue
        win = I1[y0:y0 + subset + 2 * s, x0:x0 + subset + 2 * s]
        cc = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        iy, ix = np.unravel_index(cc.argmax(), cc.shape)
        u0[i], v0[i] = du + ix - s, dv + iy - s
    # --- IC-GN, affine warp p = (u, ux, uy, v, vx, vy)
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    ox, oy = ox.ravel(), oy.ravel()
    gxI = cv2.Sobel(I0, cv2.CV_32F, 1, 0, ksize=3) / 8; gyI = cv2.Sobel(I0, cv2.CV_32F, 0, 1, ksize=3) / 8
    X = px[:, None] + ox[None]; Y = py[:, None] + oy[None]
    f = I0[Y.astype(int), X.astype(int)]
    fx = gxI[Y.astype(int), X.astype(int)]; fy = gyI[Y.astype(int), X.astype(int)]
    fm = f.mean(1, keepdims=True); df = np.sqrt(((f - fm) ** 2).sum(1, keepdims=True)) + 1e-6
    J = np.stack([fx, fx * ox, fx * oy, fy, fy * ox, fy * oy], -1)        # (N, S, 6)
    Hs = np.einsum("nsi,nsj->nij", J, J) + 1e-6 * np.eye(6)
    Hinv = np.linalg.inv(Hs)
    Wm = np.tile(np.eye(3, dtype=np.float32), (N, 1, 1))
    Wm[:, 0, 2] = u0; Wm[:, 1, 2] = v0
    e = np.zeros((N, len(ox)), np.float32)
    for _ in range(iters):
        xs = Wm[:, 0, 0:1] * ox + Wm[:, 0, 1:2] * oy + Wm[:, 0, 2:3] + px[:, None]
        ys = Wm[:, 1, 0:1] * ox + Wm[:, 1, 1:2] * oy + Wm[:, 1, 2:3] + py[:, None]
        g = cv2.remap(I1, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        gm = g.mean(1, keepdims=True); dg = np.sqrt(((g - gm) ** 2).sum(1, keepdims=True)) + 1e-6
        e = (f - fm) - (df / dg) * (g - gm)
        dp = -np.einsum("nij,nj->ni", Hinv, np.einsum("nsi,ns->ni", J, e))
        dW = np.tile(np.eye(3, dtype=np.float32), (N, 1, 1))
        dW[:, 0, 0] += dp[:, 1]; dW[:, 0, 1] = dp[:, 2]; dW[:, 0, 2] = dp[:, 0]
        dW[:, 1, 0] = dp[:, 4]; dW[:, 1, 1] += dp[:, 5]; dW[:, 1, 2] = dp[:, 3]
        # Wm stores the warp of the local offset: [[1+ux, uy, u], [vx, 1+vy, v]]
        Wfull = Wm.copy()
        Wm = Wfull @ np.linalg.inv(dW).astype(np.float32)
        if np.abs(dp[:, [0, 3]]).max() < 1e-3:
            break
    zncc = 1 - 0.5 * (e ** 2).sum(1) / (df[:, 0] ** 2)
    shape = gy.shape
    return Wm[:, 0, 2].reshape(shape), Wm[:, 1, 2].reshape(shape), gy, gx, zncc.reshape(shape)


def grid_to_dense(ug, gy, gx, shape):
    """Bilinear interpolation of a grid field to every pixel inside the grid's extent."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sy = ((yy - gy[0, 0]) / (gy[1, 0] - gy[0, 0])).astype(np.float32); sx = ((xx - gx[0, 0]) / (gx[0, 1] - gx[0, 0])).astype(np.float32)
    return cv2.remap(ug.astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ----------------------------------------------------------------------------- DIS
def dis_flow(I0, I1, preset=cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST * 0 + 2):
    d = cv2.DISOpticalFlow_create(preset)
    d.setFinestScale(0)
    fl = d.calc(np.clip(I0, 0, 255).astype(np.uint8), np.clip(I1, 0, 255).astype(np.uint8), None)
    return fl[..., 0], fl[..., 1]


# ----------------------------------------------------------------------------- RAFT
class RaftFlow:
    def __init__(self, weights_path=None, large=True, iters=12, device="cuda"):
        from torchvision.models.optical_flow import raft_large, raft_small, Raft_Large_Weights, Raft_Small_Weights
        self.net = (raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2) if large else
                    raft_small(weights=Raft_Small_Weights.C_T_V2)).to(device).eval()
        if weights_path:
            self.net.load_state_dict(torch.load(weights_path, map_location=device))
        self.iters, self.device = iters, device

    @staticmethod
    def prep(I):
        """(B,H,W) float 0..255 -> (B,3,H,W) in [-1,1], per-image contrast normalised."""
        I = torch.as_tensor(I, dtype=torch.float32)
        if I.ndim == 2:
            I = I[None]
        m = I.mean((-2, -1), keepdim=True); s = I.std((-2, -1), keepdim=True) + 1e-6
        I = ((I - m) / s / 3).clamp(-1, 1)
        return I[:, None].expand(-1, 3, -1, -1)

    @torch.no_grad()
    def __call__(self, I0, I1, tile=512, overlap=96):
        H, W = I0.shape
        if H <= tile and W <= tile:
            return self._run(I0, I1)
        U = np.zeros((H, W), np.float32); V = np.zeros((H, W), np.float32); Wt = np.zeros((H, W), np.float32)
        st = tile - overlap
        ys = list(range(0, max(H - tile, 0) + 1, st)); xs = list(range(0, max(W - tile, 0) + 1, st))
        if ys[-1] + tile < H: ys.append(H - tile)
        if xs[-1] + tile < W: xs.append(W - tile)
        w1 = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
        w1 = np.minimum(w1, overlap / 2) / (overlap / 2); w2 = np.outer(w1, w1) + 1e-3
        for y in ys:
            for x in xs:
                u, v = self._run(I0[y:y + tile, x:x + tile], I1[y:y + tile, x:x + tile])
                U[y:y + tile, x:x + tile] += u * w2; V[y:y + tile, x:x + tile] += v * w2; Wt[y:y + tile, x:x + tile] += w2
        return U / Wt, V / Wt

    def _run(self, I0, I1):
        a = self.prep(I0).to(self.device); b = self.prep(I1).to(self.device)
        H, W = a.shape[-2:]
        ph, pw = (-H) % 8, (-W) % 8
        if ph or pw:
            a = F.pad(a, (0, pw, 0, ph), mode="replicate"); b = F.pad(b, (0, pw, 0, ph), mode="replicate")
        fl = self.net(a, b, num_flow_updates=self.iters)[-1][0, :, :H, :W].float().cpu().numpy()
        return fl[0], fl[1]


# ----------------------------------------------------------------------------- strain
def strain(u, v, sigma=4.0):
    """Small-strain components from Gaussian-derivative gradients (sigma in px of the field)."""
    us = cv2.GaussianBlur(u.astype(np.float32), (0, 0), sigma); vs = cv2.GaussianBlur(v.astype(np.float32), (0, 0), sigma)
    ux = np.gradient(us, axis=1); uy = np.gradient(us, axis=0); vx = np.gradient(vs, axis=1); vy = np.gradient(vs, axis=0)
    return ux, vy, 0.5 * (uy + vx)
