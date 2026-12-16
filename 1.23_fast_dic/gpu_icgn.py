"""GPU IC-GN subset refinement (affine shape function, ZNSSD, bicubic), batched over all grid points
in torch, initialised from a dense fast flow (DIS or the learned refiner) instead of a per-subset
integer search.  Points that diverge or end with low ZNCC fall back to the initial flow and get low
confidence.

    u, v, conf = fast_dic(I0, I1, init=(u0, v0), step=4, subset=31)
"""
import numpy as np
import cv2
import torch
import torch.nn.functional as F


@torch.no_grad()
def icgn_points(I0, I1, px, py, u0, v0, subset=31, iters=15, prefilter=1.0, chunk=8192, dev="cuda"):
    if prefilter:
        I0 = cv2.GaussianBlur(I0.astype(np.float32), (0, 0), prefilter); I1 = cv2.GaussianBlur(I1.astype(np.float32), (0, 0), prefilter)
    H, W = I0.shape; r = subset // 2
    gx = cv2.Sobel(I0, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(I0, cv2.CV_32F, 0, 1, ksize=3) / 8
    T0, TX, TY = (torch.from_numpy(x).to(dev) for x in (I0, gx, gy))
    T1 = torch.from_numpy(np.ascontiguousarray(I1)).to(dev)[None, None]
    oy, ox = torch.meshgrid(torch.arange(-r, r + 1, device=dev, dtype=torch.float32), torch.arange(-r, r + 1, device=dev, dtype=torch.float32), indexing="ij")
    ox, oy = ox.reshape(-1), oy.reshape(-1)
    U = np.zeros(len(px), np.float32); V = np.zeros(len(px), np.float32); Z = np.zeros(len(px), np.float32)
    for s in range(0, len(px), chunk):
        X = torch.from_numpy(px[s:s + chunk]).to(dev).float(); Y = torch.from_numpy(py[s:s + chunk]).to(dev).float()
        n = len(X)
        xi = (X[:, None] + ox).long(); yi = (Y[:, None] + oy).long()
        f = T0[yi, xi]; fx = TX[yi, xi]; fy = TY[yi, xi]
        fm = f.mean(1, keepdim=True); fc = f - fm; df = fc.norm(dim=1, keepdim=True) + 1e-6
        J = torch.stack([fx, fx * ox, fx * oy, fy, fy * ox, fy * oy], -1)
        Hs = J.transpose(1, 2) @ J + 1e-3 * torch.eye(6, device=dev)
        Hinv = torch.linalg.inv(Hs)
        Wm = torch.eye(3, device=dev).repeat(n, 1, 1)
        Wm[:, 0, 2] = torch.from_numpy(u0[s:s + chunk]).to(dev); Wm[:, 1, 2] = torch.from_numpy(v0[s:s + chunk]).to(dev)
        for _ in range(iters):
            xs = Wm[:, 0, 0:1] * ox + Wm[:, 0, 1:2] * oy + Wm[:, 0, 2:3] + X[:, None]
            ys = Wm[:, 1, 0:1] * ox + Wm[:, 1, 1:2] * oy + Wm[:, 1, 2:3] + Y[:, None]
            grid = torch.stack([xs / (W - 1) * 2 - 1, ys / (H - 1) * 2 - 1], -1)[None]
            g = F.grid_sample(T1, grid, mode="bicubic", padding_mode="border", align_corners=True)[0, 0]
            gm = g.mean(1, keepdim=True); gc = g - gm; dg = gc.norm(dim=1, keepdim=True) + 1e-6
            e = fc - (df / dg) * gc
            dp = -(Hinv @ (J.transpose(1, 2) @ e[..., None]))[..., 0]
            dW = torch.eye(3, device=dev).repeat(n, 1, 1)
            dW[:, 0, 0] += dp[:, 1]; dW[:, 0, 1] = dp[:, 2]; dW[:, 0, 2] = dp[:, 0]
            dW[:, 1, 0] = dp[:, 4]; dW[:, 1, 1] += dp[:, 5]; dW[:, 1, 2] = dp[:, 3]
            Wm = Wm @ torch.linalg.inv(dW)
            if dp[:, [0, 3]].abs().max() < 1e-3:
                break
        zn = 1 - 0.5 * (e ** 2).sum(1) / (df[:, 0] ** 2)
        U[s:s + n] = Wm[:, 0, 2].cpu().numpy(); V[s:s + n] = Wm[:, 1, 2].cpu().numpy(); Z[s:s + n] = zn.cpu().numpy()
    return U, V, Z


def fast_dic(I0, I1, init, step=4, subset=31, iters=15, zmin=0.8, max_dev=2.0):
    """init: dense (u0, v0). Returns dense u, v (bilinear from the grid) and a dense ZNCC-based
    confidence; diverged / low-ZNCC points keep the initial flow."""
    H, W = I0.shape; r = subset // 2; m = r + 4
    gy, gx = np.mgrid[m:H - m:step, m:W - m:step]
    px, py = gx.ravel().astype(np.float32), gy.ravel().astype(np.float32)
    u0 = init[0][gy, gx].ravel().astype(np.float32); v0 = init[1][gy, gx].ravel().astype(np.float32)
    U, V, Z = icgn_points(I0, I1, px, py, u0, v0, subset, iters)
    bad = (~np.isfinite(U)) | (~np.isfinite(V)) | (Z < zmin) | (np.hypot(U - u0, V - v0) > max_dev)
    U[bad] = u0[bad]; V[bad] = v0[bad]; Z[~np.isfinite(Z)] = 0
    from methods import grid_to_dense
    shp = gy.shape
    u = grid_to_dense(U.reshape(shp), gy, gx, (H, W)); v = grid_to_dense(V.reshape(shp), gy, gx, (H, W))
    # outside the grid's extent keep the initial flow
    inside = np.zeros((H, W), bool); inside[gy[0, 0]:gy[-1, 0] + 1, gx[0, 0]:gx[0, -1] + 1] = True
    u = np.where(inside, u, init[0]); v = np.where(inside, v, init[1])
    z = grid_to_dense(np.where(bad, 0, Z).reshape(shp), gy, gx, (H, W))
    return u.astype(np.float32), v.astype(np.float32), np.clip((z - 0.8) / 0.2, 0, 1)
