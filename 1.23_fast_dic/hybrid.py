"""Hybrid fast DIC: learned refiner (DIS init + U-Net residual) -> two GPU IC-GN passes
(subsets 31 and 21) initialised from it -> per-pixel evidence fusion: for each candidate field,
local ZNCC (15 px) between the reference and the current image warped back; softmax (tau 0.002),
smoothed 4 px. Confidence = fused local ZNCC mapped to 0..1, times forward-backward consistency
is left to pipeline.py.
"""
import time
import numpy as np
import cv2
import torch
from refine import DisRefine
from methods import dis_flow
from gpu_icgn import fast_dic
from pipeline import local_zncc, backwarp


class Hybrid:
    def __init__(self, weights, step=4, tau=0.002, win=15, use_refiner=True):
        self.R = DisRefine(weights); self.step, self.tau, self.win, self.use_refiner = step, tau, win, use_refiner
        self.timing = {}

    def __call__(self, I0, I1):
        t = time.time()
        xu, xv = dis_flow(I0, I1)
        ru, rv = self.R(I0, I1) if self.use_refiner else (xu, xv); t1 = time.time()
        # IC-GN initialised from DIS (classical, robust to appearance changes the refiner never saw)
        du, dv, _ = fast_dic(I0, I1, (xu, xv), step=self.step, subset=31)
        su, sv, _ = fast_dic(I0, I1, (xu, xv), step=self.step, subset=21); torch.cuda.synchronize(); t2 = time.time()
        a = cv2.GaussianBlur(I0.astype(np.float32), (0, 0), 1.0)
        cands = ((du, dv), (su, sv), (xu, xv)) + (((ru, rv),) if self.use_refiner else ())
        Z = np.stack([local_zncc(a, cv2.GaussianBlur(backwarp(I1, u, v), (0, 0), 1.0), self.win) for u, v in cands])
        L = Z / self.tau; P = np.exp(L - L.max(0)); P /= P.sum(0)
        P = np.stack([cv2.GaussianBlur(p, (0, 0), 4) for p in P]); P /= P.sum(0)
        u = sum(p * c[0] for p, c in zip(P, cands)); v = sum(p * c[1] for p, c in zip(P, cands))
        self.weights_mean = [float(p.mean()) for p in P]
        self.timing = dict(refiner_s=t1 - t, icgn_s=t2 - t1, fusion_s=time.time() - t2)
        return u.astype(np.float32), v.astype(np.float32)
