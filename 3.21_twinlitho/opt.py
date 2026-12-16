"""Physics inverse design on GPU: optimise the dose map directly for the developed pattern.
dose = cap * sigmoid(theta); exposure = gain * shift(blur(dose)); soft development sigmoid(k (E - 1)) with k annealed
from 8 to 60; loss = class-balanced BCE between soft development and the target (+ tiny dose cost).
Robust variant: the loss is averaged over a fixed ensemble of perturbed processes (gain, core width, drift) drawn
around the NOMINAL process only (a prior on process uncertainty, never the scoring process)."""
import numpy as np, torch, torch.nn.functional as F
import tl_core as T

dev = "cuda"


def kern(sigma_px):
    k = T.gaussian(sigma_px); return torch.tensor(k, dtype=torch.float32, device=dev)


class Fwd:
    """Torch twin of TwinLitho.forward for a batch of processes (same pitch/halo/fraction, varying core/gain/drift)."""
    def __init__(self, procs):
        self.procs = procs; self.halo = kern(procs[0].halo / procs[0].pitch); self.cores = [kern(p.core / p.pitch) for p in procs]

    @staticmethod
    def sep(a, k):                                   # a: (B,1,H,W) zero padded separable conv
        r = (len(k) - 1) // 2
        a = F.conv2d(F.pad(a, (r, r, 0, 0)), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(a, (0, 0, r, r)), k.view(1, 1, -1, 1))

    def __call__(self, dose):                       # dose (1,1,H,W) -> exposures (P,1,H,W)
        f = self.procs[0].fraction; halo = self.sep(dose, self.halo); out = []
        for p, kc in zip(self.procs, self.cores):
            e = (1 - f) * self.sep(dose, kc) + f * halo
            e = torch.roll(e, (p.dy, p.dx), (2, 3))
            if p.dy > 0: e[..., :p.dy, :] = 0
            if p.dy < 0: e[..., p.dy:, :] = 0
            if p.dx > 0: e[..., :, :p.dx] = 0
            if p.dx < 0: e[..., :, p.dx:] = 0
            out.append(p.gain * e)
        return torch.cat(out, 0)


def ensemble(nominal, n=8, seed=0):
    from dataclasses import replace
    rng = np.random.default_rng(seed); ps = [nominal]
    for _ in range(n - 1):
        ps.append(replace(nominal, gain=float(nominal.gain * rng.uniform(0.85, 1.15)), core=float(nominal.core * rng.uniform(0.9, 1.3)),
                          dx=int(nominal.dx + rng.integers(-2, 3)), dy=int(nominal.dy + rng.integers(-2, 3))))
    return ps


def optimise(target, procs, steps=300, init=None, lr=0.15, penalty=1e-3):
    cap = procs[0].cap; fwd = Fwd(procs)
    t = torch.tensor(target, dtype=torch.float32, device=dev)[None, None]
    if init is None: theta = torch.where(t > 0, torch.tensor(0.0, device=dev), torch.tensor(-4.0, device=dev)).clone()
    else: theta = torch.logit(torch.tensor(np.clip(init / cap, 1e-3, 1 - 1e-3), dtype=torch.float32, device=dev))[None, None].clone()
    theta.requires_grad_(True); opt = torch.optim.Adam([theta], lr=lr)
    pos = t.mean().clamp(1e-3, 1); w = torch.where(t > 0, 0.5 / pos, 0.5 / (1 - pos))
    for s in range(steps):
        k = 8 + 52 * s / max(steps - 1, 1)
        dose = cap * torch.sigmoid(theta); E = fwd(dose)
        loss = (w * F.binary_cross_entropy_with_logits(k * (E - 1), t.expand_as(E), reduction="none")).mean() + penalty * dose.mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return (cap * torch.sigmoid(theta)).detach()[0, 0].cpu().numpy().astype(float)
