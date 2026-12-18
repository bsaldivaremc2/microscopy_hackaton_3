"""Push-pull hole filling (fixed, not learned), used by the `direct+pp` and `interp+det` pipelines."""
import os

ROOT = "work"
os.environ.setdefault("TORCH_HOME", f"{ROOT}/weights/torch")   # pretrained-weights cache under work/
os.environ.setdefault("HF_HOME", f"{ROOT}/weights/hf")

import torch
import torch.nn.functional as F


def push_pull_fill(x, obs, levels=8):
    """Fast hole filling on GPU. x, obs: (B,1,H,W); obs=1 where observed."""
    xs, os_ = [x * obs], [obs]
    for _ in range(levels):
        xs.append(F.avg_pool2d(xs[-1], 2, ceil_mode=True))
        os_.append(F.avg_pool2d(os_[-1], 2, ceil_mode=True))
    est = xs[-1] / os_[-1].clamp_min(1e-6)
    for lvl in range(levels - 1, -1, -1):
        up = F.interpolate(est, size=xs[lvl].shape[-2:], mode="bilinear", align_corners=False)
        w = os_[lvl].clamp(0, 1)
        own = xs[lvl] / os_[lvl].clamp_min(1e-6)
        est = torch.where(os_[lvl] > 1e-6, w * own + (1 - w) * up, up)
    return torch.where(obs > 0, x, est)
