"""Streaming detector for the official harness: Detector(scan_info).step(y, row_trace, row_retrace) ->
(p_deg, class_probs[5]); finalize() -> tip_radius_per_line. Strictly causal (keeps only the last K lines and
the GRU state per model), deterministic (CPU, fixed weights). TIPDET_WEIGHTS may list several comma-separated
checkpoints; their output logits are averaged (final: det_v3 + det_v4)."""
import os
import numpy as np, torch
from model import Det, K, prep_lines, autocorr

R = "work/runs/3.10"
WEIGHTS = os.environ.get("TIPDET_WEIGHTS", f"{R}/det_v3.pt,{R}/det_v4.pt")
TAU = 0.695        # pooled train+val clean calibration (FAR <= 5 %) of the final ensemble
_NETS = None
torch.set_num_threads(1)


def _nets():
    global _NETS
    if _NETS is None:
        _NETS = []
        for w in WEIGHTS.split(","):
            sd = torch.load(w, map_location="cpu")
            n = Det(use_ac=sd["proj.weight"].shape[1] > 3 * 128 + 1); n.load_state_dict(sd); n.eval(); _NETS.append(n)
    return _NETS


class Detector:
    def __init__(self, scan_info):
        self.px = float(scan_info["pixel_size_nm"]); self.nets = _nets()
        self.win = []; self.h = [None] * len(self.nets); self.radius = []

    @torch.no_grad()
    def step(self, y, row_trace, row_retrace):
        T = torch.tensor(np.asarray(row_trace, np.float32))[None]; R_ = torch.tensor(np.asarray(row_retrace, np.float32))[None]
        x = prep_lines(T, R_, self.px)[:, 0]                       # (3, nx)
        self.win.append(x); self.win = self.win[-K:]
        W = torch.stack([torch.zeros_like(x)] * (K - len(self.win)) + self.win, 1).reshape(1, -1, x.shape[-1])
        outs = []
        for k, net in enumerate(self.nets):
            f = net.enc(W)
            parts = [f.mean(-1), f.amax(-1), f.std(-1), torch.tensor([[float(self.px > 2)]])]
            if net.use_ac:
                parts.append(autocorr(x[0][None]))
            z, self.h[k] = net.gru(net.proj(torch.cat(parts, -1))[:, None], self.h[k])
            outs.append(net.head(z[0, 0]))
        o = torch.stack(outs).mean(0)
        p = float(torch.sigmoid(o[0])); c = torch.softmax(o[1:5], -1).numpy()
        self.radius.append(float(torch.exp(o[5])))
        probs = np.concatenate([[1 - p], p * c]).astype(np.float64); probs /= probs.sum()
        return p, probs.tolist()

    def finalize(self):
        r = np.maximum.accumulate(np.maximum(np.array(self.radius), 2.0))   # tip radius does not shrink
        return {"tip_radius_per_line": r}
