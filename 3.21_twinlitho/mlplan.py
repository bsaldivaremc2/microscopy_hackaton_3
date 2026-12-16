"""Learned planner: U-Net (ResNet18 encoder, ImageNet weights) maps the 80x80 target (+ the nominal adjoint
response as a second channel) to the optimised dose; output cap * sigmoid. Trained with a physics loss: the
forward twin is differentiable, so the loss is the same soft-development BCE as the optimiser (plus an L1 term to
the optimised-dose labels for stability)."""
import os
os.environ.setdefault("TORCH_HOME", "work/weights/torch")
import numpy as np, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
import tl_core as T, opt as O

RUN = "work/runs/3.21_unet.pt"


def net(): return smp.Unet("resnet18", encoder_weights="imagenet", in_channels=2, classes=1)


def inputs(masks):
    a = np.stack([T.twin.adjoint(m) for m in masks]); return torch.tensor(np.stack([masks, a / 0.5], 1), dtype=torch.float32, device="cuda")


def pad(x): return F.pad(x, (8, 8, 8, 8))           # 80 -> 96 (divisible by 32)
def crop(x): return x[..., 8:-8, 8:-8]


def predict(model, masks):
    with torch.no_grad():
        return (T.twin.process.cap * torch.sigmoid(crop(model(pad(inputs(np.asarray(masks)))))))[:, 0].cpu().numpy().astype(float)


def train(steps=3000):
    z = np.load("work/runs/3.21_labels.npz"); X, Y = z["X"], z["Y"]
    rng = np.random.default_rng(0); torch.manual_seed(0); m = net().cuda(); fwd = O.Fwd([T.twin.process]); cap = T.twin.process.cap
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
    Xin = inputs(X); Yt = torch.tensor(Y, device="cuda")[:, None]; Tt = torch.tensor(X, device="cuda")[:, None]
    for s in range(steps):
        idx = torch.tensor(rng.integers(0, len(X), 32), device="cuda")
        d = cap * torch.sigmoid(crop(m(pad(Xin[idx])))); t = Tt[idx]
        E = torch.cat([fwd(d[i:i + 1]) for i in range(len(idx))], 0)
        pos = t.mean((2, 3), keepdim=True).clamp(1e-3, 1); w = torch.where(t > 0, 0.5 / pos, 0.5 / (1 - pos))
        loss = (w * F.binary_cross_entropy_with_logits(40 * (E - 1), t, reduction="none")).mean() + 0.1 * F.l1_loss(d, Yt[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 500 == 0: print(s, round(loss.item(), 4), flush=True)
    torch.save(m.state_dict(), RUN)


if __name__ == "__main__":
    train()
