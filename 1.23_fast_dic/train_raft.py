"""Fine-tune torchvision RAFT (pretrained C+T+S+K+H) on synthetic speckle pairs with exact flow.

Training pairs come from the 'tif' reference image only; evaluation (bench.py) uses the 'bmp'
reference, i.e. a different specimen/magnification. Loss: RAFT sequence L1 (gamma 0.8) plus a
first-order smoothness-free formulation (exact GT already smooth).

    python train_raft.py --steps 4000 --out RUN
"""
import argparse, os, time
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader
import synth as S
from methods import RaftFlow

RUNS = "work/runs/1.23"


class Pairs(IterableDataset):
    def __init__(self, ref_key, size, seed):
        self.ref_key, self.size, self.seed = ref_key, size, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 7919)
        ref = S.load_ref(self.ref_key)
        while True:
            I0, I1, u, v, cr = S.make_pair(rng, ref, self.size, max_shift=rng.choice([2.0, 8.0, 16.0]),
                                           max_strain=rng.choice([0.005, 0.02, 0.05]))
            yield RaftFlow.prep(I0)[0], RaftFlow.prep(I1)[0], torch.from_numpy(np.stack([u, v]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--iters", type=int, default=12); ap.add_argument("--ref", default="tif")
    ap.add_argument("--out", default=f"{RUNS}/raft_ft")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    net = RaftFlow(large=True).net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    dl = iter(DataLoader(Pairs(a.ref, a.size, 0), batch_size=a.bs, num_workers=6))
    t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        x0, x1, gt = (t.cuda(non_blocking=True) for t in next(dl))
        preds = net(x0, x1, num_flow_updates=a.iters)
        n = len(preds)
        loss = sum(0.8 ** (n - i - 1) * (p - gt).abs().mean() for i, p in enumerate(preds))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        run.append((preds[-1] - gt).norm(dim=1).mean().item())
        if step % 200 == 0:
            print(f"step {step} train EPE {np.mean(run[-200:]):.4f}  {time.time()-t0:.0f}s", flush=True)
        if step % 1000 == 0 or step == a.steps:
            torch.save(net.state_dict(), f"{a.out}/raft.pt")


if __name__ == "__main__":
    main()
