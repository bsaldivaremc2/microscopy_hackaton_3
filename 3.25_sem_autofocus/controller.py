"""Closed-loop "probe and jump" controller built on the pair CNN, evaluated with the official
SEM-FASTGym harness (open world, every acquisition = 1 step, exact-optimum success).

Loop: take the start image, take one probe at +2 focus steps, then repeatedly
  1. combine the CNN's predictions over all pairs of acquired images (each pair gives a
     distribution of where the optimum is, in episode coordinates; log-probs are summed),
  2. jump straight to the most probable optimum (one step, whatever the distance),
  3. stop when the most probable optimum is the current position.

    python controller.py --fold 0 [--starts 100]       # evaluate a fold's held-out volumes
"""
import argparse, json, os, sys, time
import numpy as np
import torch

from train_pair import PairNet, norm_pair, K, NC, RUNS, ROOT

DATASET = f"{ROOT}/data/3.25_sem_fastgym/sem_fastgym_v1"


class PairController:
    def __init__(self, net, probe=(2, 0, 0), max_acq=10, n_recent=4, tta=True):
        self.net, self.probe, self.max_acq, self.n_recent, self.tta = net, probe, max_acq, n_recent, tta

    @torch.no_grad()
    def logp(self, pairs):
        """pairs: list of (img_a, img_b, delta) -> (n, 3, NC) log-probs of a's offset."""
        A = torch.from_numpy(np.stack([p[0] for p in pairs])).cuda()[:, None].float()
        B = torch.from_numpy(np.stack([p[1] for p in pairs])).cuda()[:, None].float()
        D = torch.tensor(np.array([p[2] for p in pairs]), dtype=torch.float32, device="cuda")
        A, B = norm_pair(A, B)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = self.net(A, B, D).float().log_softmax(-1)
            if self.tta:
                lg = 0.5 * (lg + self.net(A.flip(-1, -2), B.flip(-1, -2), D).float().log_softmax(-1))
        return lg.cpu().numpy()

    def estimate(self, seen):
        """seen: list of (rel_pos, img). Returns per-axis score arrays over episode coords."""
        last = seen[-1]
        others = seen[-1 - self.n_recent:-1]
        pairs, anchors = [], []
        for o in others:
            d = np.subtract(o[0], last[0])
            pairs.append((last[1], o[1], d)); anchors.append(last[0])
            pairs.append((o[1], last[1], -d)); anchors.append(o[0])
        lp = self.logp(pairs)
        # accumulate on an episode-coordinate grid [-3K, 3K]
        G = 3 * K
        score = np.zeros((3, 2 * G + 1))
        for l, anc in zip(lp, anchors):
            for ax in range(3):
                # optimum = anchor - offset  ->  offset index i means opt = anc - (i - K)
                opt = anc[ax] - (np.arange(NC) - K)
                score[ax, opt + G] += l[ax]
                # positions not covered by this pair get the pair's min log-prob (uninformative floor)
                mask = np.ones(2 * G + 1, bool); mask[opt + G] = False
                score[ax, mask] += l[ax].min()
        self.scores = score
        return tuple(int(np.argmax(score[ax])) - G for ax in range(3))

    def __call__(self, sim):
        seen = [(sim.rel_pos, sim.image)]
        img = sim.acquire(*np.add(sim.rel_pos, self.probe))
        seen.append((sim.rel_pos, img))
        for _ in range(self.max_acq):
            target = self.estimate(seen)
            if target == tuple(sim.rel_pos):
                break
            prev = [p for p, _ in seen]
            img = sim.acquire(*target)
            if target in prev:            # oscillating: already seen there, accept it
                break
            seen.append((sim.rel_pos, img))
        sim.stop()


class HybridController(PairController):
    """CNN probe-and-jump (n_jumps) to get close, then greedy unit-step hill climb on the
    steer_lmin sharpness feature to land exactly on the optimum."""
    def __init__(self, net, n_jumps=1, refine="hill", **kw):
        super().__init__(net, **kw); self.n_jumps, self.refine = n_jumps, refine

    def __call__(self, sim):
        from sem_fastgym.features import steer_lmin
        f = lambda im: steer_lmin(im, 2.0)
        seen = [(sim.rel_pos, sim.image)]
        img = sim.acquire(*np.add(sim.rel_pos, self.probe)); seen.append((sim.rel_pos, img))
        for _ in range(self.n_jumps):
            target = self.estimate(seen)
            if target in [p for p, _ in seen]:
                break
            img = sim.acquire(*target); seen.append((sim.rel_pos, img))
        cache = {tuple(p): f(im) for p, im in seen}
        pos = max(cache, key=cache.get)

        def val(p):
            if p not in cache:
                cache[p] = f(sim.acquire(*p))
            return cache[p]
        while True:
            best = pos
            for ax in range(3):
                for s in (-1, 1):
                    q = list(pos); q[ax] += s; q = tuple(q)
                    if val(q) > cache[best]:
                        best = q
                        if self.refine == "first":
                            break
                if best != pos and self.refine == "first":
                    break
            if best == pos:
                break
            pos = best
        if tuple(sim.rel_pos) != pos:
            sim.move_to(*pos)
        sim.stop()


def load_net(run, arch="resnet34"):
    net = PairNet(arch, pretrained=False).cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(f"{RUNS}/{run}/net.pt", map_location="cuda"))
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--run", default=None)
    ap.add_argument("--arch", default="resnet34")
    ap.add_argument("--starts", type=int, default=100)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--probe", type=int, nargs=3, default=[2, 0, 0])
    ap.add_argument("--tag", default="")
    ap.add_argument("--hybrid", type=int, default=0, help="n CNN jumps before lmin hill climb (0 = pure CNN)")
    ap.add_argument("--refine", default="hill")
    a = ap.parse_args()
    from sem_fastgym import evaluate_controller
    run = a.run or f"pair_{a.arch}_f{a.fold}"
    net = load_net(run, a.arch)
    ctl = HybridController(net, n_jumps=a.hybrid, refine=a.refine, probe=tuple(a.probe)) if a.hybrid else PairController(net, probe=tuple(a.probe))
    t0 = time.time()
    s = evaluate_controller(ctl, DATASET, fold=a.fold, max_steps=a.max_steps,
                            max_starts_per_volume=a.starts, seed=0)
    keys = ["n_episodes", "exact_success", "macro_success", "wrong_stop", "truncated", "left_area", "mean_steps", "failure_distance"]
    res = {k: s[k] for k in keys}
    res["per_volume_success"] = {v: round(d["exact_success"], 3) for v, d in s["per_volume"].items()}
    print(json.dumps(res, indent=1), f"\n{time.time()-t0:.0f}s")
    os.makedirs("results", exist_ok=True)
    with open("results/controller_results.jsonl", "a") as f:
        f.write(json.dumps(dict(run=run, fold=a.fold, starts=a.starts, max_steps=a.max_steps, probe=a.probe, tag=a.tag, hybrid=a.hybrid, refine=a.refine, **res)) + "\n")


if __name__ == "__main__":
    main()
