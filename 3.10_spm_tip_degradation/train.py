"""Train the causal detector on synthetic digital-twin scans + the 150 real training scans;
validate on the 50 public validation scans with the official latency / FAR / macro-F1 conventions."""
import argparse, glob, json, os, time
import numpy as np, torch, torch.nn.functional as F
import common as C
from model import Det, prep_lines
from simulator import tips

SYN = "work/data/3.10_spm_tip/synth"
RUNS = "work/runs/3.10"


def real_items(split):
    out = []
    for sid, m in C.labels(split).items():
        cls = m["degradation_class"]; on = m["onset_line"]
        sch = tips.tip_schedule(tips.CLASSES[cls], on, **({k: v for k, v in m["tip_params"].items()} if cls else {}))
        out.append(dict(src="real", id=sid, cls=cls, onset=on, first_obs=m["first_observable_line"], px=m["pixel_size_nm"],
                        radius=np.asarray(tips.radius_per_line(sch), np.float32)))
    return out


def syn_items():
    out = []
    for f in sorted(glob.glob(f"{SYN}/syn_*.npz")):
        try:
            z = np.load(f)
            out.append(dict(src="syn", id=f, cls=int(z["cls"]), onset=int(z["onset"]), first_obs=int(z["first_obs"]),
                            px=float(z["px"]), radius=z["radius"]))
        except Exception:
            pass
    return out


def load_item(it):
    if it["src"] == "real":
        T, R = C.load(it["id"])
    else:
        z = np.load(it["id"]); T, R = z["trace"].astype(np.float32), z["retrace"].astype(np.float32)
    return T, R


class Stream(torch.utils.data.IterableDataset):
    """infinite stream: a real training scan with probability p_real, else a random synthetic scan from the
    (still growing) pool, re-globbed every 50 draws."""
    def __init__(self, real, p_real=0.3):
        self.real, self.p_real = real, p_real

    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(1234 + (wi.id if wi else 0) + int(time.time()))
        ds = DS([], aug=True); files = []; n = 0
        while True:
            if n % 50 == 0:
                files = sorted(glob.glob(f"{SYN}/syn_*.npz"))
            n += 1
            if rng.random() < self.p_real or not files:
                it = self.real[int(rng.integers(len(self.real)))]
            else:
                try:
                    fpath = files[int(rng.integers(len(files)))]; z = np.load(fpath)
                    it = dict(src="syn", id=fpath, cls=int(z["cls"]), onset=int(z["onset"]),
                              first_obs=int(z["first_obs"]), px=float(z["px"]), radius=z["radius"])
                except Exception:
                    continue
            ds.items = [it]
            try:
                yield ds[0]
            except Exception:
                continue


class DS(torch.utils.data.Dataset):
    def __init__(self, items, aug=True):
        self.items, self.aug = items, aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]; T, R = load_item(it)
        if self.aug and np.random.rand() < 0.5:   # mirror along x (tip/sample physics are symmetric up to the double-tip offset sign)
            T, R = T[:, ::-1].copy(), R[:, ::-1].copy()
        ny = T.shape[0]
        y = np.arange(ny)
        t_on = it["first_obs"] if it["first_obs"] >= 0 else it["onset"]
        deg = (it["cls"] > 0) & (y >= max(t_on, 0)) if it["cls"] > 0 else np.zeros(ny, bool)
        return (torch.from_numpy(T), torch.from_numpy(R), torch.tensor(deg, dtype=torch.float32), int(it["cls"]),
                int(it["onset"]), int(t_on), float(it["px"]), torch.from_numpy(np.log(np.maximum(it["radius"], 0.5))))


def losses(out, deg, cls, onset, t_on):
    """out: (ny, 6) for one scan."""
    lg, lc, lr = out[:, 0], out[:, 1:5], out[:, 5]
    l_line = F.binary_cross_entropy_with_logits(lg, deg)
    ny = len(lg)
    if cls == 0:
        l_max = F.softplus(lg.max())                              # any clean trigger is a false alarm
    else:
        pre = lg[:max(onset, 1)]
        l_max = F.softplus(pre.max())                             # premature trigger
    l_cls = torch.zeros((), device=lg.device)
    if cls > 0 and t_on + 8 < ny:
        sl = lc[t_on + 8:]
        l_cls = F.cross_entropy(sl, torch.full((len(sl),), cls - 1, device=lg.device))
    return l_line, l_max, l_cls


@torch.no_grad()
def run_scan(net, T, R, px, dev="cuda"):
    X = prep_lines(torch.tensor(T, device=dev)[None], torch.tensor(R, device=dev)[None], px)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o, _ = net(X, px)
    o = o[0].float()
    return torch.sigmoid(o[:, 0]).cpu().numpy(), torch.softmax(o[:, 1:5], -1).cpu().numpy(), torch.exp(o[:, 5]).cpu().numpy()


def evaluate(preds, items, tau):
    """official conventions: latency with missed/premature = N - y0, FAR on clean, macro-F1 (5 classes)."""
    lat, fa, yt, yp = [], [], [], []
    for (p, cp, _), it in zip(preds, items):
        N = len(p); trig = np.nonzero(p >= tau)[0]; t = int(trig[0]) if len(trig) else -1
        pc = 0 if t < 0 else int(cp[-1].argmax()) + 1
        yt.append(it["cls"]); yp.append(pc)
        if it["cls"] == 0:
            fa.append(t >= 0)
        else:
            y0 = it["onset"]
            lat.append(N - y0 if (t < 0 or t < y0) else t - y0)
    from sklearn.metrics import f1_score
    return dict(tau=float(tau), far=float(np.mean(fa)), lat_mean=float(np.mean(lat)), lat_median=float(np.median(lat)),
                macro_f1=float(f1_score(yt, yp, average="macro", labels=[0, 1, 2, 3, 4])),
                missed=int(sum(1 for (p, _, _), it in zip(preds, items) if it["cls"] > 0 and not (p >= tau).any())))


def calibrate(preds, items, far=0.05):
    peaks = np.sort([p.max() for (p, _, _), it in zip(preds, items) if it["cls"] == 0])
    n = len(peaks); k = int(np.floor(far * n))     # allowed false alarms
    return float(peaks[n - 1 - k] + 1e-6) if n else 0.5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--tag", default="det"); ap.add_argument("--p_real", type=float, default=0.3)
    ap.add_argument("--w_max", type=float, default=0.5)
    ap.add_argument("--ac", action="store_true", help="add per-line autocorrelation features")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use_val", action="store_true", help="final model: also train on val")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tr_real, va = real_items("train"), real_items("val")
    real = tr_real + (va if a.use_val else [])
    print(f"train: streaming synthetic pool + {len(real)} real (p_real {a.p_real})", flush=True)
    dl = torch.utils.data.DataLoader(Stream(real, a.p_real), batch_size=None, num_workers=6, prefetch_factor=4)
    net = Det(use_ac=a.ac).cuda(); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    os.makedirs(RUNS, exist_ok=True); t0 = time.time(); acc = []; it_ = iter(dl)
    for step in range(a.steps):
        net.train(); tot = 0
        for _ in range(a.bs):
            T, R, deg, cls, onset, t_on, px, logr = next(it_)
            X = prep_lines(T.cuda()[None], R.cuda()[None], px)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o, _ = net(X, px)
            o = o[0].float()
            l1, l2, l3 = losses(o, deg.cuda(), cls, onset, t_on)
            l4 = F.smooth_l1_loss(o[:, 5], logr.cuda(), beta=0.2)
            loss = (l1 + a.w_max * l2 + 0.5 * l3 + 0.2 * l4) / a.bs
            loss.backward(); tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); opt.zero_grad(); sched.step(); acc.append(tot)
        if step % 250 == 0 or step == a.steps - 1:
            msg = f"step {step} loss {np.mean(acc[-250:]):.4f} {time.time()-t0:.0f}s"
            if step % 1000 == 0 or step == a.steps - 1:
                net.eval()
                pv = [run_scan(net, *load_item(it), it["px"]) for it in va]
                ptr = [run_scan(net, *load_item(it), it["px"]) for it in tr_real if it["cls"] == 0]
                tau_tr = calibrate(ptr, [it for it in tr_real if it["cls"] == 0])
                msg += " | val@tau_train " + json.dumps({k: round(v, 3) for k, v in evaluate(pv, va, tau_tr).items()})
                msg += " | val@tau_val " + json.dumps({k: round(v, 3) for k, v in evaluate(pv, va, calibrate(pv, va)).items()})
            print(msg, flush=True)
    torch.save(net.state_dict(), f"{RUNS}/{a.tag}.pt")


if __name__ == "__main__":
    main()
