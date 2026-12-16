"""Oracle-placement check of measure.py on training tubes: move to the midpoint of a true tube, measure, compare
with the true outer diameter. Training samples only."""
import numpy as np, json, common as C, temtwin, measure as M
rng = np.random.default_rng(0); rows = []
for s in C.samples("train"):
    sc, tr = temtwin.open(f"train-{s}", samples=[C.sample_text("train", s)], n=512)
    tb = tr.tubes(-3e-6, -3e-6, 3e-6, 3e-6); tb = [t for t in tb if t["length"] > 150e-9]
    for t in [tb[i] for i in rng.choice(len(tb), min(4, len(tb)), replace=False)] if tb else []:
        sc.move_to(*((np.array(t["a"]) + t["b"])[:2] / 2)); d, info = M.measure(sc)
        rows.append(dict(sample=s, true=t["outer"] * 1e9, inner=t["inner"] * 1e9, walls=len(t["walls"]), bundle=int(t.get("bundle", 0) or 0), meas=d, **info))
        print(s, "true %.2f walls %d bundle %d -> meas %s" % (rows[-1]["true"], rows[-1]["walls"], rows[-1]["bundle"], None if d is None else round(d, 2)), flush=True)
json.dump(rows, open("results/val_measure.json", "w"), indent=0, default=float)
ok = [r for r in rows if r["meas"] is not None]; e = np.array([r["meas"] - r["true"] for r in ok])
print("measured %d/%d, bias %.2f nm, MAE %.2f, within 1 nm %.2f" % (len(ok), len(rows), e.mean(), np.abs(e).mean(), (np.abs(e) < 1).mean()))
