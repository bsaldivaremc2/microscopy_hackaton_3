"""Task 3 (exploratory): fit the real STM cascades blind. Each bias x gate map is converted to filling with the
panel's own gate calibration (io.gate_to_nu), resampled onto the generator grid (nominal 9.5 V per nu, 188 bias
points), then scored by (a) the trained classifier (posterior over the 86 grid cascades) and (b) the organisers'
correlation matcher. The authors' twist angle is compared only after the fit."""
import json
import numpy as np, torch, timm
from scipy.interpolate import interp1d
import common as C, train as T
from cascade_hunters.baseline import Baseline

PANELS = [("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"), ("oh2021", "fig1c"), ("oh2021", "fig1d"),
          ("choi2021natphys", "fig4a"), ("zhang2026", "fig1b")]


def to_grid(e):
    pm = e["panel_meta"]
    nu = e["nu_2d"][0] if "nu_2d" in e else C.io.gate_to_nu(e["gate"], pm)
    D = np.asarray(e["didv"], float)
    if np.nanmedian(D) < 0:                    # some lock-in channels are stored with the opposite sign
        D = -D
    bias = np.asarray(e["bias"], float); order = np.argsort(bias); bias, D = bias[order], D[order]
    keep = (nu >= -4) & (nu <= 4) & np.isfinite(D).all(0)
    nu, D = nu[keep], D[:, keep]
    Db = interp1d(bias, D, axis=0, bounds_error=False, fill_value=0.0)(C.GRID.bias)   # zero outside the measured range
    # one column per grid gate position (nearest measured filling within half a column)
    g_nom = 9.5 * nu; out_g, out_D = [], []
    for gg in C.GRID.gate:
        j = np.argmin(np.abs(g_nom - gg))
        if abs(g_nom[j] - gg) <= 0.5:
            out_g.append(gg); out_D.append(Db[:, j])
    return np.array(out_D).T, np.array(out_g), pm


if __name__ == "__main__":
    net = timm.create_model("resnet18", pretrained=False, in_chans=3, num_classes=len(C.NAMES)).cuda()
    net.load_state_dict(torch.load(f"{T.RUNS}/r18.pt")); B = Baseline(); res = []
    for ds, pan in PANELS:
        e = C.io.load_experiment(ds, pan); D, g, pm = to_grid(e)
        p = T.probs(net, C.encode(D, g)[None])[0]; top = np.argsort(p)[::-1][:3]
        sc = B.scores(D, g); btop = sorted(sc, key=sc.get, reverse=True)[:3]
        mt, me = float(p @ C.LAB[:, 0]), float(p @ C.LAB[:, 1])
        r = dict(panel=f"{ds}/{pan}", n_cols=len(g), cnn_top=[(C.NAMES[k], round(float(p[k]), 3)) for k in top],
                 cnn_mean_theta=round(mt, 3), cnn_mean_eps=round(me, 2), baseline_top=[(n, round(sc[n], 3)) for n in btop],
                 authors_twist_deg=pm.get("twist_angle_deg"))
        res.append(r); print(json.dumps(r))
    json.dump(res, open("results/real_fits.json", "w"), indent=1)
