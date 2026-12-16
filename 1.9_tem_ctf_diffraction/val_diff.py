"""Validate the part-B analysis on 90 simulated patterns x 4 doses with the official case score."""
import glob, collections, json
import numpy as np
import common as C, diffraction as Dd
rng = np.random.default_rng(0); by = collections.defaultdict(list); errs = []
for f in sorted(glob.glob("work/data/1.9_tem/diff_synth/*.npz")):
    z = np.load(f); sp = str(z["specimen"]); L = int(z["L"])
    for dose in (None, 1000, 200, 50):
        P = z["pattern"] if dose is None else rng.poisson(z["pattern"] * dose).astype(np.float32)
        psp, a, fitres, c = Dd.analyse(P, float(z["k_per_px_invA"]))
        t = dict(specimen=sp, a_A=Dd.NOMINAL[sp])
        s_meas = C.score(dict(specimen=psp, a_A=a), t); s_nom = C.score(dict(specimen=psp, a_A=Dd.NOMINAL[psp]), t)
        by[("meas", L)].append(s_meas); by[("nom", L)].append(s_nom); by[("dose", str(dose))].append(s_nom)
        if psp == sp: errs.append(a - Dd.NOMINAL[sp])
        else: print("WRONG", f[-10:], sp, "->", psp, L, dose, {k: (round(v[0], 2), round(v[1], 3), v[2]) for k, v in fitres.items()})
out = {f"{k[0]}_{k[1]}": round(float(np.mean(v)), 1) for k, v in by.items()}
out["measured_a_error_mean"] = float(np.mean(errs)); out["measured_a_error_sd"] = float(np.std(errs))
out["overall_meas"] = round(float(np.mean([x for k, v in by.items() if k[0] == "meas" for x in v])), 1)
out["overall_nom"] = round(float(np.mean([x for k, v in by.items() if k[0] == "nom" for x in v])), 1)
print(json.dumps(out, indent=0)); json.dump(out, open("results/diffraction_val.json", "w"), indent=1)
