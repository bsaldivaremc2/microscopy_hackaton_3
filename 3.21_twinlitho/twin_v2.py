"""v2.0 digital-twin extension (kept separate from the benchmark): plan a bowtie with IoU-opt in the v2 engine's
own process (effective core = core (+) probe FWHM), export via the organisers' v2 engine to a virtual SEM recipe
(dwell quantisation, limits, serpentine scan, blanking), and compare planned vs delivered against the v2 physics
inverse. The v2 engine source is executed from the organisers' notebook unchanged."""
import json, types, sys
from dataclasses import replace
import numpy as np
import tl_core as T, opt as O

nb = json.load(open("work/repos/TwinLitho/TwinLitho_Challenge.ipynb"))
src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "V2_SOURCE" in "".join(c["source"]))
g = {}; exec(src.split("exec(compile")[0].replace("import types, sys", "import types, sys"), g)
v2 = types.ModuleType("tl_v2"); sys.modules["tl_v2"] = v2; exec(compile(g["V2_SOURCE"], "<v2>", "exec"), v2.__dict__)

s = v2.Settings.preset(family="bowtie", seed=2026)
proc = replace(T.Process(), core=s.effective_core, halo=s.halo, fraction=s.fraction, dx=s.dx, dy=s.dy, gain=s.gain)
target = v2.layout("bowtie", 2026)
ours = O.optimise(target, [proc])
res = {}
for name, dose in (("v2 physics inverse", None), ("IoU-opt 300 (ours)", ours)):
    r = v2.run("drive", s, target, v2.Model(s).inverse(target) if dose is None else dose, v2.Instrument())
    rc = r["recipe"]
    res[name] = dict(planned_IoU=r["scores"][0][0], executed_IoU=r["scores"][1][0], dose_rmse=rc["rmse"], est_time_us=rc["estimated_us"],
                     skipped=rc["skipped"], clipped=rc["clipped"], n_commands=len(rc["commands"]))
    if dose is not None:
        v2.save_json("results/v2_drive_ours.json", r); v2.save_csv("results/v2_recipe_ours.csv", rc)
print(json.dumps(res, indent=1)); json.dump(res, open("results/v2_summary.json", "w"), indent=1)
