"""Detect disc and pole in every known and unknown pattern -> results/poles.csv (input of fit.py)."""
import pandas as pd
import common as C, pole as P

if __name__ == "__main__":
    rows = [{**{k: v for k, v in p.items() if k != "file"}, **P.pole(C.load(p["file"]))} for p in C.known() + C.unknown()]
    D = pd.DataFrame(rows); D["dx"] = D.pole_x - D.disc_x; D["dy"] = D.pole_y - D.disc_y
    D.to_csv("results/poles.csv", index=False); print(D[["name", "dx", "dy", "resid"]].round(2).to_string(index=False))
