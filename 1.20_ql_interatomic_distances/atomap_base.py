"""Atomap baseline (the conventional method named in the brief): get_atom_positions (separation 9 px, i.e. 0.9 A)
-> Sublattice -> centre-of-mass refinement -> 2D-Gaussian refinement, on the 1-99 % normalised image. Separation
chosen on validation images only."""
import sys, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, hyperspy.api as hs, atomap.api as am
import common as C, logging
logging.getLogger("hyperspy").setLevel(logging.ERROR)


def atomap_find(img, sep=9, gauss=True):
    img = img - img.min()
    s = hs.signals.Signal2D(img)
    pk = am.get_atom_positions(s, separation=sep)
    sl = am.Sublattice(pk, image=img)
    sl.find_nearest_neighbors()
    sl.refine_atom_positions_using_center_of_mass(show_progressbar=False)
    if gauss: sl.refine_atom_positions_using_2d_gaussian(show_progressbar=False)
    return np.array(sl.atom_positions).reshape(-1, 2) if len(sl.atom_list) else np.zeros((0, 2))   # (n, 2) as (x, y)


if __name__ == "__main__":
    split = sys.argv[1]; sep = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    out = {}; t0 = time.time()
    for i in C.SPLIT[split] if split != "valsmall" else C.SPLIT["val"][:20]:
        out[i] = atomap_find(C.image(i), sep).tolist()
    json.dump(out, open(f"results/atomap_{split}_sep{sep}.json", "w")); print(split, sep, "%.1f s/img" % ((time.time() - t0) / len(out)))
