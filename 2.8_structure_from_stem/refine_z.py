"""Chemistry-aware adaptation of a substituted template:
  * z: scale each atom's cartesian z offset from the slab centre by the ratio of covalent radii
    (target element vs template element), averaged over the cell (global factor) or per atom;
    c is kept such that the vacuum stays equal to the template's.
  * lattice: blend template a, b with CNN a, b."""
import numpy as np
from pymatgen.core import Element

RCOV = {}


def rcov(e):
    if e not in RCOV:
        E = Element(e)
        RCOV[e] = float(E.atomic_radius_calculated or E.atomic_radius or 1.5)
    return RCOV[e]


def adapt(tmpl_species, s, mode="global", p=None, alpha=0.0):
    """tmpl_species: species of the template before substitution; s: substituted structure dict."""
    out = dict(s); fr = s["frac"].copy(); c = s["abc"][2]
    if mode != "none" and list(tmpl_species) != list(s["species"]):
        z = fr[:, 2] * c
        zc = 0.5 * (z.max() + z.min()); thick = z.max() - z.min()
        r_t = np.array([rcov(e) for e in tmpl_species]); r_n = np.array([rcov(e) for e in s["species"]])
        if mode == "global":
            f = r_n.mean() / r_t.mean()
            znew = zc + (z - zc) * f
        else:   # per-atom: offset of atom scales with (r_atom + r_mean)/(r_atom_t + r_mean_t)
            f = (r_n + r_n.mean()) / (r_t + r_t.mean())
            znew = zc + (z - zc) * f
        vac = c - thick; thick_new = znew.max() - znew.min()
        c_new = vac + thick_new
        fr[:, 2] = (znew - zc) / c_new + 0.5
        out["abc"] = (s["abc"][0], s["abc"][1], float(c_new))
    if p is not None and alpha > 0:
        a0, b0 = out["abc"][0], out["abc"][1]
        sq = abs(a0 - b0) < 1e-3
        pa, pb = (0.5 * (p[0] + p[1]),) * 2 if sq else (p[0], p[1])
        out["abc"] = ((1 - alpha) * a0 + alpha * pa, (1 - alpha) * b0 + alpha * pb, out["abc"][2])
    out["frac"] = fr
    return out
