"""Group training structures into anonymous prototypes (same structure up to species relabelling and
lattice scaling) with pymatgen StructureMatcher; the prototype id becomes a CNN classification target."""
import json
import numpy as np
from collections import defaultdict
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
import data as S
from retrieval import anon


def proto_ids(df):
    sm = StructureMatcher(ltol=0.3, stol=0.4, angle_tol=8, primitive_cell=True, scale=True, attempt_supercell=False)
    groups = defaultdict(list)
    for i, f in enumerate(df.formula):
        groups[(anon(f), len(df.s[i]["species"]))].append(i)
    pid = np.full(len(df), -1); reps = []
    for key, idx in groups.items():
        local = []    # (rep structure, proto id)
        for i in idx:
            st = Structure.from_str(S.to_poscar(df.s[i]), fmt="poscar")
            hit = None
            for rs, p in local:
                if sm.fit_anonymous(rs, st):
                    hit = p; break
            if hit is None:
                hit = len(reps); reps.append(i); local.append((st, hit))
            pid[i] = hit
    return pid


if __name__ == "__main__":
    tr = S.load("train")
    pid = proto_ids(tr)
    np.save("results/proto_ids_train.npy", pid)
    c = np.bincount(pid)
    print("prototypes:", len(c), "singletons:", (c == 1).sum(), "covering >=5:", (c >= 5).sum(), "largest:", sorted(c)[-10:])
