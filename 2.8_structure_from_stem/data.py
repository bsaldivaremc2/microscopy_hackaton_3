"""2.8 Atomic structure from STEM: data loading, answer parsing, POSCAR conversion, official-style metrics."""
import io, re, os
import numpy as np
import pandas as pd
from PIL import Image

D = os.environ.get("STEM_DATA", "work/data/2.8_stem_structure")
HF = f"{D}/hf/data"


def parse(answer):
    """-> dict(abc=(a,b,c), angles=(al,be,ga), species=[...], frac=Nx3)"""
    a = answer.strip().split(". The miller")[0]
    L = [l for l in a.split("\n") if l.strip()]
    abc = tuple(map(float, L[0].split())); ang = tuple(map(float, L[1].split()))
    sp = [l.split()[0] for l in L[2:]]
    fr = np.array([list(map(float, l.split()[1:4])) for l in L[2:]])
    return dict(abc=abc, angles=ang, species=sp, frac=fr)


def load(split):
    df = pd.read_parquet(f"{HF}/{split}-00000-of-00001.parquet")
    df["formula"] = df.question.str.extract(r"formula is (\S+)\.")[0]
    df["s"] = df.answer.map(parse)
    return df


def image(row):
    return np.array(Image.open(io.BytesIO(row["image"]["bytes"])).convert("L"), dtype=np.float32) / 255.0


def lattice_matrix(abc, ang):
    from pymatgen.core import Lattice
    return Lattice.from_parameters(*abc, *ang).matrix


def to_poscar(s):
    """Jarvis-style POSCAR string (species grouped)."""
    M = lattice_matrix(s["abc"], s["angles"])
    sp = list(s["species"]); fr = np.asarray(s["frac"])
    order = sorted(range(len(sp)), key=lambda i: list(dict.fromkeys(sp)).index(sp[i]))
    uniq = list(dict.fromkeys(sp))
    lines = ["System", "1.0"] + [" ".join(f"{x:.6f}" for x in row) for row in M]
    lines += [" ".join(uniq) + " ", " ".join(str(sp.count(u)) for u in uniq) + " ", "direct"]
    lines += [f"{fr[i,0] % 1:.6f} {fr[i,1] % 1:.6f} {fr[i,2] % 1:.6f} {sp[i]}" for i in order]
    return "\n".join(lines) + "\n"


def _reduced(poscar):
    from pymatgen.core import Structure
    s = Structure.from_str(poscar, fmt="poscar")
    return s.get_primitive_structure().get_reduced_structure(reduction_algo="niggli")


def metrics(targets, preds):
    """Same matcher/settings as atombench_inverse compute_metrics.py (stol .5, ltol .3, angle_tol 10).
    Also MAE of the (unreduced) lattice a, as in the leaderboard *_a files."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    m = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    rms, n_match, per = [], 0, []
    for t, p in zip(targets, preds):
        r = None
        try:
            r = m.get_rms_dist(_reduced(to_poscar(p)), _reduced(to_poscar(t)))
        except Exception:
            pass
        per.append(np.nan if r is None else float(r[0]))
        if r is not None:
            rms.append(float(r[0])); n_match += 1
    a_mae = float(np.mean([abs(t["abc"][0] - p["abc"][0]) for t, p in zip(targets, preds)]))
    return dict(match_rate=n_match / len(targets), rms_mean=float(np.mean(rms)) if rms else np.nan,
                a_mae=a_mae, n=len(targets)), np.array(per)
