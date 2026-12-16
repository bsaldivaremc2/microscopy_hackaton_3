"""Template retrieval baseline: predict the structure of a test entry from training structures with the
same formula, or the same stoichiometric prototype (anonymous formula) with species substituted.
"""
import re, json
import numpy as np
from collections import Counter, defaultdict
from pymatgen.core import Composition, Element
import data as S


def comp(formula):
    return Composition(formula)


def anon(formula):
    """anonymous reduced formula, e.g. MoSSe -> ABC, MoS2 -> AB2"""
    return comp(formula).anonymized_formula


def el_feat(e):
    E = Element(e)
    return np.array([E.Z / 10, E.group, E.row, (E.X if E.X == E.X else 2.0) * 2, (E.atomic_radius or 1.5) * 3])


def species_map(src_formula, dst_formula):
    """map elements of a same-prototype source formula to the destination formula by matching stoichiometric
    amounts, breaking ties by elemental similarity (group/row/electronegativity)."""
    cs, cd = comp(src_formula).reduced_composition, comp(dst_formula).reduced_composition
    srcs = sorted(cs.elements, key=lambda e: (cs[e], e.X)); dsts = sorted(cd.elements, key=lambda e: (cd[e], e.X))
    import itertools
    best, bm = 1e9, None
    for perm in itertools.permutations(dsts):
        if any(abs(cs[a] - cd[b]) > 1e-6 for a, b in zip(srcs, perm)):
            continue
        cost = sum(np.abs(el_feat(a.symbol) - el_feat(b.symbol)).sum() for a, b in zip(srcs, perm))
        if cost < best:
            best, bm = cost, {a.symbol: b.symbol for a, b in zip(srcs, perm)}
    return bm, best


class Retriever:
    def __init__(self, train_df):
        self.df = train_df.reset_index(drop=True)
        self.by_formula = defaultdict(list); self.by_anon = defaultdict(list)
        for i, f in enumerate(self.df.formula):
            self.by_formula[comp(f).reduced_formula].append(i); self.by_anon[anon(f)].append(i)

    def candidates(self, formula, k=5):
        """-> list of (train_idx, species_map, cost) best first."""
        rf = comp(formula).reduced_formula
        out = []
        if rf in self.by_formula:
            out += [(i, None, 0.0) for i in self.by_formula[rf]]
        for i in self.by_anon.get(anon(formula), []):
            if i in self.by_formula.get(rf, []):
                continue
            m, c = species_map(self.df.formula[i], formula)
            if m is not None:
                out.append((i, m, c))
        out.sort(key=lambda x: x[2])
        return out[:k]

    def build(self, formula, i, m, abc=None, ang=None):
        s = self.df.s[i]
        sp = s["species"] if m is None else [m[x] for x in s["species"]]
        # scale cell to the destination's number of formula units
        return dict(abc=abc or s["abc"], angles=ang or s["angles"], species=sp, frac=s["frac"].copy())


def split(df, frac=0.1, seed=0):
    rng = np.random.default_rng(seed); idx = rng.permutation(len(df)); n = int(frac * len(df))
    return df.iloc[idx[n:]].reset_index(drop=True), df.iloc[idx[:n]].reset_index(drop=True)


if __name__ == "__main__":
    tr = S.load("train"); te = S.load("test")
    fit, val = split(tr)
    R = Retriever(fit)
    preds, src = [], []
    for f in val.formula:
        c = R.candidates(f)
        if c:
            preds.append(R.build(f, *c[0][:2])); src.append("formula" if c[0][1] is None else "proto")
        else:
            src.append("none"); preds.append(None)
    print("val coverage:", Counter(src))
    print("test coverage (train):", Counter(("formula" if comp(f).reduced_formula in {comp(x).reduced_formula for x in tr.formula} else ("proto" if anon(f) in set(map(anon, tr.formula)) else "none")) for f in te.formula))
    ok = [i for i, p in enumerate(preds) if p is not None]
    for name in ("formula", "proto"):
        ii = [i for i in ok if src[i] == name]
        m, _ = S.metrics([val.s[i] for i in ii], [preds[i] for i in ii]); print(name, m)
