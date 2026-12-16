"""1.10 sample / instrument / beam: paths, cases, dev labels, the beam rule from the twin's damage physics."""
import csv, os, sys
import numpy as np
REPO = "work/repos/TEM-view-hackathon-2026"
CH = f"{REPO}/challenges/05-sample-instrument-beam"
SYN = "work/data/1.10_origin/synth"
sys.path.insert(0, CH)
CASES = list(csv.DictReader(open(f"{CH}/data/cases.csv")))
DEV = {r["case"]: r["origin"] for r in csv.DictReader(open(f"{CH}/data/dev_labels.csv"))}
FOV = {"gr": 3.0, "bio": 20.0}                       # nm; others 10 nm (112 px after 2x2 binning of the twin's 224)


def load(c):
    d = np.load(f"{CH}/data/{c['file']}"); return d["frames"].astype(np.float64), d["stage_nm"].astype(np.float64)


def beam_rule(c):
    """Damage in the twin is set by specimen, kV and dose rate (critical dose Dc300 * beta^2 scaling, knock-on
    threshold for graphene above 80 kV). Thresholds sit in the empty gap between dev classes:
    mof always damages; graphene at 200 kV (thousands of e/A2/s) does, at 80 kV it is below knock-on; apoferritin
    above ~1.2 e/A2/s (dev beam 1.50-2.71, dev non-beam <= 0.90); au, si, sto never."""
    sp, kV, dose = c["specimen"], int(c["kV"]), float(c["dose_e_per_A2_per_s"])
    if sp == "mof": return True
    if sp == "gr": return kV >= 200
    if sp == "bio": return dose >= 1.2
    return False
