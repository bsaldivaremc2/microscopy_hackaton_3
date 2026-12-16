"""Write results/predictions.csv for all 92 cases (part A: CNN ensemble; part B: CNN specimen + twin lattice,
with the rule-based indexer's measured a kept alongside for transparency)."""
import csv, glob, json
import numpy as np, torch, timm
import common as C, cnn, diffcnn, diffraction as Dd

cases = list(csv.DictReader(open(f"{C.CH}/data/cases.csv")))
nets = []
for f in sorted(glob.glob(f"{cnn.RUNS}/ctf_resnet18_s*.pt")):
    n = timm.create_model("resnet18", pretrained=False, in_chans=2, num_classes=3).cuda(); n.load_state_dict(torch.load(f)); nets.append(n)
dnet = timm.create_model("resnet18", pretrained=False, in_chans=2, num_classes=3).cuda(); dnet.load_state_dict(torch.load(f"{cnn.RUNS}/diff_cls.pt"))
rows, extra = [], []
ctf = [c for c in cases if c["part"] == "ctf"]
P = cnn.predict(nets, [np.load(f"{C.CH}/data/{c['file']}")["image"] for c in ctf])
for c, p in zip(ctf, P):
    rows.append(dict(case=c["case"], defocus_nm=round(p["defocus_nm"], 2), astigmatism_nm=round(p["astigmatism_nm"], 2),
                     astigmatism_deg=round(p["astigmatism_deg"], 1), specimen="", a_A=""))
for c in cases:
    if c["part"] != "diffraction": continue
    Pt = np.load(f"{C.CH}/data/{c['file']}")["pattern"]; k = float(c["k_per_px_invA"])
    prob = diffcnn.predict(dnet, [Pt], [k])[0]; sp = diffcnn.SP[int(prob.argmax())]
    rsp, ra, _, _ = Dd.analyse(Pt, k)
    rows.append(dict(case=c["case"], defocus_nm="", astigmatism_nm="", astigmatism_deg="", specimen=sp, a_A=Dd.NOMINAL[sp]))
    extra.append(dict(case=c["case"], L=c["camera_length_mm"], dose=c["counts_per_px"], cnn=sp, p=round(float(prob.max()), 3),
                      rule=rsp, rule_a_measured=round(ra, 4)))
with open("results/predictions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"]); w.writeheader(); w.writerows(rows)
json.dump(extra, open("results/diffraction_cases.json", "w"), indent=1)
agree = sum(e["cnn"] == e["rule"] for e in extra)
print(len(rows), "rows; diffraction CNN/rule agreement", agree, "/", len(extra))
for e in extra:
    if e["cnn"] != e["rule"] or e["p"] < 0.9: print(e)
import collections; print(collections.Counter(e["cnn"] for e in extra))
