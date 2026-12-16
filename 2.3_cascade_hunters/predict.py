"""Predict the 240 test pseudo-experiments -> results/submission_test.csv (id, theta, eps, w0w1 + sigmas).
Submission is via the organisers' Google Form with a public code repository (not sent automatically)."""
import csv, collections
import numpy as np, torch, timm
import common as C, train as T

if __name__ == "__main__":
    net = timm.create_model("resnet18", pretrained=False, in_chans=3, num_classes=len(C.NAMES)).cuda()
    net.load_state_dict(torch.load(f"{T.RUNS}/r18.pt"))
    ids = C.ch.pseudo_ids("test"); X = []
    for pid in ids:
        pe = C.ch.load_pseudo(pid, "test"); X.append(C.encode(pe["didv"], pe["gate"]))
    p = T.probs(net, np.stack(X)); cls = C.decide(p)
    rows = C.submission_rows(ids, cls, p)
    with open("results/submission_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]); w.writeheader(); w.writerows(rows)
    conf = p.max(1)
    print(len(rows), "test rows; max-prob quantiles 1/5/50 %:", np.round(np.percentile(conf, [1, 5, 50]), 4))
    print("predicted w0w1 counts:", collections.Counter(float(C.LAB[c, 2]) for c in cls))
