"""Structure-aware active learning: rank predicted cells by how informative an expert annotation
would be.
  * model disagreement: 1 - IoU between the YOLO26 and YOLOv11 OM masks of the cell
  * break ambiguity: fraction of the OM contour whose membrane z lies in the ambiguous band
    [z_break, z_break + 2] (neither clearly present nor clearly absent)
  * segmentation failure risk: cell touches the tile border
score = 0.5 * disagreement + 0.3 * ambiguity + 0.2 * border. Also checks where rejected
(non-cell-shaped) masks occur.
"""
import json
import numpy as np
import pandas as pd
from ultralytics import YOLO
import data as T, envelope as E


def main():
    m26 = YOLO(f"{T.W}/1024-YOLO26-ULDM/1024-YOLO26-ULDM.pt"); m11 = YOLO(f"{T.W}/1024-YOLOv11-ULDM/1024-YOLOv11-ULDM.pt")
    paths = T.images("test")
    P26, P11 = T.predict(m26, paths), T.predict(m11, paths)
    rows, rej_border = [], []
    for i, p in enumerate(paths):
        img = T.read(p); H, W = img.shape
        # where do non-cell-shaped OM predictions occur?
        for c, m, s in P26[i]:
            if c == 1 and m.sum() >= 500 and E.solidity(m) < 0.75:
                ys, xs = np.nonzero(m)
                rej_border.append(bool(ys.min() < E.BORDER or xs.min() < E.BORDER or ys.max() > H - 1 - E.BORDER or xs.max() > W - 1 - E.BORDER))
        c26 = E.pair_cells(P26[i]); c11 = E.pair_cells(P11[i])
        for j, cell in enumerate(c26):
            ious = [(cell["om"] & o["om"]).sum() / max((cell["om"] | o["om"]).sum(), 1) for o in c11]
            r = E.analyse_cell(img, cell)
            if r is None:
                continue
            z = r["om"]["z"]; amb = float(((z >= 1.0) & (z < 3.0)).mean())
            dis = 1 - (max(ious) if ious else 0.0)
            rows.append(dict(image=p.rsplit("/", 1)[-1][:60], cell=j, disagreement=round(dis, 3), ambiguity=round(amb, 3),
                             border=r["flags"]["touches_border"], om_breaks=len(r["om"]["breaks"]),
                             score=round(0.5 * dis + 0.3 * amb + 0.2 * r["flags"]["touches_border"], 3)))
    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    df.to_csv("results/active_learning_ranking.csv", index=False)
    out = dict(n_cells=len(df), rejected_masks=len(rej_border), rejected_touching_tile_border=int(sum(rej_border)),
               disagreement_median=float(df.disagreement.median()), top10=df.head(10).to_dict("records"))
    print(json.dumps(out, indent=1))
    json.dump(out, open("results/active_learning.json", "w"), indent=1)


if __name__ == "__main__":
    main()
