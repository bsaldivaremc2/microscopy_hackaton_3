"""TileBac 1024p YOLO-format data: images + polygon labels (class 0 = IM region, 1 = OM region)."""
import glob, os
import numpy as np
import cv2

D = "work"
B = f"{D}/data/1.19_tilebac/benchmark/annotated/1024p-YOLO/BCET Montage 2048-Tile.v8i.yolov11"
W = f"{D}/weights/1.19"
os.environ.setdefault("YOLO_CONFIG_DIR", "work/yolo_config")


B2048 = f"{D}/data/1.19_tilebac/benchmark/annotated/2048p-YOLO/BCET Montage 2048-Tile.v10i.yolov11"


def images(split="test", res=1024):
    return sorted(glob.glob(f"{B if res == 1024 else B2048}/{split}/images/*"))


def read(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return im


def labels(path):
    """-> list of (cls, polygon Nx2 in pixels)"""
    im_shape = (2048, 2048) if "2048p" in path else (1024, 1024)
    lp = path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    out = []
    if not os.path.exists(lp):
        return out
    for line in open(lp):
        v = line.split()
        if len(v) < 7:
            continue
        c = int(v[0]); p = np.array(v[1:], float).reshape(-1, 2) * [im_shape[1], im_shape[0]]
        out.append((c, p.astype(np.float32)))
    return out


def poly_mask(p, shape=(1024, 1024)):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    return m.astype(bool)


def predict(model, paths, conf=0.25):
    """-> per image list of (cls, mask bool HxW, score)"""
    res = model.predict(paths, imgsz=1024, verbose=False, device=0, conf=conf, retina_masks=True)
    out = []
    for r in res:
        items = []
        if r.masks is not None:
            from scipy.ndimage import binary_fill_holes, binary_dilation
            raw = [(int(c), m > 0.5, float(s)) for c, m, s in zip(r.boxes.cls.cpu().numpy(), r.masks.data.cpu().numpy(), r.boxes.conf.cpu().numpy())]
            ims = [m for c, m, _ in raw if c == 0]
            for c, m, s in raw:
                if c == 1:
                    # the model predicts the OM class as the envelope *ring*; GT is the filled region.
                    # Rings cut by the tile edge are not closed, so add the touching IM regions, then fill.
                    ring_d = binary_dilation(m, iterations=3)
                    for im_m in ims:
                        if (im_m & ring_d).sum() > 0.05 * im_m.sum():
                            m = m | im_m
                    m = binary_fill_holes(m)
                items.append((c, m, s))
        out.append(items)
    return out
