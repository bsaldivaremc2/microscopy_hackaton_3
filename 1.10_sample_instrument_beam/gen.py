"""Labelled sample / instrument series from the twin at the case settings (non-beam cases only: au, si, sto,
gr 80 kV, bio < 1.2 e/A2/s). Optics are randomised (corrector on/off, defocus -120..-5 nm) because the case settings are not published.
Each series: 5 frames, 2 s apart (40 x 50 ms steps), the stage moved by a logged
amount resampled from a real case of the same specimen, frames cropped to the central 112 px at the case pixel size, Poisson noise at the case's
counts per pixel added later in training. Instrument variants: focus step, astigmatism step, unlogged drift
(steady or a jump), detector defect (hot pixels or a column of different gain, from frame k or all along)."""
import json, os, sys
import numpy as np
D = "work/repos"
os.environ.setdefault("TEMVIEW_ROOT", f"{D}/TEM-view"); sys.path.insert(0, f"{D}/TEM-view-hackathon-2026/kit")
import common as C

KINDS = ["sample", "focus", "astig", "drift", "detector"]


def crop(im):
    return im[56:168, 56:168]                          # the cases look like full-resolution 112-px crops


def series(tem, c, kind, rng, logs):
    sp = c["specimen"]; fov = C.FOV.get(sp, 10.0)
    tem.set(mode="tem", specimen=sp, kV=int(c["kV"]), fov_nm=2 * fov, dose=float(c["dose_e_per_A2_per_s"]),
            corrector=bool(rng.random() < 0.5))
    if sp != "bio": tem.set(defocus_nm=float(rng.uniform(-120, -5)))   # domain randomisation: the case optics are unknown
    tem.aberrations(A1=(0, 0))
    try: tem.fresh_specimen()
    except Exception: pass
    df0 = tem.state()["defocus_nm"]
    tem.move(float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20)))
    log = logs[rng.integers(len(logs))] * rng.uniform(0.5, 1.5) * (1 if rng.random() < 0.5 else -1)
    k0 = int(rng.integers(1, 5)); info = dict(kind=kind, k=k0)
    drift_v = rng.uniform(0.1, 0.6) * fov / 10 * np.array([np.cos(t := rng.uniform(0, 2 * np.pi)), np.sin(t)])
    jump = drift_v * rng.uniform(1.5, 4)
    frames, logged = [], []
    for k in range(5):
        if k:
            d = log[k] - log[k - 1]; extra = np.zeros(2)
            if kind == "drift":
                extra = drift_v if info.setdefault("mode", "steady" if rng.random() < 0.5 else "jump") == "steady" else (jump if k == k0 else 0 * jump)
            tem.move(float(d[0] + extra[0]), float(d[1] + extra[1]))
        if kind == "focus" and k == k0:
            info["ddf"] = float(rng.choice([-1, 1]) * rng.uniform(5, 60) * (10 if sp == "bio" else 1))
            tem.set(defocus_nm=df0 + info["ddf"])
        if kind == "astig" and k == k0:
            info["A1"] = float(rng.uniform(5, 40) * (10 if sp == "bio" else 1)); tem.aberrations(A1=(info["A1"], float(rng.uniform(0, 180))))
        im = tem.acquire(steps=40 if k else 1).image.astype(np.float64)
        frames.append(crop(im)); logged.append(log[k])
    return np.array(frames, np.float32), np.array(logged, np.float32), info


def main(start, n, seed):
    import temview_kit as tk
    tem = tk.connect(); rng = np.random.default_rng(seed); os.makedirs(C.SYN, exist_ok=True)
    pool = [c for c in C.CASES if not C.beam_rule(c)]
    logs = {}
    for c in C.CASES:
        logs.setdefault(c["specimen"], []).append(C.load(c)[1])
    for i in range(start, start + n):
        f = f"{C.SYN}/s_{i:05d}.npz"
        if os.path.exists(f): continue
        c = pool[rng.integers(len(pool))]; kind = KINDS[0] if rng.random() < 0.5 else KINDS[1 + rng.integers(4)]
        fr, lg, info = series(tem, c, kind, rng, logs[c["specimen"]])
        np.savez(f, frames=fr, stage_nm=lg, case=c["case"], kind=kind, info=json.dumps(info))
        if i % 100 == 0: print(i, flush=True)


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:4]))
