"""1.3 data access. Pickles are loaded with a restricted unpickler that only resolves numpy array
reconstruction and builtin containers (no arbitrary callables), so untrusted files cannot execute code."""
import pickle, glob, os
import numpy as np

D = "work/data/1.3_forensics/gdrive"
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
           ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
           ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("collections", "OrderedDict")}


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_trace(path):
    with open(path, "rb") as f: return Safe(f).load()


def traces():
    out = {}
    for p in sorted(glob.glob(f"{D}/*decision_trace_*.pkl")):
        out[os.path.basename(p)[:-4]] = load_trace(p)
    return out


def afm():
    from igor2 import binarywave
    w = np.array(binarywave.load(f"{D}/scan_main_0000.ibw")["wave"]["wData"])
    return np.moveaxis(w, -1, 0)   # (6, 256, 256): Height, Amp1, Amp2, Phase1, Phase2, Frequency
