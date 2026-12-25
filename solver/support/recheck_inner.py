"""Verify residuals of the vectors read back from the recovery files."""

import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits


FLOOR = (Path(__file__).resolve().parents[1] / "bulk_N48_N60_20261205" / "complete_floor")
sys.path.insert(0, str(FLOOR))
from prepare import atomic_json
from solve import Packed


def verify(folder, label, indices):
    stem = folder / label
    data = json.loads((folder / f"{label}.e.json").read_text())
    op = Packed(stem, 8)
    n = len(data["energies"])
    vectors = np.memmap(folder / f"{label}.v", np.complex64, "r", shape=(op.n, n))
    residuals = {}
    for j in indices:
        v = vectors[:, j].astype(np.complex128)
        v /= np.linalg.norm(v)
        energy = data["energies"][j]
        product = op.multiply(v, np.complex128)
        residuals[j] = float(np.linalg.norm(product - energy * v))
    return residuals


folder = Path(sys.argv[1])
indices = json.loads((folder / "probe_3000.json").read_text())["indices"]
with threadpool_limits(limits=1):
    out = {"ground": verify(folder, "ground", [0]), "response": verify(folder, "response", indices)}
atomic_json(folder / "verified_inner.json", out)
print(out)
