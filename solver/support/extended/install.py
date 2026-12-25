"""Validate and install the larger column-index format without rewriting existing data."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


HERE = (Path(__file__).resolve().parents[2] / "bulk_N48_N60_20261205" / "complete_floor")
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
COMPILER = ["c++", "-O3", "-march=native", "-std=c++17", "-pthread", "-fopenmp"]


def checked_run(*args):
    subprocess.run(list(map(str, args)), check=True)


def load_kernel(library):
    text = (WORK / "solve.py").read_text()
    old = "str(HERE/('libpacked.dylib' if sys.platform=='darwin' else 'libpacked.so'))"
    assert text.count(old) == 1
    namespace = {"__name__": "packed_validation"}
    exec(compile(text.replace(old, repr(str(library))), str(WORK / "solve.py"), "exec"), namespace)
    return namespace["Packed"]


def validate(Packed, workspace, executable, forced):
    import cupy as cp

    namespace = {"__name__": "cuda_validation"}
    source = WORK / "cuda_solver.py"
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    CudaPacked = namespace["CudaPacked"]

    legacy = HERE / "packed"
    basis = workspace / "basis"
    old, normal, wide = [workspace / label for label in ("old", "normal", "wide")]
    checked_run(legacy, "seed", 4, 1, 2, 1, 1, 5, basis)
    for binary, prefix in ((legacy, old), (executable, normal), (forced, wide)):
        checked_run(binary, "packed", 4, 1, 2, 1, basis, 6, ".1", prefix)
    for suffix in (".pack", ".p", ".diag", ".values", ".m", ".bits"):
        assert Path(str(old) + suffix).read_bytes() == Path(str(normal) + suffix).read_bytes()
    print("Legacy 32-bit matrix remains byte-identical.", flush=True)

    reference, extended = Packed(old, 2), Packed(wide, 2)
    assert extended.bits == 28 and len(extended.coeff) > 16
    assert np.any(extended.codes)
    rng = np.random.default_rng(6027)
    vector = rng.standard_normal(reference.n) + 1j * rng.standard_normal(reference.n)
    vector /= np.linalg.norm(vector)
    for dtype in (np.complex64, np.complex128):
        np.testing.assert_array_equal(extended.multiply(vector, dtype), reference.multiply(vector, dtype))
    actual = cp.asnumpy(CudaPacked(extended).multiply(cp.asarray(vector)))
    np.testing.assert_allclose(actual, reference.multiply(vector, np.complex64), rtol=2e-6, atol=2e-6)
    print("Forced extended packing reproduces the archived Hamiltonian matvec on CPU and CUDA.", flush=True)

    # On the first larger production basis, five coefficient bits fit in a word.
    # This pattern includes codes above 31 and a partially filled final sidecar byte.
    n = 41
    columns = np.roll(np.arange(n, dtype=np.uint32), 1)
    codes = np.arange(n, dtype=np.uint32)
    prefix = workspace / "single_bit"
    np.arange(n + 1, dtype=np.uint64).tofile(str(prefix) + ".p")
    (columns | ((codes & 31) << 27)).tofile(str(prefix) + ".pack")
    np.zeros(n, dtype=np.float64).tofile(str(prefix) + ".diag")
    values = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
    values.tofile(str(prefix) + ".values")
    np.asarray([27], dtype=np.int32).tofile(str(prefix) + ".bits")
    np.packbits((codes >> 5).astype(np.uint8), bitorder="little").tofile(str(prefix) + ".codes")
    operator = Packed(prefix, 2)
    x = vector[:n]
    np.testing.assert_allclose(operator.multiply(x, np.complex128), values * x[columns],
                               rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(cp.asnumpy(CudaPacked(operator).multiply(cp.asarray(x))),
                               (values * x[columns]).astype(np.complex64), rtol=2e-6, atol=2e-6)
    print("27-bit column encoding decodes all 41 coefficient types on CPU and CUDA.", flush=True)


def main():
    if (HERE / "packed_before_extended").exists():
        raise FileExistsError("Extended packer was already installed")
    original = (WORK / "packed_parallel.cpp").read_text()
    test_line = "int bits=1;while((uint64_t(1)<<bits)<n)bits++;"
    assert original.count(test_line) == 1
    production_source = HERE / "packed_extended.cpp"
    test_source = HERE / "packed_extended_test.cpp"
    production_source.write_text(original)
    test_source.write_text(original.replace(test_line, "int bits=28;"))
    try:
        with tempfile.TemporaryDirectory(prefix="extended_", dir=HERE) as temp:
            stage = Path(temp)
            executable, forced, library = [stage / name for name in ("packed", "forced", "libpacked.so")]
            checked_run(*COMPILER, production_source, "-o", executable)
            checked_run(*COMPILER, test_source, "-o", forced)
            checked_run(*COMPILER, "-shared", "-fPIC", production_source, "-o", library)
            validate(load_kernel(library), stage, executable, forced)
            for name in ("solve.py", "cuda_solver.py"):
                compile((WORK / name).read_text(), name, "exec")
                shutil.copy2(WORK / name, stage / name)
            for name in ("libpacked.so", "solve.py", "cuda_solver.py", "packed"):
                os.link(HERE / name, HERE / (name + "_before_extended"))
            for name in ("libpacked.so", "solve.py", "cuda_solver.py", "packed"):
                (stage / name).replace(HERE / name)
            print("Extended encoder and validated CPU/CUDA readers installed.", flush=True)
    finally:
        test_source.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
