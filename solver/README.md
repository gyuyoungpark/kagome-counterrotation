# Finite-spin solver for the kagome clusters

This directory contains the solver and small-system checks for spin one on 48 and 60 sites. The calculations use J = F = 1, A = 6, h = 0.1 and cell phases (π/2, π). The backend resolves translations and the parity of the spin-deviation count.

## Source map

- `bulk_N48_N60_20261205/` contains the original two-word basis, sparse backend, preliminary selection and packed solver. The independent 12-site check imports `quantum_ed.py` and `check_kagome.py` from the parent directory. Their standalone examples use other parameters.
- `support/` contains the continuation code for overlap tracking, grouped residual sums, saved-vector checks and the extended matrix format. The original and extended versions of `solve.py` have different readers.
- `SOURCE_PROVENANCE.tsv` lists the source paths and SHA-256 digests before and after portability edits. The two origins correspond to `Kagome_N48_N60_Complete_Floor_PC_20261205.zip` and `Kagome_N48_N60_results.zip`, respectively. Six support scripts now resolve paths from their own locations. The workflow wrapper accepts only the three workflow commands below and omits the workstation reporting hook.

## Build and check

Use a fresh writable working copy on 64-bit little-endian Linux or WSL2 with Python 3.12, a C++17 compiler and Bash. The extensions use GCC-compatible OpenMP. Start in this directory and keep Python assertions enabled.

```sh
cd bulk_N48_N60_20261205
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
c++ -O3 -std=c++17 backend.cpp -o backend
bash complete_floor/build.sh
python validate.py
python complete_floor/validate_packed.py
```

These checks need no research checkpoints. They test the Hamiltonian, the six transition sources and residual partitions. For GPU use, install a CUDA-compatible CuPy build and run `python complete_floor/validate_cuda.py`.

## Large matrices

The largest response bases require extra coefficient bits. Keep the packer, shared library, Python readers and any `.codes` sidecar together. On CUDA systems, `python ../support/extended/install.py` tests both CPU and CUDA readers and replaces the working copies of the original tools after making backups. Run it once after the original build.

On a CPU-only system, use the following alternative in a fresh copy after the original validation. It installs the extended sources without invoking CuPy. The small packed test does not exercise the wide-index CUDA path.

```sh
cd complete_floor
cp ../../support/extended/packed_parallel.cpp packed_extended.cpp
c++ -O3 -std=c++17 -pthread -fopenmp packed_extended.cpp -o packed
c++ -O3 -std=c++17 -pthread -fopenmp -shared -fPIC packed_extended.cpp -o libpacked.so
cp ../../support/extended/solve.py ../../support/extended/cuda_solver.py .
cd ..
python complete_floor/validate_packed.py
```

Optionally run `python ../support/build_batch_audit.py` to build and validate a batched traversal against the reference. The wrapper detects this executable. The older row-parallel builder and the dispatcher for a separately installed reference executable are included for provenance.

## Continuing a calculation

The original checkpoints, packed matrices, basis files and vectors are separate. The source tree alone cannot replay the archived runs. Preliminary calculations use `python run.py solve --help`. To rebuild the starting spaces, place matching JSON and NPZ checkpoint pairs at `results/N48_A6/stage_003.{json,npz}` or `results/N60_A6/stage_005.{json,npz}`. The 48-site run resumed from its saved step-zero basis and vectors with three response poles. A new reconstruction would use `python complete_floor/prepare.py 48 --checkpoint 3` and a three-pole solve.

The following example starts the 60-site calculation and performs one enlargement. Check available memory and disk space before each stage. Use separate output directories if settings change, since the solver reuses existing eigenpairs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
old=complete_floor/N60_full6_7
new=complete_floor/N60_full6_7_round1
python complete_floor/prepare.py 60 --checkpoint 5
python complete_floor/solve.py "$old" --poles 4 --threads 8
python ../support/track.py stage:60:5 "$old"
python ../support/run_targeted.py advance.py "$old" "$new" --buckets 16 --add-per-bucket 60000 --threads 8
python complete_floor/solve.py "$new" --poles 4 --threads 8
python ../support/track.py "$old" "$new"
python ../support/run_targeted.py probe.py "$new" --parents 3000 --threads 8
python ../support/audit_decision.py "$new"
```

The default solver uses the CPU. For a GPU ground state, run `solve.py` with `--which ground --engine cuda` before the normal CPU command. The overlap assignment selects distinct columns and writes `tracked_indices.json`. Check the energy window and any additional candidate peaks before continuing.

If the decision is `requires_more_buckets`, run the zero-threshold test on the same basis.

```sh
python ../support/run_targeted.py audit.py "$new" --buckets 64 --start 0 --stop 64 --threshold 0 --mode both --threads 8
python ../support/audit_decision.py "$new"
```

The wrapper checks every four blocks and stops if the lower bounds already exclude disjoint intervals. Only a full partition supplies exterior upper bounds. If the intervals appear disjoint, the wrapper rechecks the stored vectors. The final decision includes the internal residuals and packing allowance. The test bounds eigenvalue locations and gives no error estimate for spectral weights.
