# Numerical provenance

## What can be reproduced

The [versioned repository](https://github.com/gyuyoungpark/kagome-counterrotation/tree/v1.0.0) includes numerical records, analysis scripts and solver sources. The analysis commands in the README reproduce the harmonic controls, polarization overlaps and figures from archived inputs. The B-only comparison uses both complex amplitudes on B for the normal-ordered middle harmonic mode and each transition, with a separate normalization for every pair. The six values appear in [B_only_SW.csv](data/B_only_SW.csv).

The original checkpoint archives and large basis, matrix and vector files are stored separately. They are needed to repeat the large diagonalizations, the configuration sums and the exterior enumeration. The [solver manifest](data/solver_manifest.json) records checksums of the original input and run archives and selected members. The [source map](https://github.com/gyuyoungpark/kagome-counterrotation/tree/v1.0.0/solver/SOURCE_PROVENANCE.tsv) also records the digests of the portable copies. The original and extended readers use different formats for large column indices.

## Starting spaces and target selection

The input programs use the energy origin of the fully aligned product state, with diagonal expectation value −N(2J + A + h). The same shift cancels in excitation energies and spacings.

For step zero, `complete_floor/prepare.py` took the union of all translation-compatible orbits through six even or seven odd spin deviations with the checkpoint arrays `next_ground` and `next_response`, respectively. These arrays include configurations chosen for the next enlargement of the preliminary basis. The dimensions below distinguish the preliminary response calculation from the augmented starting space. Each sum gives the complete low-deviation count plus the number of distinct retained configurations above the cutoff.

| Sites | Input checkpoint | Preliminary odd dimension | Step-zero even dimension | Step-zero odd dimension |
|---|---|---:|---:|---:|
| 48 | N48_A6/stage_003.npz | 527,417 | 1,391,845 + 82,767 | 10,482,601 + 22,422 |
| 60 | N60_A6/stage_005.npz | 1,217,903 | 4,046,541 + 227,797 | 37,535,416 + 128,738 |

The initial selector required 9.15 < E/J < 10.40, positive circularity on A and C, negative circularity on B, and absolute B⁺ weight above 10⁻⁷. It retained up to two eligible lines with the largest B⁺ weights and ordered them by energy. For N60 the tracking record includes the preliminary pair matched to step zero. This comparison precedes the 61 successive enlargements. N48 starts from the supplied step-zero vectors. Each subsequent assignment maximized the sum of squared overlaps for distinct new columns. The tracked indices determined which two exterior residuals drove the next response-space selection.

## Diagonalization

The setup logs record CPython 3.12 wheels for NumPy 2.5.5, SciPy 1.18.1 and cupy-cuda12x 14.2.0. These versions describe the continuation environment. The supplied checkpoints predate this setup.

Both final response calculations used SciPy `eigsh` on the CPU with `k=4`, `which='SA'`, `ncv=11`, `tol=1e-6`, and `maxiter=1300`. The single initial vector was the sum of the preceding four response vectors embedded in the enlarged basis. For the final ground states the initial vector was the embedded preceding ground vector. The table lists the ground-state solver settings from the execution records and solver sources.

| Sites | Final step | Ground solver | k | which | ncv | tol | maxiter |
|---|---|---|---:|---|---:|---:|---:|
| 48 | 28 | CuPy eigsh | 1 | SA | 16 | 2 × 10⁻⁶ | 1500 |
| 60 | 61 | SciPy eigsh | 1 | SA | 7 | 10⁻⁶ | 1300 |

The iteration used complex single precision. The solver normalized each vector in complex double precision and evaluated its Rayleigh quotient and internal residual before writing the vector in complex single precision. The N48 interval test used the separate read-back check in `data/verified_inner_48.json`.

## Storage and residual checks

The 58,465,043- and 147,801,658-dimensional final response spaces require 26 and 28 column-index bits, respectively. The latter format places two extra coefficient-code bits per entry in a separate file. In small-system tests the extended packer reproduced the legacy representation byte for byte in ordinary mode. Forced extended packing reproduced reference matrix-vector products on both the CPU and GPU. Batched exterior sums were tested against the serial implementation. See the validation logs identified in the manifest.

Each enlargement used 16 partitions, a parent threshold of 2 × 10⁻⁷ and at most 60,000 new coordinates per partition per target. The final residual calculations instead used 64 partitions and zero parent threshold. The archived norms cover 64 partitions for each N48 vector and 24 for each N60 vector. The N60 partial sums provide lower bounds only. These checks establish numerical consistency of the stored results within the scope stated in the manuscript.
