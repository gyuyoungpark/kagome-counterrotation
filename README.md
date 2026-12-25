# Local counterrotation in spin-1 kagome clusters

Data and code for *Shared local counterrotation in two transitions of spin-1 kagome clusters* by Gyuyoung Park, Korea Institute of Science and Technology. The calculation uses J = F = 1, A = 6, h = 0.1 and the two cell phases (π/2, π). The final bases are step 28 for 48 sites and step 61 for 60 sites.

## Comparing the polarization on B

The reference is the middle mode of the normal-ordered spin-1 harmonic Hamiltonian. L and H are the lower and higher tracked lines. U is the next computed line above H. We retain the raising and lowering amplitudes on B, normalize each complex pair, and take the squared modulus of their inner product. Each column compares a transition with the same reference. This differs from the overlap of L with H.

| Sites | SW vs L | SW vs H | SW vs U |
|---|---:|---:|---:|
| 48 | 0.997665 | 0.997226 | 0.093666 |
| 60 | 0.996210 | 0.994256 | 0.095360 |

[Full precision values](data/B_only_SW.csv) include the corresponding six-component results. The simultaneous fit to distinct harmonic modes uses relative amplitudes and phases across all three sublattices. The angular comparison on B alone cannot determine that bound.

## Reproduce the analysis

Use a fresh copy of this repository, with the repository root as the working directory. Keep Python assertions enabled. To check the saved records with the Python standard library, run

```sh
python -B verify_results.py
```

To regenerate the numerical comparisons and figures, use Python 3.12 with NumPy 2.x and Matplotlib. Run these commands in order. They update derived files in the working copy.

```sh
python -B analysis/compare.py
python -B analysis/harmonic_sectors.py
python -B analysis/polarization.py
python -B analysis/revision_checks.py
python -B verify_results.py
python -B analysis/figures.py
```

- [Harmonic and finite-spin profiles](analysis/comparison.json) record the complex amplitudes in sublattice order A, B, C with raising first. The normal-ordered reference and leading spin-wave calculation are separate.
- [Polarization](analysis/polarization.json) contains the overlap of the Ritz pair, the neighboring-line control, the joint fit bound and the field `vs_middle_SW`. The last field records the comparison in the table.
- [Spin content](analysis/sector_weights.json), [source projections](analysis/source_projection.json) and [signed overlaps](analysis/sector_gram.json) distinguish occupation probabilities from contributions to the inner product.
- [Basis history](data/enlargements.csv) contains 91 bases including the two starting bases. [Initial weights](data/initial_N60.csv) also include the preliminary 60-site pair.
- [Exterior norms](data/external_blocks.csv) cover one ground vector and two response vectors for each cluster. On 48 sites the complete 64-block sums give disjoint residual intervals. On 60 sites the 24-block lower bounds already sum to more than the spacing. The individual peak energies and weights stabilize on both clusters. The residual test certifies distinct eigenvalues only for 48 sites.

## Scope of the solver release

The [finite-spin source tree](solver/README.md) contains the C++ backend, Python drivers, validation programs and extended storage routines. The [numerical record](REPRODUCIBILITY.md) describes the starting bases and solver settings. The [source manifest](solver/SOURCE_PROVENANCE.tsv) identifies portability edits relative to the original files.

The checks above use archived transition amplitudes, projections and residual block norms. The original checkpoints, large basis files, packed matrices and Ritz vectors are held separately. Exact replay of the large runs and fresh sums over individual spin configurations require those files. The corresponding author handles inquiries about these inputs.

## Citation

Gyuyoung Park, *Data and code for shared local counterrotation in two transitions of spin-1 kagome clusters*, [version 1.0.0](https://github.com/gyuyoungpark/kagome-counterrotation/tree/v1.0.0) (2026).

This work was supported by the Korea Institute of Science and Technology (KIST) Institutional Program (Project No. 26E0031).
