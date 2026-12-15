# Reproduction guide

## Tables and figures

Install the [core environment](../requirements/core.txt) and the package with
`python -m pip install -e .` from the checkout. Run `gete-rebuild-tables`
and `gete-reproduce-figures`. To plot a subset, pass `--only 3 S4 S6`.
Use `--formats png pdf svg` to include vector exports. Both commands accept
`--output-dir`. Generated files inside the checkout go under `outputs/`.
For an installed package outside the checkout, set `GETE_TRANSPORT_ROOT` to
the data checkout.

For the first revision of PRB BX15432 the [index](../README.md#manuscript-figure-and-table-index)
maps each figure and Table S1–S6 to its input and output name. The table
command leaves the source filenames in `data/` unchanged. The figure
command renders four main figures and ten supplemental figures in sequence.
Its descriptive filenames include the manuscript number. Use the following
commands from the checkout to verify the archive and reproduce Sec. S7.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
shasum -a 256 -c data/checksums.sha256
gete-rebuild-tables
gete-reproduce-figures --only S10 S11
gete-reproduce-figures --only S12 S13
```

The [checksum list](../data/checksums.sha256) covers all 400 files under
`data/` other than the list itself, 17 reference PNGs and 305 existing
simulation inputs. The [PBE manifest](../data/pbe_dft_check/manifest.json)
adds the individual hashes of 330 input files relative to
`simulations/vasp_pbe_check/`. Run `make test` to verify both levels,
including the Cartesian displacements and the 80-case inventory.

## Static NEP pair decomposition

[Fig. S10](../figures/fig_s10.png) reads the [pair tables](../data/static_pair_decomp/)
at h = 0.005 Å. Panel (b) uses the signed projection of the second ordered
branch at (0,0,1)/7 for the final group. Panel (d) uses physical distances
on a linear axis. For Table S6 and Fig. S11, select h = 0.01 Å for both models.

The eight dense Hessian intermediates are omitted. To reconstruct them with
the [NEP potential](../simulations/potentials/nep.txt), use these steps.

1. Read the native [550 K](../simulations/vasp_pbe_check/geometry/550.xyz)
   and [585 K](../simulations/vasp_pbe_check/geometry/585.xyz) primitive
   cells. Cross their two metrics with their two fractional Ge/Te bases.
   For metric M and sites T, place each atom at `(R + b_T) @ cell_M`
   for integer R in the 7×7×7 lattice. Keep the original atom order in
   the [550 K](../simulations/gpumd/gkma/550K/model.xyz) or
   [585 K](../simulations/gpumd/gkma/585K/model.xyz) model for metric M.
   Each periodic cell has 686 atoms. Keep both the cell and reference sites fixed.
2. Evaluate static NEP forces at Cartesian displacements ±h for h = 0.005
   and 0.01 Å. Form each Hessian column as `[F(−h) − F(+h)]/(2h)`
   in eV Å⁻². Translation symmetry allows the six primitive columns to be
   tiled over the lattice. Symmetrize reciprocal blocks and divide by
   `sqrt(m_i m_j)` using Ge 72.630 and Te 127.603 amu. Project out the
   three mass-weighted translations at Γ.
3. Fourier transform the blocks on the 7³ commensurate mesh, using
   `exp(2πi q·R)` for fractional q. Check the six signed frequencies
   against `q_modes.csv` and the threshold ranks against
   [summary.json](../data/static_pair_decomp/summary.json). At −0.20 THz,
   550 → 585 K sites give ranks 109 → 211 in the 550 K cell and 109 → 217
   in the 585 K cell. Follow the [pair conventions](methodology_notes.md#static-pairs-and-pbe-response)
   when replacing blocks or changing cutoffs.

## Fixed-metric PBE check

[Table S6](../data/pbe_dft_check/) and [Fig. S11](../figures/fig_s11.png)
use the 550 K metric for both endpoint geometries. The CPU workflow needs
only the archived data. To repeat the electronic calculations, follow the
[VASP, Phonopy and LOBSTER instructions](../simulations/vasp_pbe_check/README.md).

Use the 54-atom periodic blocks for stiffnesses and the 14-atom
commensurate cell for signed frequencies and polarization overlap.
The two primitive responses on 20³ and 24³ meshes quantify convergence.
The table uses 24³ response tensors and averages each triplet of equivalent
s/p contacts on the 4001-point grid. Inspect the full-precision values in
`outputs/tables/table_s6_nep_pbe_response.json`. The PBE longitudinal
and transverse loss/gain ratios round to 6.97 and 2.77.

As an independent check, the tests project the 54-atom blocks onto the
three short-bond vectors and their three long-bond counterparts at both
steps. They also diagonalize the 14-atom cell's 6×6 dynamical matrix at
the target q and project the full 20³ and 24³ response tensors along
the polar axis. All three checks run on the archived arrays.

## GPUMD cases

```sh
gete-prepare-case --list
gete-prepare-case --case B/570K/traj_01
cd outputs/runs/B/570K/traj_01
gpumd
```

Prefixes A, B, C, D and VACF denote HNEMD, native PJT, fixed-metric,
GKMA and VACF respectively. The assembler copies the effective inputs and
records each source SHA-256 in `input_sources.json`. Pass `--case all`
to assemble every case. Existing case directories are refused. GPUMD
requires CUDA and support for the commands in the supplied `run.in`.
The archive does not record the GPUMD commit or CUDA build for every run.

## Trajectory analysis

From the repository root, with newly generated trajectories:

```sh
python -m gete_transport.postprocess.pjt outputs/runs/B/585K/traj_01
python -m gete_transport.postprocess.gkma outputs/runs/D/585K --traj 1
python -m gete_transport.postprocess.gkma outputs/runs/D/585K --combine
python -m gete_transport.postprocess.gkma outputs/runs/D/585K --validate
python -m gete_transport.postprocess.displacement --case all --source-root outputs/runs --output-dir outputs/displacement
```

Process each GKMA replica with `--traj N` before combining. PJT analysis also
accepts fixed-metric cases. Generate position and modal heat-current trajectories
with GPUMD before running these commands. A full GKMA trajectory requires
roughly 12 GB for the heat-current output.

## Force constants and eigenvectors

Install [force-constant dependencies](../requirements/force_constants.txt).
Prepare the displacement cases, run GPUMD in each generated
`force_eval/structure_XXXX/` directory, then fit and export.

```sh
python -m gete_transport.force_constants.prepare --temperature 585 --output-dir outputs/fc_585K
python -m gete_transport.force_constants.extract_forces outputs/fc_585K
python -m gete_transport.force_constants.extract_ifcs outputs/fc_585K --n-jobs 1
python -m gete_transport.force_constants.convert_fc_to_hdf5 outputs/fc_585K
python -m gete_transport.force_constants.convert_eigenvectors data/force_constants/585K/fc2.hdf5 simulations/gpumd/gkma/585K/model.xyz outputs/eigenvector_585K.in
```

The fit uses all 500 force evaluations and requires substantial memory.
Keep each GKMA trajectory paired with the eigenvector basis used to generate it.

Fig. S12 uses one row of three panels. The group velocities use all nine
temperatures. The linewidth and lifetime panels use 300, 400, 500, 600, 700
and 800 K. The CLI records selection counts in `fig_s12_retention_counts.json`.
Fig. S13 uses the nine temperature-specific dispersions and eigenvectors.

For three-phonon linewidths, create a separate Python 3.12 environment
with [linewidth dependencies](../requirements/linewidths.txt) and install the
package there with `python -m pip install --no-deps -e .`. The linewidth
calculation and figure workflow use different Phonopy versions.

```sh
python -m gete_transport.force_constants.linewidths --temperature 300 --output-dir outputs/linewidth_check_300K --check-inputs
```

Omit `--check-inputs` and choose a fresh output directory to calculate
scattering.

## OVITO structure panels

The [structure inputs](../data/structures/) use angstrom coordinates.
For Fig. S2, load `alpha_GeTe_R3m_unitcell.vasp` or
`alpha_GeTe_R3m_slab.xyz` and show the Ge and Te sublattices and the cell
orientation. For Fig. S5, load the 432-atom cubic and rhombohedral cells
and overlay the corresponding `*_ge_dipoles.xyz` vectors. For Fig. S9(a),
load `neg_mode99_585K_686.xyz` and display the eigenmode vectors. The
reference Fig. S9 also includes a projected spectrum in panel (b).

## LAMMPS benchmark

See [benchmark setup](../simulations/lammps_benchmark/README.md) for the
model generator, plugin build command and timing templates.
