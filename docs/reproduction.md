# Reproduction guide

## Tables and figures

Install the [core environment](../requirements/core.txt) and the package with
`python -m pip install -e .` from the checkout. Run `gete-rebuild-tables`
and `gete-reproduce-figures`. To plot a subset, pass `--only 3 S4 S6`.
Use `--formats png pdf svg` to include vector exports. Both commands accept
`--output-dir`. Generated files inside the checkout go under `outputs/`.
For an installed package outside the checkout, set `GETE_TRANSPORT_ROOT` to
the data checkout.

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
