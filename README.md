# GeTe heat transport

This repository accompanies *Collapse of Heat Transport Anisotropy and Collective
Orientational Decorrelation in GeTe*. It contains GeTe simulation inputs,
archived transport and structure data, reference figures, and Python workflows
for reconstructing the tables and plots in the first revision of PRB BX15432.

## Layout

| Directory | Contents |
| --- | --- |
| [data](data/) | Numerical data, force constants, structure models, and benchmark records |
| [simulations](simulations/) | GPUMD inputs, NEP potential, [VASP and LOBSTER inputs](simulations/vasp_pbe_check/README.md) and the LAMMPS benchmark plugin |
| [figures](figures/) | Reference PNGs, numbered to match the manuscript |
| [src/gete_transport](src/gete_transport/) | Table, plotting, simulation preparation, and postprocessing modules |
| [requirements](requirements/) | Pinned analysis and optional calculation environments |
| [tests](tests/) | Data integrity, table, case preparation, and documentation tests |

## Manuscript figure and table index

The [17 reference PNGs](figures/) use the final numbering and 600 dpi.
Run `gete-reproduce-figures --only LABEL` for any of the 14 Matplotlib figures.
The `gete-rebuild-tables` command collects the numerical tables under
`outputs/tables/`. OVITO inputs and rendering details are described in the
[reproduction guide](docs/reproduction.md#ovito-structure-panels).

| Item | Data and workflow |
| --- | --- |
| Fig. 1 | [HNEMD tensor conductivity](data/hnemd/), `--only 1` |
| Fig. 2 | [PJT order and replica dynamics](data/pjt/), `--only 2` |
| Fig. 3 | [Fixed-metric conductivity and order](data/fixed_metric/), `--only 3` |
| Fig. 4 | [GKMA](data/gkma/) and [eigenvectors](simulations/gpumd/gkma/), `--only 4` |
| Fig. S1 | [HNEMD running conductivities](data/hnemd/raw/), `--only S1` |
| Fig. S2 | [Rhombohedral unit cell and slab](data/structures/), OVITO |
| Fig. S3 | [GKMA running integrals](data/gkma/processed/), `--only S3` |
| Fig. S4 | [Transverse displacement spectra](data/displacement_spectra/), `--only S4` |
| Fig. S5 | [Volume-matched cells and local Ge vectors](data/structures/), OVITO |
| Fig. S6 | [Signed eigenvalue distributions](simulations/gpumd/gkma/), `--only S6` |
| Fig. S7 | [Paired and folded-wave-vector projections](data/reprojection/), `--only S7` |
| Fig. S8 | [VACF envelopes](data/vacf/), `--only S8` |
| Fig. S9 | [Finite-wave-vector mode](data/structures/) and [projected spectrum](data/gkma/), OVITO and archived composite |
| Fig. S10 | [Static NEP pair substitutions and cutoff scan](data/static_pair_decomp/), `--only S10` |
| Fig. S11 | [PBE stiffness, commensurate modes and electronic response](data/pbe_dft_check/), [inputs](simulations/vasp_pbe_check/), `--only S11` |
| Fig. S12 | [Group velocities, half-linewidths and lifetimes](data/force_constants/), `--only S12` |
| Fig. S13 | [Effective phonon dispersions and two-species participation](data/force_constants/), `--only S13` |
| Table S1 | [HNEMD tensor conductivities](data/hnemd/tensor_transport.csv), `table_s1_tensor_transport.csv` |
| Table S2 | [Production timings and throughput](data/benchmark/), `table_s2_benchmark.json` |
| Table S3 | [Nine-temperature GKMA sectors](data/gkma/modal_summary.csv), `table_s3_modal_summary.csv` |
| Table S4 | [Directional GK and GKMA](data/directional_gk/), `table_s4_directional_gk.json` |
| Table S5 | [Signed-frequency counts](data/gkma/signed_frequency_counts.csv), `table_s5_signed_frequency_counts.csv` |
| Table S6 | [NEP](data/static_pair_decomp/) and [PBE](data/pbe_dft_check/) at fixed 550 K metric, `table_s6_nep_pbe_response.json` |

## Quick start

Use a Python 3.12 environment from this checkout.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/core.txt
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
make tables
make figures
make test
make lint
```

Read the [reproduction guide](docs/reproduction.md), [data dictionary](docs/data_dictionary.md)
and [methodology notes](docs/methodology_notes.md) for commands, units and statistical conventions.

## Citation and licensing

Use [CITATION.cff](CITATION.cff) to cite the repository and the accompanying study.
Python code uses MIT and numerical data use CC BY 4.0. The
[LAMMPS plugin](simulations/lammps_benchmark/README.md) uses GPL-2.0-or-later.
See [LICENSE](LICENSE) for scope and terms.
