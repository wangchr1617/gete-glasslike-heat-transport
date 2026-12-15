# Data definitions

Units: temperature K; conductivity and its error W m⁻¹ K⁻¹; ordinary frequency
THz; time ps; displacement Å. `_A` denotes angstrom. Scientific definitions and
analysis protocols are given in the manuscript and Supplemental Material.

## HNEMD and PJT

Table S1 reports the native HNEMD tensor at 17 temperatures.

| Field or file | Definition |
| --- | --- |
| `kappa_parallel`, `kappa_perpendicular` | κzz, κxx; κyy=κxx is assumed |
| `kappa_trace` | `(κparallel + 2κperpendicular)/3` |
| `anisotropy_ratio` | `κparallel/κperpendicular` |
| HNEMD `*_sem` | Sample SEM of ten 1 ns block means, `ddof=1` |
| `kappa.out` | Five columns: z-driven diagonal is column 5; x-driven diagonal is columns 1+2 |
| `mean_local_pjt_A` | Time-mean local amplitude, Å |
| `mean_collective_order_ratio` | Time mean of `|Q(t)|/A(t)`, dimensionless |
| `order_timeseries.csv` | Time, amplitude, collective-vector components and order parameters |
| `correlation.csv` | Raw/connected local and connected collective correlations |
| `*_relaxation_time_ps` | Initial positive-lobe integral, ending before the first non-positive sample |
| `spectrum.csv` | Local-coordinate power and density normalized over 0–5 THz |

PJT summary errors use SEM across independent replicas. Single-trajectory
`sem_` fields have a different sampling unit. Overlapping spectral windows
are not independent replicas. Legacy HNEMD errors are identified in
[methodology notes](methodology_notes.md).

## GKMA arrays

Table S3 sums the modal contributions over three signed-frequency sectors.

`data/gkma/processed/<T>K/modal_results.npz` contains:

| Array family | Shape / meaning |
| --- | --- |
| `metadata_json`, `schema_version`, `n_trajectories` | Sampling, units and schema |
| `trajectory_indices`, `input_sha256_json`, `input_line_count` | Replica IDs and source-file checks |
| `kappa_total_xyz_values` | `(10,3)`, replica-level endpoint conductivities |
| `kappa_diagonal_xyz_values`, `kappa_cross_xyz_values` | `(10,3)`, self/cross terms |
| `kappa_total_xyz_mean`, `kappa_total_xyz_sem` | `(3,)`, component means and SEMs |
| `kappa_total_scalar_values` | `(10,)`, replica trace means |
| `kappa_total_scalar_mean`, `kappa_total_scalar_sem` | Scalar mean and SEM |
| `kappa_mode_total_xyz_mean`, `kappa_mode_total_xyz_sem` | `(2058,3)`, modal contributions |
| `running_kappa_total_xyz_mean`, `running_kappa_total_xyz_sem` | `(3,1000)`, 0.05–50 ps integrals |
| `mode_sum_relative_error_values` | `(10,)`, numerical consistency checks |

`eigenvector.in` stores little-endian float32 signed squared angular
frequencies, followed by eigenvectors ordered mode → direction → atom.
Signed ordinary frequency is `sign(λ)*sqrt(abs(λ))/(2π)`; its sign labels
quadratic curvature. Frequency-density bins are 0.10 THz wide.

Componentwise or per-mode SEMs require covariance information to form scalar
or sector SEMs; do not treat them as independent errors.

## Supplemental arrays

| File | Layout / units |
| --- | --- |
| `data/displacement_spectra/*/transverse_spectra.npz` | q=(1,0,0), relative Ge–Te b/c components; all replicas retained |
| `time_ps`, `relative_transverse_amplitude` | `(5000,)`, `(5000,2)`; complex amplitudes in Å |
| `q_inverse_angstrom`, `reciprocal_supercell_indices`, `polarization_axes` | Wavevector and polarization metadata |
| `frequency_20ps_THz`, `frequency_50ps_THz` | `(501,)`, `(1251,)`; frequency grids |
| `transverse_psd_20ps`, `transverse_psd_50ps` | b+c power summed within each replica, Å²/THz |
| `segments_20ps`, `segments_50ps` | Hann-window counts, 50% overlap |
| `data/vacf/*/mvac.out` | Time and Cartesian VACFs; 0.005 ps spacing |
| `data/vacf/volume_outputs/*/*/dos.out` | Angular frequency in ps⁻¹ and Cartesian DOS; divide frequency by 2π for THz |
| `data/force_constants/*/fc2.hdf5`, `POSCAR` | Second-order force constants and primitive cells |
| `data/force_constants/*/fc3.hdf5` | Third-order force constants |
| `data/force_constants/*/kappa-m151515.hdf5` | `frequency`, `gamma[0]`: `(344,6)`; 15³ mesh |

`gamma` is a half-linewidth in ordinary THz; `tau_ps=1/(4*pi*gamma)`.
Fig. S12 group-velocity magnitudes are in THz Å (×100 for m/s). Descriptor plots retain
nonnegative frequencies; linewidth/lifetime plots also require positive gamma.
The Fig. S8 VACF envelope uses Hilbert magnitude clipped to `[1e-8,1]` before `log10`.
Centroid tables use angular-frequency bands [3,6], [6,12], [12,20] ps⁻¹ and
relative volumes 0.99, 1, 1.01.

## Directional GK, reprojection, benchmark and structures

| Location | Contents |
| --- | --- |
| `data/pjt/native_pjt_7temp_*` | Seven-temperature replica means, sample SEM, and native-cell trajectories |
| `data/pjt/replicas/<T>K/traj_XX/order_timeseries.csv` | Time (ps), site-mean Ge PJT amplitude (Å), and collective/local order ratio |
| `data/directional_gk/` | Table S4 polar-axis minus the average basal-plane conductivity in W m⁻¹ K⁻¹ with 30–50 ps cutoff comparisons |
| `data/gkma/signed_frequency_counts.csv` | Table S5 effective-basis dimension, counts, and fractional weights |
| `data/reprojection/` | Matched trajectory, static coordinate/metric and folded-wave-vector projection summaries |
| `data/benchmark/` | Table S2 GPU wall seconds, integration steps, CPU block seconds and throughput in ns/day |
| `data/structures/` | Structural snapshots in Å and local-displacement or eigenmode vectors |

To read the generated Table S4 JSON, take
`delta_parallel_minus_perpendicular` in the 686-atom `native` and
`native_change_585_minus_550` records. The order is negative, 0–2 THz,
≥2 THz, then total. In the 23,040-atom `native` and `change_585_minus_550`
records, index 2 of `mean` and `ci95` gives the total directional
difference and its 95% interval. For the percent column of Table S5,
multiply `fraction_nu_lt_0` by 100.

## Static pair decomposition

[Static NEP tables](../data/static_pair_decomp/) cover the Cartesian
product of two cell metrics and two internal-coordinate sets. The `cell`
and `internal` labels are in K. Fields ending in `550` and `585` refer
to the site coordinates at fixed metric. The displacement `step_A` is
0.005 Å in Fig. S10 and 0.01 Å in Table S6.

| File | Fields and units |
| --- | --- |
| `summary.json` | Thresholds in THz, ranks and minimum frequencies for eight baselines, decomposition residuals, projector overlaps, group shares and reference hashes |
| `pair_geometry.csv` | Directed species pair and lattice translation `R`, Cartesian vectors and distances in Å, polar and pseudocubic-axis angles in degrees |
| `pair_shells.csv` | Shell `category`, multiplicity and projected changes in eV Å⁻². `native_axis` uses the direction at each endpoint. `fixed_axis` keeps the initial direction |
| `forward_leaveoneout.csv` | Trial ranks, changes, overlaps and signed frequencies after inserting or restoring a reciprocal group. `added_expectation_eV_amu_A2` sums projections on newly negative ordered modes |
| `rcut_scan.csv` | Cumulative cutoff in Å or removal of the 7.5–8.0 Å shell from the full matrix. `rank_0.20THz` counts ν < −0.20 THz |
| `q_modes.csv` | Primitive reciprocal indices divided by seven, Cartesian q in Å⁻¹ and six signed frequencies in THz at each endpoint |
| `q_stars.csv` | Symmetry-related arms, endpoint ranks and changes grouped by wave-vector star |
| `mode_expectations.csv` | Zero-based `mode`, endpoint frequency, group and total projections in eV amu⁻¹ Å⁻² and their dimensionless signed ratio |

The [summary](../data/static_pair_decomp/summary.json) uses repository-relative
paths for the four reference structures and the NEP potential. The baseline
hashes identify the omitted dense intermediates. See the
[reconstruction steps](reproduction.md#static-nep-pair-decomposition).

## PBE force constants and electronic response

The [PBE archive](../data/pbe_dft_check/) and [calculation inputs](../simulations/vasp_pbe_check/)
use identical 550 K lattice vectors at both endpoints. In the file columns,
`DFT` denotes PBE. The suffixes `_eV_A2` and `_meV_amu_A2` denote an
unweighted stiffness in eV Å⁻² and a mass-weighted curvature in meV amu⁻¹ Å⁻²,
respectively. The PBE `branch` index starts at one.

| File | Fields and units |
| --- | --- |
| `manifest.json` | Cell rows in Å, fractional bases, polar axis, threefold rotation, bond lengths in Å, case paths under `cases/` and input hashes relative to the [input root](../simulations/vasp_pbe_check/) |
| `summary.json` | Case counts, 1NN signed changes and absolute ratios, half-step and mesh differences, commensurate polar corrections and two-center s/p projection checks |
| `dft_vs_nep_pairs.csv` | Pair species, multiplicity, lengths, longitudinal and mean transverse stiffness. Use `DFT_54_periodic` and `NEP_686` for Fig. S11. Folded and short-range variants identify finite-cell and polar checks |
| `dft_vs_nep_q001_7.csv` | Signed THz frequencies, eigenvalues, differences, complex polarization components and squared overlaps. The ordered `DFT_14_commensurate` rows enter Table S6 |
| `commensurate_q7_spectra.csv` | Lowest two branches of both models at q = (0,0,n)/7 for n = 0, 1, 2, 3 |
| `mode_decomposition.csv` | Group expectation in meV amu⁻¹ Å⁻² and signed share for a specified model and branch |
| `electronic_summary.csv` | `kind=response` gives residual forces in eV Å⁻¹, gap in eV, Born charges in e and dimensionless electronic permittivity. `kind=bond` gives grid, periodic shift, distance, −ICOHP in eV, dimensionless ICOBI and spilling in percent |

The [matrix archive](../data/pbe_dft_check/dft_dynamical_and_ifc_matrices.npz)
contains 16 numeric arrays. `q7_D_n{n}_internal{T}` are complex 6×6
dynamical matrices in eV amu⁻¹ Å⁻². `fc3_h{h}_internal{T}` and
`fc3_Gonze_short_h{h}_internal{T}` are real (3,3,3,6,6) periodic and
short-range force-constant blocks in eV Å⁻². The first three axes index
primitive translations. Each six-component axis lists Ge xyz then Te xyz.

In [Table S6](../README.md#manuscript-figure-and-table-index), `models`
holds short/long changes, absolute loss/gain ratios and the two ordered
branches. `sites` holds the minimum squared subspace cosine, axial/basal
tensors and short/long three-bond means for the 550 and 585 K coordinates.
The 24³ response and `grid-4001` s/p rows provide the reported values.
The smaller meshes and `grid-2001` rows document convergence.
