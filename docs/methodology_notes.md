# Methodology notes

## HNEMD and fixed-cell estimators

Native HNEMD has two directions at each of 17 temperatures. Sample SEMs use
ten 1 ns block means and nine degrees of freedom. For the tensor trace,
the perpendicular conductivity supplies both in-plane components.
Fixed-metric results use the same sample-SEM convention. The legacy
fixed-metric table uses an earlier uncertainty convention. For native
controls the sample-SEM correction factor is sqrt(10/9). The revised Fig. 3
uses the archived sample SEMs for both native and imposed metrics. No
further rescaling is applied to that table.

Figures 1 and 4 read the [archived HNEMD source table](../data/legacy/hnemd_tensor_source.csv)
to preserve the plotted values and error bars. The source errors use
population normalization across ten blocks. Both plotting scripts apply
sqrt(10/9) once before propagating the sample SEMs. The [HNEMD summary](../data/hnemd/tensor_transport.csv)
already contains sample SEMs. The legacy directory also contains the source
PJT summary and earlier fixed-metric export. The fixed-metric sample-SEM
table is in [fixed_metric](../data/fixed_metric/).

## PJT and GKMA

PJT means and errors summarize independent trajectories. Relaxation times
integrate the initial positive correlation lobe. In each replica's
`order_summary.json`, the original production input hash includes the
original path and header comments. Prepared cases record the bundled input
and potential hashes separately.

The Table S3 GKMA totals and sectors use the 50 ps integration endpoint. The
table builder also reports the 30–50 ps average of the running total.
For the 686-atom directional GKMA and 23,040-atom equilibrium GK comparison,
Table S4 uses a 50 ps Hann cutoff. The latter trajectories are independent
of the forced HNEMD runs. Table S5 uses the archived effective-harmonic
eigenvalue binaries.

## Timing

The Table S2 JSON records contain production wall times and fixed-cell
throughput at 585 K. Throughput is calculated from integration steps,
a 1 fs step size and wall time. Hardware and software details are given
in the [benchmark instructions](../simulations/lammps_benchmark/README.md).

## Static pairs and PBE response

The [four NEP references](../data/static_pair_decomp/) separate the effect
of the lattice metric from that of the internal coordinates. Compare the
same directed pairs across both endpoints at fixed metric. For off-site
Hessian block Φ and unit bond vector n, the longitudinal stiffness is
`kL = −nᵀΦn` and the mean transverse stiffness is `kT = (−tr Φ − kL)/2`.
Use the native bond direction at each endpoint. Changes are 585 K sites
minus 550 K sites. A loss/gain ratio is the absolute short-bond change
divided by the absolute long-bond change.

In Fig. S10 a forward substitution inserts an entire reciprocal group
from the 585 K sites into the 550 K reference. Reversion restores the
550 K group in the 585 K reference. Rebuild the symmetric on-site terms
and remove translations at Γ after each operation. Count modes below
−0.20 THz. The overlap is the trace of the product of the trial and final
negative-subspace projectors divided by the final rank. Both metrics
recover 99.4% of the final subspace with the full 1NN substitution.
Signed curvature shares use the final eigenvectors. Contributions can
exceed 100% when other groups compensate. Extending the cumulative
cutoff from 7.5 to 8.0 Å leaves all four ranks unchanged.

The [PBE inputs](../simulations/vasp_pbe_check/) and [response data](../data/pbe_dft_check/)
use only the 550 K metric. The 54-atom central differences provide
local pair blocks. Use the commensurate 14-atom result for q = (0,0,1)/7.
The two lowest eigenvalues are ordered separately at each endpoint.
For the two mass-weighted polarization bases U and V, the overlap is
the smallest squared singular value of U†V. It increases from 0.449 to
0.801. Both PBE branches change sign. The lowest NEP branch already has
negative curvature at the 550 K sites. These static curvatures describe
the constrained references and do not measure a transport rate.

In Fig. S11(e,f) project the 24³ primitive-cell tensors along the polar
axis u using `uᵀAu`. The basal value is `(tr A − uᵀAu)/2`. The 20³ to
24³ changes in Cartesian components are at most 0.0134 e for the Born
charge and 0.787 for electronic permittivity. At the sampled commensurate
q the Gonze–Lee and Wang checks change the matrix by less than
5 × 10⁻¹⁴ meV amu⁻¹ Å⁻². This check applies to that wave vector.

Only panels (g,h) use the semiquantitative LOBSTER s/p projection.
Absolute total spilling is 7.73% and 7.70% at the two endpoints.
The short and long −ICOHP changes are −0.315 and +0.283 eV. Their
approximately 1.1 ratio differs from the 6.97 longitudinal stiffness ratio.

## Frequency and participation plots

Fig. S8 uses the complete `viridis` scale for the log VACF envelope
from −5.5 to 0. For Fig. S12, use `τ = 1/(4πΓ)` with the ordinary-frequency
half-linewidth Γ in THz. In Fig. S13, if the squared eigenvector weights
on the two species are p and 1 − p, the displayed participation ratio is
`1 / (2 × (p² + (1 − p)²))`. All nine panels use 0.5–1.0 and the same
0.15–0.85 interval of `viridis`. This measures how the vibration is shared
between the two species.
