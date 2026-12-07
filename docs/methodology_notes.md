# Methodology notes

## HNEMD and fixed-cell estimators

Native HNEMD has two directions at each of 17 temperatures. Sample SEMs use
ten 1 ns block means and nine degrees of freedom. For the tensor trace,
the perpendicular conductivity supplies both in-plane components.
Fixed-metric results use the same sample-SEM convention. The legacy
fixed-metric table uses an earlier uncertainty convention. For native
controls the sample-SEM correction factor is sqrt(10/9). Error bars in the
reconstructed Fig. 3 therefore differ from those in the reference PNG.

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

Archived GKMA totals and sectors use the 50 ps integration endpoint. The
table builder also reports the 30–50 ps average of the running total.
For the 686-atom directional GKMA and 23,040-atom equilibrium GK comparison,
Table S2 uses a 50 ps Hann cutoff. The latter trajectories are independent
of the forced HNEMD runs. Table S3 uses the archived effective-harmonic
eigenvalue binaries.

## Timing

The Table S5 JSON records contain production wall times and fixed-cell
throughput at 585 K. Throughput is calculated from integration steps,
a 1 fs step size and wall time. Hardware and software details are given
in the [benchmark instructions](../simulations/lammps_benchmark/README.md).
