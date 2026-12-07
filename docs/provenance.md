# Archive notes

Original numerical files and effective simulation controls are preserved.
Reference PNGs match the supplied final DOCXs; reconstructed figures are saved
separately.

## Estimators

- **Fixed-cell errors:** `fixed_metric_conductivity.csv` is the legacy export.
  Use `fixed_metric_conductivity_sample_sem.csv` for consistent sample SEM.
  The native-control conversion factor is `sqrt(10/9)` for ten blocks.
  Fig. 3 replot errors can therefore differ from the reference PNG.
- **GKMA:** archived totals and sectors use the 50 ps integration endpoint.
  The manuscript Methods describes a 30–50 ps average. The table builder
  exports both total estimators under separate names and retains the archived
  sectors.

Supplemental directory prefixes retain the historical archive order.
The current figure map is in [05_supplemental/README.md](../05_supplemental/README.md).

## Additional datasets / 补充数据来源

The four additional native PJT temperatures reuse the published transport
models. Their time series use 5,000 samples per independent trajectory.
The 686-atom directional results use the archived modal currents. The
23,040-atom equilibrium results are independent of the forced HNEMD production
trajectories. Table S2 uses a 50 ps Hann cutoff. Table S3 uses the same
eigenvalue binaries as the published modal analyses.
Table S5 uses the archived production and fixed-cell timing records at 585 K.

The 12 added PJT inputs use `potential nep.txt` because the prepared case
places the potential beside `run.in`. The `run_sha256` in each archived
`order-summary.json` identifies the original production input with its
relative potential path and original header comment. The prepared case records the public input hash in
`input_sources.json`. The potential bytes and all simulation parameters match
the production inputs.

The generated LAMMPS file uses a public descriptive header. Its hash in
`box.json` corresponds to that header and the archived cell and coordinates.
