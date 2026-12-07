# LAMMPS GeTe benchmark

The plugin and pair style implement the Zipoli–Curioni extended Tersoff
potential with the `cap3` parameterization. The plugin C++ sources and header
are licensed under [GPL-2.0-or-later](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html)
as indicated by their SPDX headers. Other repository files are covered by
the scopes in the [repository license](../../LICENSE).

From the repository root, generate the 23,040-atom cell and build the
plugin against a matching MPI-enabled LAMMPS shared library.

```sh
gete-prepare-box
LAMMPS_PREFIX=/path/to/install LAMMPS_HEADERS=/path/to/source/src \
  bash simulations/lammps_benchmark/build_plugin.sh
cp simulations/lammps_benchmark/in.* outputs/computational_benchmark/
```

Compare the source and generated model hashes printed by the generator
with [box.json](../../data/benchmark/box.json). From the output case
directory, load `plugin/zipolicurioniplugin.so` at startup before reading
`in.stability` or `in.timing`. For example, set LAMMPS's plugin search
path with `LAMMPS_PLUGIN_PATH="$PWD/plugin"`, then run
`mpiexec -n 32 lmp -in in.timing` with a plugin-enabled build.

The CPU record used the 2 Aug 2023 MPI release on 32 physical Xeon Gold
6336Y cores. The GPU record used GPUMD 5.2 on two RTX 4090 GPUs. The
fixed-cell NVT throughput comparison used 1 fs steps with the driving
field, trajectory and heat-current output disabled.
