"""Preserve the production GeTe cell while writing LAMMPS restricted triclinic data."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from gete_transport.paths import ROOT, guard_output, output_dir


def prepare(source, target):
    target = guard_output(target)
    raw = source.read_bytes()
    lines = raw.decode().splitlines()
    lattice = np.array(re.search(r'Lattice="([^"]+)"', lines[1])[1].split(), dtype=float).reshape(
        3, 3
    )
    nature = re.search(r'pbc="([^"]+)"', lines[1])[1]
    symbols, xyz = [], []
    for line in lines[2:]:
        element, *position = line.split()
        symbols.append(element)
        xyz.append([float(value) for value in position])
    counts = Counter(symbols)
    if counts != {"Ge": 11520, "Te": 11520} or int(lines[0]) != 23040 or nature != "T T T":
        raise ValueError("Unexpected input cell or species counts")
    positions = np.array(xyz)
    if (
        positions.shape != (23040, 3)
        or not np.isfinite(positions).all()
        or np.linalg.det(lattice) <= 0
    ):
        raise ValueError("Invalid positions or lattice orientation")
    metric = lattice @ lattice.T
    cell = np.linalg.cholesky(metric)
    fractional = (positions @ np.linalg.inv(lattice)) % 1.0
    wrapped = fractional @ cell
    assert np.allclose(wrapped @ np.linalg.inv(cell), fractional, atol=1e-12, rtol=0)
    assert np.allclose(cell @ cell.T, metric, atol=1e-9, rtol=0)
    lx, ly, lz = cell.diagonal()
    types = {"Ge": 1, "Te": 2}
    content = [
        "Native 585 K GeTe from GPUMD HNEMD",
        "",
        "23040 atoms",
        "2 atom types",
        "",
        f"0 {lx:.16g} xlo xhi",
        f"0 {ly:.16g} ylo yhi",
        f"0 {lz:.16g} zlo zhi",
        f"{cell[1, 0]:.16g} {cell[2, 0]:.16g} {cell[2, 1]:.16g} xy xz yz",
        "",
        "Masses",
        "",
        "1 72.630",
        "2 127.60",
        "",
        "Atoms # atomic",
        "",
    ]
    for i, (species, position) in enumerate(zip(symbols, wrapped), start=1):
        content.append(f"{i} {types[species]} " + " ".join(f"{x:.16g}" for x in position))
    target.write_text("\n".join(content) + "\n")
    print(
        json.dumps(
            {
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "data_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "atom_count": 23040,
                "species": counts,
                "cell_angstrom": cell.tolist(),
                "volume_angstrom3": float(np.linalg.det(cell)),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = output_dir(args.output_dir) / "computational_benchmark"
    destination.mkdir(parents=True, exist_ok=True)
    prepare(ROOT / "simulations/gpumd/hnemd/585K/model.xyz", destination / "model.data")


if __name__ == "__main__":
    main()
