"""Validate the CPU pair style against an independent energy and its derivatives."""

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from gete_transport.paths import guard_output

# Independently transcribed Table 1, in metal units. Index 0=Ge, 1=Te.
PAIR = np.array(
    [
        [6216.387, 417.086, 3.37634, 2.11859, 2.83633, 3.78306],
        [5368.015, 900.597, 2.84763, 2.03009, 2.74930, 4.44433],
        [4237.566, 1001.053, 2.58006, 1.91781, 2.66494, 4.08355],
    ]
)
BETA = np.array([0.00000064361, 0.34202])
N = np.array([1.20657, 0.91154])
C = np.array([1083200.0, 1202.8])
CORE = np.array([-105.56237, -221.62927])
Z0 = np.array([4.41569, 3.45086])
C1 = np.array([0.01877, 0.10449])
C2 = np.array([0.09932, 0.22749])
D = np.array([[25.61910, 28.18170, 28.07053], [27.86151, 27.88612, 35.75317]])
H = np.array([[-0.44982, -0.35175, -0.34448], [-0.33105, -0.37131, -0.46333]])
VIRIAL_COMPONENTS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
BAR_PER_EV_ANGSTROM3 = 1.6021765e6  # LAMMPS metal conversion, force->nktv2p


@dataclass
class Case:
    name: str
    types: list[int]
    positions: np.ndarray
    cell: np.ndarray
    periodic: bool = False


def correction(elements, coordinations, capped):
    delta = coordinations - Z0[elements]
    whole, fraction = np.divmod(abs(delta), 1.0)
    smooth = np.sign(delta) * (whole + (1.0 - np.cos(np.pi * fraction)) / 2.0)
    square = np.minimum(smooth**2, 9.0) if capped else smooth**2
    return C1[elements] * smooth + C2[elements] * square


def reference_energy(types, positions, cell, periodic, capped=True):
    """Scalar potential energy per central atom, using explicit periodic images."""
    elements = np.array(types)
    if periodic:
        image_range = int(
            np.ceil(PAIR[:, -1].max() * np.linalg.norm(np.linalg.inv(cell), axis=0).max())
        )
        fractional = positions @ np.linalg.inv(cell)
        positions = (fractional % 1.0) @ cell
        translations = (
            np.array(list(product(range(-image_range, image_range + 1), repeat=3))) @ cell
        )
    else:
        translations = np.zeros((1, 3))
    images = (positions + translations[:, None]).reshape(-1, 3)
    image_elements = np.tile(elements, len(translations))
    energies = CORE[elements].copy()
    for i, (element, origin) in enumerate(zip(elements, positions)):
        displacement = images - origin
        radii = np.linalg.norm(displacement, axis=1)
        parameters = PAIR[element + image_elements]
        inside = (radii > 1e-10) & (radii < parameters[:, -1])
        r = radii[inside]
        neighbor_elements = image_elements[inside]
        a, b, lam, mu, inner, outer = parameters[inside].T
        fade = (1.0 + np.cos(np.pi * np.clip((r - inner) / (outer - inner), 0.0, 1.0))) / 2.0
        directions = displacement[inside] / r[:, None]
        theta = np.arccos(np.clip(directions @ directions.T, -1.0, 1.0))
        angles = np.pi * (theta + 0.9) / (np.pi + 0.9)
        pairs = neighbor_elements[:, None] + neighbor_elements[None, :]
        d2 = D[element, pairs] ** 2
        mismatch = H[element, pairs] - np.cos(angles)
        angular = 1.0 + C[element] ** 2 / d2 - C[element] ** 2 / (d2 + mismatch**2)
        scaled = r * mu
        environment = angular * np.exp(scaled[:, None] - scaled[None, :]) * fade[None, :]
        np.fill_diagonal(environment, 0.0)
        bond_order = (1.0 + (BETA[element] * environment.sum(axis=1)) ** N[element]) ** (
            -0.5 / N[element]
        )
        energies[i] += (
            np.sum(fade * (a * np.exp(-lam * r) - bond_order * b * np.exp(-mu * r))) / 2.0
        )
        energies[i] += correction(element, fade @ bond_order, capped)
    return energies


def differences(case, step, energy):
    forces = np.zeros_like(case.positions)
    changes = np.zeros_like(case.positions)
    for atom, axis in np.ndindex(case.positions.shape):
        changes[atom, axis] = step
        forces[atom, axis] = (
            energy(case.positions - changes, case.cell)
            - energy(case.positions + changes, case.cell)
        ) / (2.0 * step)
        changes[atom, axis] = 0.0
    virial = []
    for i, j in VIRIAL_COMPONENTS:
        strain = np.zeros((3, 3))
        strain[i, j] = step
        stretching = np.eye(3) + strain
        shrinking = np.eye(3) - strain
        virial.append(
            (
                energy(case.positions @ shrinking, case.cell @ shrinking)
                - energy(case.positions @ stretching, case.cell @ stretching)
            )
            / (2.0 * step)
        )
    return forces, np.array(virial)


def rock_salt(volume_per_atom, offset):
    side = (8.0 * volume_per_atom) ** (1.0 / 3.0)
    cell = side * np.eye(3)
    ge = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    te = (ge + np.array([0.5, 0.5, 0.5]) + offset) % 1.0
    return np.vstack([ge, te]) @ cell, cell


def rhombohedral(volume_per_atom, angle, offset):
    cosine = np.cos(np.deg2rad(angle))
    metric = np.eye(3) * (1.0 - cosine) + cosine
    cell = np.linalg.cholesky(metric)
    cell *= (2.0 * volume_per_atom / np.linalg.det(cell)) ** (1.0 / 3.0)
    return np.array([[0, 0, 0], [0.5 + offset] * 3]) @ cell, cell


def configurations():
    cluster = np.diag([20.0] * 3)
    yield Case("separated-atoms", [0, 1], np.array([[2.0, 3, 4], [10, 10, 10]]), cluster)
    for name, types, distance in [
        ("ge-ge", [0, 0], 2.50),
        ("ge-te", [0, 1], 3.35),
        ("te-te", [1, 1], 3.00),
        ("cutoff-ge-te-in", [0, 1], 4.441),
        ("cutoff-ge-te-out", [0, 1], 4.448),
    ]:
        yield Case(name, types, np.array([[6.0, 7, 8], [6.0 + distance, 7, 8]]), cluster)
    _, _, _, _, inner, outer = PAIR[2]
    cap_radius = inner + (outer - inner) * np.arccos(2.0 * (Z0[1] - 3.0) - 1.0) / np.pi
    for name, radius in [("cap-below", cap_radius - 0.005), ("cap-above", cap_radius + 0.005)]:
        yield Case(name, [1, 1], np.array([[6.0, 7, 8], [6.0 + radius, 7, 8]]), cluster)
    yield Case(
        "mixed-trimer",
        [1, 0, 1],
        np.array([[5.0, 5, 5], [7.9, 5.3, 5.0], [5.2, 7.8, 5.4]]),
        cluster,
    )
    cell = np.array([[9.4, 0, 0], [1.3, 9.5, 0], [-0.9, 0.7, 9.8]])
    fractional = np.array(
        [
            [0.94, 0.35, 0.45],
            [0.22, 0.38, 0.42],
            [0.95, 0.635, 0.46],
            [0.05, 0.30, 0.71],
            [0.71, 0.24, 0.54],
        ]
    )
    yield Case("mixed-pbc-triclinic", [0, 1, 0, 1, 1], fractional @ cell, cell, True)
    # Distortion breaks cubic symmetry to exercise all virial components.
    x, cell = rock_salt(27.831, 0.018)
    x[3] += [0.04, -0.08, 0.025]
    yield Case("distorted-rock-salt", [0] * 4 + [1] * 4, x, cell, True)
    x, cell = rhombohedral(27.928, 53.81, 0.031)
    yield Case("rhombohedral-primitive", [0, 1], x, cell, True)


def make_input(case, directory, mode):
    lx, ly, lz = case.cell.diagonal()
    xy, xz, yz = case.cell[1, 0], case.cell[2, 0], case.cell[2, 1]
    data = [
        case.name,
        "",
        f"{len(case.types)} atoms",
        "2 atom types",
        "",
        f"0 {lx:.17g} xlo xhi",
        f"0 {ly:.17g} ylo yhi",
        f"0 {lz:.17g} zlo zhi",
        f"{xy:.17g} {xz:.17g} {yz:.17g} xy xz yz",
        "",
        "Atoms # atomic",
        "",
    ]
    for index, (element, position) in enumerate(zip(case.types, case.positions), 1):
        coordinates = " ".join(f"{coordinate:.17g}" for coordinate in position)
        data.append(f"{index} {element + 1} {coordinates}")
    (directory / "atoms.data").write_text("\n".join(data) + "\n")
    boundary = "p p p" if case.periodic else "f f f"
    (directory / "in.validate").write_text(f"""units metal
atom_style atomic
boundary {boundary}
read_data atoms.data
mass 1 72.630
mass 2 127.60
pair_style zipoli/curioni {mode}
pair_coeff * * Ge Te
compute pe_atoms all pe/atom pair
compute stress_atoms all stress/atom NULL pair
compute mechanical all pressure NULL pair
thermo_style custom step pe c_mechanical[1] c_mechanical[2] c_mechanical[3] c_mechanical[4] c_mechanical[5] c_mechanical[6]
thermo_modify format float %.16g
dump checked all custom 1 final.dump id fx fy fz c_pe_atoms c_stress_atoms[1] c_stress_atoms[2] c_stress_atoms[3] c_stress_atoms[4] c_stress_atoms[5] c_stress_atoms[6]
dump_modify checked sort id format float %.16g
run 0
""")


def run_case(binary, case, output, mode):
    directory = output / mode / case.name
    directory.mkdir(parents=True, exist_ok=True)
    make_input(case, directory, mode)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMPI_MCA_btl="self")
    with (directory / "screen.log").open("w") as screen:
        subprocess.run(
            [binary, "-in", "in.validate", "-log", "none"],
            cwd=directory,
            env=env,
            stdout=screen,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=30,
        )
    return read_result(case, directory)


def read_result(case, directory):
    lines = (directory / "screen.log").read_text().splitlines()
    line = next(i for i, text in enumerate(lines) if "PotEng" in text and "c_mechanical[1]" in text)
    total, *pressure = map(float, lines[line + 1].split()[1:])
    per_atom = np.loadtxt(directory / "final.dump", skiprows=9)
    virial = np.array(pressure) * np.linalg.det(case.cell) / BAR_PER_EV_ANGSTROM3
    return total, per_atom, virial


def validate(binary, output):
    # Fig. 1 original vector paths sampled at these coordinates, Ge then Te.
    z = np.array([1, 2, 3, 4, 5, 6, 6.9])
    figure = np.array(
        [
            [1.0643923, 0.5132326, 0.1602071, 0.0061119, 0.0522769, 0.2944487, 0.6550717],
            [1.0826126, 0.3120248, -0.0034627, 0.1360279, 0.7307053, 1.7800335, 3.0188811],
        ]
    )
    figure_error = float(np.max(abs(correction(np.array([[0], [1]]), z, False) - figure)))
    capped_figure_error = float(np.max(abs(correction(np.array([[0], [1]]), z, True) - figure)))
    if figure_error > 0.002:
        raise AssertionError(f"Fig. 1 energy mismatch {figure_error:g} eV")

    rows = []
    for mode, case in product(("cap3", "figure1"), configurations()):
        capped = mode == "cap3"
        total, atoms, virial = run_case(binary, case, output, mode)
        energies = reference_energy(case.types, case.positions, case.cell, case.periodic, capped)

        def energy(positions, cell):
            return reference_energy(case.types, positions, cell, case.periodic, capped).sum()

        forces, ref_virial = differences(case, 1e-5, energy)
        coarse_forces, coarse_virial = differences(case, 1e-4, energy)
        row = {
            "mode": mode,
            "case": case.name,
            "atoms": len(case.types),
            "energy_eV": total,
            "total_energy_error_eV": abs(total - energies.sum()),
            "atomic_energy_error_eV": np.max(abs(atoms[:, 4] - energies)),
            "force_error_eV_per_angstrom": np.max(abs(atoms[:, 1:4] - forces)),
            "virial_error_eV": np.max(abs(virial - ref_virial)),
            "stress_error_GPa": 160.21765
            * np.max(abs(virial - ref_virial))
            / np.linalg.det(case.cell),
            "net_force_eV_per_angstrom": np.max(abs(atoms[:, 1:4].sum(axis=0))),
            "force_fd_step_difference": np.max(abs(forces - coarse_forces)),
            "virial_fd_step_difference": np.max(abs(ref_virial - coarse_virial)),
            "virial_atom_sum_error_eV": np.max(
                abs(virial + atoms[:, 5:].sum(axis=0) / BAR_PER_EV_ANGSTROM3)
            ),
        }
        rows.append(row)
        print(
            f"{mode:7} {case.name:26} E {row['total_energy_error_eV']:.2e} eV  "
            f"F {row['force_error_eV_per_angstrom']:.2e} eV/Å  W {row['virial_error_eV']:.2e} eV"
        )
    limits = {
        "total_energy_error_eV": 2e-9,
        "atomic_energy_error_eV": 2e-9,
        "force_error_eV_per_angstrom": 2e-6,
        "virial_error_eV": 3e-6,
        "net_force_eV_per_angstrom": 1e-10,
        "virial_atom_sum_error_eV": 1e-9,
    }
    failures = [
        f"{row['mode']}/{row['case']}: {key}={row[key]:g} > {limit:g}"
        for row in rows
        for key, limit in limits.items()
        if row[key] > limit
    ]
    result = {
        "figure_1_max_error_eV": figure_error,
        "cap3_against_figure_1_max_error_eV": capped_figure_error,
        "limits": limits,
        "cases": rows,
        "failures": failures,
    }
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    if failures:
        raise AssertionError("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output = guard_output(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    validate(args.binary.resolve(strict=True), args.output.resolve())
