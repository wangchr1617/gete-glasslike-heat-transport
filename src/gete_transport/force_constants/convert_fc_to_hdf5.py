#!/usr/bin/env python3
"""
Convert HiPhive force constants into phono3py HDF5 files.

Pass a work directory with FORCE_CONSTANTS, FORCE_CONSTANTS_3RD and
primitive.xyz. The command writes fc2.hdf5 and compact fc3.hdf5 there.
"""

import os
import sys

import h5py
import numpy as np
from ase.io import read, write

from gete_transport.paths import guard_output

# Second-order ShengBTE-format input.


def parse_fc2_shengBTE(filename):
    """Read ShengBTE force constants into an (n_atom, n_atom, 3, 3) array."""
    with open(filename) as f:
        lines = f.readlines()

    # The dimension line can contain one or two atom counts.
    n_atom = int(lines[0].strip().split()[0])
    fc2 = np.zeros((n_atom, n_atom, 3, 3), dtype=np.float64)

    idx = 1
    for i in range(n_atom):
        for j in range(n_atom):
            idx += 1  # Skip the atom-pair marker.
            for a in range(3):
                vals = list(map(float, lines[idx].split()))
                fc2[i, j, a] = vals
                idx += 1

    return fc2


# Third-order HiPhive FourPhonon input.


def parse_fc3_hiphive(filename):
    """Read HiPhive FORCE_CONSTANTS_3RD into a list of clusters.

    Each cluster contains:
      cluster_id       (one line)
      R_j x y z        (Cartesian offset)
      R_k x y z        (Cartesian offset)
      i j k            (one-based primitive atom indices)
      27 component rows (Fortran order, a slowest and c fastest)

    Each result holds i, j, k, R_j, R_k and a (3, 3, 3) tensor.
    """
    with open(filename) as f:
        lines = f.readlines()

    n_clusters = int(lines[0].strip())
    clusters = []
    idx = 1

    for _ in range(n_clusters):
        # Skip blank lines.
        while idx < len(lines) and lines[idx].strip() == "":
            idx += 1
        if idx >= len(lines):
            break

        # Skip the cluster identifier.
        idx += 1

        # R_j
        R_j = np.array(list(map(float, lines[idx].split())), dtype=np.float64)
        idx += 1

        # R_k
        R_k = np.array(list(map(float, lines[idx].split())), dtype=np.float64)
        idx += 1

        # Read one-based primitive atom indices.
        i, j, k = map(int, lines[idx].split())
        idx += 1

        # Read the 27 components in a, b, c order.
        fc = np.zeros((3, 3, 3), dtype=np.float64)
        for _ in range(27):
            parts = lines[idx].split()
            a, b, c = int(parts[0]) - 1, int(parts[1]) - 1, int(parts[2]) - 1
            fc[a, b, c] = float(parts[3])
            idx += 1

        clusters.append(
            {
                "i": i,
                "j": j,
                "k": k,
                "R_j": R_j,
                "R_k": R_k,
                "fc": fc,
            }
        )

    if len(clusters) != n_clusters:
        raise ValueError("Truncated third-order force-constant file")
    return clusters


# Supercell indexing.


def build_supercell_index(prim_file, n_rep=7):
    """Build the supercell and return geometry and species indices.

    Returns:
      sc_positions: (n_sc, 3) Cartesian positions
      sc_types: (n_sc,) one-based species indices
      prim_cell: (3, 3) primitive lattice
      prim_tau:      dict      type(1-indexed) → Cartesian position in primitive cell
      sym_to_type:   dict      chemical symbol → 1-indexed type
    """
    prim = read(prim_file)
    cell = np.array(prim.cell, dtype=np.float64)
    pos = prim.get_positions()
    syms = prim.get_chemical_symbols()
    n_atom_prim = len(syms)

    # Assign one-based species indices in primitive XYZ order.
    unique = list(dict.fromkeys(syms))
    sym_to_type = {s: i + 1 for i, s in enumerate(unique)}
    prim_types = np.array([sym_to_type[s] for s in syms], dtype=int)

    # Primitive species indices.
    prim_tau = {}
    for s, p in zip(syms, pos):
        prim_tau[sym_to_type[s]] = np.array(p, dtype=np.float64)

    n_sc = n_rep**3 * n_atom_prim
    sc_positions = np.zeros((n_sc, 3), dtype=np.float64)
    sc_types = np.zeros(n_sc, dtype=int)

    idx = 0
    for n1 in range(n_rep):
        for n2 in range(n_rep):
            for n3 in range(n_rep):
                R = n1 * cell[0] + n2 * cell[1] + n3 * cell[2]
                for a in range(n_atom_prim):
                    sc_positions[idx] = R + pos[a]
                    sc_types[idx] = prim_types[a]
                    idx += 1

    return sc_positions, sc_types, cell, prim_tau, sym_to_type


def wrap_into_supercell(R, cell, n_rep=7):
    """Wrap Cartesian position R into the supercell.

    Snap near-integer fractional components before wrapping.
    This handles roundoff at a periodic boundary.
    """
    cell_inv = np.linalg.inv(cell.T)  # Column-vector convention.
    frac = cell_inv @ R  # Fractional coordinates.

    # Snap near-integer components to the boundary.
    rounded = np.round(frac)
    near_int = np.abs(frac - rounded) < 1e-4
    frac = np.where(near_int, rounded, frac)

    n_cell = np.floor(frac).astype(int)
    frac_local = frac - n_cell  # ∈ [0, 1)
    n_wrapped = n_cell % n_rep

    # Return the wrapped Cartesian position.
    w = np.zeros(3, dtype=np.float64)
    for i in range(3):
        w += (n_wrapped[i] + frac_local[i]) * cell[i]
    return w


def find_sc_index(
    R_cell_offset, sc_positions, sc_types, target_type, prim_tau, cell, n_rep=7, tol=0.2
):
    """Find a supercell atom by primitive species and lattice offset.

    R_cell_offset: Cartesian lattice offset from HiPhive.
    target_type: One-based primitive species index.
    Add the basis position before matching the wrapped atom.
    """
    # The supplied offset is a lattice translation.
    R_abs = np.asarray(R_cell_offset, dtype=np.float64) + prim_tau[target_type]

    mask = sc_types == target_type
    candidates = np.where(mask)[0]
    dists = np.linalg.norm(sc_positions[candidates] - R_abs, axis=1)
    best_local = np.argmin(dists)
    if dists[best_local] < tol:
        return candidates[best_local]

    # Retry using the wrapped position.
    R_wrapped = wrap_into_supercell(R_abs, cell, n_rep)
    dists2 = np.linalg.norm(sc_positions[candidates] - R_wrapped, axis=1)
    best2 = np.argmin(dists2)
    if dists2[best2] < tol:
        return candidates[best2]

    raise RuntimeError(
        f"No match: type={target_type}, R_offset={R_cell_offset.tolist()}, "
        f"R_abs={R_abs.tolist()}, "
        f"min_dist={dists[best_local]:.6f}, wrapped_min_dist={dists2[best2]:.6f}"
    )


# HDF5 export.


def write_fc2_hdf5(fc2, filename, p2s_map=None):
    """Write fc2.hdf5 for phono3py 4.x."""
    with h5py.File(filename, "w") as f:
        f.create_dataset("force_constants", data=fc2, compression="gzip")
        if p2s_map is not None:
            f.create_dataset("p2s_map", data=np.asarray(p2s_map, dtype="int64"))
        f.create_dataset("version", data=np.bytes_("4.3.3"))
    print(f"  → {filename}  (shape={fc2.shape})")


def write_fc3_hdf5(fc3, filename, p2s_map=None):
    """Write compact fc3.hdf5 for phono3py 4.x."""
    with h5py.File(filename, "w") as f:
        f.create_dataset("fc3", data=fc3, compression="gzip")
        if p2s_map is not None:
            f.create_dataset("p2s_map", data=np.asarray(p2s_map, dtype="int64"))
        f.create_dataset("version", data=np.bytes_("4.3.3"))
    print(f"  → {filename}  (shape={fc3.shape})")


# Command-line driver.


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} WORK_DIRECTORY")
        sys.exit(1)

    workdir = str(guard_output(sys.argv[1]))
    fc2_file = os.path.join(workdir, "FORCE_CONSTANTS")
    fc3_file = os.path.join(workdir, "FORCE_CONSTANTS_3RD")
    prim_file = os.path.join(workdir, "primitive.xyz")

    for p in [fc2_file, fc3_file, prim_file]:
        if not os.path.exists(p):
            print(f"Missing input: {p}")
            sys.exit(1)

    for name in ["fc2.hdf5", "fc3.hdf5", "POSCAR"]:
        if os.path.exists(os.path.join(workdir, name)):
            raise FileExistsError(os.path.join(workdir, name))

    # Read second-order force constants.
    print(f"Reading {fc2_file}")
    fc2 = parse_fc2_shengBTE(fc2_file)
    n_sc = fc2.shape[0]
    print(f"  fc2: {fc2.shape}")
    print(f"  |fc2| max: {np.max(np.abs(fc2)):.4f} eV/Å²")
    print(f"  diag avg: {np.mean([np.trace(fc2[i, i]) for i in range(n_sc)]):.4f}")

    # Read third-order clusters.
    print(f"\nReading {fc3_file}")
    clusters = parse_fc3_hiphive(fc3_file)
    print(f"  clusters: {len(clusters)}")

    # Map primitive indices into the supercell.
    print(f"\nMapping supercell atoms ({n_sc} atoms)")
    prim = read(prim_file)
    n_prim = len(prim)
    sc_positions, sc_types, cell, prim_tau, sym_to_type = build_supercell_index(prim_file)

    # Print primitive indexing.
    print(f"  Primitive atom types: {prim_tau}")
    # Check the magnitudes of the self terms.
    diag_vals = np.array([np.linalg.norm(fc2[i, i]) for i in range(n_sc)])
    print(f"  First ten fc2 diagonal block norms: {diag_vals[:10].round(2)}")
    print("  Near-zero diagonal blocks can indicate an indexing error.")

    # Build compact fc3.
    print(f"\nMapping clusters to compact fc3 ({n_prim}, {n_sc}, {n_sc}, 3, 3, 3)")

    fc3 = np.zeros((n_prim, n_sc, n_sc, 3, 3, 3), dtype=np.float64)
    n_nonzero = 0
    seen = {}  # (type, rounded_position_tuple) → sc_index

    for ci, cl in enumerate(clusters):
        if (ci + 1) % 1000 == 0:
            print(f"  Cluster {ci + 1}/{len(clusters)} ({len(seen)} unique sites mapped)")

        i_p = cl["i"] - 1  # 0-indexed

        key_j = (cl["j"], tuple(np.round(cl["R_j"], 8)))
        key_k = (cl["k"], tuple(np.round(cl["R_k"], 8)))

        if key_j not in seen:
            seen[key_j] = find_sc_index(cl["R_j"], sc_positions, sc_types, cl["j"], prim_tau, cell)
        if key_k not in seen:
            seen[key_k] = find_sc_index(cl["R_k"], sc_positions, sc_types, cl["k"], prim_tau, cell)

        j_sc = seen[key_j]
        k_sc = seen[key_k]

        fc3[i_p, j_sc, k_sc] = cl["fc"]
        n_nonzero += 1

    print(f"  Mapped {n_nonzero} clusters to {len(seen)} unique sites")
    print(
        f"  Nonzero blocks: {(np.abs(fc3).sum(axis=(3, 4, 5)) > 1e-8).sum()}/{fc3.shape[0] * fc3.shape[1] * fc3.shape[2]}"
    )

    # Write HDF5 files.
    print("\nWriting HDF5 files")
    write_fc2_hdf5(fc2, os.path.join(workdir, "fc2.hdf5"))
    write_fc3_hdf5(fc3, os.path.join(workdir, "fc3.hdf5"))
    write(os.path.join(workdir, "POSCAR"), prim, format="vasp", direct=True, vasp5=True)
    print("  POSCAR: temperature-matched primitive cell")

    print("Exported second- and third-order HDF5 force constants and POSCAR.")


if __name__ == "__main__":
    main()
