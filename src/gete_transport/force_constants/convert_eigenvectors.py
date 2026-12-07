#!/usr/bin/env python3
"""
convert_eigenvectors.py

Convert Phonopy-format HiPhive force constants to GPUMD's eigenvector format.

Usage: python -m gete_transport.force_constants.convert_eigenvectors FORCE_CONSTANTS model.xyz [output]
The default output is eigenvector.in in the current working directory.

The binary starts with signed squared angular frequencies in (2 pi THz)^2.
The column-major eigenvectors follow, in mode order with x, y and z blocks.
The conversion uses the GPUMD natural time unit.
"""

import os
import struct
import sys

import numpy as np

from gete_transport.paths import guard_output

# Physical constants
# GPUMD natural time: sqrt(amu Å² / eV).
# TIME_UNIT_CONVERSION = t_nat / 1e-15 s = 10.1805 (fs per natural time unit)
TIME_UNIT_CONVERSION = 10.180505772308774
NATURAL_TO_THZ = 1.0e6 / (TIME_UNIT_CONVERSION * TIME_UNIT_CONVERSION)

# Atomic masses (amu).
ATOMIC_MASSES = {
    "Ge": 72.630,
    "Te": 127.603,
}


def read_force_constants_phonopy(filepath):
    """Read Phonopy-format force constants.

    Format:
        n_atom  n_atom
        i  j
        Φ_xx Φ_xy Φ_xz
        Φ_yx Φ_yy Φ_yz
        Φ_zx Φ_zy Φ_zz
        ...

    Returns:
        fc: (n_atom, n_atom, 3, 3) ndarray in eV/Å²
    """
    if filepath.lower().endswith((".hdf5", ".h5")):
        import h5py

        with h5py.File(filepath, "r") as stream:
            fc = np.asarray(stream["force_constants"][:])
        if fc.ndim != 4 or fc.shape[0] != fc.shape[1]:
            raise ValueError("A full, square second-order force-constant array is required")
        return fc
    with open(filepath) as f:
        lines = f.readlines()

    n_atom = int(lines[0].split()[0])
    fc = np.zeros((n_atom, n_atom, 3, 3))

    line_idx = 1  # skip the first header line (n_atom n_atom)
    for _ in range(n_atom * n_atom):
        parts = lines[line_idx].split()
        i = int(parts[0]) - 1
        j = int(parts[1]) - 1
        line_idx += 1
        for a in range(3):
            vals = lines[line_idx].split()
            line_idx += 1
            for b in range(3):
                fc[i, j, a, b] = float(vals[b])

    return fc


def read_masses_from_xyz(filepath):
    """Read atomic species and masses from an extended XYZ file.

    Returns:
        masses: (n_atom,) ndarray in amu
        species: list of str
    """
    with open(filepath) as f:
        n_atom = int(f.readline().strip())
        f.readline()  # comment line
        species = []
        for _ in range(n_atom):
            sp = f.readline().split()[0]
            species.append(sp)

    masses = np.array([ATOMIC_MASSES[sp] for sp in species])
    return masses, species


def build_dynamical_matrix(fc, masses):
    """Construct the dynamical matrix from force constants and masses.

    D_{iα, jβ} = Φ_{iα, jβ} / sqrt(m_i * m_j)

    Args:
        fc: (n_atom, n_atom, 3, 3) force constants in eV/Å²
        masses: (n_atom,) atomic masses in amu

    Returns:
        D: (3*n_atom, 3*n_atom) mass-weighted dynamical matrix
    """
    n_atom = fc.shape[0]
    dim = 3 * n_atom
    D = np.zeros((dim, dim))

    inv_sqrt_m = 1.0 / np.sqrt(masses)
    for i in range(n_atom):
        for j in range(n_atom):
            D[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = fc[i, j] * inv_sqrt_m[i] * inv_sqrt_m[j]

    return D


def validate_acoustic_sum_rule(D, tol=1e-10):
    """Check the three acoustic zero modes at Gamma."""
    eigvals = np.linalg.eigvalsh(D)
    n_zero = np.sum(np.abs(eigvals) < tol)
    if n_zero < 3:
        print(f"  Found {n_zero} zero modes (expected at least three)")
        print(f"  Six smallest eigenvalues: {eigvals[:6]}")
    else:
        print(f"  Acoustic sum rule check passed ({n_zero} zero modes)")
    return eigvals


def write_eigenvector_gpumd(filepath, eigvals, eigvecs, masses, species):
    """Write eigenvalues and eigenvectors in GPUMD binary format.

    GPUMD layout:
      1. dim signed squared angular frequencies in (2 pi THz)^2.
         A negative sign marks an imaginary mode.
      2. dim × dim eigenvector components in column-major order.
         For each mode:
           all x components, all y components, all z components.

    Args:
        filepath: Output path.
        eigvals: (dim,) eigenvalues in eV/(amu Å²).
        eigvecs: (dim, dim) eigenvector matrix, columns are modes.
        masses: (n_atom,) atomic masses.
        species: (n_atom,) species labels.
    """
    dim = len(eigvals)
    n_atom = dim // 3

    # Convert squared frequencies to (2 pi THz)^2.
    om2_thz = (eigvals * NATURAL_TO_THZ).astype(np.float32)

    with guard_output(filepath).open("wb") as f:
        # Write signed eigenvalues.
        f.write(om2_thz.tobytes())

        # Write eigenvectors.
        # GPUMD order: mode, Cartesian component, atom.
        for col in range(dim):
            for a in range(3):  # x, y, z
                for b in range(n_atom):
                    row = a + b * 3
                    val = np.float32(eigvecs[row, col])
                    f.write(struct.pack("f", val))

    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  Wrote {filepath} ({file_size_mb:.1f} MB)")
    print(f"    dim={dim}, n_atom={n_atom}")


def print_frequency_summary(eigvals, species):
    """Report the frequency distribution."""
    om2_thz = eigvals * NATURAL_TO_THZ
    nu_thz = np.sign(om2_thz) * np.sqrt(np.abs(om2_thz)) / (2.0 * np.pi)

    dim = len(eigvals)
    n_imag = np.sum(om2_thz < -1e-12)
    n_zero = np.sum(np.abs(om2_thz) < 1e-12)
    n_real = dim - n_imag - n_zero

    print(f"\n  Frequency distribution ({dim} modes):")
    print(f"  Real: {n_real}, imaginary: {n_imag}, zero: {n_zero}")
    print(f"  Range: {nu_thz[n_zero:].min():.4f} to {nu_thz.max():.4f} THz")

    if n_imag > 0:
        imag_modes = np.where(om2_thz < -1e-12)[0]
        print("  Imaginary modes (index, frequency/THz):")
        for idx in imag_modes[:6]:
            print(f"      mode {idx}: {nu_thz[idx]:.4f} THz")

    return nu_thz


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        print("Usage: convert_eigenvectors FORCE_CONSTANTS model.xyz [output]")
        sys.exit(1)

    fc_path = sys.argv[1]
    xyz_path = sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else "eigenvector.in"

    if os.path.exists(out_path):
        raise FileExistsError(out_path)
    print(f"Force constants: {fc_path}")
    print(f"model.xyz:       {xyz_path}")
    print(f"Output: {out_path}")

    # Read force constants.
    print("\n[1/4] Reading force constants")
    fc = read_force_constants_phonopy(fc_path)
    n_atom = fc.shape[0]
    dim = 3 * n_atom
    print(f"  n_atom={n_atom}, dim={dim}, FC shape={fc.shape}")

    # Read masses.
    print("\n[2/4] Reading atomic masses")
    masses, species = read_masses_from_xyz(xyz_path)
    assert len(masses) == n_atom, f"model.xyz has {len(masses)} atoms; expected {n_atom}"
    ge_count = sum(1 for s in species if s == "Ge")
    te_count = sum(1 for s in species if s == "Te")
    print(f"  Ge: {ge_count}, Te: {te_count}")

    # Build and diagonalize the dynamical matrix.
    print("\n[3/4] Diagonalizing the dynamical matrix")
    D = build_dynamical_matrix(fc, masses)
    eigvals = validate_acoustic_sum_rule(D)

    # eigh returns real eigenvectors in ascending eigenvalue order.
    eigvals, eigvecs = np.linalg.eigh(D)

    print_frequency_summary(eigvals, species)

    # Write the GPUMD binary.
    print("\n[4/4] Writing eigenvector.in")
    write_eigenvector_gpumd(out_path, eigvals, eigvecs, masses, species)

    print("Place eigenvector.in in the GPUMD case directory.")


if __name__ == "__main__":
    dim = 0  # for print_frequency_summary reference
    main()
