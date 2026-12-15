# Fixed-metric PBE calculations for GeTe

[Section S7, Table S6 and Fig. S11](../../docs/reproduction.md#fixed-metric-pbe-check)
compare the 550 and 585 K internal coordinates in **one 550 K cell**.
The temperature labels identify reference structures. All 80 VASP 6.4.0
calculations use fixed ions. The response analysis used Phonopy 4.1.0
and the two-center projections used LOBSTER 5.1.1.

## Inputs

The [manifest](../../data/pbe_dft_check/manifest.json) lists the cases,
lattice vectors, fractional positions, polar axis, threefold rotation and
input hashes. The [550 K](geometry/550.xyz) and [585 K](geometry/585.xyz)
reference files contain their own native cells. Convert each set of positions
to fractions in its own cell before using the 550 K lattice for both endpoints.

The two directories [cell-550-internal-550](cases/cell-550-internal-550/)
and [cell-550-internal-585](cases/cell-550-internal-585/) each contain 40 cases.

| Name within each endpoint | Atoms | Cases | Γ-centered mesh | Use |
| --- | ---: | ---: | --- | --- |
| `fc3-h*-{Ge,Te}-d{0,1}-{m,p}` | 54 | 16 | 4×4×4 | 3×3×3 pair stiffnesses, axial and basal displacements |
| `q7-h*-{Ge,Te}-d*-{m,p}` | 14 | 16 | 12×12×2 | Direct (0,0,1)/7 modes in a 1×1×7 cell |
| `response-k{12,16,20,24}` | 2 | 4 | k³ | DFPT Born charges and electronic permittivity |
| `bond-k{16,24}-sp` | 2 | 2 | k³ | Eight bands for Ge 4s/4p and Te 5s/5p |
| `bond-k{16,24}-spd` | 2 | 2 | k³ | Eighteen-band VASP controls only |

The `fc3` prefix denotes the supercell size. These cases measure second
derivatives. In `case.json`, `site` is 0 for Ge or 1 for Te. The suffix
`m` or `p` selects −h or +h along the recorded unit vector. Both species
use h = 0.01 and 0.005 Å in the 54-atom cells. In the 14-atom cells d0–d2
are Cartesian x, y, z at 0.01 Å. Only x is repeated at 0.005 Å.

## Running the calculations

1. Copy a case to a separate working directory. Supply your own licensed
   PAW-PBE datasets for **Ge 05Jan2001 followed by Te 08Apr2002**, in the
   order specified by `POSCAR`. Concatenate them under VASP's standard
   potential filename. Check the combined SHA-256 against `paw_pbe_sha256`
   in the manifest. No pseudopotential or electronic restart data are distributed.
2. Run the standard VASP executable in each case directory with its
   `INCAR`, `KPOINTS` and `POSCAR`. Use PBE, 550 eV, Gaussian smearing
   of 0.05 eV, `EDIFF=1e-8` eV and `NSW=0`. Preserve the endpoint coordinates.
   Adjust only the parallel layout to suit the installation.
3. Form force derivatives as `[F(−h) − F(+h)]/(2h)`. For the 54-atom
   calculation rotate the basal column and the lattice translations by
   120° and 240°, fit the Cartesian columns and impose reciprocity and
   the acoustic sum rule. For the 14-atom calculation Fourier transform
   the seven translations at q = (0,0,1)/7. Compare the two lowest signed
   frequencies and mass-weighted matrices against the
   [commensurate spectra](../../data/pbe_dft_check/commensurate_q7_spectra.csv)
   and [matrices](../../data/pbe_dft_check/dft_dynamical_and_ifc_matrices.npz).
4. Read the `LEPSILON` response on 20³ and 24³ meshes. Use 24³ for the
   axial and basal projections and for the Phonopy Gonze–Lee and Wang
   checks at the commensurate q. The 12³ and 16³ responses are coarse-mesh
   controls.
5. Retain the locally generated full-mesh wave functions from each
   `bond-*-sp` run. In separate copies of that calculation run LOBSTER
   with the respective `grid-2001/lobsterin` and `grid-4001/lobsterin`.
   The built-in `pbeVaspFit2015` s/p basis needs no custom orbital files.
   For a total-spilling report on the 16³ control, enable
   `printTotalSpilling` as in the 24³ input. The energy interval is −15
   to 6 eV with 0.05 eV broadening. Average the three short and three long
   Ge–Te contacts separately within 2.9–3.3 Å. Use the 24³, 4001-point
   results for Table S6. The absolute total spilling of 7.73% and 7.70%
   limits these projections to semiquantitative comparisons.

The four `-spd` VASP controls are included in the count of 80. Their
projections and custom basis files are outside the reported s/p analysis.
The archived [numerical results](../../data/pbe_dft_check/) suffice to
rebuild the table and figure without running licensed software.
