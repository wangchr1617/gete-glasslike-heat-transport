"""Render four main figures and ten supplemental figures using Matplotlib."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from gete_transport.paths import ROOT, output_dir

FIGURES = {
    "1": "fig_01_transport_anisotropy",
    "2": "fig_02_pjt_dynamics",
    "3": "fig_03_metric_pjt_transport",
    "4": "fig_04_modal_reorganization",
    "S1": "fig_s01_hnemd_convergence",
    "S3": "fig_s03_gkma_convergence",
    "S4": "fig_s04_displacement_spectra",
    "S6": "fig_s06_signed_frequencies",
    "S7": "fig_s07_finite_q_reprojection",
    "S8": "fig_s08_vacf_decay",
    "S10": "fig_s10_static_pairs",
    "S11": "fig_s11_pbe_response",
    "S12": "fig_s12_modal_descriptors",
    "S13": "fig_s13_phonon_participation",
}


def main():
    """Dispatch the selected plotting modules in independent processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--only", nargs="+", type=str.upper, choices=tuple(FIGURES))
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png"])
    args = parser.parse_args()
    out = output_dir(args.output_dir)
    env = dict(
        os.environ,
        GETE_FIGURE_OUTPUT=str(out / "figures"),
        GETE_FIGURE_FORMATS=",".join(args.formats),
        MPLCONFIGDIR=str(out / "_mplconfig"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    for label, module in FIGURES.items():
        if args.only and label not in args.only:
            continue
        print(f"Rendering Fig. {label}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-m", f"gete_transport.plotting.{module}"],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
