"""Replot four main and eight supplemental figures with Matplotlib."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from common import ROOT, output_dir

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--only",nargs="+",help="Matplotlib figure IDs: 1–4, S1, S3–S4, S6–S8, S10–S11")
    p.add_argument("--formats",nargs="+",choices=["png","pdf","svg"],default=["png"],
                   help="PNG is always written; optionally add editable PDF/SVG")
    args=p.parse_args()
    destination=output_dir(args.output_dir)/"figures"
    destination.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).resolve().parent/"figures"
    sources = {
        "1": "fig_01_transport_anisotropy", "2": "fig_02_pjt_dynamics",
        "3": "fig_03_metric_pjt_transport", "4": "fig_04_modal_reorganization",
        "S1": "fig_s01_hnemd_convergence", "S3": "fig_s02_gkma_convergence",
        "S4": "fig_s03_collective_displacement_spectra", "S6": "fig_s06_signed_frequencies",
        "S7": "fig_s07_finite_q_reprojection", "S8": "fig_s05_vacf_decay",
        "S10": "fig_s06_modal_transport_descriptors", "S11": "fig_s04_phonon_participation",
    }
    selected = {value.upper() for value in args.only} if args.only else None
    available = set(sources)
    if selected and not selected<=available:
        p.error(f"Unknown figure IDs: {selected-available}")
    env=dict(os.environ,GETE_FIGURE_OUTPUT=str(destination),
             GETE_FIGURE_FORMATS=','.join(args.formats),PYTHONUTF8="1",
             PYTHONDONTWRITEBYTECODE="1",MPLCONFIGDIR=str(output_dir(args.output_dir)/"_mplconfig"),
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    for label, stem in sources.items():
        if selected and label not in selected:
            continue
        print(f"Rendering Fig. {label}", flush=True)
        script = source / f"{stem}.py"
        subprocess.run([sys.executable, "-B", str(script)], cwd=ROOT, env=env, check=True)
        if label.startswith("S"):
            for extension in set(args.formats) | {"png"}:
                rendered = destination / f"{stem}.{extension}"
                if rendered.exists():
                    rendered.replace(destination / f"Fig_{label}.{extension}")

if __name__=="__main__":main()
