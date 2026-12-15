"""Shared PRB figure settings and output paths."""

import os
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import AutoMinorLocator

from gete_transport.paths import DEFAULT_OUTPUT, guard_output

DPI = 600
DEEP_BLUE = "#33539E"
STEEL_BLUE = "#637EB5"
LAVENDER = "#8877B1"
ROSE = "#AD628F"
DEEP_PLUM = "#87446B"
COOL_SLATE = "#525C6E"
BG_FERRO = "#F2F5FA"
BG_PARA = "#FAF3F7"
BG_NEUTRAL = "#F5F6F8"
BORDER_GRAY = "#D3D6DA"
TEXT_DARK = "#262626"
SPINE_DARK = "#333333"
PAIR = (DEEP_BLUE, ROSE)
TRIPLE = (DEEP_BLUE, LAVENDER, ROSE)
DIVERGING = mpl.colormaps["PuOr"]
# Single-panel figures use a common physical canvas; colourbars fit inside it.
SINGLE_PANEL_SIZE = (3.6, 2.65)
# Temperature is encoded consistently in all temperature-comparison figures.
TEMPERATURE_CMAP = LinearSegmentedColormap.from_list(
    "prb_temperature",
    [(0.0, DEEP_BLUE), (0.50, STEEL_BLUE), (0.57, LAVENDER), (0.70, ROSE), (1.0, DEEP_PLUM)],
    N=1024,
)
TEMPERATURE_NORM = Normalize(vmin=300, vmax=800)


def temperature_color(temperature):
    return TEMPERATURE_CMAP(TEMPERATURE_NORM(temperature))


def apply_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.grid": False,
            "axes.linewidth": 0.7,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "legend.fontsize": 7.2,
            "legend.title_fontsize": 7.2,
            "legend.fancybox": False,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#D3D6DA",
            "text.color": "#262626",
            "axes.labelcolor": "#262626",
            "axes.edgecolor": "#333333",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": DPI,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def apply_panel_style(font_size=8.0):
    """Boxed panels with inward ticks on all four sides in Figs. 2, 4, S6 and S7."""
    apply_style()
    mpl.rcParams.update(
        {
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": font_size,
            "axes.labelsize": font_size + 0.6,
            "axes.titlesize": font_size + 0.8,
            "xtick.labelsize": font_size - 0.6,
            "ytick.labelsize": font_size - 0.6,
            "legend.fontsize": font_size - 0.7,
            "legend.title_fontsize": font_size - 0.5,
            "axes.linewidth": 0.75,
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "lines.linewidth": 1.35,
            "lines.markersize": 4.6,
            "errorbar.capsize": 2.2,
            "legend.framealpha": 0.92,
            "legend.facecolor": "white",
            "legend.borderpad": 0.3,
            "legend.handlelength": 1.5,
            "legend.handletextpad": 0.45,
            "legend.labelspacing": 0.28,
            "savefig.edgecolor": "none",
            "savefig.pad_inches": 0.05,
        }
    )


def style_axes(ax, minor_x=True, minor_y=True):
    ax.tick_params(which="both", direction="in", top=True, right=True)
    if minor_x:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor_y:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def participation_cmap():
    # Sequential lightness; avoids the nearly white middle of the old palette.
    return mpl.colors.ListedColormap(mpl.colormaps["viridis"](np.linspace(0.15, 0.85, 256)))


def output_path(name):
    default = DEFAULT_OUTPUT / "figures"
    destination = guard_output(os.environ.get("GETE_FIGURE_OUTPUT", default))
    destination.mkdir(parents=True, exist_ok=True)
    return destination / name


def save_figure(fig, filename, **kwargs):
    """Save the PNG and optional editable PDF/SVG with the same canvas settings."""
    fig.savefig(filename, **kwargs)
    formats = os.environ.get("GETE_FIGURE_FORMATS", "png").split(",")
    vector_kwargs = {key: value for key, value in kwargs.items() if key != "metadata"}
    if "pdf" in formats:
        fig.savefig(Path(filename).with_suffix(".pdf"), **vector_kwargs)
    if "svg" in formats:
        fig.savefig(Path(filename).with_suffix(".svg"), **vector_kwargs)
