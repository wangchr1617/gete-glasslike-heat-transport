"""Common panel and marker conventions for the static response comparisons."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from gete_transport.plotting.style import DPI, PAIR, output_path, save_figure

TEXT = "#222633"
CELLS = ("550", "585")


def apply_response_style():
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": "#363941",
            "axes.linewidth": 0.7,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "axes.titlepad": 6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "legend.frameon": False,
            "legend.fontsize": 8.2,
            "legend.columnspacing": 1.2,
            "legend.handlelength": 1.05,
            "legend.handletextpad": 0.45,
            "legend.borderaxespad": 0.45,
        }
    )


def panel(ax, letter, label, ylabel, bounds, ticks=None):
    ax.set_title(f"({letter})  {label}", loc="left")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*bounds)
    if ticks is not None:
        ax.set_yticks(ticks)
    if bounds[0] < 0:
        ax.axhline(0, lw=0.65, color="#6C7080", zorder=1)


def grouped_bars(ax, vals, labels, names, width=0.32):
    for i, ys in enumerate(vals):
        ax.bar(
            np.arange(len(ys)) + (i - 0.5) * width,
            ys,
            width * 0.94,
            color=PAIR[i],
            label=names[i],
            zorder=2,
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    ax.tick_params(axis="x", length=0)


def pair_legend(ax, loc="upper right"):
    ax.legend(loc=loc, ncols=2, borderpad=0.1)


def render(fig, filename):
    """Preserve the fixed journal canvas across output formats."""
    save_figure(
        fig,
        output_path(filename),
        dpi=DPI,
        facecolor="white",
        bbox_inches=fig.bbox_inches,
        pad_inches=0,
    )
    plt.close(fig)
