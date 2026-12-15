#!/usr/bin/env python3
"""Main Fig. 2: PJT dynamics with six independent 585 K trajectories."""

from __future__ import annotations

import csv
import json
import os

import matplotlib

from gete_transport.paths import ROOT
from gete_transport.plotting import style as ms
from gete_transport.plotting.style import output_path, save_figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = ROOT
DATA = os.path.join(PROJECT_ROOT, "data/pjt", "replicas")
OUTPUT_STEM = str(output_path("fig_02_pjt_dynamics"))
OUTPUT = f"{OUTPUT_STEM}.png"
TEMPERATURES = (550, 585, 650)
REPLICAS = {550: (1, 2, 3), 585: (1, 2, 3, 4, 5, 6), 650: (1, 2, 3)}
TEMP_COLORS = dict(zip(TEMPERATURES, ms.TRIPLE))
ms.apply_panel_style(7.6)


def read_csv(path: str) -> dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty data file: {path}")
    return {key: np.asarray([float(row[key]) for row in rows]) for key in rows[0]}


def sem(values: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.std(values, axis=axis, ddof=1) / np.sqrt(values.shape[axis])


summaries, correlations, spectra = {}, {}, {}
reference_time = reference_frequency = None
for temperature in TEMPERATURES:
    summaries[temperature], corr_reps, spec_reps = [], [], []
    for replica in REPLICAS[temperature]:
        analysis = os.path.join(DATA, f"{temperature}K", f"traj_{replica:02d}")
        with open(os.path.join(analysis, "summary.json"), encoding="utf-8") as stream:
            summary = json.load(stream)
        if summary["temperature_K"] != temperature or summary["replica"] != replica:
            raise ValueError(f"Metadata mismatch: {analysis}")
        summaries[temperature].append(summary)
        correlation = read_csv(os.path.join(analysis, "correlation.csv"))
        spectrum = read_csv(os.path.join(analysis, "spectrum.csv"))
        if reference_time is None:
            reference_time = correlation["time_ps"]
            reference_frequency = spectrum["frequency_THz"]
        if not np.array_equal(correlation["time_ps"], reference_time):
            raise ValueError("Correlation time grids differ")
        if not np.array_equal(spectrum["frequency_THz"], reference_frequency):
            raise ValueError("Spectrum frequency grids differ")
        corr_reps.append(correlation)
        spec_reps.append(spectrum)
    correlations[temperature] = {
        key: np.stack([item[key] for item in corr_reps]) for key in corr_reps[0]
    }
    spectra[temperature] = {
        key: np.stack([item[key] for item in spec_reps]) for key in spec_reps[0]
    }


# (a) The temperature series and its independent-trajectory errors.
points = json.loads((ROOT / "data/pjt/native_pjt_7temp_summary.json").read_text())["points"]
assert [p["temperature_K"] for p in points] == [550, 570, 580, 585, 590, 600, 650]
for point in points:
    t = point["temperature_K"]
    if t in summaries:
        for field in ("mean_local_pjt_A", "mean_collective_order_ratio"):
            sample = np.array([r[field] for r in summaries[t]])
            np.testing.assert_allclose(
                [sample.mean(), sem(sample)], [point[field]["mean"], point[field]["sem"]]
            )
fig = plt.figure(figsize=(7.32, 2.85))
ax = fig.add_axes([0.066, 0.162, 0.230, 0.739])
x = [p["mean_local_pjt_A"]["mean"] for p in points]
y = [p["mean_collective_order_ratio"]["mean"] for p in points]
temps = [p["temperature_K"] for p in points]
colors = ms.TEMPERATURE_CMAP
offsets = [(-5, 4), (-5, 2), (5, 1), (5, 9), (0, -10), (6, 4), (-4, 6)]
for i, (t, p) in enumerate(zip(temps, points)):
    c = colors(i / 6)
    ax.errorbar(
        x[i],
        y[i],
        xerr=p["mean_local_pjt_A"]["sem"],
        yerr=p["mean_collective_order_ratio"]["sem"],
        fmt="D" if t == 585 else "o",
        markersize=4,
        mfc=c if t == 585 else "white",
        mec=c,
        ecolor=c,
        capsize=1.6,
        elinewidth=0.8,
        zorder=3,
    )
    ax.annotate(
        f"{t} K",
        (x[i], y[i]),
        xytext=offsets[i],
        textcoords="offset points",
        ha="right" if i in (0, 1, 6) else "left",
        va="center",
        fontsize=7.0,
        color=ms.TEXT_DARK,
        fontweight="bold" if t == 585 else "normal",
    )
ax.set(
    xlim=(0.339, 0.363),
    ylim=(0, 0.54),
    xticks=[0.34, 0.35, 0.36],
    yticks=np.arange(0, 0.51, 0.1),
    xlabel="Mean local PJT amplitude (Å)",
    ylabel=r"Collective/local PJT ratio $R$",
)
ax.set_title("(a)", fontsize=9, fontweight="bold", pad=2)
ms.style_axes(ax)

# (b) Twelve rows in each map. The original time windows and normalization
# are retained. The diverging color scale centers at zero.
ax_local = fig.add_axes([0.393, 0.648, 0.202, 0.253])
ax_collective = fig.add_axes([0.393, 0.162, 0.202, 0.253])
cax = fig.add_axes([0.611, 0.162, 0.010, 0.722])
local_rows = np.asarray([row for t in TEMPERATURES for row in correlations[t]["C_self_connected"]])
collective_rows = np.asarray(
    [row for t in TEMPERATURES for row in correlations[t]["C_collective_connected"]]
)
assert local_rows.shape[0] == collective_rows.shape[0] == 12
time = reference_time
local_use, collective_use = time <= 0.5, time <= 10.0
norm = TwoSlopeNorm(vmin=-0.25, vcenter=0.0, vmax=1.0)
image = ax_local.imshow(
    local_rows[:, local_use],
    aspect="auto",
    origin="upper",
    extent=(time[local_use][0], time[local_use][-1], 11.5, -0.5),
    cmap=ms.DIVERGING,
    norm=norm,
    interpolation="nearest",
    rasterized=True,
)
ax_collective.imshow(
    collective_rows[:, collective_use],
    aspect="auto",
    origin="upper",
    extent=(time[collective_use][0], time[collective_use][-1], 11.5, -0.5),
    cmap=ms.DIVERGING,
    norm=norm,
    interpolation="nearest",
    rasterized=True,
)
for heat_axis in (ax_local, ax_collective):
    heat_axis.axhline(2.5, color="white", linewidth=1.0)
    heat_axis.axhline(8.5, color="white", linewidth=1.0)
    heat_axis.set_ylim(11.5, -0.5)
ax_local.set_yticks((1, 5.5, 10), labels=("550", "585", "650"))
ax_collective.set_yticks((1, 5.5, 10), labels=("550", "585", "650"))
ax_local.set_xticks(np.arange(0, 0.51, 0.1))
ax_local.set_xlabel("Lag time (ps)", labelpad=1)
ax_collective.set_xlabel("Lag time (ps)", labelpad=3)
ax_local.set_ylabel("T (K)", labelpad=2)
ax_collective.set_ylabel("T (K)", labelpad=2)
ax_local.set_title("(b)  Local", fontsize=9, fontweight="bold", loc="center", pad=2)
ax_collective.set_title("Collective", fontsize=8.4, fontweight="bold", loc="center", pad=2)
colorbar = fig.colorbar(image, cax=cax)
colorbar.set_ticks([-0.25, 0, 0.5, 1], labels=["−0.25", "0", "0.5", "1"])
colorbar.ax.set_title(r"$C_{\rm conn}$", fontsize=8.2, pad=6)
colorbar.ax.tick_params(direction="in", length=3.0, width=0.6, labelsize=6.8)


# (c) Identical frequency grid for the three independent trajectory groups.
ax = fig.add_axes([0.757, 0.162, 0.231, 0.739])
frequency = reference_frequency
use = (frequency >= 0) & (frequency <= 5.0)
frequency = frequency[use]
means = {t: np.mean(spectra[t]["normalized_density"][:, use], axis=0) for t in TEMPERATURES}
errors = {t: sem(spectra[t]["normalized_density"][:, use], axis=0) for t in TEMPERATURES}
for temperature, linestyle in zip(TEMPERATURES, ("-", "--", ":")):
    mean, error = means[temperature], errors[temperature]
    color = TEMP_COLORS[temperature]
    ax.fill_between(
        frequency,
        np.maximum(mean - error, 0),
        mean + error,
        color=color,
        alpha=0.13,
        linewidth=0,
    )
    ax.plot(
        frequency, mean, color=color, linestyle=linestyle, linewidth=1.35, label=f"{temperature} K"
    )
ax.set_xlim(0, 5)
ax.set_ylim(0, 0.65)
ax.set_yticks((0, 0.2, 0.4, 0.6))
ax.set_xlabel("Frequency (THz)", labelpad=3)
ax.set_ylabel(r"Normalized spectral density (THz$^{-1}$)", labelpad=1)
ax.set_title("(c)", fontsize=9, fontweight="bold", loc="center", pad=3)
ax.legend(loc="upper right", fontsize=6.9, frameon=False)

save_figure(
    fig, OUTPUT, dpi=600, facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.05
)

plt.close(fig)

print(f"Saved: {OUTPUT}")
