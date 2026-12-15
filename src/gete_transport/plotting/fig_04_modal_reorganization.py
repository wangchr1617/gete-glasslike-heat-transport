#!/usr/bin/env python3
"""PRB Fig. 4: effective modes, GKMA sectors, and MD conductivity agreement.

Panels (a)-(c) use nine temperature-specific quadratic projection bases.
Panel (d) compares HNEMD and GKMA on their common nine-temperature grid.
"""

from __future__ import annotations

import matplotlib

from gete_transport.paths import ROOT
from gete_transport.plotting import style as ms
from gete_transport.plotting.style import output_path, save_figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

GKMA = ROOT / "data/gkma" / "processed"
# Use the historical source to reproduce the figure. Block errors are converted
# to sample SEM below. The rebuilt HNEMD table already applies that correction.
HNEMD_CSV = ROOT / "data/legacy/hnemd_tensor_source.csv"
OUTPUT = output_path("fig_04_modal_reorganization")
TEMPERATURES = np.array([300, 400, 500, 550, 585, 600, 650, 700, 800])
TC = 585
N_MODES = 2058
BIN_WIDTH = 0.10
BIN_EDGES = np.arange(-1.8, 5.6 + BIN_WIDTH, BIN_WIDTH)
BIN_CENTERS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2
ms.apply_panel_style()


def read_modes(temperature: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(GKMA / f"{temperature}K" / "modal_results.npz") as result:
        kappa_mode = result["kappa_mode_total_xyz_mean"].mean(axis=1)
    omega_squared = np.fromfile(
        ROOT / "simulations/gpumd/gkma" / f"{temperature}K" / "eigenvector.in",
        dtype=np.float32,
        count=N_MODES,
    )
    if omega_squared.size != N_MODES or kappa_mode.size != N_MODES:
        raise ValueError(f"Unexpected number of GKMA modes at {temperature} K")
    frequency = np.sign(omega_squared) * np.sqrt(np.abs(omega_squared)) / (2 * np.pi)
    return frequency, kappa_mode


def transport_on_common_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hnemd = pd.read_csv(HNEMD_CSV).set_index("T")
    if not hnemd.index.is_unique or not set(TEMPERATURES).issubset(hnemd.index):
        raise ValueError("HNEMD source must contain each common-grid temperature once")
    hnemd = hnemd.loc[TEMPERATURES]
    hnemd_value = ((hnemd["kappa_para"] + 2 * hnemd["kappa_perp"]) / 3).to_numpy()

    # The source CSV used population-normalized block errors. The manuscript's
    # Table S1 reports sample SEM for ten 1 ns blocks (nine degrees of freedom).
    sample_sem_factor = np.sqrt(10 / 9)
    hnemd_sem = (
        np.sqrt(hnemd["kappa_para_err"] ** 2 + 4 * hnemd["kappa_perp_err"] ** 2)
        / 3
        * sample_sem_factor
    ).to_numpy()

    gkma_value, gkma_sem = [], []
    for temperature in TEMPERATURES:
        with np.load(GKMA / f"{temperature}K" / "modal_results.npz") as result:
            values = result["kappa_total_scalar_values"]
            if values.size != 10:
                raise ValueError(f"Expected ten GKMA trajectories at {temperature} K")
            gkma_value.append(values.mean())
            gkma_sem.append(values.std(ddof=1) / np.sqrt(values.size))
    return hnemd_value, hnemd_sem, np.asarray(gkma_value), np.asarray(gkma_sem)


negative_fraction = []
spectra, sectors = [], []
for temperature in TEMPERATURES:
    frequency, kappa_mode = read_modes(int(temperature))
    negative_fraction.append(100 * np.mean(frequency < 0))
    spectra.append(np.histogram(frequency, bins=BIN_EDGES, weights=kappa_mode)[0] / BIN_WIDTH)
    sectors.append(
        [
            kappa_mode[frequency < 0].sum(),
            kappa_mode[(frequency >= 0) & (frequency < 2)].sum(),
            kappa_mode[frequency >= 2].sum(),
        ]
    )
spectra = np.asarray(spectra)
sectors = np.asarray(sectors)
hnemd_value, hnemd_sem, gkma_value, gkma_sem = transport_on_common_grid()


assert np.isclose(hnemd_value[TEMPERATURES == 585][0], 0.857, atol=0.001)
assert np.isclose(gkma_value[TEMPERATURES == 585][0], 0.790, atol=0.001)
assert np.isclose(sectors[TEMPERATURES == 585, 0][0], 0.088, atol=0.001)

fig, axes = plt.subplots(2, 2, figsize=(6.95, 5.25))
ax_a, ax_b, ax_c, ax_d = axes.ravel()
fig.subplots_adjust(
    left=0.102,
    right=0.905,
    bottom=0.105,
    top=0.945,
    wspace=0.315,
    hspace=0.285,
)

# Panel (a): Fraction of the complete fitted basis below zero
ax_a.axvspan(280, TC, color=ms.BG_FERRO, alpha=0.80, zorder=0)
ax_a.axvspan(TC, 820, color=ms.BG_PARA, alpha=0.80, zorder=0)
ax_a.axvline(TC, color=ms.COOL_SLATE, ls="--", lw=0.9, alpha=0.8, zorder=1)
counts = np.genfromtxt(ROOT / "data/gkma/signed_frequency_counts.csv", delimiter=",", names=True)
np.testing.assert_array_equal(counts["temperature_K"], TEMPERATURES)
np.testing.assert_allclose(100 * counts["fraction_nu_lt_0"], negative_fraction, atol=1e-7, rtol=0)
ax_a.fill_between(
    TEMPERATURES, 0, 100 * counts["fraction_nu_lt_0"], color=ms.ROSE, alpha=0.13, linewidth=0
)
ax_a.plot(
    counts["temperature_K"],
    100 * counts["fraction_nu_lt_0"],
    "o-",
    color=ms.ROSE,
    markerfacecolor="white",
    label=r"$\nu < 0$ (2,058 modes)",
)
ax_a.set(
    xlim=(280, 820),
    ylim=(-0.6, 15),
    xlabel="Temperature (K)",
    ylabel="Negative-curvature fraction (%)",
)
ax_a.legend(loc="upper left", fontsize=7.5, frameon=False)
ax_a.text(TC + 9, 13.0, r"$T_c$", color=ms.ROSE, fontsize=7.5)
ax_a.set_xticks([300, 400, 500, 600, 700, 800])
ms.style_axes(ax_a)

# Panel (b): Signed conductivity density with white at zero
scale = np.nanpercentile(np.abs(spectra), 98)
mesh = ax_b.pcolormesh(
    BIN_CENTERS,
    TEMPERATURES,
    spectra,
    cmap=ms.DIVERGING,
    shading="nearest",
    rasterized=True,
    norm=TwoSlopeNorm(vmin=-scale, vcenter=0.0, vmax=scale),
)
ax_b.axvline(0.0, color="#777777", ls="--", lw=0.9, alpha=0.85)
ax_b.axvline(2.0, color="#777777", ls=":", lw=0.9, alpha=0.85)
ax_b.axhline(TC, color="#777777", ls="--", lw=0.9, alpha=0.85)
ax_b.set(
    xlim=(BIN_EDGES[0], BIN_EDGES[-1]),
    xlabel="Signed effective frequency (THz)",
    ylabel="Temperature (K)",
)
ms.style_axes(ax_b, minor_x=True, minor_y=False)

cax = inset_axes(
    ax_b,
    width="3.5%",
    height="100%",
    loc="lower left",
    bbox_to_anchor=(1.028, 0, 1, 1),
    bbox_transform=ax_b.transAxes,
    borderpad=0,
)
cbar = fig.colorbar(mesh, cax=cax)
cbar.set_label(
    r"$\kappa_\nu$ (W m$^{-1}$ K$^{-1}$ THz$^{-1}$)", fontsize=8.2, labelpad=4, color=ms.TEXT_DARK
)
cbar.ax.tick_params(direction="in", length=3.0, width=0.65, labelsize=7.0)
cbar.outline.set_linewidth(0.7)
cbar.outline.set_edgecolor(ms.SPINE_DARK)

# Panel (c): Sector-integrated projected conductivity
ax_c.axvspan(280, TC, color=ms.BG_FERRO, alpha=0.80, zorder=0)
ax_c.axvspan(TC, 820, color=ms.BG_PARA, alpha=0.80, zorder=0)
ax_c.axvline(TC, color=ms.COOL_SLATE, ls="--", lw=0.9, alpha=0.8, zorder=1)
ax_c.axhline(0.0, color=ms.BORDER_GRAY, ls="--", lw=0.75, zorder=1)
ax_c.fill_between(TEMPERATURES, 0.0, sectors[:, 0], color=ms.ROSE, alpha=0.13, zorder=2)

for idx, lbl, col, mk in (
    (1, r"$0 \leq \nu < 2$ THz", ms.DEEP_BLUE, "o"),
    (2, r"$\nu \geq 2$ THz", ms.LAVENDER, "s"),
    (0, r"$\nu < 0$", ms.ROSE, "D"),
):
    ax_c.plot(
        TEMPERATURES,
        sectors[:, idx],
        marker=mk,
        color=col,
        lw=1.45,
        markersize=4.7,
        markerfacecolor="white",
        markeredgewidth=1.2,
        label=lbl,
        zorder=4 if idx == 0 else 3,
    )
ax_c.text(
    TC - 14, 0.99, r"$T_c$", fontsize=7.4, fontweight="bold", color=ms.ROSE, ha="right", va="top"
)
ax_c.set(
    xlim=(280, 820),
    ylim=(-0.04, 1.06),
    xlabel="Temperature (K)",
    ylabel=r"Projected $\kappa$ (W m$^{-1}$ K$^{-1}$)",
)
ax_c.set_xticks([300, 400, 500, 600, 700, 800])
ms.style_axes(ax_c)
ax_c.legend(
    loc="upper right",
    fontsize=7.1,
    frameon=True,
    facecolor="white",
    edgecolor=ms.BORDER_GRAY,
    framealpha=0.94,
    handlelength=1.35,
    labelspacing=0.30,
)

# Panel (d): Tensor-trace HNEMD vs GKMA comparison
ax_d.axvspan(280, TC, color=ms.BG_FERRO, alpha=0.80, zorder=0)
ax_d.axvspan(TC, 820, color=ms.BG_PARA, alpha=0.80, zorder=0)
ax_d.axvline(TC, color=ms.COOL_SLATE, ls="--", lw=0.9, alpha=0.8, zorder=1)
ax_d.fill_between(TEMPERATURES, gkma_value, hnemd_value, color=ms.DEEP_PLUM, alpha=0.10, zorder=2)

for val, sem, mk, col, lbl in (
    (hnemd_value, hnemd_sem, "s", ms.DEEP_BLUE, "HNEMD"),
    (gkma_value, gkma_sem, "o", ms.ROSE, "GKMA"),
):
    ax_d.errorbar(
        TEMPERATURES,
        val,
        yerr=sem,
        fmt=mk + "-",
        color=col,
        lw=1.45,
        markersize=4.7,
        markerfacecolor="white",
        markeredgewidth=1.2,
        elinewidth=0.9,
        capsize=2.4,
        label=lbl,
        zorder=4,
    )
ax_d.text(
    TC - 14, 2.32, r"$T_c$", fontsize=7.4, fontweight="bold", color=ms.ROSE, ha="right", va="top"
)
ax_d.set(
    xlim=(280, 820),
    ylim=(0.0, 2.46),
    xlabel="Temperature (K)",
    ylabel=r"Tensor-trace $\kappa$ (W m$^{-1}$ K$^{-1}$)",
)
ax_d.set_xticks([300, 400, 500, 600, 700, 800])
ms.style_axes(ax_d)
ax_d.legend(
    loc="upper right",
    fontsize=7.1,
    frameon=True,
    facecolor="white",
    edgecolor=ms.BORDER_GRAY,
    framealpha=0.94,
    handlelength=1.35,
    labelspacing=0.30,
)

# Consistent bold PRB panel labels
for lbl, ax in zip("abcd", (ax_a, ax_b, ax_c, ax_d)):
    ax.set_title(
        f"({lbl})", loc="center", fontsize=9.2, fontweight="bold", color=ms.TEXT_DARK, pad=4.5
    )

save_figure(
    fig,
    OUTPUT.with_suffix(".png"),
    dpi=600,
    pad_inches=0.05,
    bbox_inches="tight",
    facecolor="white",
    edgecolor="none",
)
plt.close(fig)
print(f"[OK] Saved {OUTPUT.with_suffix('.png')}")
