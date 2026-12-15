"""Fig. S11. PBE and NEP at fixed metric, commensurate q and primitive response."""

import matplotlib

from gete_transport.io import read_csv
from gete_transport.paths import ROOT
from gete_transport.plotting.style import DEEP_PLUM

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gete_transport.plotting.response_style import (
    CELLS,
    apply_response_style,
    grouped_bars,
    pair_legend,
    panel,
    render,
)
from gete_transport.tables import nep_pbe_response


def main():
    apply_response_style()
    response = nep_pbe_response()
    models = response["models"]
    sites = response["sites"]
    modelnames = ["NEP", "PBE"]
    coords = ["550 K sites", "585 K sites"]
    pairs = read_csv(ROOT / "data/pbe_dft_check/dft_vs_nep_pairs.csv")
    fig, grid = plt.subplots(4, 2, figsize=(6.65, 7.33))
    fig.subplots_adjust(
        top=0.964, bottom=0.052, left=0.096, right=0.982, wspace=0.315, hspace=0.568
    )
    (a, b), (c, d), (e, f), (g, h) = grid
    panel(
        a,
        "a",
        "First-neighbor stiffness",
        r"$\Delta k$ (eV Å$^{-2}$)",
        (-0.73, 0.22),
        np.arange(-0.6, 0.21, 0.2),
    )
    panel(
        b,
        "b",
        "Second neighbors and chains",
        r"$\Delta k_{\mathrm{L}}$ (eV Å$^{-2}$)",
        (-0.031, 0.197),
        [0, 0.05, 0.1, 0.15],
    )
    first = [
        [
            models[name][key][group]
            for key in ("delta_kL_eV_A2", "delta_kT_eV_A2")
            for group in ("short", "long")
        ]
        for name in modelnames
    ]
    far = []
    for model in ("NEP_686", "DFT_54_periodic"):
        rs = [r for r in pairs if r["model"] == model and r["step_A"] == "0.01"]
        others = sorted(
            [r for r in rs if r["group"] in ("2NN", "6.13 A chain")],
            key=lambda r: (float(r["distance_550_A"]), r["species"]),
        )
        assert [r["species"] for r in others] == ["Ge-Ge", "Te-Te"] * 3
        far.append([float(r["delta_longitudinal_eV_A2"]) for r in others])
    grouped_bars(a, first, ["Short L", "Long L", "Short T", "Long T"], modelnames)
    pair_legend(a, "lower right")
    grouped_bars(b, far, ["Ge", "Te"] * 3, modelnames, 0.37)
    for i, x in enumerate([0.5, 2.5, 4.5]):
        b.text(
            x,
            -0.218,
            ["4.31 Å", "4.35 Å", "6.13 Å"][i],
            transform=b.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.2,
        )
    for x in [1.5, 3.5]:
        b.axvline(x, lw=0.8, ls=":", color=DEEP_PLUM)
    panel(c, "c", "Signed frequencies at (0,0,1)/7", r"$\nu$ (THz)", (-2.05, 1.23), [-2, -1, 0, 1])
    grouped_bars(
        c,
        [
            [branch[f"nu_{t}_THz"] for branch in models[name]["branches"] for t in CELLS]
            for name in modelnames
        ],
        ["550 K", "585 K"] * 2,
        modelnames,
    )
    c.axvline(1.5, lw=0.8, ls=":", color=DEEP_PLUM)
    for i in range(2):
        c.text(
            0.5 + 2 * i,
            -0.218,
            f"Branch {i + 1}",
            transform=c.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.2,
        )
    panel(
        d,
        "d",
        "PBE–NEP polarization overlap",
        r"Minimum $\cos^2\theta$",
        (0, 1),
        [0, 0.25, 0.5, 0.75, 1],
    )
    overlaps = [sites[t]["min_cos2"] for t in CELLS]
    d.bar([0, 1], overlaps, width=0.46, color=DEEP_PLUM)
    d.set_xticks([0, 1], coords)
    d.tick_params(axis="x", length=0)
    d.set_xlim(-0.65, 1.65)
    for i, y in enumerate(overlaps):
        d.text(i, y + 0.035, f"{y:.3f}", ha="center", va="bottom", fontsize=8.5)
    panel(e, "e", "Ge Born effective charge", r"$Z^*$ ($e$)", (0, 11.5), [0, 2, 4, 6, 8, 10])
    panel(f, "f", "Electronic permittivity", r"$\varepsilon_\infty$", (0, 72), [0, 20, 40, 60])
    panel(g, "g", "Bond population (s/p)", "−ICOHP (eV)", (0, 2.4), [0, 0.5, 1, 1.5, 2])
    panel(h, "h", "Bond index (s/p)", "ICOBI", (0, 0.62), [0, 0.2, 0.4, 0.6])
    for ax, key in [(e, "Zstar_Ge_e"), (f, "epsilon_infinity")]:
        grouped_bars(
            ax,
            [[sites[t][key][k] for k in ("axial", "basal")] for t in CELLS],
            ["Axial", "In-plane"],
            coords,
            0.275,
        )
    # The endpoint legend in (e) applies to all four primitive-cell panels.
    pair_legend(e, "upper center")
    for ax, key in [(g, "minus_ICOHP_eV"), (h, "ICOBI")]:
        grouped_bars(
            ax,
            [[sites[t][key][k] for k in ("short", "long")] for t in CELLS],
            ["Short", "Long"],
            coords,
            0.275,
        )
    render(fig, "fig_s11_pbe_response.png")


if __name__ == "__main__":
    main()
