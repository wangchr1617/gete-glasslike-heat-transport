"""Fig. S10. Static NEP pair substitutions and the real-space cutoff scan."""

import matplotlib

from gete_transport.io import read_csv
from gete_transport.paths import ROOT
from gete_transport.plotting.style import DEEP_PLUM, PAIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath

from gete_transport.plotting.response_style import (
    CELLS,
    TEXT,
    apply_response_style,
    grouped_bars,
    panel,
    render,
)

SRC = ROOT / "data/static_pair_decomp"


def select(name):
    """Use the 0.005 Å series for the four-reference decomposition."""
    return [r for r in read_csv(SRC / f"{name}.csv") if r["step_A"] == "0.005"]


def main():
    apply_response_style()
    pairs = {
        (r["cell"], r["category"]): r
        for r in select("pair_shells")
        if r["category"].startswith("1NN")
    }
    swaps = {
        (r["cell"], r["group"], r["experiment"]): r
        for r in select("forward_leaveoneout")
        if r["group_kind"] == "aggregate"
    }
    scan = {
        (r["cell"], r["internal"], float(r["cutoff_A"])): int(r["rank_0.20THz"])
        for r in select("rcut_scan")
        if r["experiment"] == "cumulative"
    }
    qshare = {
        r["cell"]: float(r["signed_share"])
        for r in select("mode_expectations")
        if r["group"] == "1NN combined" and r["q"] == "(0, 0, 1)" and r["mode"] == "1"
    }
    labels = ["550 K metric", "585 K metric"]
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(6.65, 4.12))
    fig.subplots_adjust(
        left=0.096, right=0.982, bottom=0.125, top=0.924, wspace=0.315, hspace=0.545
    )
    panel(
        a,
        "a",
        "First-neighbor stiffness",
        r"$\Delta k$ (eV Å$^{-2}$)",
        (-0.38, 0.175),
        np.arange(-0.3, 0.16, 0.1),
    )
    grouped_bars(
        a,
        [
            [
                float(pairs[m, "1NN " + g][f"delta_{v}_native_axis_mean_eV_A2"])
                for v in ("longitudinal", "transverse")
                for g in ("short", "long")
            ]
            for m in CELLS
        ],
        ["Short L", "Long L", "Short T", "Long T"],
        labels,
    )
    # Empty space below the two right-hand bars.
    a.legend(loc="lower right", borderpad=0.3)
    panel(
        b, "b", "Newly negative branches", "Curvature share (%)", (-84, 188), [-50, 0, 50, 100, 150]
    )
    vals = []
    for m in CELLS:
        groups = ("1NN short", "1NN long", "1NN combined")
        total = float(swaps[m, "all groups", "forward"]["added_expectation_eV_amu_A2"])
        shares = [
            float(swaps[m, g, "forward"]["added_expectation_eV_amu_A2"]) / total for g in groups
        ]
        vals.append([100 * x for x in (*shares, qshare[m])])
    grouped_bars(b, vals, ["Short", "Long", "Both", "Both at q"], labels)
    b.axvline(2.5, ls=":", color=DEEP_PLUM, lw=0.8)
    panel(c, "c", "Block replacement and reversion", "Negative rank", (0, 310), [0, 100, 200, 300])
    changes = [
        ("all groups", "leave_one_out"),
        ("1NN short", "forward"),
        ("1NN combined", "forward"),
        ("all groups", "forward"),
        ("1NN short", "leave_one_out"),
        ("1NN combined", "leave_one_out"),
    ]
    grouped_bars(
        c,
        [[int(swaps[m, g, x]["rank_0.20THz"]) for g, x in changes] for m in CELLS],
        ["550", "S+", "SL+", "585", "S−", "SL−"],
        labels,
        0.36,
    )
    c.axvline(2.5, ls=":", color=DEEP_PLUM, lw=0.8)
    panel(d, "d", "Cumulative real-space cutoff", "Negative rank", (0, 310), [0, 100, 200, 300])
    # Each half-symbol is anchored on the actual cutoff. Using two half
    # markers keeps coincident ranks visible without shifting the radii.
    xs = np.array([7.0, 7.5, 8.0, 10.0, 12.0, 14.0, 16.0])
    d.set_xscale("linear")
    d.axvspan(7.5, 8.0, color=DEEP_PLUM, alpha=0.15, lw=0)
    for j, m in enumerate(CELLS):
        sign = -1 if j == 0 else 1
        theta = np.linspace(-np.pi / 2, np.pi / 2, 49)
        arc = MarkerPath(np.vstack([np.c_[sign * np.cos(theta), np.sin(theta)], [0.0, -1.0]]))
        square = MarkerPath(np.array([[0, -1], [sign, -1], [sign, 1], [0, 1], [0, -1]]))
        for k, t in enumerate(CELLS):
            ys = [scan[m, t, x] for x in xs]
            d.scatter(
                xs,
                ys,
                facecolor=PAIR[j] if k else "none",
                edgecolor=PAIR[j],
                marker=square if k else arc,
                s=24 if k else 27,
                linewidth=0.45 if k else 0.93,
                zorder=3,
            )
    d.set_xticks(xs, [f"{x:g}" for x in xs])
    d.set_xlim(6.68, 16.34)
    d.tick_params(axis="x", labelsize=8.1)
    d.get_xticklabels()[0].set_ha("right")
    d.get_xticklabels()[2].set_ha("left")
    assert all(np.array_equal(series.get_offsets()[:, 0], xs) for series in d.collections)
    d.set_xlabel("Cutoff (Å)", labelpad=2)
    d.legend(
        handles=[
            Line2D(
                [],
                [],
                color=TEXT,
                ls="",
                marker=shape,
                mfc=face,
                markersize=4,
                label=f"{t} K sites",
            )
            for t, shape, face in zip(CELLS, "os", ["white", TEXT])
        ],
        loc="upper right",
        ncols=2,
        borderpad=0.05,
        columnspacing=0.55,
    )
    render(fig, "fig_s10_static_pairs.png")


if __name__ == "__main__":
    main()
