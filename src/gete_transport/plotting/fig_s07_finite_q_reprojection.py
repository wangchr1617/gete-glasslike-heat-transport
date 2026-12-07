"""Basis replacement, 3D Brillouin zone, and finite-q member remainder (600 dpi PRB figure).

Uses archived trajectory reprojections and rhombohedral GeTe structural data.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.spatial import Voronoi

from gete_transport.paths import ROOT
from gete_transport.plotting.style import apply_style, output_path, save_figure, temperature_color

SUMMARY_JSON = ROOT / "data/reprojection/summary.json"
REPROJ_JSON = SUMMARY_JSON.with_name("comparison.json")
POSCAR_585 = ROOT / "data/force_constants/585K/POSCAR"
OUT_PNG = output_path("fig_s07_finite_q_reprojection").with_suffix(".png")


def read_poscar_lattice(path: Path) -> np.ndarray:
    """Read 3x3 row-vector lattice matrix (Angstrom) from a VASP POSCAR."""
    lines = path.read_text().splitlines()
    scale = float(lines[1].strip())
    cell = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)], dtype=float)
    return scale * cell


def build_brillouin_zone(cell_a: np.ndarray):
    """Compute exact 3D Wigner-Seitz First Brillouin Zone faces from real-space lattice."""
    b_mat = 2.0 * np.pi * np.linalg.inv(cell_a).T
    grid = []
    origin_idx = None
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if (i, j, k) == (0, 0, 0):
                    origin_idx = len(grid)
                grid.append(i * b_mat[0] + j * b_mat[1] + k * b_mat[2])
    pts = np.asarray(grid, dtype=float)
    vor = Voronoi(pts)

    faces = []
    for (p1, p2), ridge_verts in zip(vor.ridge_points, vor.ridge_vertices):
        if origin_idx not in (p1, p2) or -1 in ridge_verts:
            continue
        verts = vor.vertices[ridge_verts]
        center = verts.mean(axis=0)
        normal = pts[p2] - pts[p1] if p1 == origin_idx else pts[p1] - pts[p2]
        normal = normal / np.linalg.norm(normal)
        ref = verts[0] - center
        u = ref - np.dot(ref, normal) * normal
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        order = np.argsort(np.arctan2((verts - center) @ v, (verts - center) @ u))
        faces.append((verts[order], normal))
    return b_mat, faces


def rotation_align_polar_up(
    b_mat: np.ndarray, elev_deg: float = 18.5, azim_deg: float = 26.0
) -> np.ndarray:
    """Build 3x3 orthographic rotation: polar axis [111]_pc vertical (+y on screen)."""
    polar = b_mat.sum(axis=0)
    z_axis = polar / np.linalg.norm(polar)
    x_raw = b_mat[0] - b_mat[1]
    x_axis = x_raw - np.dot(x_raw, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    r_align = np.vstack([x_axis, y_axis, z_axis])

    az, el = np.radians(azim_deg), np.radians(elev_deg)
    r_az = np.array(
        [
            [np.cos(az), -np.sin(az), 0.0],
            [np.sin(az), np.cos(az), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    r_screen = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ]
    )
    r_el = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(el), -np.sin(el)],
            [0.0, np.sin(el), np.cos(el)],
        ]
    )
    return r_el @ r_screen @ r_az @ r_align


def draw_brillouin_zone_panel(ax: plt.Axes, cell_a: np.ndarray) -> None:
    """Render frameless 3D First Brillouin Zone of rhombohedral GeTe in PRB blue-rose palette."""
    b_mat, faces = build_brillouin_zone(cell_a)
    rot = rotation_align_polar_up(b_mat, elev_deg=18.5, azim_deg=26.0)

    def proj(vec: np.ndarray) -> np.ndarray:
        return vec @ rot.T

    def edge_key(a: np.ndarray, b: np.ndarray):
        ka, kb = tuple(np.round(a, 5)), tuple(np.round(b, 5))
        return (ka, kb) if ka <= kb else (kb, ka)

    back_edges, front_edges = set(), set()
    front_polys, back_polys = [], []

    for verts, normal in faces:
        pverts = proj(verts)
        pnorm = proj(normal)
        depth = pverts[:, 2].mean()
        n_v = len(pverts)
        if pnorm[2] >= 0.0:
            front_polys.append((depth, pverts[:, :2], pnorm[2]))
            for idx in range(n_v):
                front_edges.add(edge_key(verts[idx], verts[(idx + 1) % n_v]))
        else:
            back_polys.append((depth, pverts[:, :2], pnorm[2]))
            for idx in range(n_v):
                back_edges.add(edge_key(verts[idx], verts[(idx + 1) % n_v]))

    pure_back_edges = back_edges - front_edges

    # Subtle back faces & dashed back wireframe
    back_polys.sort(key=lambda item: item[0])
    for _, xy, _ in back_polys:
        ax.add_patch(
            mpatches.Polygon(
                xy, closed=True, facecolor="#F2F5FA", edgecolor="none", alpha=0.45, zorder=1
            )
        )

    for ka, kb in pure_back_edges:
        pa, pb = proj(np.array(ka)), proj(np.array(kb))
        ax.plot(
            [pa[0], pb[0]], [pa[1], pb[1]], color="#A2AEC2", lw=0.65, ls="--", alpha=0.72, zorder=2
        )

    # Polar axis [111]_pc
    z_pt = 0.5 * b_mat.sum(axis=0)
    pz_pos, pz_neg = proj(z_pt), proj(-z_pt)
    ax.plot(
        [pz_neg[0], pz_pos[0]],
        [pz_neg[1], pz_pos[1]],
        color="#617184",
        lw=0.75,
        ls="-.",
        alpha=0.50,
        zorder=3,
    )

    # Subtle radial guides toward L faces
    for lf in ((0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5)):
        pl = proj(np.array(lf) @ b_mat)
        ax.plot([0.0, pl[0]], [0.0, pl[1]], color="#637EB5", lw=0.45, ls=":", alpha=0.35, zorder=3)

    # Wave-vector stars on exact 7x7x7 primitive reciprocal grid
    q001_fracs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    q111_fracs = [(1, 1, 1), (-1, -1, -1)]

    star_items = []
    for f in q001_fracs:
        pv = proj((np.array(f) / 7.0) @ b_mat)
        star_items.append((pv[2], "q001", pv))
    for f in q111_fracs:
        pv = proj((np.array(f) / 7.0) @ b_mat)
        star_items.append((pv[2], "q111", pv))
    star_items.append((0.0, "gamma", np.zeros(3)))
    star_items.sort(key=lambda item: item[0])

    for _, kind, pv in star_items:
        if kind == "gamma":
            ax.scatter(
                0.0, 0.0, s=28, facecolor="#8877B1", edgecolor="white", linewidth=0.75, zorder=10
            )
        elif kind == "q001":
            ax.annotate(
                "",
                xy=(pv[0], pv[1]),
                xytext=(0.0, 0.0),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.28,head_width=0.16",
                    color="#33539E",
                    lw=1.45,
                    shrinkA=2.4,
                    shrinkB=1.4,
                ),
                zorder=9 if pv[2] >= 0 else 7,
            )
            ax.scatter(
                pv[0],
                pv[1],
                s=25,
                facecolor="#33539E",
                edgecolor="white",
                linewidth=0.65,
                zorder=11 if pv[2] >= 0 else 8,
            )
        elif kind == "q111":
            ax.annotate(
                "",
                xy=(pv[0], pv[1]),
                xytext=(0.0, 0.0),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.30,head_width=0.17",
                    color="#AD628F",
                    lw=1.55,
                    shrinkA=2.4,
                    shrinkB=1.4,
                ),
                zorder=9 if pv[2] >= 0 else 7,
            )
            ax.scatter(
                pv[0],
                pv[1],
                s=27,
                marker="D",
                facecolor="#AD628F",
                edgecolor="white",
                linewidth=0.65,
                zorder=11 if pv[2] >= 0 else 8,
            )

    # Translucent front faces + crisp deep-blue edges
    front_polys.sort(key=lambda item: item[0])
    for _, xy, nz in front_polys:
        ax.add_patch(
            mpatches.Polygon(
                xy,
                closed=True,
                facecolor="#E2EAF6",
                edgecolor="none",
                alpha=0.14 + 0.09 * nz,
                zorder=12,
            )
        )

    for ka, kb in front_edges:
        pa, pb = proj(np.array(ka)), proj(np.array(kb))
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#33539E", lw=0.85, alpha=0.82, zorder=13)

    # High-symmetry points
    for label, frac, (dx, dy) in [
        (r"$Z$", (0.5, 0.5, 0.5), (0.09, 0.05)),
        (r"$L$", (0.5, 0.0, 0.0), (0.09, -0.05)),
        (r"$F$", (0.5, 0.5, 0.0), (0.08, 0.04)),
    ]:
        p = proj(np.array(frac) @ b_mat)
        ax.scatter(
            p[0], p[1], s=17, facecolor="white", edgecolor="#33539E", linewidth=0.85, zorder=15
        )
        ax.text(
            p[0] + dx,
            p[1] + dy,
            label,
            fontsize=7.6,
            fontweight="bold",
            color="#33539E",
            ha="left",
            va="center",
            zorder=16,
        )

    ax.text(
        pz_pos[0] + 0.07,
        pz_pos[1] + 0.16,
        r"$[111]_{\mathrm{pc}}$",
        fontsize=7.1,
        color="#617184",
        ha="left",
        va="bottom",
        style="italic",
        zorder=16,
    )
    ax.text(
        -0.23,
        -0.22,
        r"$\Gamma$",
        fontsize=7.8,
        fontweight="bold",
        color="#8877B1",
        ha="right",
        va="top",
        zorder=16,
    )

    all_v = np.vstack([proj(v) for v, _ in faces])
    max_rx = np.abs(all_v[:, 0]).max()
    max_ry = np.abs(all_v[:, 1]).max()
    ax.set_xlim(-max_rx * 1.18, max_rx * 1.24)
    ax.set_ylim(-max_ry * 1.48, max_ry * 1.30)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.axis("off")  # Zero frame border around 3D BZ schematic

    bz_handles = [
        Line2D(
            [],
            [],
            color="#33539E",
            marker="o",
            ms=4.4,
            lw=1.3,
            mec="white",
            mew=0.5,
            label=r"$(0,0,1)/7$",
        ),
        Line2D(
            [],
            [],
            color="#AD628F",
            marker="D",
            ms=4.1,
            lw=1.3,
            mec="white",
            mew=0.5,
            label=r"$(1,1,1)/7$",
        ),
    ]
    ax.legend(
        handles=bz_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, -0.02),
        ncol=2,
        frameon=False,
        fontsize=7.0,
        handlelength=1.4,
        columnspacing=1.0,
    )


def main() -> None:
    apply_style()

    summary = json.loads(SUMMARY_JSON.read_text())
    reproj = summary["reprojection"]
    comp = json.loads(REPROJ_JSON.read_text())
    sf50 = comp["by_cutoff_ps"]["50"]
    cell_a = read_poscar_lattice(POSCAR_585)

    # Temperature colors (550 K steel blue #637EB5, 585 K lavender #8877B1)
    c550 = temperature_color(550)
    c585 = temperature_color(585)
    c550_edge = "#33539E"
    c585_edge = "#87446B"
    c550_light = "#DCE5F4"
    c585_light = "#E9E2F3"

    fig = plt.figure(figsize=(6.8, 4.95), facecolor="white")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.02, 1.12],
        width_ratios=[0.92, 1.22],
        hspace=0.49,
        wspace=0.24,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL (a): Fixed-basis heating vs Basis replacement vs Static Ge/Cell split
    # ═══════════════════════════════════════════════════════════════════════════
    ax_a.tick_params(top=True, right=True)
    ax_a.axhline(0.0, color="#333333", lw=0.75, zorder=2)

    # Shading separates the comparison groups
    ax_a.axvspan(-0.56, 0.56, color="#f7f7f7", alpha=0.9, zorder=0)
    ax_a.axvspan(4.86, 9.06, color="#f6f4fa", alpha=0.85, zorder=0)
    ax_a.axvline(0.56, color="#b7b7b7", lw=0.75, ls="--", zorder=1)
    ax_a.axvline(4.86, color="#b7b7b7", lw=0.75, ls="--", zorder=1)

    x_fixed = 0.0
    x_rep = [1.20, 2.20, 3.20, 4.20]
    x_stat = [5.46, 6.46, 7.46, 8.46]
    bar_w = 0.31

    # 1) Fixed-basis temperature contrast (Mean +/- SEM)
    fb = reproj["fixed_basis_temperature_effect"]
    for idx, (shift, fc, ec) in enumerate(
        [
            (-bar_w / 2 - 0.02, c550, c550_edge),
            (+bar_w / 2 + 0.02, c585, c585_edge),
        ]
    ):
        mean = fb["mean"][idx]
        sem = fb["sem"][idx]
        xp = x_fixed + shift
        ax_a.bar(xp, mean, width=bar_w, facecolor=fc, edgecolor=ec, lw=0.65, zorder=3)
        ax_a.errorbar(
            xp,
            mean,
            yerr=sem,
            fmt="none",
            ecolor="#262626",
            elinewidth=0.9,
            capsize=2.3,
            zorder=5,
        )

    # 2) Same-trajectory basis replacement (Mean +/- SEM)
    rep_specs = [
        lambda row: row["basis_replacement"],
        lambda row: row["refits"]["ridge8"],
        lambda row: row["refits"]["ridge75"],
        lambda row: row["refits"]["static0.005"],
    ]
    for x0, getter in zip(x_rep, rep_specs):
        for t, shift, fc, ec in [
            ("550", -bar_w / 2 - 0.02, c550, c550_edge),
            ("585", +bar_w / 2 + 0.02, c585, c585_edge),
        ]:
            item = getter(reproj["by_temperature"][t])
            mean, pts = item["mean"], np.asarray(item["per_trajectory"], dtype=float)
            sem = float(np.std(pts, ddof=1) / np.sqrt(len(pts)))
            xp = x0 + shift
            ax_a.bar(xp, mean, width=bar_w, facecolor=fc, edgecolor=ec, lw=0.65, zorder=3)
            ax_a.errorbar(
                xp,
                mean,
                yerr=sem,
                fmt="none",
                ecolor="#262626",
                elinewidth=0.9,
                capsize=2.3,
                zorder=5,
            )

    # 3) Static structural split (Ge internal coords vs Cell metric only; Mean +/- SEM)
    for x0, key in zip(
        x_stat,
        (
            "inner_at_550_metric",
            "inner_at_585_metric",
            "metric_at_550_inner",
            "metric_at_585_inner",
        ),
    ):
        for t, shift, fc_l, ec in [
            ("550", -bar_w / 2 - 0.02, c550_light, c550_edge),
            ("585", +bar_w / 2 + 0.02, c585_light, c585_edge),
        ]:
            item = sf50[t]["static_factors"][key]
            mean, pts = item["mean"], np.asarray(item["per_trajectory_mean"], dtype=float)
            sem = float(np.std(pts, ddof=1) / np.sqrt(len(pts)))
            xp = x0 + shift
            ax_a.bar(
                xp, mean, width=bar_w, facecolor=fc_l, edgecolor=ec, lw=0.8, hatch="///", zorder=3
            )
            ax_a.errorbar(
                xp,
                mean,
                yerr=sem,
                fmt="none",
                ecolor="#262626",
                elinewidth=0.9,
                capsize=2.3,
                zorder=5,
            )

    ax_a.set_xlim(-0.56, 9.06)
    ax_a.set_ylim(-0.015, 0.122)

    # Minimal, quiet single-line zone headers
    ax_a.text(0.0, 0.115, "Fixed basis", ha="center", va="top", fontsize=7.2, color="#617184")
    ax_a.text(
        2.70, 0.115, "Basis replacement", ha="center", va="top", fontsize=7.2, color="#262626"
    )
    ax_a.text(
        6.96,
        0.115,
        "Static reference contrasts",
        ha="center",
        va="top",
        fontsize=7.2,
        color="#33539E",
    )

    ax_a.set_xticks(
        [x_fixed] + x_rep + x_stat,
        [
            "550 / 585 K",
            "Archived",
            "Ridge\n8 Å",
            "Ridge\n7.5 Å",
            "Static",
            "Ge at\n550 cell",
            "Ge at\n585 cell",
            "Cell at\n550 Ge",
            "Cell at\n585 Ge",
        ],
        fontsize=7.3,
    )
    ax_a.set_ylabel(r"$\Delta\kappa_{\mathrm{neg}}$ (W m$^{-1}$ K$^{-1}$)")

    leg_a = [
        mpatches.Patch(facecolor=c550, edgecolor=c550_edge, lw=0.65, label="550 K"),
        mpatches.Patch(facecolor=c585, edgecolor=c585_edge, lw=0.65, label="585 K"),
    ]
    ax_a.legend(
        handles=leg_a,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.85),
        ncol=2,
        frameon=False,
        fontsize=7.0,
        columnspacing=1.0,
        handlelength=1.2,
    )
    ax_a.set_title("(a)", loc="center", fontsize=9.2, fontweight="bold", pad=5)

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL (b): Frameless 3D First Brillouin Zone of rhombohedral GeTe
    # ═══════════════════════════════════════════════════════════════════════════
    draw_brillouin_zone_panel(ax_b, cell_a)
    ax_b.set_title("(b)", loc="center", fontsize=9.2, fontweight="bold", pad=5)

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL (c): Wave-vector-resolved contribution to archived member remainder
    # ═══════════════════════════════════════════════════════════════════════════
    ax_c.tick_params(top=True, right=True)
    ax_c.axhline(0.0, color="#333333", lw=0.75, zorder=2)

    families = ["q001", "q111", "gamma"]
    fam_labels = ["(0, 0, 1)/7", "(1, 1, 1)/7", r"$\Gamma$"]
    x_fam = np.arange(len(families), dtype=float)
    w_c = 0.18
    series_cfg = [
        ("550", "ridge", -1.55 * w_c, c550, c550_edge, None, "550 K Ridge"),
        ("550", "static", -0.52 * w_c, c550_light, c550_edge, "///", "550 K Static"),
        ("585", "ridge", +0.52 * w_c, c585, c585_edge, None, "585 K Ridge"),
        ("585", "static", +1.55 * w_c, c585_light, c585_edge, "///", "585 K Static"),
    ]

    for t, model, dx, fc, ec, hatch, lbl in series_cfg:
        for i, fam in enumerate(families):
            item = reproj["by_temperature"][t]["remainder"][model]["families"][fam]["heat"]
            mean, pts = item["mean"], np.asarray(item["per_trajectory"], dtype=float)
            sem = float(np.std(pts, ddof=1) / np.sqrt(len(pts)))
            xp = x_fam[i] + dx
            ax_c.bar(
                xp,
                mean,
                width=w_c * 0.90,
                facecolor=fc,
                edgecolor=ec,
                lw=0.7,
                hatch=hatch,
                label=lbl if i == 0 else None,
                zorder=3,
            )
            ax_c.errorbar(
                xp,
                mean,
                yerr=sem,
                fmt="none",
                ecolor="#262626",
                elinewidth=0.9,
                capsize=2.0,
                zorder=5,
            )

    ax_c.set_xticks(x_fam, fam_labels, fontsize=7.5)
    ax_c.set_xlim(-0.56, 2.56)
    ax_c.set_ylim(-0.0055, 0.031)
    ax_c.set_xlabel("Folded wave-vector family")
    ax_c.set_ylabel(r"Remainder $\Delta\kappa_{\mathbf{q}}$ (W m$^{-1}$ K$^{-1}$)")

    ax_c.legend(
        loc="upper right",
        ncol=2,
        frameon=False,
        fontsize=6.8,
        columnspacing=0.85,
        handlelength=1.2,
    )
    ax_c.set_title("(c)", loc="center", fontsize=9.2, fontweight="bold", pad=5)

    save_figure(fig, OUT_PNG, dpi=600, pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
