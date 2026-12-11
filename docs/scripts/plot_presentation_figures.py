"""Slide figures of the model overview, adapted from plot_method_figures.py.

Two figures, with larger text and fewer symbols than the thesis versions:

1. ``slide_bed_columns``: side view of a flow on a curved bed (the bed of
   ``method_bed_geometry``) discretised into particles drawn as columns
   normal to the bed, as the model treats them: thickness h measured along
   the bed normal. One column carries the forces of the grid update (gravity,
   pressure from the thicker neighbour, basal friction against the flow),
   another the velocity tangent to the bed, and the osculating circles mark
   the convex and concave parts where the curvature term changes the bed
   load.
2. ``slide_mpm_step``: one step of the material point method in plan view
   as a 2x2 grid (particles to grid, forces on the grid, grid to
   particles, move along the bed), the four panels of ``method_mpm_step``
   without the formulas.

Usage:
    python plot_presentation_figures.py
    python plot_presentation_figures.py --figures bed --out-dir <dir>
"""

import argparse
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_method_figures import (
    BED_LW,
    OUTPUT_DIR,
    REPO_ROOT,
    bspline,
    dimension,
    label,
    unit,
    vector,
)

sys.path.insert(0, str(REPO_ROOT / "verification"))

FIGURES = ("bed", "mpm")
FORMATS = ("pdf", "png", "svg")
# slides are viewed from a distance: larger text than the thesis rcParams
SLIDE_RC = {"font.size": 13, "axes.titlesize": 13}
# background of labels drawn over the flow
WHITE = {"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.0}


def slide_style():
    import matplotlib.pyplot as plt
    import thesis_style as ts

    return plt.rc_context({**ts.RC, **SLIDE_RC})


# ---------------------------------------------------------------------------
# figure 1: particle columns on the curved bed with the forces


def figure_bed_columns(out_dir):
    import matplotlib.pyplot as plt
    import thesis_style as ts
    from matplotlib.patches import Polygon

    # bed of method_bed_geometry: convex at the top, steep, concave below
    scale = 1.6

    def bed(x):
        return -scale * np.tanh(x / scale)

    def slope(x):
        return -1.0 / np.cosh(x / scale) ** 2

    def second(x):
        return 2.0 / scale * np.tanh(x / scale) / np.cosh(x / scale) ** 2

    def normal(xv):
        return unit((-slope(xv), 1.0))

    def tangent(xv):  # downhill, in the flow direction
        return unit((1.0, slope(xv)))

    def curvature(xv):
        return second(xv) / (1.0 + slope(xv) ** 2) ** 1.5

    # bed-normal thickness: a head around x = 0.2 on a thinner body,
    # tapering to zero at the tail and the front
    x_tail, x_front = -2.7, 3.0

    def thickness(xv):
        xv = np.asarray(xv, float)
        body = 0.3 + 0.32 * np.exp(-(((xv - 0.2) / 1.2) ** 2))
        s = np.clip((xv - x_tail) / (x_front - x_tail), 0.0, 1.0)
        taper = np.clip(np.sin(math.pi * s), 0.0, None) ** 0.35
        return body * taper

    colors = {
        "col": ts.SKY,
        "edge": ts.BLUE,
        "hi": ts.ORANGE,
        "g": ts.PURPLE,
        "p": ts.BLUE,
        "f": ts.VERMILION,
        "u": ts.ORANGE,
        "kappa": ts.GREEN,
    }

    # particles are seeded on the horizontal grid: column centres at equal
    # horizontal spacing, each covering the same horizontal width, so the
    # width along the bed grows as 1 / cos(theta) on steep ground
    n_columns = 17
    x_centres = np.linspace(x_tail, x_front, n_columns + 2)[1:-1]
    horizontal_width = 0.82 * (x_centres[1] - x_centres[0])

    def bed_width(xc):
        return horizontal_width * math.sqrt(1.0 + slope(xc) ** 2)  # / cos(theta)

    def column(xc):
        """Corners of the column at xc: a rectangle normal to the bed."""
        p = np.array([xc, bed(xc)])
        t, n = tangent(xc), normal(xc)
        h = float(thickness(xc))
        half = 0.5 * bed_width(xc) * t
        return np.array([p - half, p + half, p + half + h * n, p - half + h * n]), p, t, n, h

    x = np.linspace(-4.2, 4.2, 800)
    with slide_style():
        fig, ax = plt.subplots(figsize=(13.6 * ts.CM, 9.2 * ts.CM))
        ax.set_aspect("equal")
        ax.axis("off")
        ax.fill_between(x, bed(x) - 0.45, bed(x), color="0.88", linewidth=0, zorder=0)
        ax.plot(x, bed(x), color=ts.BLACK, linewidth=BED_LW, zorder=3)

        i_force = int(np.argmin(np.abs(x_centres - 0.95)))
        i_velocity = int(np.argmin(np.abs(x_centres + 1.35)))
        i_height = i_force + 2
        for i, xc in enumerate(x_centres):
            corners, *_ = column(xc)
            highlighted = i == i_force
            ax.add_patch(
                Polygon(
                    corners,
                    closed=True,
                    facecolor=colors["col"],
                    edgecolor=colors["hi"] if highlighted else colors["edge"],
                    linewidth=1.4 if highlighted else 0.6,
                    alpha=0.9 if highlighted else 0.55,
                    zorder=4 if highlighted else 2,
                )
            )

        # forces on the highlighted column
        corners, p, t, n, h = column(x_centres[i_force])
        centre = p + 0.5 * h * n
        vector(ax, centre, centre + (0.0, -1.3), colors["g"], lw=1.6, zorder=7)
        label(ax, centre + (-0.12, -1.2), "gravity", colors["g"], ha="right")
        # curvature term: on the concave bed the column is pressed into it
        vector(ax, centre, centre - 0.55 * n, colors["kappa"], lw=1.8, zorder=8)
        label(ax, centre - 0.62 * n - 0.05 * t, r"$\kappa |\mathbf{u}|^2$", colors["kappa"], ha="right", va="top")
        # pressure: the thicker neighbour behind pushes harder than the
        # thinner one in front
        width = bed_width(x_centres[i_force])
        back = p - 0.5 * width * t + 0.5 * h * n
        front = p + 0.5 * width * t + 0.5 * h * n
        vector(ax, back - 0.62 * t, back, colors["p"], lw=1.8, zorder=7)
        vector(ax, front + 0.3 * t, front, colors["p"], lw=1.0, zorder=7)
        label(ax, back - 0.75 * t - 0.15 * n, "pressure", colors["p"], ha="right", bbox=WHITE)
        # friction at the base, against the flow
        base = p + 0.06 * n
        vector(ax, base, base - 0.6 * t, colors["f"], lw=1.8, zorder=7)
        label(ax, base - 0.55 * t - 0.32 * n, "friction", colors["f"], ha="right")

        # velocity tangent to the bed
        corners, p, t, n, h = column(x_centres[i_velocity])
        start = p + (h + 0.15) * n
        vector(ax, start, start + 0.9 * t, colors["u"], lw=1.8, zorder=7)
        label(ax, start + 0.7 * t + 0.32 * n, r"velocity $\parallel$ bed", colors["u"], ha="left")

        # bed-normal thickness
        corners, p, t, n, h = column(x_centres[i_height])
        dimension(ax, p, p + h * n, color="0.15", lw=1.0, zorder=6)
        label(ax, p + (h + 0.22) * n + 0.1 * t, r"$h \perp$ bed", "0.15", ha="left")

        # curvature: osculating circles of the convex and the concave part
        for xc, text, offset, ha in (
            (-2.55, "convex:\nlighter load", (0.75, -0.6), "center"),
            (2.75, "concave:\nheavier load", (-0.15, 1.35), "center"),
        ):
            k = curvature(xc)
            radius = 1.0 / abs(k)
            q = np.array([xc, bed(xc)])
            centre = q + normal(xc) / k
            phi0 = math.atan2(*(q - centre)[::-1])
            phi = np.linspace(phi0 - 0.35, phi0 + 0.35, 60)
            ax.plot(
                centre[0] + radius * np.cos(phi),
                centre[1] + radius * np.sin(phi),
                color=colors["kappa"],
                linewidth=1.0,
                linestyle="--",
                zorder=1,
            )
            label(ax, q + offset, text, colors["kappa"], ha=ha, fontsize=11)

        ax.set_xlim(-3.3, 3.8)
        ax.set_ylim(-2.25, 2.1)
        fig.tight_layout(pad=0.1)
        ts.save(fig, out_dir, "slide_bed_columns", formats=FORMATS)


# ---------------------------------------------------------------------------
# figure 2: one step of the material point method in a 2x2 grid


def figure_mpm_grid(out_dir):
    import matplotlib.pyplot as plt
    import thesis_style as ts

    # the configuration of method_mpm_step
    nodes = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], dtype=float)
    xp = np.array([0.3, -0.2])
    xp_new = np.array([1.05, 0.25])
    up, up_new = np.array([0.75, 0.3]), np.array([0.8, 0.5])
    others = np.array(
        [
            [-1.3, 0.8],
            [-0.6, -1.2],
            [0.9, 1.1],
            [1.6, -0.9],
            [-1.5, -0.4],
            [0.2, 0.9],
            [-0.4, 0.3],
            [1.25, -0.3],
        ]
    )

    def weights(x):
        eta = nodes - x
        return bspline(eta[:, 0]) * bspline(eta[:, 1])

    w, w_new = weights(xp), weights(xp_new)
    rng = np.random.default_rng(3)
    node_mass = np.array(
        [sum(weights(o)[k] for o in np.vstack([others, xp])) for k in range(len(nodes))]
    )
    has_mass = node_mass > 0.02
    u_before = 0.45 * np.array([1.0, 0.3]) + 0.12 * rng.standard_normal((len(nodes), 2))
    u_after = u_before + np.array([0.3, 0.15])
    colors = {"p": ts.VERMILION, "node": ts.BLUE, "transfer": ts.GREEN, "u": ts.PURPLE}

    with slide_style():
        fig, axes = plt.subplots(2, 2, figsize=(13 * ts.CM, 13.6 * ts.CM), layout="constrained")
        axes = axes.ravel()
        titles = (
            r"1  particles $\rightarrow$ grid",
            "2  forces on the grid",
            r"3  grid $\rightarrow$ particles",
            "4  move along the bed",
        )
        for ax, title in zip(axes, titles):
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_xlim(-2.5, 2.5)
            ax.set_ylim(-2.5, 2.5)
            for v in np.arange(-2.5, 3.0, 1.0):
                ax.plot([v, v], [-2.5, 2.5], color="0.8", linewidth=0.5, zorder=0)
                ax.plot([-2.5, 2.5], [v, v], color="0.8", linewidth=0.5, zorder=0)
            ax.scatter(*nodes.T, marker="s", s=6, color="0.6", zorder=1)
            ax.set_title(title, loc="left")

        def stencil(ax, weights_, center, toward_particle):
            for node, wk in zip(nodes, weights_):
                if wk <= 0:
                    continue
                start, end = (node, center) if toward_particle else (center, node)
                vector(ax, start, end, colors["transfer"], lw=0.4 + 2.2 * wk, zorder=3, shrink=3.0)
                ax.scatter(
                    *node,
                    marker="s",
                    s=10 + 160 * wk,
                    color=colors["node"],
                    alpha=0.85,
                    zorder=4,
                    linewidths=0,
                )

        def caption(ax, text):
            label(
                ax,
                (0.0, -2.42),
                text,
                "0.25",
                va="bottom",
                fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
            )

        # 1 particles to grid: mass and momentum
        ax = axes[0]
        ax.scatter(*others.T, s=12, color="0.55", zorder=5)
        stencil(ax, w, xp, toward_particle=False)
        ax.scatter(*xp, s=34, color=colors["p"], zorder=6)
        vector(ax, xp, xp + up, colors["u"], lw=1.6, zorder=7)
        caption(ax, "mass, momentum")

        # 2 forces on the grid: velocity before and after
        ax = axes[1]
        for node, a, b in zip(nodes[has_mass], u_before[has_mass], u_after[has_mass]):
            vector(ax, node, node + 0.6 * a, "0.6", lw=0.8, zorder=3)
            vector(ax, node, node + 0.6 * b, colors["node"], lw=1.2, zorder=4)
        caption(ax, "gravity, pressure, friction")

        # 3 grid to particles: new velocity
        ax = axes[2]
        stencil(ax, w, xp, toward_particle=True)
        ax.scatter(*xp, s=34, color=colors["p"], zorder=6)
        vector(ax, xp, xp + up_new, colors["u"], lw=1.6, zorder=7)
        caption(ax, "new velocity")

        # 4 advection along the bed with the new stencil
        ax = axes[3]
        for node, wk in zip(nodes, w):
            if wk > 0:
                ax.scatter(
                    *node,
                    marker="s",
                    s=10 + 160 * wk,
                    facecolor="none",
                    edgecolor="0.55",
                    linewidths=0.6,
                    zorder=3,
                )
        for node, wk in zip(nodes, w_new):
            if wk > 0:
                ax.scatter(
                    *node,
                    marker="s",
                    s=10 + 160 * wk,
                    color=colors["node"],
                    alpha=0.85,
                    zorder=4,
                    linewidths=0,
                )
        path = np.array(
            [
                xp + s * (xp_new - xp) + (0, 0.12 * math.sin(math.pi * s))
                for s in np.linspace(0, 1, 30)
            ]
        )
        ax.plot(*path.T, color=colors["p"], linewidth=1.2, linestyle="--", zorder=5)
        ax.scatter(*xp, s=34, facecolor="white", edgecolor=colors["p"], linewidths=1.2, zorder=6)
        ax.scatter(*xp_new, s=34, color=colors["p"], zorder=6)
        caption(ax, "new position")

        ts.save(fig, out_dir, "slide_mpm_step", formats=FORMATS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=list(FIGURES))
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    out_dir = args.out_dir.resolve()
    if "bed" in args.figures:
        figure_bed_columns(out_dir)
    if "mpm" in args.figures:
        figure_mpm_grid(out_dir)


if __name__ == "__main__":
    main()
