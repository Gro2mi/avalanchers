"""Thesis figure ``calibration_examples``: simulated against mapped avalanches.

One row per avalanche, a decent and a bad fit of the simple friction predictor
(``calibration.predict_simple`` of avalanchers_evaluation), and one column per
friction: the calibrated optimum, the parameter table and the predictor. Each
panel shows the peak flow thickness of the simulated footprint, the mapped
outline and the release area; the runout error below it is the absolute
difference of the simulated and the mapped avalanche length (``beeline_3d``).

The default avalanches are validation avalanches with a good calibrated fit
(loss below the validation median) whose three runs stay inside the domain: the
predictor's loss of 16220 lies near its 25th percentile, that of 10057 near its
95th. 16220 is chosen as a case where the predictor beats the parameter table in
loss, IoU and runout; over all validation avalanches it does so in loss for only
about half.

The friction of every run comes from ``added_runs.parquet`` of the campaign. The
runs are repeated locally with the campaign's frozen ``config.json`` and the
setup of its calibration, since the stored fields stay on the cluster; the
printed losses compare each rerun with the stored run.

Usage:
    python plot_calibration_examples.py --campaign <c2018d copy>
"""

import argparse
import dataclasses
import pathlib
import sys

import numpy as np
import pandas as pd
from plot_method_figures import (
    EVALUATION_DIR,
    OUTLINES_SUBDIR,
    OUTPUT_DIR,
    crop_to,
    map_axes,
    outline_edges,
    working_directory,
)

DECENT_ID = 16220
BAD_ID = 10057
PREDICTOR_LABEL = "linear-v1"
# relative loss difference to the stored run above which a rerun is reported
LOSS_TOLERANCE = 0.05
VIEW_MARGIN_M = 60.0
# AvaFrame's colors of the peak flow thickness, lajolla (colorsT in
# avaframe/out3Plot/plotUtils.py), here reversed and interpolated to a continuous
# colormap: dark for thin, light for thick flow. It spans the footprint threshold
# to PFT_MAX, AvaFrame's highest thickness level (plotUtilsCfg.ini).
PFT_COLORS = ("#FCFFC9", "#EBCE7B", "#DE9529", "#BE5A32", "#7F2B3F", "#1D0B14")
PFT_MAX = 5.0


def simulate(evaluation_dir, config, row, frictions):
    """Runs the avalanche of the table ``row`` at each (mu, xi) of
    ``frictions`` as the campaign did; one dict of rasters and metrics each."""
    if str(evaluation_dir) not in sys.path:
        sys.path.insert(0, str(evaluation_dir))
    import avalanchers
    from calibration.calibrate import create_avalanche, evaluate_parameters

    runs = []
    with working_directory(evaluation_dir):
        sim = avalanchers.PySimulation.new()
        create_avalanche(sim, row, config, *frictions[0])
        for mu, xi in frictions:
            metrics = evaluate_parameters(
                sim,
                mu,
                xi,
                config.base_settings["max_steps"],
                **config.evaluation_options,
            )
            runs.append(
                {
                    "metrics": metrics,
                    "dem": np.array(sim.dem, float),
                    "roi": np.array(sim.roi, bool),
                    "release": np.array(sim.release_areas, float) > 0,
                    "peak": np.array(sim.peak_flow_thickness, float),
                    "cell": float(sim.cell_size),
                }
            )
    return runs


def load_config(evaluation_dir, campaign):
    """The frozen campaign config with the outlines of the local checkout."""
    if str(evaluation_dir) not in sys.path:
        sys.path.insert(0, str(evaluation_dir))
    from calibration.config import load_config as load_frozen

    config = load_frozen(campaign / "config.json")
    return dataclasses.replace(
        config, outlines_dir=str(evaluation_dir / OUTLINES_SUBDIR)
    )


def report(avalanche_id, label, metrics, stored):
    change = metrics["loss"] / stored["loss"] - 1
    note = "" if abs(change) <= LOSS_TOLERANCE else "  <-- differs"
    print(
        f"{avalanche_id} {label}: mu {stored['mu']:.3f}, xi {stored['xi']:.0f}, "
        f"loss {metrics['loss']:.4f} (stored {stored['loss']:.4f}), "
        f"IoU {metrics['iou']:.3f} ({stored['iou']:.3f}), runout "
        f"{metrics['beeline_3d']:.0f} m ({stored['beeline_3d']:.0f} m), mapped "
        f"{metrics['beeline_3d_ref']:.0f} m{note}"
    )


def figure_examples(cases, columns, threshold, out_dir):
    """``cases``: (name, avalanche id, runs) per row; ``columns``: titles."""
    import matplotlib.pyplot as plt
    import thesis_style as ts
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    cmap = LinearSegmentedColormap.from_list("pft", PFT_COLORS[::-1])

    views = []
    for _, _, runs in cases:
        covered = runs[0]["roi"].copy()
        for run in runs:
            covered |= run["peak"] >= threshold
        views.append(crop_to(covered, round(VIEW_MARGIN_M / runs[0]["cell"])))
    heights = [(v[3] - v[2]) / (v[1] - v[0]) for v in views]

    # the colorbar leaves about 83 % of the width to the maps; 0.3 of the width
    # for the titles, the panel texts and the legend
    aspect = 0.83 * sum(heights) / len(columns) + 0.3
    with ts.style():
        fig, axes = plt.subplots(
            len(cases),
            len(columns),
            figsize=ts.size(1.0, aspect),
            height_ratios=heights,
            layout="constrained",
            squeeze=False,
        )
        image = None
        for i, (name, avalanche_id, runs) in enumerate(cases):
            for j, run in enumerate(runs):
                ax = axes[i, j]
                map_axes(ax, run["dem"], views[i], run["cell"], bar_m=200)
                shape = run["dem"].shape
                image = ax.imshow(
                    np.ma.masked_less(run["peak"], threshold),
                    cmap=cmap,
                    vmin=threshold,
                    vmax=PFT_MAX,
                    extent=(0, shape[1], 0, shape[0]),
                    origin="lower",
                    interpolation="nearest",
                    zorder=3,
                )
                for mask, color, width in (
                    (run["release"], ts.GREEN, 0.7),
                    (run["roi"], ts.SKY, 1.0),
                ):
                    ax.add_collection(
                        LineCollection(
                            outline_edges(mask),
                            colors=color,
                            linewidths=width,
                            zorder=6,
                        )
                    )
                m = run["metrics"]
                runout_error = abs(m["beeline_3d"] - m["beeline_3d_ref"])
                ax.set_xlabel(
                    rf"$\mu = {m['mu']:.2f}$, $\xi = {m['xi']:.0f}$ m s$^{{-2}}$"
                    "\n"
                    rf"$\mathcal{{L}} = {m['loss']:.2f}$, $\mathrm{{IoU}} = {m['iou']:.2f}$"
                    "\n"
                    f"runout error {runout_error:.0f} m",
                    fontsize=ts.RC["legend.fontsize"],
                )
                if i == 0:
                    ax.set_title(columns[j])
                if j == 0:
                    ax.set_ylabel(f"{name}\n(no. {avalanche_id})")
                ts.panel_label(ax, "abcdefghi"[i * len(columns) + j], loc=(0.88, 0.97))
        fig.colorbar(
            image,
            ax=axes,
            label="peak flow thickness (m)",
            extend="max",
            ticks=[threshold, *range(1, int(PFT_MAX) + 1)],
            format="%g",
            shrink=0.6,
            aspect=30,
        )
        fig.legend(
            handles=[
                Line2D([], [], color=ts.SKY, linewidth=1.0, label="mapped outline"),
                Line2D([], [], color=ts.GREEN, linewidth=0.7, label="release area"),
            ],
            loc="outside lower center",
            ncol=2,
        )
        ts.save(fig, out_dir, "calibration_examples")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--campaign",
        required=True,
        type=pathlib.Path,
        help="copy of the campaign: config.json, added_runs.parquet, analysis/",
    )
    parser.add_argument("--decent", type=int, default=DECENT_ID)
    parser.add_argument("--bad", type=int, default=BAD_ID)
    parser.add_argument("--predictor-label", default=PREDICTOR_LABEL)
    parser.add_argument("--evaluation-dir", type=pathlib.Path, default=EVALUATION_DIR)
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")

    campaign = args.campaign.resolve()
    evaluation_dir = args.evaluation_dir.resolve()
    config = load_config(evaluation_dir, campaign)
    table = pd.read_csv(campaign / "analysis" / "avalanches.csv", low_memory=False)
    table = table.set_index("avalanche_id", drop=False)
    stored = pd.read_parquet(campaign / "added_runs.parquet")
    stored = stored.set_index(["avalanche_id", "label"]).sort_index()

    columns = {
        "cma_best": "best fit",
        "table": "parameter table",
        args.predictor_label: "simple predictor",
    }
    cases = []
    for name, avalanche_id in (("decent fit", args.decent), ("bad fit", args.bad)):
        rows = [stored.loc[(avalanche_id, label)] for label in columns]
        runs = simulate(
            evaluation_dir,
            config,
            table.loc[avalanche_id],
            [(row["mu"], row["xi"]) for row in rows],
        )
        for label, run, row in zip(columns, runs, rows):
            report(avalanche_id, label, run["metrics"], row)
        cases.append((name, avalanche_id, runs))
    figure_examples(
        cases,
        list(columns.values()),
        config.outline_thresholds["min_peak_flow_thickness"],
        args.out_dir.resolve(),
    )


if __name__ == "__main__":
    main()
