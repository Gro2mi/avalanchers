"""Thesis figures of the calibration of the January 2018 avalanches.

Reads the tables of a compacted and analyzed campaign of avalanchers_evaluation
(``analysis/avalanches.csv`` and ``transfer.parquet``) and, for the
out-of-bounds figure, those of a second campaign with a larger domain:

1. ``calibration_optima``: calibrated mu and xi of the ok avalanches, 2D
   histogram with marginal histograms, search bounds and regional parameters.
2. ``calibration_dependencies``: mu and xi against release volume and release
   altitude (H1, H2): density of the training avalanches, binned medians with
   interquartile range and the Spearman rank correlation with its bootstrap
   95 % interval.
3. ``calibration_identifiability``: width of the near-optimal set in mu and
   log10 xi, relative to the search range (H3).
4. ``calibration_transfer``: loss of the validation avalanches with their own
   optimum, the parameter table and the regional parameters (H4), and the
   paired loss difference table - regional.
5. ``calibration_out_of_bounds``: share of the mean-friction runs that leave
   the domain against the calibrated mu, and the runout error of the same runs
   in the campaign with the larger domain (``--large-domain``).

Runs are read from ``added_runs.parquet`` (every label), falling back to
``transfer.parquet``.

Styled by verification/thesis_style.py with one hue per quantity in every
figure: mu blue, xi orange, parameter table green, regional parameters and runs
that leave the domain vermilion, calibrated runs black.

Usage:
    python plot_calibration_figures.py --campaign <c2018d copy> --large-domain <c2018e copy>
"""

import argparse
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "verification"))
OUTPUT_DIR = REPO_ROOT / "docs" / "figures"

MU_BOUNDS = (0.1, 0.7)
XI_BOUNDS = (500.0, 8000.0)
NEAR_TOLERANCE = 0.05
LABELS = {
    "cma_best": "calibrated",
    "table": "parameter table",
    "regional": "regional parameters",
}
BOOTSTRAP = 1000
SEED = 0


def load(campaign):
    campaign = pathlib.Path(campaign)
    avalanches = pd.read_csv(campaign / "analysis" / "avalanches.csv")
    # added_runs.parquet holds every labeled run; transfer.parquet only the
    # labels of the last transfer call per avalanche
    path = campaign / "added_runs.parquet"
    transfer = pd.read_parquet(path if path.exists() else campaign / "transfer.parquet")
    transfer["runout_error"] = transfer["beeline_3d"] / transfer["beeline_3d_ref"] - 1
    transfer["runout_error_m"] = transfer["beeline_3d"] - transfer["beeline_3d_ref"]
    transfer["left_domain"] = transfer["loss_out_of_bounds"] > 0
    return avalanches, transfer


def signed(value, digits=2):
    """Signed number as math text: cmr10 has no minus sign outside math."""
    return f"${value:+.{digits}f}$"


def spearman_ci(x, y, rng):
    from scipy.stats import spearmanr

    data = np.column_stack([x, y])
    data = data[np.isfinite(data).all(axis=1)]
    rho = spearmanr(data[:, 0], data[:, 1])[0]
    boot = [
        spearmanr(*data[rng.integers(0, len(data), len(data))].T)[0]
        for _ in range(BOOTSTRAP)
    ]
    return rho, np.percentile(boot, [2.5, 97.5]), len(data)


def binned(x, y, edges):
    """Median and quartiles of y in bins of x with at least 30 values."""
    rows = []
    for lo, hi in itertools.pairwise(edges):
        values = y[(x >= lo) & (x < hi)]
        if len(values) >= 30:
            rows.append((np.sqrt(lo * hi) if lo > 0 else 0.5 * (lo + hi),
                         *np.percentile(values, [25, 50, 75])))
    return np.array(rows)


def figure_optima(ok, regional, out_dir, ts, plt):
    log_xi = np.log10(ok["xi_best"])
    with ts.style():
        fig = plt.figure(figsize=ts.size(0.75, 0.82), layout="constrained")
        grid = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4))
        ax = fig.add_subplot(grid[1, 0])
        top = fig.add_subplot(grid[0, 0], sharex=ax)
        right = fig.add_subplot(grid[1, 1], sharey=ax)
        mu_edges = np.linspace(*MU_BOUNDS, 31)
        xi_edges = np.linspace(*np.log10(XI_BOUNDS), 31)
        _, _, _, image = ax.hist2d(
            ok["mu_best"], log_xi, bins=(mu_edges, xi_edges), cmap="Blues", cmin=1
        )
        ax.grid(False)
        cbar = fig.colorbar(image, ax=right, location="right", shrink=0.9, pad=0.02)
        cbar.set_label("avalanches per bin")
        ax.plot(regional["mu"], np.log10(regional["xi"]), marker="+", color=ts.VERMILION,
                markersize=9, markeredgewidth=1.4, linestyle="none", label="regional parameters")
        ax.set_xlim(MU_BOUNDS)
        ax.set_ylim(np.log10(XI_BOUNDS))
        ticks = [500, 1000, 2000, 4000, 8000]
        ax.set_yticks(np.log10(ticks), [str(t) for t in ticks])
        ax.set_xlabel(r"$\mu$")
        ax.set_ylabel(r"$\xi$ (m s$^{-2}$)")
        ax.legend(loc="lower left")
        top.hist(ok["mu_best"], bins=mu_edges, color=ts.BLUE, alpha=0.8)
        right.hist(log_xi, bins=xi_edges, orientation="horizontal", color=ts.ORANGE, alpha=0.8)
        top.set_ylabel("avalanches")
        right.set_xlabel("avalanches")
        top.tick_params(labelbottom=False)
        right.tick_params(labelleft=False)
        ts.save(fig, out_dir, "calibration_optima")


def figure_dependencies(train, out_dir, ts, plt, rng):
    columns = (
        ("release_volume_m3", r"release volume (m$^3$)", True),
        ("release_elevation_mean", "release altitude (m a.s.l.)", False),
    )
    targets = (("mu_best", r"$\mu$", False), ("xi_best", r"$\xi$ (m s$^{-2}$)", True))
    stats = {}
    with ts.style():
        fig, axes = plt.subplots(2, 2, figsize=ts.size(1.0, 0.68), layout="constrained",
                                 sharex="col", sharey="row")
        for col, (feature, xlabel, logx) in enumerate(columns):
            x = train[feature].to_numpy(float)
            if logx:
                edges = np.logspace(np.log10(np.nanpercentile(x, 0.5)),
                                    np.log10(np.nanpercentile(x, 99.5)), 16)
            else:
                edges = np.linspace(np.nanpercentile(x, 0.5), np.nanpercentile(x, 99.5), 16)
            for row, (target, ylabel, logy) in enumerate(targets):
                ax = axes[row, col]
                y = train[target].to_numpy(float)
                density_y = np.log10(y) if logy else y
                ybins = (np.linspace(*np.log10(XI_BOUNDS), 30) if logy
                         else np.linspace(*MU_BOUNDS, 30))
                xbins = np.log10(edges) if logx else edges
                counts = np.histogram2d(np.log10(x) if logx else x, density_y,
                                        bins=(xbins, ybins))[0]
                ax.hist2d(np.log10(x) if logx else x, density_y, bins=(xbins, ybins),
                          cmap="Greys", cmin=1, vmin=0, vmax=2.5 * counts.max())
                ax.grid(False)
                med = binned(x, y, edges)
                xs = np.log10(med[:, 0]) if logx else med[:, 0]
                lo, mid, hi = med[:, 1], med[:, 2], med[:, 3]
                if logy:
                    lo, mid, hi = np.log10(lo), np.log10(mid), np.log10(hi)
                color = ts.ORANGE if target == "xi_best" else ts.BLUE
                ax.fill_between(xs, lo, hi, color=color, alpha=0.25, linewidth=0)
                ax.plot(xs, mid, color=color, marker="o", markersize=2.5)
                rho, ci, n = spearman_ci(x, np.log10(y) if logy else y, rng)
                stats[(feature, target)] = (rho, ci, n)
                # lower corner for xi: its medians reach the upper one
                ax.text(0.97, 0.05 if logy else 0.95,
                        rf"$r_s =$ {signed(rho)} [{signed(ci[0])}, {signed(ci[1])}]",
                        transform=ax.transAxes, ha="right",
                        va="bottom" if logy else "top",
                        fontsize=ts.RC["legend.fontsize"],
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})
                if logx:
                    ticks = [t for t in (1e2, 1e3, 1e4, 1e5) if edges[0] <= t <= edges[-1] * 1.5]
                    ax.set_xticks(np.log10(ticks),
                                  [rf"$10^{{{int(np.log10(t))}}}$" for t in ticks])
                if logy:
                    ticks = [500, 1000, 2000, 4000, 8000]
                    ax.set_yticks(np.log10(ticks), [str(t) for t in ticks])
                if row == 1:
                    ax.set_xlabel(xlabel)
                if col == 0:
                    ax.set_ylabel(ylabel)
                ts.panel_label(ax, "abcd"[2 * row + col])
        ts.save(fig, out_dir, "calibration_dependencies")
    return stats


def near_widths(ok):
    width_mu = (ok["near_mu_max"] - ok["near_mu_min"]) / (MU_BOUNDS[1] - MU_BOUNDS[0])
    width_xi = (np.log10(ok["near_xi_max"]) - np.log10(ok["near_xi_min"])) / np.log10(
        XI_BOUNDS[1] / XI_BOUNDS[0]
    )
    return width_mu.to_numpy(), width_xi.to_numpy()


def figure_identifiability(ok, out_dir, ts, plt):
    width_mu, width_xi = near_widths(ok)
    share = float(np.mean(width_xi > width_mu))
    with ts.style():
        fig, axes = plt.subplots(1, 2, figsize=ts.size(1.0, 0.4), layout="constrained")
        bins = np.linspace(0, 1, 41)
        axes[0].hist(width_mu, bins=bins, histtype="step", color=ts.BLUE, linewidth=1.2,
                     label=rf"$\mu$ (median {np.median(width_mu):.2f})")
        axes[0].hist(width_xi, bins=bins, histtype="step", color=ts.ORANGE, linewidth=1.2,
                     label=rf"$\log_{{10}}\xi$ (median {np.median(width_xi):.2f})")
        axes[0].set_xlabel("width of the near-optimal set / search range")
        axes[0].set_ylabel("avalanches")
        axes[0].set_xlim(0, 0.8)
        axes[0].set_ylim(0, 1.2 * axes[0].get_ylim()[1])
        axes[0].legend(loc="upper right")
        edges = np.linspace(0, 1, 41)
        _, _, _, image = axes[1].hist2d(width_mu, width_xi, bins=(edges, edges),
                                             cmap="Blues", cmin=1, norm="log")
        axes[1].grid(False)
        axes[1].plot([0, 1], [0, 1], color=ts.NEUTRAL, linestyle="--", linewidth=0.8)
        axes[1].text(0.35, 0.92, rf"{share:.0%} above $1{{:}}1$", transform=axes[1].transAxes,
                     ha="left", va="top")
        axes[1].set_aspect("equal")
        axes[1].set_xlabel(r"width in $\mu$")
        axes[1].set_ylabel(r"width in $\log_{10}\xi$")
        fig.colorbar(image, ax=axes[1], label="avalanches", shrink=0.9)
        ts.panel_label(axes[0], "a")
        ts.panel_label(axes[1], "b")
        ts.save(fig, out_dir, "calibration_identifiability")
    return np.median(width_mu), np.median(width_xi), share


def figure_transfer(paired, out_dir, ts, plt):
    colors = {"cma_best": ts.BLACK, "table": ts.GREEN, "regional": ts.VERMILION}
    with ts.style():
        fig, axes = plt.subplots(1, 2, figsize=ts.size(1.0, 0.4), layout="constrained")
        ax = axes[0]
        for label in ("cma_best", "table", "regional"):
            loss = np.sort(paired[label].to_numpy())
            ax.step(loss, np.arange(1, len(loss) + 1) / len(loss), where="post",
                    color=colors[label], label=LABELS[label])
        ax.axvspan(10, 30, color=ts.NEUTRAL, alpha=0.25, zorder=0, linewidth=0)
        ax.text(11, 0.05, "left the\ndomain", fontsize=ts.RC["legend.fontsize"], va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(0.05, 30)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"loss $\mathcal{L}$")
        ax.set_ylabel("share of validation avalanches")
        # right edge at the start of the shaded band
        ax.legend(loc="lower right", bbox_to_anchor=(0.83, 0.08))
        ax = axes[1]
        both_inside = paired["inside"]
        delta = (paired["table"] - paired["regional"])[both_inside]
        edges = np.linspace(-0.4, 0.4, 61)
        ax.hist(delta.clip(edges[0], edges[-1]), bins=edges, color=ts.GREEN, alpha=0.8)
        ax.axvline(0, color=ts.NEUTRAL, linewidth=0.8)
        ax.axvline(np.median(delta), color=ts.BLACK, linestyle="--", linewidth=1.0,
                   label=f"median {signed(np.median(delta), 3)}")
        ax.set_xlabel(r"$\Delta\mathcal{L} = \mathcal{L}_{\mathrm{table}} - \mathcal{L}_{\mathrm{regional}}$")
        ax.set_ylabel("validation avalanches")
        ax.legend(loc="upper right")
        for label, ax in zip("ab", axes):
            ts.panel_label(ax, label)
        ts.save(fig, out_dir, "calibration_transfer")


def figure_out_of_bounds(ok, transfer, large, out_dir, ts, plt, label):
    runs = transfer[transfer["label"] == label].set_index("avalanche_id")
    frame = ok.set_index("avalanche_id")[["mu_best"]].join(runs[["left_domain"]], how="inner")
    edges = np.arange(0.1, 0.701, 0.05)
    centers = 0.5 * (edges[:-1] + edges[1:])
    share = [frame["left_domain"][(frame["mu_best"] >= lo) & (frame["mu_best"] < hi)].mean()
             for lo, hi in itertools.pairwise(edges)]
    large_avalanches, large_transfer = large
    big = large_transfer[large_transfer["label"] == label].set_index("avalanche_id")
    big = big.join(large_avalanches.set_index("avalanche_id")[["mu_best"]], how="inner")
    with ts.style():
        fig, axes = plt.subplots(1, 2, figsize=ts.size(1.0, 0.4), layout="constrained")
        ax = axes[0]
        ax.bar(centers, share, width=0.045, color=ts.VERMILION, alpha=0.85)
        ax.set_xlim(MU_BOUNDS)
        ax.set_ylim(0, 0.5)
        ax.set_xlabel(r"calibrated $\mu$")
        ax.set_ylabel("share of runs leaving the domain")
        ax = axes[1]
        inside = big[~big["left_domain"]]
        outside = big[big["left_domain"]]
        ax.scatter(inside["mu_best"], inside["runout_error_m"], s=3, color=ts.BLUE,
                   alpha=0.6, linewidths=0, label=f"inside ({len(inside)})")
        ax.scatter(outside["mu_best"], np.full(len(outside), 2080.0), s=7, marker="^",
                   color=ts.VERMILION, linewidths=0, label=f"left the domain ({len(outside)})")
        ax.axhline(0, color=ts.NEUTRAL, linewidth=0.8)
        ax.set_ylim(-750, 2200)
        ax.set_xlim(0.29, 0.71)
        ax.set_xlabel(r"calibrated $\mu$")
        ax.set_ylabel("runout error (m)")
        ax.legend(loc="lower right", markerscale=2, ncol=2, columnspacing=1.0,
                  handlelength=1.0, handletextpad=0.5)
        for label_, ax in zip("ab", axes):
            ts.panel_label(ax, label_, loc=(0.015, 0.9 if label_ == "b" else 0.97))
        ts.save(fig, out_dir, "calibration_out_of_bounds")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--campaign", required=True, type=pathlib.Path)
    parser.add_argument("--large-domain", type=pathlib.Path)
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUTPUT_DIR)
    parser.add_argument("--reference-label", default="regional",
                        help="transfer label of the single regional parameter set")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import thesis_style as ts

    rng = np.random.default_rng(SEED)
    avalanches, transfer = load(args.campaign)
    ok = avalanches[avalanches["category"] == "ok"]
    train = ok[ok["split"] == "train"]
    regional = {"mu": train["mu_best"].median(), "xi": 10 ** np.log10(train["xi_best"]).median()}

    figure_optima(ok, regional, args.out_dir, ts, plt)
    stats = figure_dependencies(train, args.out_dir, ts, plt, rng)
    for (feature, target), (rho, ci, n) in stats.items():
        print(f"H1/H2 {feature} vs {target}: rho {rho:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], n={n}")
    width_mu, width_xi, share = figure_identifiability(ok, args.out_dir, ts, plt)
    print(f"H3 median width mu {width_mu:.3f}, log10 xi {width_xi:.3f}; xi wider for {share:.1%}")

    labels = set(transfer["label"])
    if {"table", args.reference_label} <= labels:
        validation = ok[ok["split"] == "validation"]["avalanche_id"]
        sub = transfer[transfer["avalanche_id"].isin(validation)]
        loss = sub.pivot_table(index="avalanche_id", columns="label", values="loss")
        left = sub.pivot_table(index="avalanche_id", columns="label", values="left_domain")
        paired = pd.DataFrame({
            "cma_best": loss["cma_best"], "table": loss["table"],
            "regional": loss[args.reference_label],
        })
        finite = np.isfinite(paired).all(axis=1)
        print(f"H4: {int((~finite).sum())} validation avalanches without flow "
              "(non-finite loss) excluded")
        paired = paired[finite]
        paired["inside"] = ~(left.loc[paired.index, "table"].astype(bool)
                             | left.loc[paired.index, args.reference_label].astype(bool))
        figure_transfer(paired, args.out_dir, ts, plt)
        report_transfer(paired, sub, args.reference_label)
    else:
        print(f"no table/{args.reference_label} transfer runs: skipped calibration_transfer")
    if args.large_domain is not None:
        # the larger-domain campaign holds only the mean-friction runs
        large = load(args.large_domain)
        figure_out_of_bounds(ok, transfer, large, args.out_dir, ts, plt, "mean")


def report_transfer(paired, sub, reference):
    from scipy.stats import wilcoxon

    delta = paired["table"] - paired["regional"]
    test = wilcoxon(delta, alternative="less")
    medians = paired[["cma_best", "table", "regional"]].median()
    gap = (medians["regional"] - medians["table"]) / (medians["regional"] - medians["cma_best"])
    print(f"H4 n={len(paired)}: median loss {medians.round(3).to_dict()}")
    print(f"H4 median dL {delta.median():+.4f}, table better {np.mean(delta < 0):.1%}, "
          f"Wilcoxon one-sided p={test.pvalue:.2e}, G={gap:.3f}")
    inside = delta[paired["inside"]]
    print(f"H4 both inside n={len(inside)}: median dL {inside.median():+.4f}")
    for label in ("cma_best", "table", reference):
        runs = sub[sub["label"] == label]
        runs = runs[runs["avalanche_id"].isin(paired.index)]
        print(f"  {label}: left domain {runs['left_domain'].mean():.1%}, median IoU "
              f"{runs['iou'].median():.3f}, median |runout error| "
              f"{runs['runout_error'].abs().median():.1%} "
              f"({runs['runout_error_m'].abs().median():.0f} m), version "
              f"{runs['avalanchers_version'].unique().tolist()}")


if __name__ == "__main__":
    main()
