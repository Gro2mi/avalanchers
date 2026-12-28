"""Float-atomic P2G through the workgroup tile against the full f32 P2G (avaWog).

Runs the avaWog case of the convergence tests (run_ppc_convergence_test.py) on
the float-atomic grid with a fixed particle seed in two variants:

- full f32: every particle adds its mass and momentum to the grid with f32
  atomics (``particle_sort_interval`` 0),
- tile: the particles are sorted and every workgroup first sums them in
  workgroup memory, in fixed point units sized to its own particles, before it
  adds the node sums to the f32 grid (p2g_sorted.wgsl, the default).

The integer-atomic grid runs once for context. f32 sums round in the order of
the GPU threads, so two full f32 runs differ as well: the test compares the
difference between the variants with the spread of the full f32 runs, by the
relative L2 difference of the peak flow velocity and peak flow thickness over
all pairs of runs.

Outputs go to verification/outputs/float_atomics_test/: maps of the peak
fields and their differences, CSV of the runs and a summary (console and
summary.txt).

Usage:
    python verification/run_float_atomics_test.py
    python verification/run_float_atomics_test.py --runs 10 --particles-per-cell 32
"""

import argparse
import csv
import itertools
import pathlib

import numpy as np
from cli_args import positive_int
from run_ppc_convergence_test import OUT_DIR as PPC_OUT_DIR
from run_ppc_convergence_test import SETTINGS, footprint, iou, rel_l2, run

OUT_DIR = PPC_OUT_DIR.parent / "float_atomics_test"
CFG = {
    "ppc": 4,  # thesis default
    "runs": 5,  # per float variant
    "affected_threshold": (0.25, 1.0),  # m and m/s, footprint as in the calibration
    # median L2 difference of the tile to the full f32 runs over the largest
    # one between two full f32 runs
    "max_noise_ratio": 2.0,
}
VARIANTS = {
    "full_f32": {"integer_atomics": False, "particle_sort_interval": 0},
    "tile": {"integer_atomics": False},
    "integer": {"integer_atomics": True},
}
LABELS = {
    "full_f32": "full f32",
    "tile": "f32 with workgroup tile",
    "integer": "integer",
}
FIELDS = {
    "pfv": ("peak flow velocity", r"$u_{\max}$", "m/s"),
    "pft": ("peak flow thickness", r"$h_{\max}$", "m"),
}


def variant_state(settings):
    """Whether a run with ``settings`` uses the float-atomic grid and
    sorts its particles for the workgroup tile."""
    import avalanchers

    sim = avalanchers.PySimulation.new()
    sim.create(dict(settings))
    sim.prepare()
    sim.run_n_steps(1)  # sets up the passes of the steps
    return sim.float_atomics_enabled, sim.particle_sort_enabled


def compare(r, ref, threshold):
    """Differences of run ``r`` to run ``ref``: per field the relative L2 norm,
    the largest and the 99th percentile cell difference over the cells either
    run reached, and the difference of the maxima."""
    out = {}
    for key in FIELDS:
        a, b = r[key], ref[key]
        reached = (a > 0) | (b > 0)
        delta = np.abs(a - b)[reached]
        out[f"l2_{key}"] = rel_l2(a, b)
        out[f"max_{key}"] = float(delta.max())
        out[f"p99_{key}"] = float(np.percentile(delta, 99))
        out[f"peak_{key}"] = float(a.max() - b.max())
    out["iou"] = iou(
        footprint(r, threshold) & ~r["release"],
        footprint(ref, threshold) & ~ref["release"],
    )
    return out


def summarize(pairs):
    """Median and largest magnitude of every metric over ``pairs``."""
    return {
        key: (
            float(np.median([abs(p[key]) for p in pairs])),
            float(max(abs(p[key]) for p in pairs)),
        )
        for key in pairs[0]
    }


def window(ref, pad=15):
    """Rows and columns around every cell the run reached."""
    rows, cols = np.nonzero((ref["pft"] > 0) | ref["release"])
    ny, nx = ref["pft"].shape
    return (
        slice(max(rows.min() - pad, 0), min(rows.max() + pad + 1, ny)),
        slice(max(cols.min() - pad, 0), min(cols.max() + pad + 1, nx)),
    )


def plot_maps(full, tile, full_again, out_dir):
    """Per field (rows) the full f32 run, the tile run, their difference and,
    on the same colour scale, the difference of two full f32 runs."""
    import matplotlib.pyplot as plt
    import thesis_style as ts

    view = window(full)
    xmin, _, ymin, _ = full["bounds"]
    cs = full["cell_size"]
    # metres from the lower left corner of the window
    ny, nx = full["dem"][view].shape
    extent = (0.0, nx * cs, 0.0, ny * cs)
    dem = full["dem"][view]
    levels = np.arange(np.floor(np.nanmin(dem) / 100) * 100, np.nanmax(dem), 100.0)
    # two rows of maps, a fifth of the width for labels and colour bars
    aspect = 2 * 0.8 * ny / nx / 4 + 0.05
    with ts.style():
        fig, axes = plt.subplots(
            2,
            4,
            figsize=ts.size(1.6, max(aspect, 0.3)),
            layout="constrained",
            sharex=True,
            sharey=True,
        )
        for i, (key, (name, symbol, unit)) in enumerate(FIELDS.items()):
            row = axes[i]
            vmax = max(full[key].max(), tile[key].max())
            changes = [tile[key] - full[key], full_again[key] - full[key]]
            # one colour scale for change and noise; a few cells may exceed it
            reached = full[key] > 0
            limit = max(np.percentile(np.abs(c[reached]), 99.5) for c in changes)
            limit = max(float(limit), 1e-9)
            panels = [
                (full[key], "full f32", "viridis", 0.0, vmax),
                (tile[key], "f32, workgroup tile", "viridis", 0.0, vmax),
                (changes[0], "tile $-$ full f32", "RdBu_r", -limit, limit),
                (
                    changes[1],
                    "full f32, 2nd $-$ 1st run",
                    "RdBu_r",
                    -limit,
                    limit,
                ),
            ]
            images = []
            for ax, (field, title, cmap, low, high) in zip(row, panels):
                ts.hillshade(ax, dem, extent, cs, contour_levels=levels)
                shown = np.where(
                    (full[key] > 0) | (tile[key] > 0) | (full_again[key] > 0),
                    field,
                    np.nan,
                )[view]
                images.append(
                    ax.imshow(
                        shown,
                        cmap=cmap,
                        vmin=low,
                        vmax=high,
                        extent=extent,
                        origin="lower",
                        zorder=2,
                        interpolation="nearest",
                    )
                )
                ax.contour(
                    full["release"][view].astype(float),
                    levels=[0.5],
                    colors=["0.25"],
                    linewidths=0.7,
                    linestyles="--",
                    extent=extent,
                    origin="lower",
                    zorder=3,
                )
                ax.set_aspect("equal")
                ax.grid(False)
                if i == 0:
                    ax.set_title(title)
                else:
                    ax.set_xlabel(r"$x$ (m)")
            row[0].set_ylabel(f"{name}\n" + r"$y$ (m)")
            fig.colorbar(
                images[0], ax=row[:2], label=f"{symbol} ({unit})", shrink=0.9, pad=0.01
            )
            fig.colorbar(
                images[2],
                ax=row[2:],
                label=rf"$\Delta$ {symbol} ({unit})",
                shrink=0.9,
                pad=0.01,
                extend="both",
            )
        return ts.save(fig, out_dir, "float_atomics_peak_fields")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs", type=positive_int, default=CFG["runs"], help="runs per float variant"
    )
    parser.add_argument("--particles-per-cell", type=positive_int, default=CFG["ppc"])
    parser.add_argument("--sim-model", default=SETTINGS["sim_model"])
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if args.runs < 3:
        parser.error("--runs needs at least 3 for the spread of the full f32 runs")

    import matplotlib

    matplotlib.use("Agg")

    base = dict(
        SETTINGS,
        sim_model=args.sim_model,
        released_particles_per_cell=args.particles_per_cell,
    )
    settings = {name: dict(base, **extra) for name, extra in VARIANTS.items()}
    print(
        f"=== Float atomics: avaWog, {args.sim_model}, "
        f"N_ppc = {args.particles_per_cell}, {args.runs} runs per float variant ==="
    )
    states = {name: variant_state(s) for name, s in settings.items()}
    if not states["full_f32"][0]:
        print("SKIP: the GPU has no 32-bit float atomics")
        return True
    expected = {"full_f32": (True, False), "tile": (True, True), "integer": (False, True)}
    if states != expected:
        raise RuntimeError(f"(float grid, particle sort) of the variants: {states}")

    runs = {name: [] for name in VARIANTS}
    # alternating, so a drift of the GPU clock hits every variant alike; the
    # first round warms up the GPU and its times are not used
    for i in range(args.runs):
        for name in VARIANTS:
            r = run(settings[name])
            r["variant"], r["run"] = name, i
            runs[name].append(r)
            print(
                f"{LABELS[name]:<24} run {i + 1}: {r['steps']} steps, "
                f"alpha {r['travel_angle']:.3f} deg, s_3D {r['travel_length_3d']:.1f} m, "
                f"simulation {r['t_sim']:.2f} s"
            )

    thr = CFG["affected_threshold"]
    full, tile = runs["full_f32"], runs["tile"]
    differences = {
        "full f32 - full f32": summarize(
            [compare(a, b, thr) for a, b in itertools.combinations(full, 2)]
        ),
        "tile - full f32": summarize(
            [compare(a, b, thr) for a, b in itertools.product(tile, full)]
        ),
        "tile - tile": summarize(
            [compare(a, b, thr) for a, b in itertools.combinations(tile, 2)]
        ),
        "integer - full f32": summarize(
            [compare(runs["integer"][0], b, thr) for b in full]
        ),
    }

    lines = [
        f"avaWog, {args.sim_model}, N_ppc = {args.particles_per_cell}, "
        f"{full[0]['particles']} particles, {args.runs} runs per variant",
        "differences between pairs of runs, median (max):",
    ]
    for key, (name, _, unit) in FIELDS.items():
        lines += [
            f"{name} (maximum {np.median([r[key].max() for r in full]):.2f} {unit})",
            (
                f"  {'':<22}{'relative L2':>22}{'largest cell':>18}"
                f"{'99 % of cells':>18}{'field maximum':>18}"
            ),
        ]
        for label, d in differences.items():
            lines.append(
                f"  {label:<22}"
                + f"{d[f'l2_{key}'][0]:.2e} ({d[f'l2_{key}'][1]:.2e})".rjust(22)
                + "".join(
                    f"{d[f'{m}_{key}'][0]:.3f} ({d[f'{m}_{key}'][1]:.3f})".rjust(18)
                    for m in ("max", "p99", "peak")
                )
            )
    lines.append("footprint IoU, median:")
    lines += [f"  {label:<22}{d['iou'][0]:.4f}" for label, d in differences.items()]
    lines.append("run time and runout, median:")
    for name, group in runs.items():
        timed = group[1:]
        steps = np.median([r["steps"] for r in timed])
        t_sim = np.median([r["t_sim"] for r in timed])
        lines.append(
            f"  {LABELS[name]:<24}{t_sim:.2f} s, {steps:.0f} steps, "
            f"{1e3 * t_sim / steps:.3f} ms per step, "
            f"alpha {np.median([r['travel_angle'] for r in group]):.3f} deg, "
            f"s_3D {np.median([r['travel_length_3d'] for r in group]):.1f} m"
        )
    ratios = {
        key: differences["tile - full f32"][f"l2_{key}"][0]
        / differences["full f32 - full f32"][f"l2_{key}"][1]
        for key in FIELDS
    }
    ok = all(ratio <= CFG["max_noise_ratio"] for ratio in ratios.values())
    lines.append(
        f"{'PASS' if ok else 'FAIL'}: tile - full f32 (median L2) over the largest L2 of "
        "two full f32 runs: "
        + ", ".join(f"{FIELDS[key][0]} {ratio:.2f}" for key, ratio in ratios.items())
        + f" (limit {CFG['max_noise_ratio']:g})"
    )
    print()
    print("\n".join(lines))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    keys = (
        "variant",
        "run",
        "particles",
        "steps",
        "t_end",
        "t_sim",
        "travel_angle",
        "travel_length_3d",
    )
    with open(args.out_dir / "float_atomics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*keys, "max_velocity", "max_thickness"])
        for r in itertools.chain(*runs.values()):
            writer.writerow([*(r[k] for k in keys), r["pfv"].max(), r["pft"].max()])
    (args.out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    plot_maps(full[0], tile[0], full[1], args.out_dir)
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
