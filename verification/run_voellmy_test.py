"""Voellmy friction test: a uniform slab sliding down an inclined plane.

A slab of constant bed-normal thickness h on a plane of slope theta, with the
pressure term switched off, accelerates as a rigid block under the Voellmy law
(tau_b = mu rho h g cos(theta) + rho g |u|^2 / xi):

    du/dt = A (1 - u^2 / u_inf^2),   A = g (sin(theta) - mu cos(theta)),
    u_inf = sqrt(xi h (sin(theta) - mu cos(theta))),

which, from rest, gives

    u(t) = u_inf tanh(A t / u_inf),
    s(t) = (u_inf^2 / A) ln cosh(A t / u_inf)     (travel along the slope).

The test checks the turbulent drag over the whole transient, not only the
terminal speed. Three cases vary xi and h at the default CFL number; two of
them share the product xi h, and with it u_inf, as the drag only depends on
xi h. A sweep over the CFL number (``cfl_sweep``) repeats the case
xi = 2000 m/s^2, h = 1 m: the friction step evaluates the drag at the
predictor speed, which already holds the gravity increment of the step, so
the scheme settles near u_inf - dt g sin(theta), an error of first order in
dt.

The margins of the slab are thinner on the grid (the B-spline spreads their
mass over the neighbouring empty nodes), so they feel more drag and lag
behind. The comparison therefore uses the core of the slab: the particles
that start between the 25th and 75th percentiles of the along-slope and
cross-slope positions, followed every ``--sample-steps`` steps (the particle
sort is switched off, so the particles keep their indices). Without the
pressure term nothing keeps the thickness uniform: the thinned rear slows
down further and the front thickens and speeds up, so after about 20 s the
slab breaks up and the core is no longer uniform; the runs end at
t_end = 15 s, when the core thickness still lies within 1.5 % of h. Measures per run: the relative error of the core speed at the
end and its largest relative error once the analytical speed exceeds half of
u_inf, and the relative error of the travel of the core along the slope at
the end.

Runs on a synthetic DEM (no input files); plots and a CSV go to
verification/outputs/voellmy_test/. Also run by run_all_tests.py (test name
``voellmy``).

Usage:
    python verification/run_voellmy_test.py
    python verification/run_voellmy_test.py --particles-per-cell 64 --cfl 0.8
"""

import argparse
import csv
import math
import pathlib

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "verification" / "outputs" / "voellmy_test"
SIM_INFO_STOPPED = 1 << 31
G = 9.81

SETTINGS = {
    "enable_entrainment": False,
    "sim_model": "dampm-global-cartesian",
    "friction_model": "voellmy",
    "friction_coefficient": 0.2,
    "drag_coefficient": 2000.0,  # set per case
    "density": 200.0,
    "released_particles_per_cell": 4,
    "cfl": 0.8,
    "velocity_threshold": 0.1,
    # no pressure: the slab slides as a rigid block
    "enable_particle_interaction": False,
    "particle_placement": "uniform-relaxed",
    "max_steps": 20000,
    # keep the particle order, so the core particles can be followed
    "particle_sort_interval": 0,
}

VOELLMY_CFG = {
    "slope": 30.0,  # deg
    "cell_size": 5.0,  # m
    "domain": (1400.0, 200.0),  # horizontal x (downslope) and y extent (m)
    "release_x": (50.0, 250.0),  # horizontal extent of the slab along x (m)
    "release_width": 100.0,  # cross-slope width of the slab (m)
    # (xi in m/s^2, bed-normal thickness h in m); the last two share xi h
    "cases": ((1000.0, 1.0), (2000.0, 1.0), (1000.0, 2.0)),
    "t_end": 15.0,  # s, before the slab breaks up (see the docstring)
    "cfl_sweep": (0.8, 0.4, 0.2, 0.1, 0.05),
    "sweep_case": (2000.0, 1.0),
    "core_percentiles": (25.0, 75.0),
}


def analytical(t, mu, xi, h, slope_deg):
    """Speed and travel along the slope of a block released at rest."""
    theta = math.radians(slope_deg)
    drive = math.sin(theta) - mu * math.cos(theta)
    if drive <= 0.0:
        raise ValueError("the slab does not slide: tan(slope) <= mu")
    accel = G * drive
    u_inf = math.sqrt(xi * h * drive)
    x = accel * np.asarray(t, dtype=float) / u_inf
    speed = u_inf * np.tanh(x)
    # ln cosh(x) without overflow for large x
    travel = (
        u_inf**2
        / accel
        * (np.abs(x) + np.log1p(np.exp(-2.0 * np.abs(x))) - math.log(2.0))
    )
    return speed, travel, u_inf, accel


def build_case(cfg, h):
    """Inclined plane (downhill = +x, row 0 = south) and a rectangular slab
    of bed-normal thickness h."""
    cs = cfg["cell_size"]
    lx, ly = cfg["domain"]
    nx, ny = round(lx / cs), round(ly / cs)
    x = (np.arange(nx) + 0.5) * cs
    y = (np.arange(ny) + 0.5) * cs - ly / 2.0
    xx, yy = np.meshgrid(x, y)
    dem = (lx - xx) * math.tan(math.radians(cfg["slope"]))
    x0, x1 = cfg["release_x"]
    inside = (xx > x0) & (xx < x1) & (np.abs(yy) < cfg["release_width"] / 2.0)
    release = np.where(inside, h, 0.0)
    bounds = (0.0, nx * cs, -ly / 2.0, ly / 2.0)
    return dem, release, bounds


def core_particles(sim, cfg):
    """Indices of the particles in the core of the slab at the start."""
    pos = np.asarray(sim.particles_position, dtype=float)
    lo, hi = cfg["core_percentiles"]
    x0, x1 = np.percentile(pos[:, 0], (lo, hi))
    y0, y1 = np.percentile(pos[:, 1], (lo, hi))
    return np.flatnonzero(
        (pos[:, 0] >= x0) & (pos[:, 0] <= x1) & (pos[:, 1] >= y0) & (pos[:, 1] <= y1)
    )


def core_state(sim, core):
    """Mass-weighted speed and along-slope position of the core particles.
    The terrain-following model gives a 2D velocity in the surface plane,
    whose norm is the speed as well."""
    pos = np.asarray(sim.particles_position, dtype=float)[core]
    vel = np.asarray(sim.particles_velocity, dtype=float)[core]
    w = np.asarray(sim.particles_mass, dtype=float)[core]
    speed = np.linalg.norm(vel, axis=1)
    return float(np.average(speed, weights=w)), float(np.average(pos[:, 0], weights=w))


def run_case(settings, cfg, xi, h, sample_steps):
    import avalanchers

    dem, release, bounds = build_case(cfg, h)
    sim = avalanchers.PySimulation.new()
    sim.create(dict(settings, drag_coefficient=float(xi)))
    sim.set_dem_with_bounds(
        np.ascontiguousarray(dem.astype(np.float32)), cfg["cell_size"], *bounds, 1.0
    )
    sim.set_release_areas(np.ascontiguousarray(release.astype(np.float32)))
    sim.prepare()
    core = core_particles(sim, cfg)
    n_core = int(core.size)
    speed0, x_start = core_state(sim, core)
    series = {"t": [0.0], "speed": [speed0], "travel": [0.0]}
    cos_theta = math.cos(math.radians(cfg["slope"]))
    stopped = False
    while series["t"][-1] < cfg["t_end"]:
        info = sim.run_n_steps(sample_steps)
        speed, x_mean = core_state(sim, core)
        series["t"].append(float(info.elapsed_time))
        series["speed"].append(speed)
        # horizontal displacement of the core -> travel along the plane
        series["travel"].append((x_mean - x_start) / cos_theta)
        if info.flags & SIM_INFO_STOPPED or sim.state == "Finished":
            stopped = True
            break
    series = {k: np.asarray(v) for k, v in series.items()}
    return series, n_core, stopped, int(info.timestep)


def evaluate(series, mu, xi, h, slope):
    speed_ref, travel_ref, u_inf, accel = analytical(series["t"], mu, xi, h, slope)
    fast = speed_ref > 0.5 * u_inf
    rel_speed = series["speed"] / np.where(speed_ref > 0, speed_ref, np.nan) - 1.0
    return {
        "xi": xi,
        "h": h,
        "u_inf": u_inf,
        "tau": u_inf / accel,
        "t_end": float(series["t"][-1]),
        "speed_end": float(series["speed"][-1]),
        "speed_ref_end": float(speed_ref[-1]),
        "speed_error_end": float(rel_speed[-1]),
        "speed_error_max": float(np.nanmax(np.abs(rel_speed[fast])))
        if fast.any()
        else float("nan"),
        "travel_end": float(series["travel"][-1]),
        "travel_ref_end": float(travel_ref[-1]),
        "travel_error_end": float(series["travel"][-1] / travel_ref[-1] - 1.0),
    }


def plot_thesis(cases, sweep, settings, cfg, out_dir):
    """(a) core speed over time against the analytical solution, (b) its
    relative error, (c) error over the CFL number."""
    import matplotlib.pyplot as plt
    import thesis_style as ts
    from matplotlib.lines import Line2D

    mu = settings["friction_coefficient"]
    with ts.style():
        fig = plt.figure(figsize=ts.size(1.0, 0.55), layout="constrained")
        grid = fig.add_gridspec(2, 2, width_ratios=(1.7, 1.0), height_ratios=(2.0, 1.0))
        axes = [fig.add_subplot(grid[0, 0])]
        axes.append(fig.add_subplot(grid[1, 0], sharex=axes[0]))
        axes.append(fig.add_subplot(grid[:, 1]))
        axes[0].tick_params(labelbottom=False)
        handles = []
        for (series, result), color in zip(cases, ts.SERIES_COLORS):
            t_fine = np.linspace(0.0, series["t"][-1], 400)
            ref, _, _, _ = analytical(
                t_fine, mu, result["xi"], result["h"], cfg["slope"]
            )
            axes[0].plot(t_fine, ref, color=color, linestyle="--", linewidth=1.0)
            axes[0].plot(
                series["t"],
                series["speed"],
                linestyle="none",
                marker="o",
                markersize=2.5,
                markerfacecolor="none",
                color=color,
            )
            ref_s, _, _, _ = analytical(
                series["t"], mu, result["xi"], result["h"], cfg["slope"]
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = series["speed"] / ref_s - 1.0
            valid = ref_s > 0.1 * result["u_inf"]
            axes[1].plot(
                series["t"][valid], 100.0 * rel[valid], color=color, linewidth=1.0
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    color=color,
                    label=rf"$\xi = {result['xi']:.0f}$ m s$^{{-2}}$, $h = {result['h']:g}$ m",
                )
            )
        axes[0].set_ylabel(r"core speed $\Vert\mathbf{u}\Vert$ (m s$^{-1}$)")
        axes[0].set_ylim(bottom=0.0)
        axes[1].axhline(0.0, color="grey", linewidth=0.5)
        axes[1].set_ylabel("error (%)")
        axes[1].set_xlabel(r"time $t$ (s)")
        axes[1].set_xlim(0.0, max(s["t"][-1] for s, _ in cases))
        axes[1].set_ylim(-8.0, 2.0)
        ts.panel_label(axes[0], "a", loc=(0.015, 0.95))
        ts.panel_label(axes[1], "b", loc=(0.015, 0.92))
        handles += [
            Line2D(
                [],
                [],
                color=ts.BLACK,
                linestyle="none",
                marker="o",
                markersize=3,
                markerfacecolor="none",
                label="simulation",
            ),
            Line2D([], [], color=ts.BLACK, linestyle="--", label="analytical"),
        ]
        axes[0].legend(handles=handles, loc="lower right", fontsize=7)
        # (c) errors over the CFL number
        ax = axes[2]
        c = np.array([r["cfl"] for r in sweep])
        for key, label, marker, color in (
            ("speed_error_end", r"speed at $t_{\mathrm{end}}$", "s", ts.BLUE),
            ("travel_error_end", r"travel at $t_{\mathrm{end}}$", "^", ts.GREEN),
        ):
            ax.plot(
                c,
                [100.0 * r[key] for r in sweep],
                marker=marker,
                markersize=3,
                color=color,
                label=label,
            )
        ax.axhline(0.0, color="grey", linewidth=0.5)
        ax.set_xscale("log")
        ax.set_xticks(c, [f"{v:g}" for v in c])
        ax.minorticks_off()
        ax.set_xlabel(r"$C_{\mathrm{CFL}}$")
        ax.set_ylabel("error (%)")
        ax.legend(loc="lower left", fontsize=7)
        ts.panel_label(ax, "c", loc=(0.88, 0.97))
        return ts.save(fig, pathlib.Path(out_dir) / "pics" / "thesis", "voellmy_speed")


def write_csv(results, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--mu", type=float, default=None)
    parser.add_argument("--cfl", type=float, default=None)
    parser.add_argument("--t-end", type=float, default=None)
    parser.add_argument(
        "--sample-steps", type=int, default=1, help="steps between two samples"
    )
    from cli_args import add_particles_per_cell_argument

    add_particles_per_cell_argument(parser)
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")

    settings = dict(SETTINGS)
    cfg = dict(VOELLMY_CFG)
    if args.mu is not None:
        settings["friction_coefficient"] = args.mu
    if args.cfl is not None:
        settings["cfl"] = args.cfl
    if args.particles_per_cell is not None:
        settings["released_particles_per_cell"] = args.particles_per_cell
    if args.t_end is not None:
        cfg["t_end"] = args.t_end
    if args.sample_steps < 1:
        parser.error("--sample-steps must be positive")
    mu = settings["friction_coefficient"]
    print(
        f"=== Voellmy test: {settings['sim_model']}, slope {cfg['slope']:g} deg, mu = {mu:g}, "
        f"N_ppc = {settings['released_particles_per_cell']}, CFL = {settings['cfl']:g}, "
        f"pressure off ==="
    )

    def one(run_settings, xi, h):
        series, n_core, stopped, steps = run_case(
            run_settings, cfg, xi, h, args.sample_steps
        )
        result = {"cfl": float(run_settings["cfl"])}
        result.update(evaluate(series, mu, xi, h, cfg["slope"]))
        result.update(
            {"core_particles": n_core, "steps": steps, "stopped_early": stopped}
        )
        print(
            f"CFL {result['cfl']:g}, xi = {xi:6.0f} m/s^2, h = {h:g} m: "
            f"u_inf {result['u_inf']:.2f} m/s, "
            f"tau {result['tau']:.1f} s; at t = {result['t_end']:.1f} s ({steps} steps) "
            f"core speed {result['speed_end']:.2f} m/s (analytical {result['speed_ref_end']:.2f}, "
            f"error {100 * result['speed_error_end']:+.2f} %, max {100 * result['speed_error_max']:.2f} % "
            f"above u_inf/2), travel {result['travel_end']:.1f} m "
            f"(analytical {result['travel_ref_end']:.1f}, error {100 * result['travel_error_end']:+.2f} %)"
            + (" - STOPPED EARLY" if stopped else "")
        )
        return series, result

    cases = [one(settings, xi, h) for xi, h in cfg["cases"]]
    results = [result for _, result in cases]
    print("CFL sweep:")
    xi, h = cfg["sweep_case"]
    sweep = [
        one(dict(settings, cfl=float(c)), xi, h)[1]
        for c in sorted(cfg["cfl_sweep"], reverse=True)
    ]
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results, out_dir / "voellmy_test.csv")
    write_csv(sweep, out_dir / "voellmy_test_cfl.csv")
    plot_thesis(cases, sweep, settings, cfg, out_dir)
    same = [r for r in results if math.isclose(r["xi"] * r["h"], xi * h)]
    checks = [
        (
            "every run reaches t_end",
            not any(r["stopped_early"] for r in results + sweep),
        ),
        (
            "core speed within 7 % of the analytical speed above u_inf / 2",
            all(abs(r["speed_error_max"]) <= 0.07 for r in results),
        ),
        (
            "travel of the core within 7 % of the analytical travel",
            all(abs(r["travel_error_end"]) <= 0.07 for r in results),
        ),
        (
            "smallest CFL: speed and travel within 1.5 %",
            abs(sweep[-1]["speed_error_max"]) <= 0.015
            and abs(sweep[-1]["travel_error_end"]) <= 0.015,
        ),
        (
            "equal xi h gives the same core speed within 1 %",
            len(same) < 2
            or max(r["speed_end"] for r in same) / min(r["speed_end"] for r in same)
            - 1.0
            <= 0.01,
        ),
        (
            "the speed error falls by at least half from the largest to the smallest CFL",
            abs(sweep[-1]["speed_error_max"]) <= 0.5 * abs(sweep[0]["speed_error_max"]),
        ),
    ]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}: {name}")
    return {"cases": results, "sweep": sweep, "checks": checks}


if __name__ == "__main__":
    main()
