"""k-epsilon basal friction: accelerating slab on an inclined plane.

A long, wide slab of uniform thickness h0 is released on a plane inclined at
theta. Far from its edges the flow stays uniform (no thickness gradient, no
pressure force), so its speed follows the ordinary differential equation of a
sliding block

    du/dt = g sin(theta) - a_f(u; h0, g cos(theta)),

whose steady speed is the root of a_f = g sin(theta). This test compares the
mean speed of the particles that start in the slab centre against that ODE for
the Voellmy law and the k-epsilon law with contact production alpha_c = 0
(identical to Voellmy) and alpha_c = 1, which checks that the shaders pass the
right speed, thickness and normal load to the friction law in a full run.

The friction laws are the Python mirrors in docs/scripts/plot_method_figures.py
(friction_deceleration), which reproduce the GPU unit test values.

Outputs (verification/outputs/k_epsilon_friction_test/):
- k_epsilon_slab_speed: mean centre speed against time, simulation and ODE,
  for every law and slope;
- summary.json with the speeds at t_end and their relative errors.

Usage:
    python run_k_epsilon_friction_test.py
    python run_k_epsilon_friction_test.py --angles 30 40 --t-end 20
    python run_k_epsilon_friction_test.py --sim-model curvilinear
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "verification" / "outputs" / "k_epsilon_friction_test"
sys.path.insert(0, str(REPO_ROOT / "docs" / "scripts"))
GRAVITY = 9.81

SETTINGS = {
    "sim_model": "dampm-global-cartesian",
    "friction_coefficient": 0.2,
    "drag_coefficient": 2000.0,
    "k_epsilon_c_mu": 0.09,
    "density": 200.0,
    "released_particles_per_cell": 4,
    "enable_earth_pressure_coefficient": False,
    "enable_entrainment": False,
    "reference_surface_length": 0.0,
    "detachment": "none",
    "particle_placement": "uniform-relaxed",
    "velocity_threshold": 0.1,
    # The grid update pushes with gravity, u* = u + dt g sin(theta), and then
    # applies the friction of u*, so the steady state of the scheme has
    # a_f(u*) = g sin(theta): the stored speed lags the ODE by dt g sin(theta)
    # (first order in dt). At the default CFL of 0.9 that is 2.5-7 % here
    # (dt 0.15-0.3 s); a small CFL makes the friction law itself visible.
    "cfl": 0.1,
    "max_steps": 200000,
}

SLAB_CFG = {
    "cell_size": 5.0,
    "thickness": 1.0,  # h0, bed-normal [m]
    "slab_length": 400.0,  # along the slope [m]
    "slab_width": 200.0,  # across the slope [m]
    "run_out": 900.0,  # plane below the slab [m]
    "margin": 50.0,  # plane above and beside the slab [m]
    # particles starting in this centre box (fractions of the slab) are
    # measured; the edge waves need about 20 s to reach it
    "centre_fraction": (0.4, 0.4),
    "t_end": 20.0,  # [s]
    "sample_interval": 0.5,  # [s]
}

# friction law name (plot_method_figures), engine settings and parameters
LAWS = (
    ("Voellmy", {"friction_model": "voellmy"}, {}),
    (
        r"k-$\varepsilon$, $\alpha_c = 0$",
        {"friction_model": "k-epsilon", "k_epsilon_contact_production": 0.0},
        {"alpha_c": 0.0},
    ),
    (
        r"k-$\varepsilon$, $\alpha_c = 1$",
        {"friction_model": "k-epsilon", "k_epsilon_contact_production": 1.0},
        {"alpha_c": 1.0},
    ),
)

BATCH_STEPS = 10


def deceleration(label, speed, h, g_n, parameters, settings):
    import plot_method_figures as pmf

    law = "Voellmy" if label == "Voellmy" else r"k-$\varepsilon$"
    p = {
        "mu": settings["friction_coefficient"],
        "xi": settings["drag_coefficient"],
        "c_mu": settings["k_epsilon_c_mu"],
        **parameters,
    }
    return float(pmf.friction_deceleration(law, np.array([speed]), h, g_n, p)[0])


def ode_speed(label, theta_deg, h, parameters, settings, times):
    """Speed of the uniform slab from the sliding block ODE (RK4, 1 ms)."""
    theta = math.radians(theta_deg)
    g_n, drive = GRAVITY * math.cos(theta), GRAVITY * math.sin(theta)
    velocity_threshold = settings["velocity_threshold"]

    def rate(u):
        if u < velocity_threshold:
            # the engine applies no friction below the threshold
            return drive
        return drive - deceleration(label, u, h, g_n, parameters, settings)

    dt, u, t, out = 1e-3, 0.0, 0.0, []
    for target in times:
        while t < target - 1e-12:
            step = min(dt, target - t)
            k1 = rate(u)
            k2 = rate(u + 0.5 * step * k1)
            k3 = rate(u + 0.5 * step * k2)
            k4 = rate(u + step * k3)
            u += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            t += step
        out.append(u)
    return np.asarray(out)


def steady_speed(label, theta_deg, h, parameters, settings):
    theta = math.radians(theta_deg)
    g_n, drive = GRAVITY * math.cos(theta), GRAVITY * math.sin(theta)
    lo, hi = 1e-3, 150.0
    if deceleration(label, hi, h, g_n, parameters, settings) < drive:
        return math.inf
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        excess = deceleration(label, mid, h, g_n, parameters, settings) - drive
        lo, hi = (mid, hi) if excess < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def build_case(theta_deg, cfg):
    """Plane falling towards +x and the slab release (bed-normal thickness)."""
    cs = cfg["cell_size"]
    length = cfg["margin"] + cfg["slab_length"] + cfg["run_out"]
    width = cfg["slab_width"] + 2 * cfg["margin"]
    nx, ny = round(length / cs), round(width / cs)
    x = (np.arange(nx) + 0.5) * cs
    y = (np.arange(ny) + 0.5) * cs
    xx, yy = np.meshgrid(x, y)
    dem = 2000.0 - math.tan(math.radians(theta_deg)) * xx
    x0, y0 = cfg["margin"], cfg["margin"]
    slab = (
        (xx > x0)
        & (xx < x0 + cfg["slab_length"])
        & (yy > y0)
        & (yy < y0 + cfg["slab_width"])
    )
    release = np.where(slab, 1.0, 0.0)
    fx, fy = cfg["centre_fraction"]
    centre = (
        x0 + 0.5 * (1 - fx) * cfg["slab_length"],
        x0 + 0.5 * (1 + fx) * cfg["slab_length"],
        y0 + 0.5 * (1 - fy) * cfg["slab_width"],
        y0 + 0.5 * (1 + fy) * cfg["slab_width"],
    )
    return dem, release, (0.0, nx * cs, 0.0, ny * cs), centre


def run(settings, theta_deg, cfg):
    import avalanchers

    dem, release, bounds, centre = build_case(theta_deg, cfg)
    settings = dict(settings, release_thickness=cfg["thickness"])
    sim = avalanchers.PySimulation.new()
    sim.create(settings)
    sim.set_dem_with_bounds(
        np.ascontiguousarray(dem.astype(np.float32)), cfg["cell_size"], *bounds, 1.0
    )
    sim.set_release_areas(np.ascontiguousarray(release.astype(np.float32)))
    sim.prepare()
    start = np.asarray(sim.particles_position_xy, dtype=np.float64)
    tracked = (
        (start[:, 0] > centre[0])
        & (start[:, 0] < centre[1])
        & (start[:, 1] > centre[2])
        & (start[:, 1] < centre[3])
    )

    times, speeds = [0.0], [0.0]
    next_sample = cfg["sample_interval"]
    info = sim.run_n_steps(0)
    while info.grid_elapsed_time < cfg["t_end"] - 1e-6:
        info = sim.run_n_steps(
            1 if info.grid_elapsed_time >= next_sample - 2 * info.dt else BATCH_STEPS
        )
        if info.grid_elapsed_time >= next_sample - 1e-6:
            velocity = np.asarray(sim.particles_velocity, dtype=np.float64)[tracked]
            times.append(info.grid_elapsed_time)
            speeds.append(float(np.linalg.norm(velocity, axis=1).mean()))
            next_sample += cfg["sample_interval"]
    return np.asarray(times), np.asarray(speeds), int(tracked.sum())


def plot(results, angles, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import thesis_style as ts

    colors = (ts.BLUE, ts.ORANGE, ts.PURPLE)
    with ts.style():
        fig, axes = plt.subplots(
            1,
            len(angles),
            figsize=ts.size(1.0, 0.36),
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for ax, angle in zip(axes[0], angles):
            for (label, _, _), color in zip(LAWS, colors):
                r = results[f"{angle:g}"][label]
                ax.plot(r["t_ode"], r["u_ode"], color=color, linewidth=2.2, alpha=0.35)
                # Voellmy hollow and larger: k-epsilon with alpha_c = 0 lies on it
                hollow = label == "Voellmy"
                ax.plot(
                    r["t"],
                    r["u"],
                    color=color,
                    linestyle="none",
                    marker="o",
                    markersize=5.0 if hollow else 2.5,
                    markerfacecolor="none" if hollow else color,
                )
            ax.set_title(rf"$\theta = {angle:g}^\circ$")
            ax.set_xlabel(r"time $t$ (s)")
        axes[0][0].set_ylabel(r"centre speed (m s$^{-1}$)")
        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [],
                [],
                color=color,
                linestyle="none",
                marker="o",
                markersize=5.0 if label == "Voellmy" else 2.5,
                markerfacecolor="none" if label == "Voellmy" else color,
                label=label,
            )
            for (label, _, _), color in zip(LAWS, colors)
        ]
        handles += [
            Line2D(
                [], [], color=ts.NEUTRAL, linewidth=2.2, alpha=0.35, label="ODE (lines)"
            )
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=len(handles),
            handlelength=1.8,
            columnspacing=1.2,
        )
        ts.save(fig, out_dir, "k_epsilon_slab_speed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--angles", type=float, nargs="+", default=[30.0, 35.0, 40.0])
    parser.add_argument("--t-end", type=float, default=SLAB_CFG["t_end"])
    parser.add_argument("--sim-model", default=SETTINGS["sim_model"])
    parser.add_argument(
        "--cfl",
        type=float,
        default=SETTINGS["cfl"],
        help="CFL number; the speed lags the ODE by about dt g sin(theta)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.015,
        help="largest relative speed error at t_end (default 0.015)",
    )
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    cfg = dict(SLAB_CFG, t_end=args.t_end)
    settings = dict(SETTINGS, sim_model=args.sim_model, cfl=args.cfl)
    h = cfg["thickness"]
    results, failures = {}, []
    print(
        f"=== k-epsilon friction: uniform slab, {args.sim_model}, h0 = {h:g} m, "
        f"mu = {settings['friction_coefficient']:g}, xi = {settings['drag_coefficient']:g} ==="
    )
    print(
        f"{'theta':>6} {'law':<28} {'u_sim':>8} {'u_ode':>8} {'err':>7} {'u_steady':>9}"
    )
    for angle in args.angles:
        results[f"{angle:g}"] = {}
        for label, engine, parameters in LAWS:
            t, u, tracked = run(dict(settings, **engine), angle, cfg)
            t_ode = np.linspace(0.0, t[-1], 400)
            u_ode = ode_speed(label, angle, h, parameters, settings, t_ode)
            u_end = float(ode_speed(label, angle, h, parameters, settings, [t[-1]])[0])
            error = (u[-1] - u_end) / u_end
            u_steady = steady_speed(label, angle, h, parameters, settings)
            results[f"{angle:g}"][label] = {
                "t": t.tolist(),
                "u": u.tolist(),
                "t_ode": t_ode.tolist(),
                "u_ode": u_ode.tolist(),
                "u_end_sim": float(u[-1]),
                "u_end_ode": u_end,
                "relative_error": float(error),
                "u_steady": u_steady,
                "tracked": tracked,
            }
            plain = (
                label.replace(r"k-$\varepsilon$", "k-epsilon")
                .replace("$", "")
                .replace(r"\alpha_c", "alpha_c")
            )
            print(
                f"{angle:6g} {plain:<28} {u[-1]:8.3f} {u_end:8.3f} {100 * error:6.2f}% "
                f"{u_steady:9.3f}"
            )
            if abs(error) > args.tolerance:
                failures.append(f"theta {angle:g}, {plain}: {100 * error:.2f} %")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "settings": settings,
        "slab": cfg,
        "results": {
            angle: {
                label: {
                    key: value
                    for key, value in r.items()
                    if key not in ("t", "u", "t_ode", "u_ode")
                }
                for label, r in laws.items()
            }
            for angle, laws in results.items()
        },
        "failures": failures,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if not args.no_plot:
        plot(results, args.angles, args.out_dir)
    if failures:
        print("FAILED (speed error above tolerance):\n  " + "\n  ".join(failures))
        sys.exit(1)
    print(f"passed: all centre speeds within {100 * args.tolerance:g} % of the ODE")


if __name__ == "__main__":
    main()
