import importlib.util
import os
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np

from ._avalanchers import (  # noqa: F401
    PyChamferDistance,
    PyEnsembleMember,
    PyEvaluation,
    PyPendingSave,
    PySettings,
    PySimInfo,
    PySimulation,
    PyTimestepData,
    build_info,
    list_available_gpus,
    set_log_level,
)
from .output import AvalanchersOutput, AvalanchersScenario  # noqa: F401

__version__ = version("avalanchers")

# The commit the native module was built from (see build_info()).
_build_info = build_info()
__software_version__ = _build_info["software_version"]
__git_commit__ = _build_info["git_commit"]
__git_dirty__ = _build_info["git_dirty"]


# Calibration-relevant simulation parameters and the engine defaults used
# when a key is missing from the settings dictionary. Mirrors
# `SimSettings::new()` in crates/compute_core/src/settings.rs.
CALIBRATION_PARAMETER_DEFAULTS = {
    "sim_model": "dampm-global-cartesian",
    "friction_model": "voellmy",
    "constitutive_model": "drucker-prager",
    "density": 200.0,
    "release_thickness": None,
    "release_swe": None,
    "friction_coefficient": 0.2,
    "drag_coefficient": 2000.0,
    "n0": 70.0,
    "i0": 0.29,
    "mu0": 0.38,
    "mu2": 0.65,
    "grain_diameter": 0.002,
    "k_epsilon_c_mu": 0.09,
    "k_epsilon_contact_production": 0.0,
    "internal_friction_angle": 40.0,
    "basal_friction_angle": 25.0,
    "shear_modulus": 5.0e4,
    "hardening_modulus": 0.0,
    "bulk_modulus": 2.0e4,
    "compaction_pressure": 2.0e3,
    "released_particles_per_cell": 8,
    "cfl": 0.8,
    "cell_size": 1.0,
    "min_slope_angle": 28.0,
    "max_slope_angle": 60.0,
    "release_min_elevation": 1500.0,
    "release_max_elevation": 8848.0,
    "release_area_fraction": None,
    "release_fill_method": "geodesic",
    "release_slope_weight": 3.0,
    "outlines_padding": None,
    "outlines_crop_height": None,
    "outlines_crop_angle": None,
    "outlines_crop_margin": None,
    "velocity_threshold": 0.1,
    "roughness_threshold": 0.01,
    "peak_flow_thickness_threshold": 0.1,
    "enable_curvature": True,
    "enable_particle_interaction": True,
    "enable_earth_pressure_coefficient": False,
    "enable_entrainment": False,
    "entrainment_model": "erosion-energy",
    "erosion_energy": 5000.0,
    "entrainment_density": 100.0,
    "entrainment_thickness": 0.3,
    "critical_shear_stress": 300.0,
    "shear_erosion_coefficient": 0.01,
    "entrainment_velocity_coefficient": 0.5,
    "enable_weak_pressure": False,
    "detachment": "none",
    "enable_grid_occupied": False,
    "enable_timestep_data": False,
    "flight_terminal_velocity": 40.0,
    "enable_forest": True,
    "forest_drag_coefficient": 1.0,
    "forest_trunk_diameter": 0.3,
    "forest_crown_diameter": 6.0,
    "forest_tree_height": 20.0,
    "forest_modulus_of_rupture": 50.0e6,
    "forest_decay_coefficient": 0.15,
    "forest_release_max_cover": 0.5,
}

# Metric names of PyEvaluation (see crates/python_bindings/src/lib.rs),
# exported alongside the parameters. chamfer_distance is omitted because it
# duplicates sim_to_roi/roi_to_sim/chamfer.
EVALUATION_METRICS = (
    "intersection",
    "undershoot",
    "overshoot",
    "iou",
    "horizontal_distance",
    "vertical_drop",
    "beeline_3d",
    "horizontal_distance_ref",
    "vertical_drop_ref",
    "beeline_3d_ref",
    "peak_velocity",
    "sim_to_roi",
    "roi_to_sim",
    "chamfer",
)

# Aliases accepted by the FromStr implementations of the Rust settings
# enums, normalized to the first canonical name of each group.
_ENUM_ALIASES = {
    "sim_model": {
        "dampm-terrain-following": "dampm-terrain-following",
        "terrain-following": "dampm-terrain-following",
        "terrain": "dampm-terrain-following",
        "t": "dampm-terrain-following",
        "dampm-curvilinear": "dampm-curvilinear",
        "curvilinear": "dampm-curvilinear",
        "curvi": "dampm-curvilinear",
        "c": "dampm-curvilinear",
        "mpmdac": "mpmdac",
        "mpm-dac": "mpmdac",
        "mpm_depth_averaged_curvilinear": "mpmdac",
        "sliding-block": "sliding-block",
        "block": "sliding-block",
        "b": "sliding-block",
        "dampm-global-cartesian": "dampm-global-cartesian",
        "global": "dampm-global-cartesian",
        "3d-depth-averaged": "dampm-global-cartesian",
        "3d": "dampm-global-cartesian",
    },
    "friction_model": {
        "coulomb": "coulomb",
        "voellmy": "voellmy",
        "voellmy-min-shear": "voellmy-min-shear",
        "voellmyminshear": "voellmy-min-shear",
        "samosat": "samosat",
        "samos-at": "samosat",
        "mu-i": "mu-i",
        "mui": "mu-i",
        "mu(i)": "mu-i",
        "k-epsilon": "k-epsilon",
        "kepsilon": "k-epsilon",
        "k-eps": "k-epsilon",
        "keps": "k-epsilon",
    },
    "constitutive_model": {
        "drucker-prager": "drucker-prager",
        "dp": "drucker-prager",
        "mohr-coulomb": "drucker-prager",
        "mu-i": "mu-i",
        "mui": "mu-i",
        "mu(i)": "mu-i",
        "mu-i-rheology": "mu-i",
    },
    "entrainment_model": {
        "erosion-energy": "erosion-energy",
        "erosion_energy": "erosion-energy",
        "samos-at": "erosion-energy",
        "com1dfa": "erosion-energy",
        "excess-shear-stress": "excess-shear-stress",
        "excess_shear_stress": "excess-shear-stress",
        "shear-stress": "excess-shear-stress",
        "velocity-proportional": "velocity-proportional",
        "velocity_proportional": "velocity-proportional",
        "ramms": "velocity-proportional",
    },
    "release_fill_method": {
        "geodesic": "geodesic",
        "distance": "geodesic",
        "slope-weighted": "slope-weighted",
        "slope_weighted": "slope-weighted",
        "slope": "slope-weighted",
    },
}


# integer ids that do not follow the alias order (friction model 4 is a stub)
_ENUM_INDICES = {
    "friction_model": [
        "coulomb",
        "voellmy",
        "voellmy-min-shear",
        "samosat",
        None,
        "mu-i",
        "k-epsilon",
    ],
}


def _normalize_enum(name, value):
    aliases = _ENUM_ALIASES[name]
    if isinstance(value, (int, np.integer)):
        choices = _ENUM_INDICES.get(name) or list(dict.fromkeys(aliases.values()))
        if 0 <= int(value) < len(choices) and choices[int(value)] is not None:
            return choices[int(value)]
        raise ValueError(f"Invalid {name} index: {value}")
    key = str(value).lower()
    if key in aliases:
        return aliases[key]
    raise ValueError(f"Unknown {name}: '{value}'")


def calibration_parameters(settings):
    """Resolve the calibration-relevant parameters from a settings dictionary.

    ``settings`` uses the same keys as :meth:`PySimulation.create`. Missing
    keys fall back to the engine defaults (``SimSettings::new`` in
    ``crates/compute_core/src/settings.rs``).

    Returns:
        dict: Parameter name -> value, with the model enums normalized to
        their canonical names (e.g. ``"voellmy"`` instead of ``1``).
    """
    params = {}
    for key, default in CALIBRATION_PARAMETER_DEFAULTS.items():
        value = settings.get(key, default)
        if key in _ENUM_ALIASES:
            value = _normalize_enum(key, value)
        params[key] = value
    return params


def evaluation_metrics(evaluation):
    """Extract the results of a :class:`PyEvaluation` as a flat dict.

    ``evaluation`` may be a ``PyEvaluation`` (as returned by
    :meth:`PySimulation.evaluate`) or a dict of metrics, which may contain a
    subset of the names.

    Returns:
        dict: Metric name -> value for all :data:`EVALUATION_METRICS`;
        metrics missing from a dict input are ``None``.
    """
    return {
        name: (
            evaluation.get(name) if isinstance(evaluation, dict) else evaluation[name]
        )
        for name in EVALUATION_METRICS
    }


def export_calibration_parameters(
    settings, path, run_name=None, append=True, evaluation=None
):
    """Export the parameters and results of a calibration run to a parquet file.

    Each settings dictionary (the same schema as :meth:`PySimulation.create`)
    becomes one row. Parameters that are not set explicitly are recorded
    with their engine defaults, so the file fully describes what was
    simulated. When a :class:`PyEvaluation` is given, its metrics (IoU,
    chamfer distance, runout, peak velocity, ...) are stored in the same
    row, pairing a run outcome with its parameters. By default new rows are
    appended to an existing file, letting a calibration loop grow the table
    run by run.

    Args:
        settings: Settings dict, or a list of dicts for a parameter sweep.
        path: Destination ``.parquet`` file path.
        run_name: Name (or list of names, one per settings dict) stored in
            the ``run_name`` column. Defaults to ``run_1``, ``run_2``, ...
            continuing the numbering of an existing file.
        append: When True (default) and ``path`` exists, new rows are
            appended; otherwise the file is overwritten.
        evaluation: :class:`PyEvaluation` as returned by
            :meth:`PySimulation.evaluate` (or a flat dict of metrics), or a
            list of these matching ``settings``. Without an evaluation the
            metric columns are written as null.

    Returns:
        pandas.DataFrame: The full parameter table written to ``path``.
    """
    try:
        import pandas as pd
        import pyarrow  # noqa: F401  (parquet engine)
    except ImportError:
        raise ImportError(
            "The 'pandas' and 'pyarrow' packages are required to export "
            "calibration parameters. Install them using: pip install pandas pyarrow"
        )

    configs = [settings] if isinstance(settings, dict) else list(settings)
    if run_name is None:
        start = (
            len(pd.read_parquet(path, columns=["run_name"]))
            if append and os.path.exists(path)
            else 0
        )
        run_names = [f"run_{start + i + 1}" for i in range(len(configs))]
    elif isinstance(run_name, str):
        run_names = [run_name]
    else:
        run_names = list(run_name)
    if len(run_names) != len(configs):
        raise ValueError(
            f"Got {len(run_names)} run names for {len(configs)} settings dicts"
        )

    if evaluation is None:
        evaluations = [None] * len(configs)
    elif isinstance(evaluation, (list, tuple)):
        evaluations = list(evaluation)
    else:
        evaluations = [evaluation]
    if len(evaluations) != len(configs):
        raise ValueError(
            f"Got {len(evaluations)} evaluations for {len(configs)} settings dicts"
        )

    rows = []
    for config, result in zip(configs, evaluations):
        row = calibration_parameters(config)
        if result is not None:
            row.update(evaluation_metrics(result))
        rows.append(row)

    columns = list(CALIBRATION_PARAMETER_DEFAULTS) + list(EVALUATION_METRICS)
    frame = pd.DataFrame(rows, columns=columns)
    frame.insert(0, "run_name", run_names)
    frame.insert(1, "timestamp", datetime.now(timezone.utc).isoformat())
    frame.insert(2, "avalanchers_version", __version__)

    if append and os.path.exists(path):
        frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
    frame.to_parquet(path, index=False)
    return frame


def main_deposit(sim, min_thickness=0.25, density=200.0):
    """Center of mass and cells of the main deposit in the current state.

    The main deposit is the connected area (8 neighbors) with the most mass
    among the cells whose flow thickness, normal to the bed, reaches
    ``min_thickness``. Unlike ``center_of_mass_x`` / ``_y`` it leaves out
    detached patches and thin layers that stayed behind on the slope.

    Args:
        sim (PySimulation): Simulation, usually finished.
        min_thickness (float): Smallest flow thickness of the deposit in m.
        density (float): Flow density of the run in kg/m^3 (the ``density``
            setting), converts the grid mass to a thickness.

    Returns:
        dict: ``x``, ``y`` (m, coordinates of the DEM, as ``dem_bounds``) and
        ``z`` (m, mean bed elevation) of the center of mass, ``mass`` (kg),
        ``mass_fraction`` of the total mass, and ``mask``, a (height, width)
        bool array of its cells.

    Raises:
        ValueError: If no cell reaches ``min_thickness``.
    """
    dem = np.asarray(sim.dem, dtype=float)
    mass = np.asarray(sim.grid_mass, dtype=float).reshape(dem.shape)
    cell_size = float(sim.cell_size)
    xmin, _, ymin, _ = (float(v) for v in sim.dem_bounds)
    # the solver's thickness: normal to the bed, hence the cosine of the slope
    dz_dy, dz_dx = np.gradient(dem, cell_size)
    normal_z = 1.0 / np.sqrt(1.0 + dz_dx**2 + dz_dy**2)
    thickness = mass / (density * cell_size**2) * normal_z

    mask = _heaviest_connected_area(thickness >= min_thickness, mass)
    if not mask.any():
        raise ValueError(f"No cell has a flow thickness of {min_thickness} m or more")
    rows, cols = np.nonzero(mask)
    weights = mass[mask]
    total = weights.sum()
    return {
        "x": xmin + float((cols + 0.5) @ weights / total) * cell_size,
        "y": ymin + float((rows + 0.5) @ weights / total) * cell_size,
        "z": float(dem[mask] @ weights / total),
        "mass": float(total),
        "mass_fraction": float(total / mass.sum()),
        "mask": mask,
    }


def _heaviest_connected_area(candidates, weights):
    """Mask of the 8-connected area of ``candidates`` with the largest sum of
    ``weights`` (empty if there are no candidates)."""
    ny, nx = candidates.shape
    left = candidates.copy()
    best_cells, best_weight = [], -np.inf
    for start in zip(*np.nonzero(candidates)):
        if not left[start]:
            continue
        left[start] = False
        cells = [start]
        for row, col in cells:  # grows while it is read
            for r in range(max(row - 1, 0), min(row + 2, ny)):
                for c in range(max(col - 1, 0), min(col + 2, nx)):
                    if left[r, c]:
                        left[r, c] = False
                        cells.append((r, c))
        weight = weights[tuple(np.transpose(cells))].sum()
        if weight > best_weight:
            best_cells, best_weight = cells, weight
    mask = np.zeros_like(candidates)
    if best_cells:
        mask[tuple(np.transpose(best_cells))] = True
    return mask


def create_mesh(sim):
    dem = sim.dem
    dem_mask = dem < sim.elevation_threshold
    dem[dem_mask] = np.nan
    ny, nx = dem.shape
    x = np.arange(nx).astype(np.float32) * sim.cell_size
    y = np.arange(ny).astype(np.float32) * sim.cell_size
    x, y = np.meshgrid(x, y)
    return x, y, dem, dem_mask


def blur_nan_grid(data, passes=1):
    blurred = data.copy()
    for _ in range(max(0, int(passes))):
        valid = np.isfinite(blurred)
        values = np.where(valid, blurred, 0.0)
        weights = valid.astype(np.float32)

        values_sum = np.zeros_like(blurred, dtype=np.float32)
        weights_sum = np.zeros_like(blurred, dtype=np.float32)

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                values_sum += np.roll(np.roll(values, dy, axis=0), dx, axis=1)
                weights_sum += np.roll(np.roll(weights, dy, axis=0), dx, axis=1)

        with np.errstate(invalid="ignore", divide="ignore"):
            blurred = np.where(weights_sum > 0, values_sum / weights_sum, np.nan)
    return blurred


def plot3d(
    sim,
    parameter,
    particles=False,
    threshold_value=1e-3,
    blur_passes=0,
):
    try:
        import pyvista as pv
    except ImportError:
        raise ImportError(
            "The 'pyvista' package is required for 3d visualization. "
            "Install it using: pip install 'avalanchers[viz]'"
        )
    data = getattr(sim, parameter).astype(np.float32)
    x, y, dem, dem_mask = create_mesh(sim)

    data[dem_mask] = np.nan
    data[data < threshold_value] = np.nan

    if blur_passes > 0:
        data = blur_nan_grid(data, passes=blur_passes)

    # 2. Create the StructuredGrid
    # We pass x, y, and the elevation (dem) directly as coordinates
    grid = pv.StructuredGrid(x, y, dem)
    # 3. Add the aspect data as point scalars
    # Use .flatten() to match the point count of the mesh
    grid.point_data["Elevation"] = dem.flatten(order="F")
    grid.point_data[parameter] = data.flatten(order="F")

    clipped = grid.clip_scalar(value=threshold_value, scalars="Elevation", invert=False)

    # Vertical exaggeration
    final_mesh = clipped.scale([1, 1, 1.3], inplace=False)

    # 4. Visualization
    plotter = pv.Plotter()
    plotter.add_mesh(
        final_mesh,
        scalars=parameter,
        cmap="rainbow",
        # clim=[0, 1],
        scalar_bar_args={"title": parameter.replace("_", " ").title()},
        edge_color="black",
        show_edges=False,
    )
    if particles:
        # add particles

        positions = sim.particles_position.copy()
        positions[:, 2] *= 1.3
        poly = pv.PolyData(positions)
        plotter.add_mesh(
            poly,
            color="red",
            point_size=3,
            render_points_as_spheres=True,
            # style='points_gaussian',
        )
    plotter.enable_eye_dome_lighting()
    plotter.show(jupyter_backend="trame") if is_jupyter() else plotter.show()
    return plotter


def plot_dem(sim, ax, dark=True):
    import_plt()
    xx, yy, dem, dem_mask = create_mesh(sim)
    ls = LightSource(azdeg=315, altdeg=45)

    ax.imshow(
        ls.hillshade(dem),
        cmap="gray",
        alpha=0.5,
        vmin=0,
        vmax=1,
        extent=[xx.min(), xx.max(), yy.max(), yy.min()],
        origin="upper",
    )
    _dem_contours(ax, xx, yy, dem)
    ax.invert_yaxis()
    return xx, yy, dem, dem_mask


def _dem_contours(ax, xx, yy, dem, label_size=14):
    """Minor (100 m) and labelled major (500 m) elevation contours."""
    ax.contour(
        xx,
        yy,
        dem,
        levels=np.arange(0, 5000, 100),
        colors="grey",
        linewidths=0.8,
        alpha=0.65,
    )
    cs = ax.contour(
        xx,
        yy,
        dem,
        levels=np.arange(0, 5000, 500),
        colors="black",
        linewidths=0.8,
        alpha=0.65,
    )
    if label_size:
        ax.clabel(cs, inline=True, fontsize=label_size, fmt="%d m", use_clabeltext=True)


def plot_dem_geo(ax, x, y, dem, label_size=14):
    """Hillshade and contours of a DEM on georeferenced cell centres ``x``,
    ``y`` (1d, either order), north up. The stored counterpart of
    ``plot_dem``, e.g. for ``AvalancherSite.dem``."""
    import_plt()
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dem = np.asarray(dem, dtype=np.float32)
    dx = abs(x[1] - x[0]) if len(x) > 1 else 1.0
    dy = abs(y[1] - y[0]) if len(y) > 1 else 1.0
    # LightSource expects row 0 at the top (north)
    north_up = dem[::-1] if y[0] < y[-1] else dem
    filled = np.where(np.isfinite(north_up), north_up, np.nanmin(north_up))
    shade = LightSource(azdeg=315, altdeg=45).hillshade(filled, dx=dx, dy=dy)
    ax.imshow(
        shade,
        cmap="gray",
        alpha=0.5,
        vmin=0,
        vmax=1,
        extent=[x.min() - dx / 2, x.max() + dx / 2, y.min() - dy / 2, y.max() + dy / 2],
        origin="upper",
    )
    xx, yy = np.meshgrid(x, y)
    _dem_contours(ax, xx, yy, dem, label_size=label_size)
    ax.set_aspect("equal")
    return xx, yy


def import_plt():
    global plt, make_axes_locatable, ListedColormap, mpltPath, LightSource
    try:
        import matplotlib.path as _mpltPath
        import matplotlib.pyplot as _plt
        from mpl_toolkits.axes_grid1 import make_axes_locatable as _make_axes_locatable

        # from matplotlib.colors
        plt = _plt
        make_axes_locatable = _make_axes_locatable
        ListedColormap = importlib.import_module("matplotlib.colors").ListedColormap
        LightSource = importlib.import_module("matplotlib.colors").LightSource
        mpltPath = _mpltPath
    except ImportError:
        raise ImportError(
            "The 'matplotlib' package is required for 2d plots. "
            "Install it using: pip install 'avalanchers[viz]'"
        )


def plot2d(
    sim,
    parameter,
    title="Avalanche Simulation",
    threshold_value=1e-3,
    particles=False,
    roi=False,
):
    import_plt()
    fig, ax = plt.subplots(figsize=(10, 8))
    ax, surf, x, y = ax2d(ax, sim, parameter, title, threshold_value)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = fig.colorbar(surf, ax=ax, cax=cax)
    cbar.set_label(parameter.replace("_", " ").title())
    if particles:
        positions = sim.particles_position.copy()
        velocities = sim.particles_velocity.copy()
        speed = np.linalg.norm(velocities, axis=1)
        mask = speed > 0
        ax.scatter(
            positions[mask, 0],
            positions[mask, 1],
            c=speed[mask],
            s=2,
            alpha=0.7,
            cmap="Blues",
        )
    if roi:
        ax.contour(x, y, sim.roi, levels=[0.99], colors="red")
        ax.legend(
            handles=[
                plt.Line2D([0], [0], color="cyan", lw=2, label="Release Areas"),
                plt.Line2D([0], [0], color="red", lw=2, label="Mapped Outline"),
            ]
        )
    if not is_jupyter():
        plt.show()
    return fig, ax, x, y


def ax2d(ax, sim, parameter, title="Avalanche Simulation", threshold_value=1e-3):
    import_plt()
    data = getattr(sim, parameter).astype(np.float32)
    ax.set_aspect("equal")
    x, y, _, dem_mask = plot_dem(sim, ax, dark=False)
    data[dem_mask] = np.nan
    data[data < threshold_value] = np.nan
    surf = ax.contourf(x, y, data, cmap="magma")
    ax.contour(
        x,
        y,
        sim.release_areas.astype(np.float32),
        colors="cyan",
        linewidths=1,
        alpha=0.3,
    )
    ax.legend(
        handles=[
            plt.Line2D([0], [0], color="cyan", lw=1, alpha=0.8, label="Release Areas")
        ],
    )
    ax.set(title=title)
    return ax, surf, x, y


def plot_overview(sim, threshold_value=1e-3):
    # Setup parameters, titles, and distinct colormaps
    params = ["peak_velocity", "peak_flow_thickness"]
    colormaps = ["magma", "viridis"]

    import_plt()

    # Create a figure with 3 subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    for i, (param, cmap) in enumerate(zip(params, colormaps)):
        ax = axes[i]
        ax.set_aspect("equal")

        # 1. Plot DEM in the background
        x, y, _dem, dem_mask = plot_dem(sim, ax, dark=False)

        # 2. Prepare Data
        data = getattr(sim, param).astype(np.float32)
        data[dem_mask] = np.nan

        # Apply thresholds
        data[data < threshold_value] = np.nan

        if param == "cell_count":
            data = np.log10(data)

        # 3. Plot Simulation Results
        surf = ax.contourf(x, y, data, cmap=cmap)

        # 4. Plot Release Areas (Cyan Outline)
        ax.contour(
            x,
            y,
            sim.release_areas.astype(np.float32),
            colors="cyan",
            linewidths=1,
            alpha=0.3,
        )

        # 5. Configure Colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        cbar = fig.colorbar(surf, cax=cax)
        cbar.set_label(param.replace("_", " ").title())

        ax.set_title(param.replace("_", " ").title(), fontsize=14, fontweight="bold")
        ax.set_xlabel("X-Coordinate")
        if i == 0:
            ax.set_ylabel("Y-Coordinate")

    plt.tight_layout()
    plt.show()
    return fig, axes


def _scenario_run(scenario, run=None, label=None):
    """Run index of ``scenario``: ``run`` if given, else the last run with
    ``label``, else the last run."""
    if run is not None:
        return int(run)
    if label is not None:
        runs = scenario.runs_labeled(label)
        if not runs:
            raise ValueError(f"no run labelled {label!r} in {scenario.name}")
        return runs[-1]
    return scenario.number_of_runs - 1


def plot_scenario(
    scenario,
    parameter="peak_flow_thickness",
    run=None,
    label=None,
    ax=None,
    threshold_value=None,
    cmap="viridis",
    levels=None,
    outline=True,
    release_area=True,
    colorbar=True,
    title=None,
    contour_label_size=14,
    dataset=None,
    dem=None,
):
    """Plots ``parameter`` of one stored run over the hillshaded DEM, north up
    in the store's coordinates. The stored counterpart of ``plot2d``.

    Args:
        scenario: an ``AvalanchersScenario``, e.g.
            ``AvalanchersOutput(path).get_site("polygon-528").get_scenario(name)``.
        parameter: a data variable of the scenario with ``(run, y, x)`` or
            ``(y, x)`` dimensions, e.g. ``peak_flow_thickness``,
            ``peak_flow_velocity``, ``release_area``.
        run, label: the run to plot (see ``_scenario_run``); default the last.
        threshold_value: cells below it are transparent. Default: the run's
            ``peak_flow_thickness_threshold`` for ``peak_flow_thickness``,
            else 1e-3.
        levels: contourf levels; pass the same levels to several panels for
            a shared colour scale.
        outline: draws the mapped outline (red), release_area the release
            area (cyan).
        dataset, dem: the already opened ``scenario.dataset`` and site DEM
            (``(y, x)`` array), to avoid reopening the store per panel.

    Returns:
        (ax, mappable): the axes and the filled contour set (None if no cell
        exceeds the threshold).
    """
    import_plt()
    from .output import AvalancherSite

    ds = scenario.dataset if dataset is None else dataset
    run = _scenario_run(scenario, run, label)
    if dem is None:
        dem = AvalancherSite(scenario.path, scenario.site).dem.values
    if ax is None:
        _fig, ax = plt.subplots(figsize=(10, 8))

    variable = ds[parameter]
    if "run" in variable.dims:
        variable = variable.isel(run=run)
    data = np.asarray(variable.values, dtype=np.float32)
    if threshold_value is None:
        threshold_value = (
            float(ds["peak_flow_thickness_threshold"].isel(run=run))
            if parameter == "peak_flow_thickness"
            and "peak_flow_thickness_threshold" in ds
            else 1e-3
        )
    data[~np.isfinite(np.asarray(dem, dtype=np.float32))] = np.nan
    data[data < threshold_value] = np.nan

    x, y = ds["x"].values, ds["y"].values
    xx, yy = plot_dem_geo(ax, x, y, dem, label_size=contour_label_size)
    surf = None
    if np.isfinite(data).any():
        surf = ax.contourf(
            xx,
            yy,
            data,
            cmap=cmap,
            levels=levels,
            extend="max" if levels is not None else "neither",
        )

    handles = []
    if release_area and "release_area" in ds:
        mask = (np.nan_to_num(ds["release_area"].values) > 0).astype(np.float32)
        if mask.any():
            ax.contour(xx, yy, mask, levels=[0.5], colors="cyan", linewidths=1)
            handles.append(
                plt.Line2D([0], [0], color="cyan", lw=1, label="Release area")
            )
    if outline and "outline" in ds:
        mask = (ds["outline"].values > 0).astype(np.float32)
        if mask.any():
            ax.contour(xx, yy, mask, levels=[0.5], colors="red", linewidths=1.2)
            handles.append(
                plt.Line2D([0], [0], color="red", lw=1.2, label="Mapped outline")
            )
    if handles:
        ax.legend(handles=handles, loc="lower right", fontsize="small")

    if colorbar and surf is not None:
        units = variable.attrs.get("units")
        name = variable.attrs.get("long_name", parameter.replace("_", " ").title())
        cbar = ax.figure.colorbar(surf, ax=ax, shrink=0.8)
        cbar.set_label(f"{name} [{units}]" if units else name)
    ax.set(
        title=title
        if title is not None
        else f"{scenario.site.split('_')[0]}, run {run}",
        xlim=(x.min(), x.max()),
        ylim=(y.min(), y.max()),
    )
    ax.ticklabel_format(useOffset=False, style="plain")
    return ax, surf


def _ensemble_runs(scenario, runs=None, label=None):
    """Run indices of an ensemble: ``runs`` if given, else those with
    ``label``, else all runs of ``scenario``."""
    if runs is not None:
        return [int(run) for run in runs]
    if label is not None:
        labeled = scenario.runs_labeled(label)
        if not labeled:
            raise ValueError(f"no run labelled {label!r} in {scenario.name}")
        return labeled
    return list(range(scenario.number_of_runs))


def ensemble_exceedance(
    scenario,
    thickness_threshold=0.1,
    velocity_threshold=1.0,
    runs=None,
    label=None,
    dataset=None,
    block=64,
):
    """Share of the runs of an ensemble that reach each threshold, per cell.

    Args:
        scenario: an ``AvalanchersScenario`` whose runs form the ensemble,
            e.g. one release area run with many friction parameters.
        thickness_threshold: peak flow thickness in m a run must reach in a
            cell to count there (default 0.1 m).
        velocity_threshold: peak flow velocity in m/s a run must reach in a
            cell to count there (default 1 m/s).
        runs, label: the runs of the ensemble: the indices ``runs``, else the
            runs labelled ``label``, else all runs.
        dataset: the already opened ``scenario.dataset``.
        block: runs read from the store at a time, which bounds the memory.

    Returns:
        dict with ``peak_flow_thickness`` and ``peak_flow_velocity``: ``(y, x)``
        float32 arrays of the share of runs in [0, 1]; ``runs``: the number
        of runs; ``x`` and ``y``: the cell centres.
    """
    ds = scenario.dataset if dataset is None else dataset
    runs = _ensemble_runs(scenario, runs, label)
    if not runs:
        raise ValueError(f"{scenario.name} has no runs")
    thresholds = {
        "peak_flow_thickness": thickness_threshold,
        "peak_flow_velocity": velocity_threshold,
    }
    counts = {}
    for name, threshold in thresholds.items():
        variable = ds[name]
        count = np.zeros(variable.shape[-2:], dtype=np.uint32)
        for start in range(0, len(runs), block):
            values = np.asarray(
                variable.isel(run=runs[start : start + block]).values,
                dtype=np.float32,
            )
            # NaN (no data) compares False, so it never counts
            count += (values >= threshold).sum(axis=0, dtype=np.uint32)
        counts[name] = count
    result = {
        name: count.astype(np.float32) / len(runs) for name, count in counts.items()
    }
    result.update(runs=len(runs), x=ds["x"].values, y=ds["y"].values)
    return result


def plot_ensemble(
    scenario,
    thickness_threshold=0.1,
    velocity_threshold=1.0,
    runs=None,
    label=None,
    axes=None,
    cmap="inferno_r",
    outline=True,
    release_area=True,
    contour_label_size=10,
    title=None,
):
    """Heatmaps of an ensemble over the hillshaded DEM: per cell, the share of
    runs whose peak flow thickness reaches ``thickness_threshold`` (left) and
    whose peak flow velocity reaches ``velocity_threshold`` (right). Cells no
    run reaches are left transparent.

    Args:
        scenario: an ``AvalanchersScenario`` whose runs form the ensemble.
        thickness_threshold: in m, default 0.1.
        velocity_threshold: in m/s, default 1.
        runs, label: the runs of the ensemble, see ``ensemble_exceedance``.
        axes: two matplotlib axes to draw on; default a new figure.
        outline, release_area: draw the mapped outline (red) and the release
            area (cyan) when the scenario has them.

    Returns:
        (fig, axes, exceedance): the figure, its two axes and the result of
        ``ensemble_exceedance``.
    """
    from .output import AvalancherSite

    ds = scenario.dataset
    exceedance = ensemble_exceedance(
        scenario,
        thickness_threshold,
        velocity_threshold,
        runs=runs,
        label=label,
        dataset=ds,
    )
    dem = AvalancherSite(scenario.path, scenario.site).dem.values
    release_mask = None
    if release_area and "release_area" in ds:
        release_mask = np.nan_to_num(ds["release_area"].values) > 0
    outline_mask = None
    if outline and "outline" in ds:
        outline_mask = ds["outline"].values > 0
    fig, axes = plot_exceedance(
        exceedance["x"],
        exceedance["y"],
        dem,
        exceedance,
        thickness_threshold,
        velocity_threshold,
        axes=axes,
        cmap=cmap,
        release_area=release_mask,
        outline=outline_mask,
        contour_label_size=contour_label_size,
        title=title
        if title is not None
        else f"{scenario.site.split('_')[0]}: ensemble of {exceedance['runs']} runs",
    )
    return fig, axes, exceedance


def plot_exceedance(
    x,
    y,
    dem,
    shares,
    thickness_threshold=0.1,
    velocity_threshold=1.0,
    axes=None,
    cmap="inferno_r",
    release_area=None,
    outline=None,
    contour_label_size=10,
    title=None,
):
    """Draws the shares of ``ensemble_exceedance`` (or any ``(y, x)`` arrays of
    shares in [0, 1] under the keys ``peak_flow_thickness`` and
    ``peak_flow_velocity``) as two heatmaps over the hillshaded ``dem``.

    Args:
        x, y: cell centres (1d, either order); row ``i`` of ``dem`` and of
            the shares lies at ``y[i]``.
        thickness_threshold, velocity_threshold: only for the panel titles.
        release_area, outline: optional ``(y, x)`` boolean masks, drawn in
            cyan and red.

    Returns:
        (fig, axes)
    """
    import_plt()
    dem = np.asarray(dem, dtype=np.float32)
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)
    else:
        fig = axes[0].figure
    panels = [
        ("peak_flow_thickness", f"Peak flow thickness ≥ {thickness_threshold:g} m"),
        ("peak_flow_velocity", f"Peak flow velocity ≥ {velocity_threshold:g} m/s"),
    ]
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    for ax, (name, panel_title) in zip(axes, panels):
        xx, yy = plot_dem_geo(ax, x, y, dem, label_size=contour_label_size)
        share = np.asarray(shares[name], dtype=np.float32) * 100.0
        share = np.where(np.isfinite(dem) & (share > 0.0), share, np.nan)
        mesh = ax.pcolormesh(
            xx,
            yy,
            share,
            cmap=cmap,
            vmin=0.0,
            vmax=100.0,
            shading="nearest",
            alpha=0.85,
        )
        handles = []
        for mask, color, width, text in (
            (release_area, "cyan", 1.0, "Release area"),
            (outline, "red", 1.2, "Mapped outline"),
        ):
            if mask is not None and np.any(mask):
                ax.contour(
                    xx,
                    yy,
                    np.asarray(mask, dtype=np.float32),
                    levels=[0.5],
                    colors=color,
                    linewidths=width,
                )
                handles.append(plt.Line2D([0], [0], color=color, lw=width, label=text))
        if handles:
            ax.legend(handles=handles, loc="lower right", fontsize="small")
        cbar = fig.colorbar(mesh, ax=ax, shrink=0.8)
        cbar.set_label("Runs reaching the threshold [%]")
        ax.set(title=panel_title, xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
        ax.ticklabel_format(useOffset=False, style="plain")
    if title is not None:
        fig.suptitle(title)
    return fig, axes


def calculate_dice(model_a, model_b):
    """
    Calculates the Sørensen-Dice coefficient for two binary numpy arrays.

    Args:
        model_a (np.ndarray): Binary mask of the Reference Model.
        model_b (np.ndarray): Binary mask of the Proposed Model.

    Returns:
        float: Dice coefficient (0.0 to 1.0)
    """
    # Ensure the arrays are boolean for logical operations
    mask_a = model_a > 0
    mask_b = model_b > 0

    intersection = np.logical_and(mask_a, mask_b).sum()
    total_area = mask_a.sum() + mask_b.sum()

    if total_area == 0:
        return 1.0  # Both models agree on "no runout"

    return (2.0 * intersection) / total_area


def plot_comparison_binary(
    sim,
    parameter,
    reference_array,
    threshold_value=1,
    title="Avalanche Simulation Comparison",
):
    import_plt()
    data = getattr(sim, parameter).astype(np.float32)
    fig, ax = plt.subplots(figsize=(10, 8))
    x, y, _dem, dem_mask = plot_dem(sim, ax, dark=False)
    data[dem_mask] = np.nan
    data[data < threshold_value] = np.nan
    only_reference = ~(data > 0) & (reference_array > 0)
    only_sim = (data > 0) & ~(reference_array > 0)
    both = (data > 0) & (reference_array > 0)
    comparison = np.zeros_like(data, dtype=int)
    comparison[only_reference] = 1
    comparison[both] = 2
    comparison[only_sim] = 3
    cmap = ListedColormap(["red", "magenta", "blue"])
    cont = ax.contourf(
        x,
        y,
        comparison,
        cmap=cmap,
        levels=[0.5, 1.5, 2.5, 3.5],
        alpha=0.7,
        antialiased=False,
    )
    cbar = fig.colorbar(cont, ax=ax, ticks=[0, 1, 2, 3], shrink=0.8, aspect=10)
    cbar.ax.set_yticklabels(["No avalanche", "reference only", "both", "sim only"])
    dice = calculate_dice(reference_array, data)
    ax.set_title(title + f"\nDice coefficient: {dice:.4f}")
    print(f"Dice coefficient: {dice:.4f}")
    return fig, ax


def plot_comparison(
    sim, parameter, reference_array, title="Avalanche Simulation Comparison"
):
    import_plt()
    data = getattr(sim, parameter).astype(np.float32)
    fig, ax = plt.subplots(figsize=(10, 8))
    x, y, _dem, dem_mask = plot_dem(sim, ax, dark=False)
    data[dem_mask] = np.nan
    diff = reference_array - data
    diff[diff == 0] = np.nan
    # diff[(data == 0) | (reference_array == 0)] = np.nan
    max_abs = np.nanmax(np.abs(diff))
    if not np.isfinite(max_abs) or max_abs == 0:
        max_abs = 1.0
    levels = np.linspace(-max_abs, max_abs, 21)
    cont = ax.contourf(x, y, diff, cmap="bwr", levels=levels)
    cbar = fig.colorbar(cont, ax=ax, shrink=0.8, aspect=10)
    cbar.ax.set_yticklabels(["No avalanche", "reference only", "both", "sim only"])
    dice = calculate_dice(reference_array, data)
    ax.set_title(title + f"\nDice coefficient: {dice:.4f}")
    print(f"Dice coefficient: {dice:.4f}")
    return fig, ax


def is_jupyter():
    try:
        from IPython import get_ipython

        # ZMQInteractiveShell is the standard Jupyter kernel
        return get_ipython().__class__.__name__ == "ZMQInteractiveShell"
    except (ImportError, NameError):
        return False


async def setup_jupyter_3d():
    if importlib.util.find_spec("pyvista") is None:
        raise ImportError(
            "The 'pyvista' package is required for this feature. "
            "Install it using: pip install 'avalanchers[viz]'"
        )
    if is_jupyter():
        try:
            from pyvista.trame.jupyter import launch_server

            print("Jupyter detected: Launching PyVista Trame server...")
            await launch_server().ready
        except ImportError:
            print(
                "Warning: pyvista or trame not installed. Visualization may be limited."
            )
        except Exception as e:  # noqa: BLE001
            print(f"Failed to start Trame server: {e}")
    else:
        print("Standard environment detected: Skipping Jupyter server launch.")
