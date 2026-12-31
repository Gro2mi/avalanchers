"""Run-to-run determinism of the solver, from Python.

The Python counterpart of ``crates/simulation/tests/determinism.rs``, for
machines that install a wheel instead of building the crates (e.g. a GPU
cluster). Each case runs one scenario several times on the same GPU and
compares the state bit for bit after the particles are seeded, after each of
the first steps and then every few steps, and finally the peak fields. The
report (``pytest -s``) names the first step at which a run leaves the first
one and how the difference grows:

- ``new``: a new simulation (and GPU device) seeds and runs,
- ``restored``: the first simulation restores the particles it stored before
  its run, so only the stepping can differ.

On the integer-atomic grid the grid sums are sums of integers, so runs must
match exactly; the particle buffers may come out in another order, as the
seeding hands out the indices in thread order. With float atomics
(``SHADER_FLOAT32_ATOMIC``) the sums round in thread order and runs part by
rounding: the float test reports how far, and is skipped on GPUs without
float atomics.

Environment:

- ``AVALANCHERS_TEST_GPU``: adapter name (see
  ``avalanchers.list_available_gpus()``); unset uses the default adapter,
- ``AVALANCHERS_TEST_RUNS``: runs per case (at least 2, default 3),
- ``AVALANCHERS_TEST_PARTICLES_PER_CELL``: particles per release cell
  (default 32, about 15000 particles),
- ``AVALANCHERS_TEST_CHECK_INTERVAL``: steps between checkpoints (default 25).

::

    AVALANCHERS_TEST_GPU="A100" pytest -s python_module/tests/test_determinism.py
"""

import os
import time

import avalanchers
import numpy as np
import pytest

pytestmark = pytest.mark.slow

MODELS = [
    "dampm-global-cartesian",
    "dampm-curvilinear",
    "dampm-terrain-following",
    "mpmdac",
    "sliding-block",
]
# the models that sort the particles for the shared-tile P2G
SORTED_P2G_MODELS = MODELS[:3]
WIDTH, HEIGHT, CELL_SIZE = 200, 120, 5.0
FIRST_STEPS = 3
# peak fields of float-atomic runs may differ by this fraction of the field
# maximum (a first guess, to be set from the reports of float-atomic GPUs)
FLOAT_TOLERANCE = 1e-2


def _env_int(name, default, minimum):
    value = os.environ.get(name, "").strip()
    return max(int(value) if value else default, minimum)


GPU = os.environ.get("AVALANCHERS_TEST_GPU", "").strip() or None
RUNS = _env_int("AVALANCHERS_TEST_RUNS", 3, 2)
PARTICLES_PER_CELL = _env_int("AVALANCHERS_TEST_PARTICLES_PER_CELL", 32, 1)
CHECK_INTERVAL = _env_int("AVALANCHERS_TEST_CHECK_INTERVAL", 25, 1)


def terrain():
    """A slope steepening to ~35 degrees at the top that runs out into a flat
    plain, with a lateral gully so the flow converges and spreads."""
    slope_length = 150.0 * CELL_SIZE
    height = 0.7 * slope_length / 2.0
    y, x = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32) * np.float32(CELL_SIZE)
    profile = np.maximum(1.0 - x / slope_length, 0.0)
    gully = 1.0 - np.cos(2.0 * np.pi * y / (HEIGHT * CELL_SIZE))
    return np.ascontiguousarray((height * profile**2 + 15.0 * gully).astype(np.float32))


def release():
    """A 1.5 m slab of 20 x 24 cells near the top, off the gully axis."""
    release = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    release[HEIGHT // 2 - 8 : HEIGHT // 2 + 16, 10:30] = 1.5
    return release


def new_simulation(model, integer_atomics, particle_sort=True, max_steps=5000):
    sim = avalanchers.PySimulation.new(GPU)
    settings = {
        "sim_model": model,
        "particle_placement": "uniform-relaxed",
        "integer_atomics": integer_atomics,
        "released_particles_per_cell": PARTICLES_PER_CELL,
        "max_steps": max_steps,
        # older wheels (0.3.5) ignore max_time: their runs end at max_steps
        # or when the flow stops
        "max_time": 60.0,
        "enable_entrainment": False,
        "enable_forest": False,
    }
    if not particle_sort:
        settings["particle_sort_interval"] = 0
    sim.create(settings)
    sim.set_dem(terrain(), CELL_SIZE)
    sim.set_release_areas(release())
    return sim


def _optional(read):
    try:
        return np.array(read(), copy=True)
    except RuntimeError:
        # the sliding block model has no grid
        return np.zeros(0, dtype=np.float32)


def checkpoint(sim, info):
    return {
        "step": info.timestep,
        "info": {
            name: getattr(info, name)
            for name in (
                "timestep",
                "dt",
                "elapsed_time",
                "max_velocity",
                "max_flow_thickness",
                "flags",
                "number_particles",
            )
        },
        "position": np.array(sim.particles_position_xy, copy=True),
        "velocity": _optional(lambda: sim.particles_velocity_xy),
        "mass": _optional(lambda: sim.particles_mass),
        "grid_mass": _optional(lambda: sim.grid_mass),
        "grid_momentum": _optional(lambda: sim.grid_momentum),
    }


def run_with_checkpoints(sim, kind):
    """Runs `sim` to the end with a checkpoint after the preparation, after
    each of the first steps and every CHECK_INTERVAL steps."""
    checkpoints = [checkpoint(sim, sim.run_n_steps(0))]
    while sim.state != "Finished":
        steps = 1 if len(checkpoints) <= FIRST_STEPS else CHECK_INTERVAL
        checkpoints.append(checkpoint(sim, sim.run_n_steps(steps)))
    return {
        "kind": kind,
        "checkpoints": checkpoints,
        "peak_thickness": np.array(sim.peak_flow_thickness, copy=True),
        "peak_velocity": np.array(sim.peak_velocity, copy=True),
    }


def run_case(model, integer_atomics, **options):
    first = new_simulation(model, integer_atomics, **options)
    first.store_initial_state()
    runs = [run_with_checkpoints(first, "new")]
    for index in range(1, RUNS):
        if index == 1:
            first.restore_initial_state()
            runs.append(run_with_checkpoints(first, "restored"))
        else:
            sim = new_simulation(model, integer_atomics, **options)
            runs.append(run_with_checkpoints(sim, "new"))
    return runs


def bits(array):
    return np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)


def field_difference(left, right):
    """Cells that differ bit for bit, the largest difference and that
    relative to the largest finite value of either field."""
    left, right = np.asarray(left, np.float32), np.asarray(right, np.float32)
    if left.shape != right.shape:
        return {"cells": max(left.size, right.size), "max": np.inf, "relative": np.inf}
    differs = bits(left) != bits(right)
    cells = int(np.count_nonzero(differs))
    if cells == 0:
        return {"cells": 0, "max": 0.0, "relative": 0.0}
    difference = np.abs(left[differs].astype(np.float64) - right[differs])
    largest = float(np.nan_to_num(difference, nan=np.inf).max())
    both = np.concatenate([left.ravel(), right.ravel()])
    finite = both[np.isfinite(both)]
    scale = float(np.abs(finite).max()) if finite.size else 0.0
    return {
        "cells": cells,
        "max": largest,
        "relative": largest / scale if scale > 0 else largest,
    }


def describe_field(difference):
    if difference["cells"] == 0:
        return "same"
    return (
        f"{difference['cells']} cells, max {difference['max']:.3e} "
        f"({difference['relative']:.2e} of max)"
    )


def particle_rows(point):
    """The bits of each particle's position, velocity and mass, one row per
    particle in buffer order."""
    count = len(point["position"])
    columns = [bits(point["position"]).reshape(count, -1)]
    for name in ("velocity", "mass"):
        if len(point[name]) == count:
            columns.append(bits(point[name]).reshape(count, -1))
    return np.concatenate(columns, axis=1)


def sorted_rows(rows):
    return rows[np.lexsort(rows.T[::-1])]


def centroid(point):
    """Mass-weighted mean position, summed in a fixed particle order."""
    rows = sorted_rows(particle_rows(point))
    position = rows[:, :2].view(np.float32).astype(np.float64)
    mass = (
        rows[:, -1].view(np.float32).astype(np.float64)
        if len(point["mass"]) == len(position)
        else np.ones(len(position))
    )
    valid = np.isfinite(position).all(axis=1) & np.isfinite(mass)
    return (position[valid] * mass[valid, None]).sum(axis=0) / mass[valid].sum()


def _same_value(left, right):
    """Equal, or both NaN (the f32 sim info values convert to Python floats
    exactly, so equality is bit equality)."""
    both_nan = (
        isinstance(left, float)
        and isinstance(right, float)
        and np.isnan(left)
        and np.isnan(right)
    )
    return left == right or both_nan


def compare_checkpoints(reference, other):
    left, right = particle_rows(reference), particle_rows(other)
    particle_order = not np.array_equal(left, right)
    particle_set = particle_order and not np.array_equal(
        sorted_rows(left), sorted_rows(right)
    )
    # before the first step the grid still holds what the previous run on
    # the device left
    stepped = reference["step"] > 0
    empty = {"cells": 0, "max": 0.0, "relative": 0.0}
    info = [
        name
        for name, value in reference["info"].items()
        if not _same_value(value, other["info"][name])
    ]
    return {
        "step": reference["step"],
        "info": info,
        "particle_order": particle_order,
        "particle_set": particle_set,
        "centroid": float(np.hypot(*(centroid(reference) - centroid(other)))),
        "grid_mass": field_difference(reference["grid_mass"], other["grid_mass"])
        if stepped
        else empty,
        "grid_momentum": field_difference(
            reference["grid_momentum"], other["grid_momentum"]
        )
        if stepped
        else empty,
    }


def checkpoint_differs(difference):
    return (
        bool(difference["info"])
        or difference["particle_set"]
        or difference["grid_mass"]["cells"] > 0
        or difference["grid_momentum"]["cells"] > 0
    )


def describe_checkpoint(difference):
    what = []
    if difference["particle_set"]:
        what.append(f"particles (centroid {difference['centroid']:.2e} m)")
    elif difference["particle_order"]:
        what.append("particle order")
    for name in ("grid_mass", "grid_momentum"):
        if difference[name]["cells"]:
            what.append(f"{name.replace('_', ' ')} {describe_field(difference[name])}")
    if difference["info"]:
        what.append("sim info " + " ".join(difference["info"]))
    return "; ".join(what)


def compare_runs(reference, run):
    checkpoints = [
        compare_checkpoints(left, right)
        for left, right in zip(reference["checkpoints"], run["checkpoints"])
    ]
    steps = run["checkpoints"][-1]["step"]
    peak_thickness = field_difference(
        reference["peak_thickness"], run["peak_thickness"]
    )
    peak_velocity = field_difference(reference["peak_velocity"], run["peak_velocity"])
    # the cells the flow reached in either run: elsewhere single particles
    # leave a peak velocity, and with float atomics one of them may cross a
    # fringe cell in one run and miss it in the other
    in_flow = (np.asarray(reference["peak_thickness"]) > 0) | (
        np.asarray(run["peak_thickness"]) > 0
    )
    peak_velocity_in_flow = field_difference(
        np.where(in_flow, reference["peak_velocity"], 0.0),
        np.where(in_flow, run["peak_velocity"], 0.0),
    )
    first = next((c for c in checkpoints if checkpoint_differs(c)), None)
    identical = (
        first is None
        and steps == reference["checkpoints"][-1]["step"]
        and peak_thickness["cells"] == 0
        and peak_velocity["cells"] == 0
    )
    return {
        "kind": run["kind"],
        "steps": steps,
        "checkpoints": checkpoints,
        "first": first,
        "reordered": next((c for c in checkpoints if c["particle_order"]), None),
        "peak_thickness": peak_thickness,
        "peak_velocity": peak_velocity,
        "peak_velocity_in_flow": peak_velocity_in_flow,
        "identical": identical,
    }


def report(title, runs, comparisons, seconds):
    reference = runs[0]["checkpoints"]
    last = reference[-1]["info"]
    particles = len(reference[0]["position"])
    header = (
        f"\n== {title}: {len(runs)} runs of {particles} particles, "
        f"{last['timestep']} steps to {last['elapsed_time']:.1f} s "
        f"({seconds:.1f} s wall)"
    )
    lines = [header]
    for comparison in comparisons:
        head = f"  {comparison['kind']:<9} {comparison['steps']:>5} steps: "
        first, reordered = comparison["first"], comparison["reordered"]
        if comparison["identical"]:
            order = (
                f" (particle order differs from step {reordered['step']})"
                if reordered
                else ""
            )
            lines.append(head + "identical" + order)
            continue
        if first is None:
            lines.append(head + "same at every checkpoint, then")
        else:
            lines.append(
                head
                + f"differs from step {first['step']}: {describe_checkpoint(first)}"
            )
        pad = " " * 25
        lines.append(
            pad + f"peak thickness {describe_field(comparison['peak_thickness'])}"
        )
        lines.append(
            pad + f"peak velocity {describe_field(comparison['peak_velocity'])}"
        )
    if any(c["first"] is not None for c in comparisons):
        lines.append("  growth (step: grid mass of max / particle centroid):")
        count = min(len(c["checkpoints"]) for c in comparisons)
        for index in range(count):
            mass = max(
                c["checkpoints"][index]["grid_mass"]["relative"] for c in comparisons
            )
            shift = max(c["checkpoints"][index]["centroid"] for c in comparisons)
            if (mass > 0 or shift > 0) and (index < FIRST_STEPS + 2 or index % 2 == 0):
                step = comparisons[0]["checkpoints"][index]["step"]
                lines.append(f"    {step:>5}: {mass:.2e} / {shift:.2e} m")
    print("\n".join(lines))


def repeated_runs(model, integer_atomics, **options):
    started = time.perf_counter()
    runs = run_case(model, integer_atomics, **options)
    comparisons = [compare_runs(runs[0], run) for run in runs[1:]]
    grid = "integer grid" if integer_atomics else "float atomics"
    report(f"{model}, {grid}", runs, comparisons, time.perf_counter() - started)
    return comparisons


@pytest.fixture(scope="module")
def float_atomics():
    """Whether the GPU accumulates the grid with float atomics: without them
    `integer_atomics: False` falls back to the integer grid, so a short run
    then matches the integer run bit for bit."""
    peaks = []
    # the short probe runs warn that they end while the flow still moves
    avalanchers.set_log_level("error")
    for integer_atomics in (True, False):
        sim = new_simulation("dampm-curvilinear", integer_atomics, max_steps=10)
        sim.run()
        peaks.append(np.array(sim.peak_flow_thickness, copy=True))
    avalanchers.set_log_level("warn")
    info = avalanchers.PySimulation.new(GPU).adapter_info
    supported = not np.array_equal(bits(peaks[0]), bits(peaks[1]))
    print(
        f"\nGPU: {info['name']} ({info['backend']}, driver {info['driver']} "
        f"{info['driver_info']}), float atomics: {supported}, "
        f"avalanchers {avalanchers.build_info()['software_version']}"
    )
    return supported


@pytest.mark.parametrize("model", MODELS)
def test_integer_grid_runs_repeat_exactly(model, float_atomics):
    comparisons = repeated_runs(model, integer_atomics=True)
    differing = [c["kind"] for c in comparisons if not c["identical"]]
    assert not differing, f"{model}: the {', '.join(differing)} runs differ"


# MPMDAC is left out: its float-atomic runs part far beyond the tolerance, and
# the model is known not to work correctly (as in the Rust determinism test)
@pytest.mark.parametrize("model", [m for m in MODELS if m != "mpmdac"])
def test_float_atomic_runs_stay_close(model, float_atomics):
    if not float_atomics:
        pytest.skip("the GPU has no 32-bit float atomics")
    comparisons = repeated_runs(model, integer_atomics=False)
    # the peak velocity counts where the flow went, see compare_runs
    too_far = [
        f"{c['kind']} run: peak thickness {describe_field(c['peak_thickness'])}, "
        f"peak velocity in the flow {describe_field(c['peak_velocity_in_flow'])} "
        f"(everywhere {describe_field(c['peak_velocity'])})"
        for c in comparisons
        if max(c["peak_thickness"]["relative"], c["peak_velocity_in_flow"]["relative"])
        > FLOAT_TOLERANCE
    ]
    assert not too_far, f"{model}: " + "; ".join(too_far)


@pytest.mark.parametrize("model", SORTED_P2G_MODELS)
def test_sorted_p2g_matches_direct_p2g(model, float_atomics):
    """On the integer grid the shared-tile P2G and the direct P2G it falls
    back to must deposit the same integers, so a run with the particle sort
    matches one without it bit for bit (the 3D tile of 0.3.5 and earlier
    rounded differently, which made DAMPM global runs part)."""
    sorted_run = run_with_checkpoints(
        new_simulation(model, True, max_steps=60), "sorted"
    )
    direct_run = run_with_checkpoints(
        new_simulation(model, True, particle_sort=False, max_steps=60), "direct"
    )
    comparison = compare_runs(sorted_run, direct_run)
    first = comparison["first"]
    where = (
        f"step {first['step']}: {describe_checkpoint(first)}"
        if first
        else "the peak fields"
    )
    print(
        f"\n{model}: the direct P2G "
        + ("gives the same run" if comparison["identical"] else f"differs from {where}")
    )
    assert comparison["identical"], f"{model}: the direct P2G differs from {where}"
