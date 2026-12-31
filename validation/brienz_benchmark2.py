"""Benchmark 2 of Kammholz et al. (Sec. 3.3.3, "Computational Performance") with avalanchers.

An ensemble of 1000 Voellmy simulations of the 2023 Brienz/Brinzauls rockslide at 5 m resolution:
40 values of mu in [0.2, 0.7] x 25 values of xi in [200, 5000] m s^-2, both spaced uniformly in
linear space. Uniform vertical release height h0 = 22.59 m in the release polygon, 80 s of physical
time, stopping criteria disabled, 4 particles per cell, no time-step output. The reported time is the
wall-clock time of the whole ensemble including I/O, from the start of the simulations until all
peak fields are on disk (paper: 52 s for DAMPM on 32 CPU threads of an i9-14900K, 58 min for
AvaFrame com1DFA, 7.8 h for RAMMS::AVALANCHE).

Setup, data source and the differences to the paper are described in ``brienz_benchmark_common.py``.

Ensembles (default): a single run of 7700 particles leaves the GPU mostly idle, as every time step
pays a fixed dispatch overhead. ``--ensemble-size`` runs (default 100) are therefore integrated as
the members of one ensemble (``PySimulation.set_ensemble``): they share the DEM, its terrain
analysis and the seeded release, and run in the same GPU dispatches with the member index in the
workgroup z coordinate. Each member has its own grid, particles, mu and xi, time step and stop
criteria, so its results are those of a single run with its parameters, bit for bit on the integer
grid. On NVIDIA GPUs with Vulkan this ends after about 3 s of stepping, so later ensembles can
differ by rounding (docs/model_conventions.md, "Repeatability"). ``--check-sequential N`` therefore
reruns N members one at a time and asserts that their peak fields agree within 1 %. The run info of
a member (time steps, stop flags, center-of-mass travel with ``--center-of-mass``) is written per run to
runs.csv.

The grid passes run only on the 16x16 tiles that hold particles (``enable_active_tiles``;
``--no-active-tiles`` runs them on the whole grid, for comparison).

The peak fields are saved into an avalanchers zarr store (``brienz_benchmark2.zarr``, blosc/zstd
compressed). With ensembles each member is one run of the store; an ensemble is saved at once on
the background writer (``PySimulation.save_ensemble_in_background``) while the next ensemble
simulates. ``--npy`` writes uncompressed (run, y, x) .npy files instead (``peak_flow_thickness.npy``,
``peak_velocity.npy``), which ``--check-sequential`` compares against.

After the timed attempts, ``ensemble.png`` in the output directory shows per cell the share of the
runs whose peak flow thickness reaches ``--thickness-threshold`` (default 0.1 m) and whose peak
velocity reaches ``--velocity-threshold`` (default 1 m/s), read from the outputs of the last attempt
(``--no-plot`` skips it).

``--sequential`` runs one simulation after the other instead, optionally spread over ``--workers``
processes that share the GPU.

Usage:
    python validation/brienz_benchmark2.py                       # 1000 runs, 100 per ensemble
    python validation/brienz_benchmark2.py --ensemble-size 500 --center-of-mass
    python validation/brienz_benchmark2.py --npy                 # .npy files instead of zarr
    python validation/brienz_benchmark2.py --sequential --workers 2
    python validation/brienz_benchmark2.py --n-mu 4 --n-xi 3 --repeat 1 --npy --check-sequential 3
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from brienz_benchmark_common import (
    DEFAULT_DATA_DIR,
    END_TIME,
    REPO_ROOT,
    SIM_MAX_TIME,
    WARNING_FLAGS_MASK,
    WARNING_FLAGS_NOTE,
    adapter_description,
    base_settings,
    collect_pass_times,
    download_data,
    format_duration,
    print_comparison,
    print_pass_times,
    quiet_logs,
    run_to_end_time,
    terrain_file,
)

RESOLUTION = 5  # m
# simulation steps of the profiled ensembles (--profile)
pass_steps = [0]
DEFAULT_ENSEMBLE_SIZE = 100

# Paper, Sec. 3.3.3 / Fig. 10, Benchmark 2 (1000 simulations, 5 m, 32 CPU threads)
PAPER_RUNTIMES_S = {
    "DAMPM (paper)": 52.0,
    "AvaFrame com1DFA (paper)": 58 * 60.0,
    "RAMMS::AVALANCHE (paper)": 7.8 * 3600.0,
}


def parameter_grid(n_mu: int, n_xi: int) -> list[tuple[float, float]]:
    mus = np.linspace(0.2, 0.7, n_mu)
    xis = np.linspace(200.0, 5000.0, n_xi)
    return [(float(mu), float(xi)) for mu in mus for xi in xis]


def open_outputs(
    out_dir: Path, runs: int, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Preallocated .npy files of the peak fields, (run, y, x) with row 0 at the south edge."""
    return tuple(
        np.lib.format.open_memmap(
            out_dir / f"{name}.npy", mode="w+", dtype=np.float32, shape=(runs, *shape)
        )
        for name in ("peak_flow_thickness", "peak_velocity")
    )


def write_rows(out_dir: Path, rows: list[dict]) -> None:
    with open(out_dir / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# --- ensembles -------------------------------------------------------------------------------


def run_ensemble_to_end_time(sim) -> list:
    """Runs the ensemble until ``max_time`` ends every member and returns their final infos."""
    sim.run()
    infos = sim.ensemble_sim_info
    early = [k for k, info in enumerate(infos) if not info.flags & SIM_MAX_TIME]
    if early:
        raise RuntimeError(f"members {early} ended before max_time: {infos[early[0]]}")
    return infos


def run_ensembles(
    grid,
    data_dir: Path,
    out_dir: Path,
    ensemble_size: int,
    gpu,
    active_tiles: bool = True,
    center_of_mass: bool = False,
    use_zarr: bool = True,
) -> tuple[float, list, dict]:
    """Runs the ensemble in ensembles of ``ensemble_size`` members; returns the wall-clock time (s),
    the per-run rows and the time (s) of each phase: ``setup`` (terrain analysis, seeding, member
    parameters and restores), ``simulate`` (the steps) and ``write`` (reading the peak fields back
    and copying them into the output files, flushing those to disk and writing runs.csv; with
    ``use_zarr`` queueing the background saves and waiting for the last of them)."""
    import avalanchers

    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    settings = base_settings(data_dir, RESOLUTION, active_tiles)
    settings["enable_center_of_mass"] = center_of_mass
    sim = avalanchers.PySimulation.new(gpu)
    sim.create(settings)
    # terrain analysis, release and particle seeding once for every member
    sim.store_initial_state()
    zarr_store = str(out_dir / "brienz_benchmark2.zarr")
    pending_saves = []
    if not use_zarr:
        pft_out, pv_out = open_outputs(out_dir, len(grid), sim.dem.shape)
    phases = {"setup": time.perf_counter() - t_start, "simulate": 0.0, "write": 0.0}

    rows = []
    for ensemble, start in enumerate(range(0, len(grid), ensemble_size)):
        members = grid[start : start + ensemble_size]
        t0 = time.perf_counter()
        sim.set_ensemble(
            friction_coefficient=[mu for mu, _ in members],
            drag_coefficient=[xi for _, xi in members],
        )
        sim.restore_initial_state()
        t_setup = time.perf_counter()
        infos = run_ensemble_to_end_time(sim)
        collect_pass_times(sim)
        pass_steps[0] += max(info.timestep for info in infos)
        t_simulated = time.perf_counter()
        if use_zarr:
            # copies the members' results on the GPU, then the writer thread stores them as
            # one save while the next ensemble runs
            pending_saves.append(
                sim.save_ensemble_in_background(
                    zarr_store,
                    labels=[f"mu={mu:.4f},xi={xi:.1f}" for mu, xi in members],
                )
            )
        else:
            pft_out[start : start + len(members)] = sim.ensemble_peak_flow_thickness
            pv_out[start : start + len(members)] = sim.ensemble_peak_velocity
        t_end = time.perf_counter()
        phases["setup"] += t_setup - t0
        phases["simulate"] += t_simulated - t_setup
        phases["write"] += t_end - t_simulated
        wall = t_end - t0
        for k, ((mu, xi), info) in enumerate(zip(members, infos)):
            row = {
                "index": start + k,
                "mu": mu,
                "xi": xi,
                "ensemble": ensemble,
                "timesteps": info.timestep,
                "simulated_time_s": round(info.elapsed_time, 4),
                "number_particles": info.number_particles,
                "flags": hex(info.flags),
                "reached_dem_edge": bool(info.flags & WARNING_FLAGS_MASK),
            }
            if center_of_mass:
                row["travel_length_2d_m"] = round(info.travel_length_2d, 3)
                row["travel_length_3d_m"] = round(info.travel_length_3d, 3)
                row["travel_angle_deg"] = round(info.travel_angle, 3)
            row["wall_ensemble_s"] = round(wall, 4)
            row["wall_per_run_s"] = round(wall / len(members), 4)
            rows.append(row)
    t_flush = time.perf_counter()
    if use_zarr:
        for pending in pending_saves:
            pending.result()  # waits; raises if the save failed
    else:
        pft_out.flush()
        pv_out.flush()
    write_rows(out_dir, rows)
    t_end = time.perf_counter()
    phases["write"] += t_end - t_flush
    return t_end - t_start, rows, phases


# Largest difference of a peak field between an ensemble member and its single run, as the L2 norm
# relative to the single run. Rounding on NVIDIA GPUs stays below 0.3 %, while the peak velocities of
# two neighbouring runs of the grid differ by at least 1.9 %, so members mixed up still fail.
SEQUENTIAL_TOLERANCE = 0.01


def check_sequential(
    grid, data_dir: Path, out_dir: Path, count: int, gpu, active_tiles: bool
) -> None:
    """Reruns ``count`` runs spread over the grid one at a time and asserts that their peak fields
    agree with the ones the ensembles wrote within SEQUENTIAL_TOLERANCE."""
    import avalanchers

    pft = np.load(out_dir / "peak_flow_thickness.npy", mmap_mode="r")
    pv = np.load(out_dir / "peak_velocity.npy", mmap_mode="r")
    sim = avalanchers.PySimulation.new(gpu)
    sim.create(base_settings(data_dir, RESOLUTION, active_tiles))
    sim.store_initial_state()
    indices = np.unique(np.linspace(0, len(grid) - 1, count).round().astype(int))
    identical = 0
    largest = 0.0
    for index in indices:
        mu, xi = grid[index]
        sim.update_settings({"friction_coefficient": mu, "drag_coefficient": xi})
        sim.restore_initial_state()
        run_to_end_time(sim)
        same = True
        for name, single, member in (
            ("peak flow thickness", sim.peak_flow_thickness, pft[index]),
            ("peak velocity", sim.peak_velocity, pv[index]),
        ):
            same &= np.array_equal(single, member)
            difference = float(np.linalg.norm(member - single) / np.linalg.norm(single))
            # also fails for NaN
            if not difference <= SEQUENTIAL_TOLERANCE:
                raise AssertionError(
                    f"run {index} (mu = {mu:.3f}, xi = {xi:.0f}): the {name} of the ensemble "
                    f"member differs by {difference:.2%} from its single run, more than "
                    f"{SEQUENTIAL_TOLERANCE:.0%}"
                )
            largest = max(largest, difference)
        identical += same
    print(
        f"{len(indices)} runs rerun one at a time agree with their ensemble members: {identical} "
        f"bit for bit, the others within {100 * largest:.2g} % (relative L2 norm, "
        f"{100 * SEQUENTIAL_TOLERANCE:.0f} % allowed)"
    )


# --- sequential runs --------------------------------------------------------------------------


def worker(args: tuple) -> list[dict]:
    worker_id, jobs, data_dir, out_dir, gpu, zarr_store, active_tiles = args
    import avalanchers

    quiet_logs(avalanchers)
    settings = base_settings(Path(data_dir), RESOLUTION, active_tiles)
    sim = avalanchers.PySimulation.new(gpu)
    sim.create(settings)
    sim.store_initial_state()

    pft_out = pv_out = None
    if zarr_store is None:
        pft_out = np.load(Path(out_dir) / "peak_flow_thickness.npy", mmap_mode="r+")
        pv_out = np.load(Path(out_dir) / "peak_velocity.npy", mmap_mode="r+")

    rows = []
    for index, mu, xi in jobs:
        t0 = time.perf_counter()
        sim.update_settings({"friction_coefficient": mu, "drag_coefficient": xi})
        sim.restore_initial_state()
        info = run_to_end_time(sim)
        if zarr_store is None:
            pft_out[index] = sim.peak_flow_thickness
            pv_out[index] = sim.peak_velocity
        else:
            sim.save(zarr_store, label=f"mu={mu:.4f},xi={xi:.1f}")
        rows.append(
            {
                "index": index,
                "mu": mu,
                "xi": xi,
                "worker": worker_id,
                "timesteps": info.timestep,
                "simulated_time_s": round(info.elapsed_time, 4),
                "number_particles": info.number_particles,
                "flags": hex(info.flags),
                "reached_dem_edge": bool(info.flags & WARNING_FLAGS_MASK),
                "wall_per_run_s": round(time.perf_counter() - t0, 4),
            }
        )
    if pft_out is not None:
        pft_out.flush()
        pv_out.flush()
    return rows


def run_sequential(
    grid,
    data_dir: Path,
    out_dir: Path,
    workers: int,
    gpu,
    use_zarr: bool,
    active_tiles: bool = True,
) -> tuple[float, list]:
    """Runs the ensemble one simulation at a time per worker; returns the wall-clock time (s) and rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zarr_store = None
    t_start = time.perf_counter()
    if use_zarr:
        zarr_store = str(out_dir / "brienz_benchmark2.zarr")
    else:
        # The grid shape is known only after loading the DEM; peek at the ESRI ASCII header.
        header = {}
        with open(data_dir / terrain_file(RESOLUTION)) as f:
            for _ in range(6):
                key, value = f.readline().split()
                header[key.lower()] = value
        open_outputs(out_dir, len(grid), (int(header["nrows"]), int(header["ncols"])))

    jobs = [(i, mu, xi) for i, (mu, xi) in enumerate(grid)]
    # interleave so that every worker gets a similar mix of cheap and expensive runs
    chunks = [jobs[w::workers] for w in range(workers)]
    tasks = [
        (w, chunk, str(data_dir), str(out_dir), gpu, zarr_store, active_tiles)
        for w, chunk in enumerate(chunks)
        if chunk
    ]
    if workers == 1:
        results = [worker(tasks[0])]
    else:
        with mp.get_context("spawn").Pool(len(tasks)) as pool:
            results = pool.map(worker, tasks)
    rows = sorted((r for chunk in results for r in chunk), key=lambda r: r["index"])
    write_rows(out_dir, rows)
    return time.perf_counter() - t_start, rows


def ensemble_shares(
    out_dir: Path,
    rows: list[dict],
    shape: tuple[int, int],
    use_zarr: bool,
    thresholds: dict[str, float],
    block: int = 64,
) -> dict[str, np.ndarray]:
    """Per cell, the share of the runs whose peak field reaches its threshold, read from the
    outputs of the last attempt; ``thresholds`` maps the .npy names (``peak_flow_thickness``,
    ``peak_velocity``) to the threshold. Rows as the simulation arrays: row 0 at the south edge."""
    counts = {name: np.zeros(shape, dtype=np.uint32) for name in thresholds}
    runs = len(rows)
    if not use_zarr:
        for name, threshold in thresholds.items():
            fields = np.load(out_dir / f"{name}.npy", mmap_mode="r")
            for start in range(0, len(fields), block):
                counts[name] += (fields[start : start + block] >= threshold).sum(
                    axis=0, dtype=np.uint32
                )
        return {name: count / runs for name, count in counts.items()}

    from avalanchers import AvalanchersOutput

    output = AvalanchersOutput(str(out_dir / "brienz_benchmark2.zarr"))
    (site,) = output.sites
    (name,) = output.site(site).list_scenarios()
    scenario = output.scenario(site, name)
    ds = scenario.dataset
    north_first = ds["y"].values[0] > ds["y"].values[-1]
    if scenario.number_of_runs != runs:
        raise RuntimeError(
            f"the store holds {scenario.number_of_runs} runs, the last attempt made {runs}"
        )
    # one stored run per run, ensemble members included
    for name, threshold in thresholds.items():
        variable = ds["peak_flow_velocity" if name == "peak_velocity" else name]
        for run in range(runs):
            field = np.asarray(variable.isel(run=run).values, dtype=np.float32)
            if north_first:
                field = field[::-1]
            counts[name] += field >= threshold
    return {name: count / runs for name, count in counts.items()}


def plot_ensemble_output(
    args: argparse.Namespace,
    rows: list[dict],
    thickness_threshold: float,
    velocity_threshold: float,
) -> Path:
    """Saves ``ensemble.png`` in the output directory: per cell the share of the runs that reach
    each threshold, over the hillshaded DEM, with the release area."""
    import avalanchers

    avalanchers.import_plt()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the terrain and release of one run, as the simulations saw them
    sim = avalanchers.PySimulation.new(args.gpu)
    sim.create(base_settings(args.data_dir, RESOLUTION))
    sim.prepare()
    dem = sim.dem.copy()
    release = sim.release_areas > 0
    xmin, _, ymin, _ = (float(v) for v in sim.dem_bounds)
    cell_size = sim.cell_size
    del sim
    x = xmin + (np.arange(dem.shape[1]) + 0.5) * cell_size
    y = ymin + (np.arange(dem.shape[0]) + 0.5) * cell_size

    shares = ensemble_shares(
        args.out_dir,
        rows,
        dem.shape,
        args.zarr,
        {
            "peak_flow_thickness": thickness_threshold,
            "peak_velocity": velocity_threshold,
        },
    )
    fig, _ = avalanchers.plot_exceedance(
        x,
        y,
        dem,
        {
            "peak_flow_thickness": shares["peak_flow_thickness"],
            "peak_flow_velocity": shares["peak_velocity"],
        },
        thickness_threshold,
        velocity_threshold,
        release_area=release,
        title=f"Brienz/Brinzauls, ensemble of {len(rows)} runs "
        f"(mu {min(r['mu'] for r in rows):.2f}-{max(r['mu'] for r in rows):.2f}, "
        f"xi {min(r['xi'] for r in rows):.0f}-{max(r['xi'] for r in rows):.0f} m/s^2)",
    )
    path = args.out_dir / "ensemble.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--ensemble-size",
        type=int,
        default=DEFAULT_ENSEMBLE_SIZE,
        help=f"runs integrated together as one ensemble (default {DEFAULT_ENSEMBLE_SIZE})",
    )
    parser.add_argument(
        "--center-of-mass",
        action="store_true",
        help="record the center-of-mass travel of every run in runs.csv (two passes per step)",
    )
    parser.add_argument(
        "--check-sequential",
        type=int,
        default=0,
        metavar="N",
        help="rerun N runs one at a time and assert that their peak fields agree "
        "with their ensemble members within 1 %% (L2 norm)",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="one simulation at a time instead of ensembles",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="with --sequential: concurrent processes (default 1)",
    )
    parser.add_argument(
        "--npy",
        action="store_true",
        help="write uncompressed .npy files instead of the zarr store (default: zarr; ensembles: "
        "one run per member, written in the background)",
    )
    parser.add_argument(
        "--gpu", default=None, help="GPU name, see avalanchers.list_available_gpus()"
    )
    parser.add_argument(
        "--no-active-tiles",
        action="store_true",
        help="run the grid passes on the whole grid (same results, for comparison)",
    )
    parser.add_argument(
        "--n-mu", type=int, default=40, help="number of mu values (default 40)"
    )
    parser.add_argument(
        "--n-xi", type=int, default=25, help="number of xi values (default 25)"
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=2,
        help="runs of the ensemble, the shortest is reported (paper: 2)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="time every GPU pass and print the totals (makes the run slower)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="skip the ensemble plot (ensemble.png in the output directory)",
    )
    parser.add_argument(
        "--thickness-threshold",
        type=float,
        default=0.1,
        help="peak flow thickness in m a run must reach in a cell, for the plot (default 0.1)",
    )
    parser.add_argument(
        "--velocity-threshold",
        type=float,
        default=1.0,
        help="peak flow velocity in m/s a run must reach in a cell, for the plot (default 1)",
    )
    parser.add_argument(
        "--float-atomics",
        action="store_true",
        help="accumulate the grid with float atomics where the GPU has them (runs no longer "
        "repeat bit for bit)",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "outputs" / "brienz_benchmark2"
    )
    args = parser.parse_args()
    args.zarr = not args.npy
    if args.profile:
        os.environ["BRIENZ_PROFILE"] = "1"
    if args.float_atomics:
        os.environ["BRIENZ_FLOAT_ATOMICS"] = "1"
    if not args.sequential and args.workers != 1:
        parser.error("--workers needs --sequential")
    if args.sequential and (args.center_of_mass or args.check_sequential):
        parser.error("--center-of-mass and --check-sequential need ensembles")
    if args.check_sequential and args.zarr:
        parser.error("--check-sequential compares the .npy outputs, it needs --npy")
    if args.check_sequential and args.float_atomics:
        parser.error("--check-sequential needs the integer grid, float runs do not repeat exactly")
    if args.ensemble_size < 1:
        parser.error("--ensemble-size must be at least 1")

    import avalanchers

    quiet_logs(avalanchers)
    download_data(args.data_dir, RESOLUTION)
    grid = parameter_grid(args.n_mu, args.n_xi)

    print(f"Adapter: {adapter_description(avalanchers, args.gpu)}")
    if args.sequential:
        mode = f"sequential, {args.workers} worker(s), output: {'zarr' if args.zarr else 'npy'}"
    else:
        mode = (
            f"ensembles of {min(args.ensemble_size, len(grid))} members, "
            f"output: {'zarr (background writer)' if args.zarr else 'npy'}"
        )
    print(
        f"Ensemble: {len(grid)} runs ({args.n_mu} mu x {args.n_xi} xi), {END_TIME:.0f} s each, {mode}"
    )

    wall_times = []
    rows = []
    for attempt in range(args.repeat):
        phases = None
        if args.zarr:
            # start from an empty store so every attempt writes the same amount of data
            import shutil

            shutil.rmtree(args.out_dir / "brienz_benchmark2.zarr", ignore_errors=True)
        if args.sequential:
            wall, rows = run_sequential(
                grid,
                args.data_dir,
                args.out_dir,
                args.workers,
                args.gpu,
                args.zarr,
                not args.no_active_tiles,
            )
        else:
            wall, rows, phases = run_ensembles(
                grid,
                args.data_dir,
                args.out_dir,
                args.ensemble_size,
                args.gpu,
                not args.no_active_tiles,
                args.center_of_mass,
                args.zarr,
            )
        wall_times.append(wall)
        split = ""
        if phases is not None:
            split = (
                f", setup {phases['setup']:.2f} s, simulate {phases['simulate']:.2f} s, "
                f"write {phases['write']:.2f} s"
            )
        print(
            f"  attempt {attempt + 1}: {format_duration(wall)} "
            f"({len(grid) / wall:.1f} runs/s{split})"
        )

    best = min(wall_times)
    n_particles = {r["number_particles"] for r in rows}
    steps = np.array([r["timesteps"] for r in rows])
    per_run = np.array([r["wall_per_run_s"] for r in rows])
    at_edge = sum(r["reached_dem_edge"] for r in rows)

    print()
    print(
        f"Particles per run: {sorted(n_particles)} (paper: 7700 for DAMPM, 8279 for com1DFA)"
    )
    print(
        f"Time steps per run: min {steps.min()}, median {int(np.median(steps))}, max {steps.max()}"
    )
    print(
        f"Wall time per run: median {np.median(per_run):.3f} s, max {per_run.max():.3f} s"
    )
    if at_edge:
        print(
            f"{at_edge} runs reached the edge of the DEM data ({WARNING_FLAGS_NOTE}), see runs.csv"
        )
    print()
    scale = 1000 / len(grid)
    if scale != 1:
        print(f"Extrapolated to 1000 runs: {format_duration(best * scale)}")
    print_comparison("1000 runs", best * scale, PAPER_RUNTIMES_S)
    print_pass_times(pass_steps[0])
    if args.check_sequential:
        check_sequential(
            grid,
            args.data_dir,
            args.out_dir,
            args.check_sequential,
            args.gpu,
            not args.no_active_tiles,
        )
    if not args.no_plot:
        # after the timed attempts, from the outputs of the last one
        try:
            path = plot_ensemble_output(
                args, rows, args.thickness_threshold, args.velocity_threshold
            )
            print(f"Ensemble plot: {path}")
        except ImportError as error:
            print(f"No ensemble plot: {error}")
    print(f"Results in {args.out_dir}")


if __name__ == "__main__":
    os.environ.setdefault("RUST_LOG", "warn")
    main()
