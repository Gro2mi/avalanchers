"""Benchmark 2 of Kammholz et al. (Sec. 3.3.3, "Computational Performance") with avalanchers.

An ensemble of 1000 Voellmy simulations of the 2023 Brienz/Brinzauls rockslide at 5 m resolution:
40 values of mu in [0.2, 0.7] x 25 values of xi in [200, 5000] m s^-2, both spaced uniformly in
linear space. Uniform vertical release height h0 = 22.59 m in the release polygon, 80 s of physical
time, stopping criteria disabled, 4 particles per cell, no time-step output. The reported time is the
wall-clock time of the whole ensemble including I/O, from the start of the simulations until all
peak fields are on disk (paper: 52 s for DAMPM on 32 CPU threads of an i9-14900K, 58 min for
AvaFrame com1DFA, 7.8 h for RAMMS::AVALANCHE).

Setup, data source and the differences to the paper are described in ``brienz_benchmark_common.py``.

Batched ensemble (default): a single run of 7700 particles leaves the GPU mostly idle, as every time
step pays a fixed dispatch overhead. ``--batch-size`` runs (default 25) are therefore simulated side
by side as tiles of one grid: copies of the DEM and the release, separated by gutters of missing DEM
data, which stop any particle that reaches them, so the tiles cannot interact. Each tile gets its own
mu and xi through the friction map of the DAMPM global model (``PySimulation.set_friction_map``).
The tiles of a batch share the time step (the smallest CFL step of all of them, so every tile is
integrated at least as finely as on its own) and the end at ``max_time``. Their peak fields agree
with single runs to within the effect of that smaller step.

Within a batch, the grid passes run only on the 16x16 tiles that hold particles
(``enable_active_tiles``; ``--no-active-tiles`` runs them on the whole grid, for comparison).

``--sequential`` runs one simulation after the other instead, optionally spread over ``--workers``
processes that share the GPU.

Usage:
    python validation/brienz_benchmark2.py                       # 1000 runs, 25 per batch
    python validation/brienz_benchmark2.py --batch-size 50
    python validation/brienz_benchmark2.py --sequential --workers 2
    python validation/brienz_benchmark2.py --n-mu 4 --n-xi 3 --repeat 1   # quick check
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from brienz_benchmark_common import (
    DEFAULT_DATA_DIR,
    END_TIME,
    REPO_ROOT,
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
# simulation steps of the profiled batches (--profile)
pass_steps = [0]
# Missing DEM data between the tiles, in cells: wider than the 3-cell transfer stencil, so no node
# of one tile ever receives mass from another
DEFAULT_GUTTER = 8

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


# --- batched ensemble -------------------------------------------------------------------------


@dataclass
class TiledBatch:
    """One simulation holding ``len(tiles)`` copies of the terrain and release side by side."""

    sim: object
    tiles: list[tuple[slice, slice]]
    friction_coefficient: np.ndarray
    drag_coefficient: np.ndarray


def tile_layout(
    count: int, shape: tuple[int, int], gutter: int
) -> tuple[tuple[int, int], list[tuple[slice, slice]]]:
    """Arranges ``count`` tiles of ``shape`` in a near-square grid with ``gutter`` cells around each."""
    ny, nx = shape
    cols = max(1, round(math.sqrt(count * ny / nx)))
    rows = math.ceil(count / cols)
    tiles = []
    for k in range(count):
        row, col = divmod(k, cols)
        y0 = gutter + row * (ny + gutter)
        x0 = gutter + col * (nx + gutter)
        tiles.append((slice(y0, y0 + ny), slice(x0, x0 + nx)))
    return (rows * (ny + gutter) + gutter, cols * (nx + gutter) + gutter), tiles


def build_batch(
    avalanchers,
    settings: dict,
    dem: np.ndarray,
    release: np.ndarray,
    cell_size: float,
    count: int,
    gutter: int,
    gpu,
) -> TiledBatch:
    (height, width), tiles = tile_layout(count, dem.shape, gutter)
    big_dem = np.full((height, width), np.nan, dtype=np.float32)
    big_release = np.zeros((height, width), dtype=np.float32)
    for tile in tiles:
        big_dem[tile] = dem
        big_release[tile] = release
    friction_coefficient = np.full((height, width), np.nan, dtype=np.float32)
    drag_coefficient = np.full((height, width), np.nan, dtype=np.float32)

    sim = avalanchers.PySimulation.new(gpu)
    sim.create(
        {
            key: value
            for key, value in settings.items()
            if key not in ("dem_path", "release_areas_path")
        }
    )
    sim.set_dem_with_bounds(
        big_dem, cell_size, 0.0, width * cell_size, 0.0, height * cell_size, 1.0
    )
    sim.set_release_areas(big_release)
    # a map must exist before the initial state is stored, which sizes its texture
    sim.set_friction_map(friction_coefficient, drag_coefficient)
    sim.store_initial_state()
    return TiledBatch(sim, tiles, friction_coefficient, drag_coefficient)


def edge_cells(dem: np.ndarray, width: int = 2) -> np.ndarray:
    """Cells with DEM data within ``width`` cells of missing data or the grid border.

    Flow recorded there reached the edge of the terrain, which the run flags with
    PARTICLE_OUT_OF_DEM_DATA (0x8) for the whole batch. The nodes right next to missing data
    have no bed normal and record no peaks, so a band of two cells matches that flag.
    """
    invalid = np.pad(~np.isfinite(dem), width, constant_values=True)
    near_invalid = np.zeros(dem.shape, dtype=bool)
    ny, nx = dem.shape
    for dy in range(2 * width + 1):
        for dx in range(2 * width + 1):
            near_invalid |= invalid[dy : dy + ny, dx : dx + nx]
    return np.isfinite(dem) & near_invalid


def run_batched(
    grid,
    data_dir: Path,
    out_dir: Path,
    batch_size: int,
    gutter: int,
    gpu,
    active_tiles: bool = True,
) -> tuple[float, list]:
    """Runs the ensemble in tiled batches; returns the wall-clock time (s) and the per-run rows."""
    import avalanchers

    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    settings = base_settings(data_dir, RESOLUTION, active_tiles)
    # one prepared run gives the terrain and the rasterized release polygon of a tile
    template = avalanchers.PySimulation.new(gpu)
    template.create(settings)
    template.prepare()
    dem = template.dem.copy()
    release = (template.release_areas > 0).astype(np.float32)
    cell_size = template.cell_size
    del template
    edges = edge_cells(dem)
    pft_out, pv_out = open_outputs(out_dir, len(grid), dem.shape)

    batches: dict[int, TiledBatch] = {}
    rows = []
    jobs = list(enumerate(grid))
    for batch_index, start in enumerate(range(0, len(jobs), batch_size)):
        members = jobs[start : start + batch_size]
        t0 = time.perf_counter()
        batch = batches.get(len(members))
        if batch is None:
            batch = build_batch(
                avalanchers,
                settings,
                dem,
                release,
                cell_size,
                len(members),
                gutter,
                gpu,
            )
            batches[len(members)] = batch
        for tile, (_, (mu, xi)) in zip(batch.tiles, members):
            batch.friction_coefficient[tile] = mu
            batch.drag_coefficient[tile] = xi
        sim = batch.sim
        sim.set_friction_map(batch.friction_coefficient, batch.drag_coefficient)
        sim.restore_initial_state()
        info = run_to_end_time(sim)
        collect_pass_times(sim)
        pass_steps[0] += info.timestep
        pft = sim.peak_flow_thickness
        pv = sim.peak_velocity
        for tile, (index, _) in zip(batch.tiles, members):
            pft_out[index] = pft[tile]
            pv_out[index] = pv[tile]
        wall = time.perf_counter() - t0
        for tile, (index, (mu, xi)) in zip(batch.tiles, members):
            rows.append(
                {
                    "index": index,
                    "mu": mu,
                    "xi": xi,
                    "batch": batch_index,
                    "timesteps": info.timestep,
                    "simulated_time_s": round(info.elapsed_time, 4),
                    "number_particles": info.number_particles // len(members),
                    "flags": hex(info.flags),
                    # per tile: the batch's warning flags are shared by all of its tiles
                    "reached_dem_edge": bool((pft[tile][edges] > 0.0).any()),
                    "wall_batch_s": round(wall, 4),
                    "wall_per_run_s": round(wall / len(members), 4),
                }
            )
    pft_out.flush()
    pv_out.flush()
    write_rows(out_dir, rows)
    return time.perf_counter() - t_start, rows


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="runs simulated side by side (default 25)",
    )
    parser.add_argument(
        "--gutter",
        type=int,
        default=DEFAULT_GUTTER,
        help=f"cells of missing data between the tiles of a batch (default {DEFAULT_GUTTER})",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="one simulation at a time instead of batches",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="with --sequential: concurrent processes (default 1)",
    )
    parser.add_argument(
        "--zarr",
        action="store_true",
        help="with --sequential: save every run into an avalanchers zarr store instead of .npy",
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
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "outputs" / "brienz_benchmark2"
    )
    args = parser.parse_args()
    if args.profile:
        os.environ["BRIENZ_PROFILE"] = "1"
    if not args.sequential and (args.workers != 1 or args.zarr):
        parser.error("--workers and --zarr need --sequential")
    if args.batch_size < 1 or args.gutter < 4:
        parser.error("--batch-size must be at least 1 and --gutter at least 4")

    import avalanchers

    quiet_logs(avalanchers)
    download_data(args.data_dir, RESOLUTION)
    grid = parameter_grid(args.n_mu, args.n_xi)

    print(f"Adapter: {adapter_description(avalanchers, args.gpu)}")
    if args.sequential:
        mode = f"sequential, {args.workers} worker(s), output: {'zarr' if args.zarr else 'npy'}"
    else:
        mode = f"batches of {min(args.batch_size, len(grid))} tiles, output: npy"
    print(
        f"Ensemble: {len(grid)} runs ({args.n_mu} mu x {args.n_xi} xi), {END_TIME:.0f} s each, {mode}"
    )

    wall_times = []
    rows = []
    for attempt in range(args.repeat):
        if args.sequential:
            if args.zarr:
                # start from an empty store so every attempt writes the same amount of data
                import shutil

                shutil.rmtree(
                    args.out_dir / "brienz_benchmark2.zarr", ignore_errors=True
                )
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
            wall, rows = run_batched(
                grid,
                args.data_dir,
                args.out_dir,
                args.batch_size,
                args.gutter,
                args.gpu,
                not args.no_active_tiles,
            )
        wall_times.append(wall)
        print(
            f"  attempt {attempt + 1}: {format_duration(wall)} ({len(grid) / wall:.1f} runs/s)"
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
    print(f"Results in {args.out_dir}")


if __name__ == "__main__":
    os.environ.setdefault("RUST_LOG", "warn")
    main()
