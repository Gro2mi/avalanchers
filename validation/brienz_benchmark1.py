"""Benchmark 1 of Kammholz et al. (Sec. 3.3.3, "Computational Performance") with avalanchers.

A single Voellmy simulation of the 2023 Brienz/Brinzauls rockslide at 1 m resolution with the
back-calculated parameters mu = tan 24.5 deg and xi = 1000 m s^-2. Uniform vertical release height
h0 = 22.59 m in the release polygon, 80 s of physical time, stopping criteria disabled, 4 particles
per cell, no time-step output. The reported time is the wall-clock time including I/O, from the start
of the simulation (loading the inputs) until the peak fields are on disk (paper, single CPU thread of
an i9-14900K: 40 s for DAMPM with 191 817 particles, 11 min for AvaFrame com1DFA, 46 min for
RAMMS::AVALANCHE).

Setup, data source and the differences to the paper are described in ``brienz_benchmark_common.py``.
Here, the simulation runs on the GPU instead of one CPU thread.

Usage:
    python validation/brienz_benchmark1.py               # two attempts, the shorter is reported
    python validation/brienz_benchmark1.py --repeat 1
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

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
)

RESOLUTION = 1  # m

# Paper, Sec. 3.3.3 / Fig. 10, Benchmark 1 (1 simulation, 1 m, 1 CPU thread)
PAPER_RUNTIMES_S = {
    "DAMPM (paper)": 40.0,
    "AvaFrame com1DFA (paper)": 11 * 60.0,
    "RAMMS::AVALANCHE (paper)": 46 * 60.0,
}
PAPER_PARTICLES = {"DAMPM": 191_817, "com1DFA": 200_505}


def run_once(
    avalanchers, data_dir: Path, out_dir: Path, gpu, active_tiles: bool = True
) -> dict:
    """Runs the simulation once and returns the wall-clock times of its phases and run info."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    sim = avalanchers.PySimulation.new(gpu)
    sim.create(base_settings(data_dir, RESOLUTION, active_tiles))
    t_loaded = time.perf_counter()
    sim.prepare()
    t_prepared = time.perf_counter()
    info = run_to_end_time(sim)
    collect_pass_times(sim)
    t_simulated = time.perf_counter()
    sim.write_asc("peak_flow_thickness", str(out_dir / "peak_flow_thickness.asc"))
    sim.write_asc("peak_velocity", str(out_dir / "peak_velocity.asc"))
    t_end = time.perf_counter()
    return {
        "total": t_end - t_start,
        "load": t_loaded - t_start,
        "prepare": t_prepared - t_loaded,
        "simulate": t_simulated - t_prepared,
        "write": t_end - t_simulated,
        "info": info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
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
        "--repeat",
        type=int,
        default=2,
        help="runs of the simulation, the shortest is reported (paper: 2)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="time every GPU pass and print the totals (makes the run slower)",
    )
    parser.add_argument(
        "--float-atomics",
        action="store_true",
        help="accumulate the grid with float atomics where the GPU has them (runs no longer "
        "repeat bit for bit)",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "outputs" / "brienz_benchmark1"
    )
    args = parser.parse_args()
    if args.profile:
        os.environ["BRIENZ_PROFILE"] = "1"
    if args.float_atomics:
        os.environ["BRIENZ_FLOAT_ATOMICS"] = "1"

    import avalanchers

    quiet_logs(avalanchers)
    download_data(args.data_dir, RESOLUTION)
    print(f"Adapter: {adapter_description(avalanchers, args.gpu)}")
    print(
        f"Single run at {RESOLUTION} m, {END_TIME:.0f} s, output: peak fields as ESRI ASCII"
    )

    results = []
    for attempt in range(args.repeat):
        result = run_once(
            avalanchers, args.data_dir, args.out_dir, args.gpu, not args.no_active_tiles
        )
        results.append(result)
        print(
            f"  attempt {attempt + 1}: {format_duration(result['total'])} "
            f"(load {result['load']:.2f} s, prepare {result['prepare']:.2f} s, "
            f"simulate {result['simulate']:.2f} s, write {result['write']:.2f} s)"
        )

    best = min(results, key=lambda r: r["total"])
    info = best["info"]
    print()
    print(
        f"Particles: {info.number_particles} (paper: {PAPER_PARTICLES['DAMPM']} for DAMPM, "
        f"{PAPER_PARTICLES['com1DFA']} for com1DFA)"
    )
    print(
        f"Time steps: {info.timestep}, simulated {info.elapsed_time:.2f} s, "
        f"{best['simulate'] / info.timestep * 1e3:.2f} ms per step, "
        f"{END_TIME / best['simulate']:.1f}x faster than real time"
    )
    if info.flags & WARNING_FLAGS_MASK:
        print(
            f"Warning flags: {hex(info.flags & WARNING_FLAGS_MASK)} ({WARNING_FLAGS_NOTE})"
        )
    print()
    print_comparison("1 run", best["total"], PAPER_RUNTIMES_S)
    print_pass_times(sum(r["info"].timestep for r in results))
    print(f"Results in {args.out_dir}")


if __name__ == "__main__":
    os.environ.setdefault("RUST_LOG", "warn")
    main()
