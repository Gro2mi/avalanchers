"""Shared setup of the Brienz/Brinzauls performance benchmarks of Kammholz et al. (Sec. 3.3.3).

Used by ``brienz_benchmark1.py`` (one simulation at 1 m) and ``brienz_benchmark2.py`` (1000 at 5 m).
Input data come from the Slab-Pro repository, the reference implementation of the paper
(examples/brienz_polygon.json), and are downloaded on first use:
https://github.com/ALMO-SLF-ETH/Slab-Pro/tree/main/examples

Both benchmarks use Voellmy friction, a uniform vertical release height h0 = 22.59 m in the release
polygon (the volume of the back-calculation in Sec. 3.3.1), 80 s of physical time, 4 particles per
cell, stopping criteria disabled and no time-step output.

Differences to the paper's setup:
- avalanchers runs on the GPU instead of CPU threads.
- avalanchers has no maximum time step; dt follows the CFL condition (``cfl`` = 0.5 as Slab-Pro's
  C_cfl). ``max_time`` ends every run at 80 s, shortening the last step to land on it.
- The stopping criteria are disabled with ``velocity_threshold = 0`` (no particle ever counts as
  resting), ``momentum_stop_fraction = 0`` and ``no_new_cells_travel = 0``.
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "brienz"
SLAB_PRO_URL = "https://raw.githubusercontent.com/ALMO-SLF-ETH/Slab-Pro/main/examples/"
RELEASE_FILES = [
    "brienz_release_polygon.shp",
    "brienz_release_polygon.shx",
    "brienz_release_polygon.dbf",
]

END_TIME = 80.0  # s of physical time
H0_VERTICAL = 22.59  # m, uniform vertical release height
DENSITY = 2500.0  # kg m^-3, as Slab-Pro (does not affect Voellmy dynamics)
MU = math.tan(math.radians(24.5))  # back-calculated Voellmy parameters, Sec. 3.3.1
XI = 1000.0  # m s^-2
CFL = 0.5
SIM_MAX_TIME = 1 << 26  # stop flag: the simulated time reached max_time
# warning flags (low bits); the high bits say why the run stopped
WARNING_FLAGS_MASK = 0xFFFF
WARNING_FLAGS_NOTE = "0x8: particles reached the edge of the DEM data"

PAPER_HARDWARE = "Intel Core i9-14900K (24 cores, 32 threads)"


def terrain_file(resolution: int) -> str:
    return f"brienz_terrain_{resolution}m.asc"


def download_data(data_dir: Path, resolution: int) -> None:
    """Downloads the terrain of the given resolution (1 or 5 m) and the release polygon."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in [terrain_file(resolution), *RELEASE_FILES]:
        target = data_dir / name
        if target.exists():
            continue
        print(f"Downloading {name} from Slab-Pro ...")
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(SLAB_PRO_URL + name, partial)
        partial.replace(target)


def base_settings(data_dir: Path, resolution: int, active_tiles: bool = True) -> dict:
    return {
        "dem_path": str(data_dir / terrain_file(resolution)),
        "release_areas_path": str(data_dir / "brienz_release_polygon.shp"),
        "sim_model": "dampm-global-cartesian",
        "friction_model": "voellmy",
        "density": DENSITY,
        # mass per horizontal area, i.e. a vertical release height of H0_VERTICAL
        "release_swe": H0_VERTICAL * DENSITY,
        "friction_coefficient": MU,
        "drag_coefficient": XI,
        "released_particles_per_cell": 4,
        "cfl": CFL,
        # stopping criteria off
        "velocity_threshold": 0.0,
        "momentum_stop_fraction": 0.0,
        "no_new_cells_travel": 0.0,
        "max_time": END_TIME,
        # not part of the paper's model; costs two passes per step
        "enable_center_of_mass": False,
        # grid passes only on the tiles that hold particles (same results)
        "enable_active_tiles": active_tiles,
        "max_steps": 1_000_000,
    }


def quiet_logs(avalanchers) -> None:
    """Logs only errors: every Brienz run warns that particles reached the edge of the DEM data,
    which the run flags record as well."""
    avalanchers.set_log_level("error")


def run_to_end_time(sim):
    """Runs the simulation until ``max_time`` ends it and returns its final info."""
    sim.run()
    info = sim.sim_info
    if not info.flags & SIM_MAX_TIME:
        raise RuntimeError(f"the run ended before max_time: {info}")
    return info


def format_duration(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.1f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.2f} h"


def print_comparison(
    label: str, seconds: float, paper_runtimes: dict[str, float]
) -> None:
    """Prints the measured time next to the paper's, with factors relative to avalanchers."""
    print(f"{'Model':<28}{label:>12}{'vs avalanchers':>16}")
    print(f"{'avalanchers (this run)':<28}{format_duration(seconds):>12}{'1.0x':>16}")
    for name, paper_seconds in paper_runtimes.items():
        print(
            f"{name:<28}{format_duration(paper_seconds):>12}{paper_seconds / seconds:>15.1f}x"
        )
    print(
        f"Note: the paper's times are on an {PAPER_HARDWARE}; avalanchers ran on the adapter above."
    )


def adapter_description(avalanchers, gpu) -> str:
    sim = avalanchers.PySimulation.new(gpu)
    adapter = sim.adapter_info
    return f"{adapter['name']} ({adapter['device_type']}, {adapter['backend']})"
