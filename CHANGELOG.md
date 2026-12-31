# Changelog

All notable changes to this project might be documented in this file.

## [Unreleased]

### Added

- `avalanchers.main_deposit(sim, min_thickness=0.25, density=200.0)`: center of mass, mass and
  cells of the main deposit, the heaviest connected area with at least this flow thickness.
- `Simulation::save_checkpoint` and `restore_checkpoint` (Rust): keep the state of a running
  simulation on the GPU and continue from it again. On the integer grid the continued run repeats
  the original bit for bit. `shorten_next_step` limits the length of a single step.
- `live_sim`: pause button (`Space`), a timeline slider that shows the run at the handle while it is
  dragged forward or back, and an info button that lists the shortcuts. The keys `1` and `2` are
  swapped: `1` shows the peak flow thickness, now the default, and `2` the peak flow velocity.
- `live_sim` stays smooth in slow motion: between two steps of the run it computes the state at the
  time of every frame, which leaves the run and its results unchanged.
- `verification/run_float_atomics_test.py`: peak flow velocity and thickness of avaWog with the
  tile-sorted P2G on the float grid against the direct f32 P2G, with maps of the differences. The
  spread of repeated f32 runs is the scale: the two differ no more than two f32 runs do.
- `PySimulation.float_atomics_enabled` and `particle_sort_enabled`, and `--float-atomics` for the
  Brienz benchmarks.

### Changed

- GPUs with float atomics sort the particles too and sum the grid deposits in workgroup memory
  first (curvilinear, terrain-following and DAMPM global model), which makes them about as fast as
  the integer grid. On an RTX 2080 the P2G of Benchmark 2 takes 0.87 instead of 1.42 ms per step
  (integer: 0.79) and the 1000 runs simulate in 8.4 instead of 10.5 s (integer: 8.5 s); a step of
  avaWog with 64 particles per cell takes 0.36 instead of 0.69 ms (integer: 0.34).
  Workgroup memory has integer atomics only, so every workgroup sums in fixed point units sized to
  its own heaviest and fastest particle, about an f32 epsilon of it (`p2g_sorted.wgsl`), and adds
  deposits too light for them to the grid directly. As on the integer grid, the particle buffers
  change order during a run. `particle_sort_interval` 0 keeps the direct P2G.
- The documentation limits the claim that ensembles on the integer grid repeat bit for bit: on
  NVIDIA GPUs (Vulkan) results can change by rounding after about 3 s of stepping in a process, as
  the driver recompiles the shaders. See
  [docs/model_conventions.md](docs/model_conventions.md#repeatability).
- `--check-sequential` of Brienz benchmark 2 allows the peak fields of a member to differ by 1 %
  (L2 norm) from its single run and reports how many match bit for bit, as later ensembles differ by
  rounding on NVIDIA GPUs.
- A misspelled setting names the similar one (``unknown field `integer_atomicss`, did you mean
  `integer_atomics`?``) instead of listing all settings, which it still does if none is similar.

### Fixed

- The double bump verification follows every particle by its index, which the particle reorder
  changes during a run, so on the integer grid it counted 81 instead of 93 % of the first landings
  on the second bump. It now sets `enable_timestep_data`, which keeps the particles in place.
- Saving runs no longer waits until every file is on the disk. zarrs_filesystem 0.3.13 and later,
  as in the 0.4.4 wheels, flush each file they write: on an RTX 5090 this took 1.9 of the 4.0 s of
  the 1000 Brienz runs. The operating system now writes the files in the background, as before.
  Runs saved in the last seconds before a power cut can be lost; a crash of the program loses
  nothing.
- The float-atomic determinism tests (`crates/simulation/tests/determinism.rs`,
  `python_module/tests/test_determinism.py`) compare the peak velocity only in the cells the flow
  reached (peak thickness above zero in either run). A lone sliding-block particle crossed a fringe
  cell without flow in only some runs (4.75 against 3.46 m/s on an RTX 2080), which failed about
  half of the runs although the cells with flow agreed to 1e-4 of the maximum.

## [0.4.4] - 2026-12-20

### Added

- Ensembles (DAMPM global model): `set_ensemble(friction_coefficient=[...], drag_coefficient=[...])`
  runs K members with their own mu and xi on one DEM, in the same GPU dispatches, with the member
  index as the workgroup z coordinate. Each member has its own grid, particles, time step, stop
  criteria and center-of-mass travel, and ends as the single run with its parameters would, bit
  for bit with integer atomics. Read a member's results with `sim.member(k)` (`sim_info`,
  `peak_*`, `particles_*`, `evaluate`, `run_summary`, `save`) or all members with
  `ensemble_sim_info` and `ensemble_peak_*` as (K, height, width) arrays; the single-run getters
  raise for K > 1. Not available with entrainment, the forest model, the weak-form pressure, the
  biggest-blob center of mass or `enable_timestep_data`. See
  [docs/model_conventions.md](docs/model_conventions.md#ensembles).
- `particle_seed` setting (CLI `--particle-seed`, default 42): seed of the random particle
  positions in the release cells, until now fixed to 42 in the seeding shader. The default gives
  the same particles, results and result hashes as before. Changing it seeds the particles again
  on `restore_initial_state`. `verification/run_placement_noise_test.py` runs avaWog with ten
  seeds to measure the run-to-run noise of the particle placement.
- Voellmy verification test (`verification/run_voellmy_test.py`, also `voellmy` in
  `run_all_tests.py`): a slab of uniform thickness slides down a 30° plane with the pressure term
  off, and the speed and travel of its core are compared with the block solution
  u(t) = u_inf tanh(A t / u_inf). It runs three combinations of xi and h (two with the same xi h)
  and a CFL sweep. At CFL 0.8 the core is 2.6 to 4.8 % slower at 15 s, because the friction step
  evaluates the drag at the predictor speed, which settles near u_inf - dt g sin(theta). The
  error falls to 0.3 % at CFL 0.2.
- `verification/run_cfl_convergence_test.py` uses CFL 0.2 as reference (was 0.05) and lists the
  runs at CFL 0.1 and 0.05 below it (`--finer-cfl`), since the results drift rather than converge
  for smaller steps. The table and CSV gain the size of the affected area.

### Changed

- `validation/brienz_benchmark2.py` runs its parameter grid as ensembles (`--ensemble-size`,
  default 250) instead of DEM copies side by side; `--batch-size` and `--gutter` are gone.
  `runs.csv` has one row per run with its own time steps, flags and DEM-edge stop, the travel
  length with `--center-of-mass`, and `--check-sequential N` reruns N members alone and checks
  that their peak fields match.
- The tiled grid physics and the grid-to-particle pass that marks the tiles bind 16 storage
  buffers (one more, for the per-member friction parameters). GPUs that allow only 15 per stage
  run these passes on the whole grid.

### Fixed

- The no-new-cells stop criterion counted the newly reached cells with a non-atomic
  read-modify-write in the grid physics shaders, so concurrent increments were lost. When the
  count in the window was near the threshold of 4, runs stopped one step early at random, and
  repeated runs on the integer grid did not always match (e.g. calibration avalanche 16894: 5 of 40
  runs stopped at step 823 instead of 824). The count now uses `atomicAdd`. Results of runs that
  ended through this criterion can change by the extra steps.

## [0.4.3] - 2026-12-13

### Added

- `outlines_crop_margin` setting (CLI `--outlines-crop-margin`, metres): the outline crop keeps at
  least this distance around the outline's bounding box. The energy line cuts the terrain above
  the release, so the crop could end right at the outline's top row; the release cells then lay
  within the two border cells where particles are stopped, and the run counted as leaving the
  domain whatever the friction. Only applies with the crop. Unset, the margin is 5 cells (25 m on
  the 5 m outline grid), so crops set up with 0.4.2 can come out larger than before; set it to 0
  for the 0.4.2 crop.

## [0.4.2] - 2026-12-11

### Added

- `outlines_crop_height` setting (CLI `--outlines-crop-height`): crops the domain padded around an
  outline (`outlines_padding`) to the smallest rectangle that holds the outline and every cell
  reachable from it through 8-connected cells at most this many metres above the outline's highest
  cell. Cells without elevation block. The cut-off cells, mostly terrain above the release, cannot
  be reached by the flow and only cost time, so a larger padding can be used where the flow runs
  out. The DEM is read again from the tile cache for the cropped window, and the NaN check
  (missing swissALTI3D coverage) applies to it, so gaps in the cut-off terrain no longer fail a
  case. Unset (default), the whole padded domain is kept, as before.
- `outlines_crop_angle` setting (CLI `--outlines-crop-angle`, degrees): turns the crop into an
  energy line. The allowed height starts `outlines_crop_height` above the outline's highest cell
  and falls by `tan(angle)` per metre of the shortest horizontal 8-connected path from the outline,
  so opposite slopes and long valleys the flow cannot reach are cut as well. The 8-connected path
  is up to 8 % longer than a straight line, so the line falls up to 8 % faster. Either setting
  enables the crop; an unset one counts as 0.

### Changed

- Default `cfl` is 0.8 (was 0.9). On avaWog (`verification/run_cfl_convergence_test.py`) both
  take about the same number of steps (1780 against 1776), and 0.8 lies slightly closer to the
  CFL 0.05 reference (IoU 0.773 against 0.766). Also in `settings.json`, the Python defaults, the
  frontend slider and `live_sim`. The no-new-cells stopping window is 81 steps by default (was 72).

### Fixed

- The no-new-cells stop criterion works at every CFL number. The CPU sized its rolling window with
  Rust's `round` (half away from zero), and the GPU computed the length again with WGSL's `round`
  (half to even). Where `no_new_cells_travel / cfl` falls on a half (65 / 0.4 = 162.5), the GPU
  read the running sum from a step slot, and the u32 sum underflowed. The run then ended far too
  early (avaWog at CFL 0.4 with active tiles: step 887, still at 34 m/s) or was never ended by the
  criterion (without active tiles: 3578 steps until rest). The CPU now passes the window length in
  `SimInfo::no_new_cells_window` (the former `_pad0`), and the GPU no longer computes it. The
  CFL 0.4 run now stops by the criterion after 3279 steps with active tiles or without
  (`verification/run_cfl_convergence_test.py` no longer switches them off). The other CFL numbers
  stop at the same step as before.

## [0.4.0] - 2026-12-07

### Added

- Background saves: `PySimulation.save_in_background(path, label)` (Rust
  `Simulation::save_labeled_in_background`) reads the results from the GPU and returns, so the next
  run can start while the store is written. It returns a `PyPendingSave` with `store`, `site` and
  `scenario`; `done()` checks and `result()` waits for the dict `save` returns (and raises if the
  save failed). Four writer threads write runs of different sites side by side and the runs of one
  site in the order they were queued; up to two runs per thread wait, then the call waits too.
  `PySimulation.wait_for_saves()` waits for all of them, and dropping the simulation does as well.
  The writer is `data_processor::background_writer::BackgroundWriter`.
- Active tiles for the DAMPM global model (`enable_active_tiles`, default true; CLI
  `--enable-active-tiles`): the grid reset, grid physics and center-of-mass partials run only on
  the 16x16 tiles that hold particles. Each step rebuilds the tile list (`active_tiles.wgsl`:
  particles mark their tiles, de-duplicated per workgroup, then a compaction pass), and the tiled
  passes are dispatched indirectly over it. The results are bit for bit those of the whole grid.
  On an Iris Xe a 25-run Brienz batch takes 2.6 instead of 4.5 ms per step: the grid reset dropped
  from 1.16 to 0.20 ms and the grid physics from 1.29 to 0.38 ms. Benchmark 2 (1000 runs) went from
  4.2 to 2.2 min and Benchmark 1 from 23 to 18 s. The device now requests up to 16 storage buffers
  per stage; GPUs with fewer than 15 keep the whole-grid passes.
- Less host overhead per run, mainly for ensembles of many runs:
  - Preparing a run keeps the per-step record buffers (`CenterOfMass`, `TimestepData`) of the
    previous run of the same `max_steps` and resets only the slots that run wrote, instead of
    allocating and uploading them anew (320 MB at `max_steps = 1_000_000`, 260 to 380 ms per run on
    an Iris Xe, now about 5 ms).
  - The run loop submits the next chunk of `batch_compute_steps` before it reads back the
    `SimInfo` of the previous one, so the GPU keeps working while the CPU waits and encodes. Steps
    queued behind the stop do nothing, as before for the rest of the chunk in which a run stops.
    With `profile_gpu_passes` every chunk is still read back before the next.
  - The particle states are read back for the end-of-run warnings only when warnings are logged.
  - The per-step trajectory record (`timestep_data`, a development aid) is off by default:
    `enable_timestep_data` (CLI `--enable-timestep-data`, flag bit 12) turns it on. Without it the
    `TimestepData` buffer holds a single slot instead of `3 * max_steps` records of 96 bytes,
    the shaders skip the write, `timestep_data` raises and `fetch_results` leaves it out. The web
    frontend plots the trajectory only when it was recorded.
  - The Brienz benchmarks cap `max_steps` at 10,000 instead of 1,000,000; `max_time` ends their
    runs after about 1300 (5 m) or 5000 (1 m) steps.
    A one-run Brienz batch (5 m, 80 s) on an Iris Xe went from 1.0 to 0.39 s.
- The tile-sorted P2G (GPUs without float atomics) flushes only the node box of each workgroup's
  particles instead of all 31 x 31 shared tile slots: about 100 instead of 961 slots per workgroup,
  1.25 to 1.03 ms per step for a 25-run Brienz batch on an Iris Xe. The grids are unchanged.
  The 3D kernel deposits and flushes the z momentum in the same pass over the stencil and the box as
  mass and xy momentum, so the weights are evaluated once (about 5 % less P2G time).
- `profile_gpu_passes` setting (CLI `--profile-gpu-passes`): GPU time per pass from timestamp
  queries, as `PySimulation.gpu_pass_times` and a table in the run log.
- Friction maps for the DAMPM global model: `PySimulation.set_friction_map(friction_coefficient, drag_coefficient)` (Rust `Simulation::set_friction_map`) sets mu and xi per cell, replacing the
  `friction_coefficient` and `drag_coefficient` settings where a cell holds a value (NaN cells keep
  them). Stored as an `Rg32Float` texture (`TextureName::FrictionMap`, flag `FRICTION_MAP`, 1 << 11)
  read by the grid physics and the landing friction of detached particles; the other models reject a
  map. Changing the values keeps a stored initial state, so parameter sets can run side by side.
  `basal_friction_acceleration` in `friction.wgsl` takes the parameters as an argument.
- `validation/brienz_benchmark2.py` runs the ensemble in batches by default: `--batch-size` runs
  (25) as tiles of one grid, separated by gutters of missing DEM data and with their own mu and xi
  from the friction map, which shares the fixed per-step GPU overhead between them. `--sequential`
  keeps one run at a time.
- `validation/brienz_benchmark2.py` reports the setup, simulate and write time of the ensembles
  and saves into the zarr store by default, with ensembles too: each member is queued with
  `member(k).save_in_background` while the next ensemble runs. `--npy` writes the uncompressed .npy
  files instead (`--zarr` is gone; `--check-sequential` needs `--npy`). After the timed attempts it
  saves `ensemble.png`, the share of runs reaching `--thickness-threshold` (0.1 m) and
  `--velocity-threshold` (1 m/s) per cell (`--no-plot` skips it).
- Ensemble heatmaps in the Python module: `avalanchers.ensemble_exceedance(scenario, thickness_threshold=0.1, velocity_threshold=1.0, runs=None, label=None)` gives per cell the
  share of the runs of a stored scenario whose peak flow thickness and velocity reach the
  thresholds (read 64 runs at a time); `avalanchers.plot_ensemble(scenario, ...)` draws both as
  heatmaps over the hillshaded DEM with the release area and outline, and
  `avalanchers.plot_exceedance(x, y, dem, shares, ...)` draws shares computed elsewhere.
- `max_time` setting (CLI `--max-time`): the simulated time in s at which a run ends, with stop
  flag `MAX_TIME` (1 << 26). The last time step is shortened to land on it (within two steps of the
  end the rest is split in halves, so the final step is never a tiny remainder), so a run ends at
  exactly `max_time` with every model. 0, the default, disables it; runs without it keep their
  settings hash.
- `validation/brienz_benchmark1.py` and `validation/brienz_benchmark2.py` recreate the performance
  benchmarks of Kammholz et al. (Sec. 3.3.3) on the 2023 Brienz/Brinzauls rockslide: one run at 1 m
  and 1000 Voellmy runs at 5 m, with the inputs of the Slab-Pro examples downloaded on first use.

### Changed

- Fewer and cheaper passes per step of the DAMPM global model on the integer-atomic grid, with
  bit-identical results. Benchmark 2 (1000 runs) on an RTX 2080 takes 18.0 instead of about 20 s
  (about -13 % batch time in alternating A/B runs, from the four changes below):
  - The grid physics loads the neighbourhood of a node up front (`load_neighbourhood` in
    `grid_physics_terrain_following.wgsl`: the nine node masses, the bed normals of the four
    neighbours, the curvature and the previous peaks) instead of one load after another, so the
    memory waits overlap (-4.7 % batch time). The flow thickness of the node comes from its own
    mass and bed normal instead of a second load.
  - Every 4th particle sort (every 100 steps) also moves the particle data into the sorted order
    (`reorder_particles.wgsl`: a gather into one packed scratch buffer, `ParticlesReorder`, and a
    copy back), so neighbouring threads of P2G and G2P read neighbouring particles (-4 % P2G and
    G2P time). Particle buffers therefore change order during a run; the reorder is off when
    `enable_timestep_data` tracks a particle by its index.
  - Without the center of mass, G2P marks the active tiles of the next step (`g2p_3d_mark`) and
    the next step's `build_active_tiles_update` runs `update_sim_info` in its first invocation:
    two dispatches fewer per step. The last step of a chunk still ends with `update_sim_info`, and
    a restore, particle initialization or a write to `ParticlesPosition` marks the tiles in a
    separate pass again. The shared code moved to the modules `tile_marking.wgsl` and
    `advance_sim_info.wgsl`.
  - The grid reset clears the grid forces only for MPMDAC and the weak pressure pass, which alone
    deposit them (`SIM_FLAG_WEAK_PRESSURE` in `sim_settings.wgsl`); -30 % reset time.
- Cheaper saves for ensembles: the simulation caches the release areas with their scenario hash
  and the DEM copy for the store, and a save shares them with the background writer (`Arc` in
  `RunToSave` and `GatheredSave`) instead of reading back, hashing and copying them each time.
  `restore_initial_state` keeps the cached release areas, and a changed release thickness
  replaces them with the rescaled values. The DEM hash that names the site is computed once per
  DEM instead of on every save.
- A background save no longer reads the results back before it returns: it queues GPU copies of
  the peak fields, the center-of-mass record and the particle masses into staging buffers
  (`ComputeOrchestrator::stage_buffers`, `StagedBuffers`), and the writer thread waits for the
  copies and makes the record (`RunData::Deferred` in `RunToSave`). The copies run before anything
  submitted later, so the next run can start at once. Results already fetched are used as they
  are. A background save of an ensemble member stages only the member's slices, its run info
  included (`ComputeOrchestrator::stage_member_buffers`). A save call of Benchmark 2 takes 0.2 instead of 26 ms, and the batched zarr write phase
  0.1 s instead of 0.5 s for the `.npy` output, at 1/13 of the size.
- Ensembles are saved in one go: `PySimulation.save_ensemble(path, labels=None)` and
  `save_ensemble_in_background` (Rust `Simulation::save_ensemble_labeled[_in_background]`) store
  every member as a run of its scenario with its friction parameters, with consecutive run ids in
  member order (`result["runs"]`), and either all members or none. The results of all members are
  staged in one GPU submission (`ComputeOrchestrator::stage_member_buffers` takes a member range,
  `StagedBuffers::read_slice`), and `Output::add_runs` writes the runs as one save: the scenario is
  opened, its `run_values` rows written and `number_of_runs` committed once, and the chunks of the
  runs are compressed side by side on the rayon threads (`add_run` is a batch of one). Benchmark 2
  with ensembles of 1000: write phase 1.5 s instead of 5.8 s for a `member(k).save_in_background`
  per member (npy: 0.8 s); with ensembles of 250 the write overlaps the next ensemble and zarr
  ends before npy (9.7 s against 10.1 s). The float16 conversion of the peak fields uses the
  CPU's float16 instructions (8x faster).
- Result stores are compressed with zstd level 1 instead of 3 (blosc, byte shuffle): about 3x
  faster to compress for 2-3 % more bytes, and compression is most of the CPU time of a save.
  Benchmark 2 with ensembles of 1000: write phase 1.0 s instead of 1.5 s, the store 40 instead of
  39 MB. The level is part of an array's metadata, so scenarios created before keep level 3
  for the runs added to them; all stores stay readable.
- The live viewer drapes orthophotos up to 8192 px per side instead of 4096 (or the GPU's texture
  limit, if lower), so DEMs up to about 2 km across get native SWISSIMAGE / basemap.at resolution.
  It keeps two orthophotos in memory instead of four, so the cache holds at most 512 MB of RGBA
  (was 256 MB). `fetch_orthophoto` loads up to 2500 tiles instead of 1024 before it falls back to
  a coarser zoom, so 8192 px images use zoom-19 tiles; building one holds up to about 640 MB of
  decoded tiles.
- The no-new-cells stop criterion keeps a running sum of the rolling window instead of summing every
  slot in a single GPU thread each step, so its cost no longer grows with the window length (an
  8000-step window took 2.7 instead of 0.9 ms per step on the 5 m Brienz case). `no_new_cells_travel`
  of 0 or below now disables the criterion (CLI `--no-new-cells-travel 0`).
- Store format **0.3.0**: the scalars of a run (results, provenance and every setting) are one
  row of a `run_values` (run, value) float64 array instead of one array each. Its attribute
  `values` names each column with the data type and attributes to read it as.
  `AvalanchersScenario.dataset` unpacks it, so readers still see `ds["friction_coefficient"]`,
  `ds["run_label"]` and the rest with their former data types; `AvalanchersScenario.run_value(name)`
  reads one value. A saved run is now about 30 files instead of about 160, which took a save on
  a network filesystem (BeeGFS) from about 70 s to a few seconds. New runs are saved only to 0.3.0
  stores; 0.2.0 stores are still read (Python, as inputs in the settings and in the browser).
- A save locks only its site (`<store>.zarr.locks/<site>.lock`) instead of the whole store, so
  processes and threads that save different sites no longer wait for each other. Creating or
  checking the root of a store still takes `<store>.zarr.lock`.
- Store format 0.4.0 (work in progress), fewer files and directories per save:
  - The center-of-mass series `center_of_mass_x`, `center_of_mass_y` and `time` are the rows of
    one float32 array `trajectory` with dimensions `(run, quantity, timestep)`; its attribute
    `quantities` names row `i` and gives its attributes. The trajectory of a run (up to 8192 steps)
    is one chunk `[1, 3, 8192]`, written as one new file without reading a chunk shared with other
    runs (0.3.0 stored three arrays chunked `[64, 512]`).
  - The grids `peak_flow_velocity` and `peak_flow_thickness` are the fields of one float16 array
    `peak_flow` with dimensions `(run, field, y, x)`, described by its attribute `fields`; the
    grids of a run are one chunk.
  - Chunk keys use `.` as separator (`c.0.0.0.0` instead of `c/0/0/0`), so a chunk is one file
    and creates no directories.
  - A new site with one run is 25 files in 14 directories instead of 45 to 47 files in about 45
    directories, and each further run adds 2 files instead of 5. `AvalanchersScenario.dataset`
    unpacks `peak_flow` and `trajectory` into the variables of the earlier formats, so it reads the
    same in every format. New runs are saved only to 0.4.0 stores; 0.3.0 and 0.2.0 stores are
    still read (Python, as inputs in the settings and in the browser).
- `PySimulation.save_inputs(path)` (Rust `Simulation::save_inputs`, `Output::add_inputs`) writes
  the site and scenario a save would write to (DEM, release area, outline) without a run, after
  `store_initial_state`. The runs saved later only add their own chunks (2 to 3 files instead of
  25 for a new site), so a calibration can write the inputs while it searches the run to keep.
  `PySimulation.save_inputs_in_background(path)` (Rust `Simulation::save_inputs_in_background`)
  writes them on the site's writer thread, ahead of the site's runs queued after them; its
  `PyPendingSave.result()` returns what `save_inputs` returns.
- Saves can skip the site lock: `sim.site_locks = False` (Rust `Simulation::set_site_locks`,
  `Output::without_site_locks`), for a process that is the only one saving to its sites. It saves
  opening and locking a file per save on network filesystems.

### Fixed

- Sliding-block particles that reach missing DEM data are stopped with `out_of_dem_data` again on
  NVIDIA GPUs, where the crown line detection run found no particle entering the outline
  ("No particle of the crown line detection run reached the outline"). The NVIDIA compiler drops
  NaN checks of computed values: the check of the normalized normal and the `is_finite` check of
  the curvature in `arc_step` never fired, and the particles went on with NaN friction and
  positions and were flagged `is_nan`. `compute_particles.wgsl` now checks the sampled normal
  and curvature, as the terrain-following G2P does (lavapipe, used in CI, kept the NaN checks).
- Tests: `test_curvilinear_diagnostic_avawog` and `test_trajectory` read the avaWog data from a
  path relative to the crate instead of `C:/git/avalanchers`. The Python active tiles test
  compares bit for bit only on the integer-atomic grid and within the tolerance of the Rust test
  with float atomics; the Python float-atomic determinism test leaves out MPMDAC like the Rust one.
- Repeated runs of every model on the integer-atomic grid give identical results again
  (`tests/determinism.rs`), which changes results slightly (benchmark 2: mean peak thickness
  difference 0.0016 m, reached cells -0.003 %):
  - The relaxed particle placement summed the neighbour pushes in the order of the lock-free
    neighbour lists, which changes from run to run; the pushes are now summed in fixed point.
  - The shared-tile P2G of the curvilinear and terrain-following models and its direct fallback
    deposit through one function (`quantized_deposit` in `transfer_p2g.wgsl`), so they give the
    same integers whichever path a workgroup takes.
  - All P2G kernels compute the node-unit particle position as a product with the reciprocal cell
    size (`p2g_grid_position`): the division compiled to differently rounded code in the sorted
    and the direct P2G, so a run with the particle sort differed from one without it.
- The float-atomic determinism test leaves out MPMDAC, whose float-atomic runs part far beyond
  rounding.
- Repeated DAMPM global runs on the integer-atomic grid give identical results. The shared-tile
  P2G rounded the momentum of a contribution in another order than the direct P2G that
  workgroups spanning more than the tile fall back to, and which workgroups fall back depends on
  the order the particle sort gives the particles of a tile, which changes from run to run. Runs
  of the same scenario parted after the second sort (step 26) and their peak fields differed in
  thousands of cells by up to 1e-4 of the maximum. The other models already repeated exactly.
  `crates/simulation/tests/determinism.rs` and, for machines with only a wheel,
  `python_module/tests/test_determinism.py` compare repeated runs bit for bit and report where
  they part, with float atomics too (`AVALANCHERS_TEST_GPU` selects the adapter).

## [0.3.1] - 2026-11-30

### Added

- `k-epsilon` friction model (id 6, aliases `k-eps`, `keps`, `kepsilon`): a one-equation k-ε closure
  of the basal stress, tau_b = mu sigma_b + rho c_mu^(1/2) k, with the depth-averaged turbulent
  kinetic energy k in local equilibrium of production by the basal shear work and dissipation
  c_mu^(3/4) k^(3/2) / l. The mixing length l = h sqrt(g / `drag_coefficient`) makes it exactly Voellmy
  for `k_epsilon_contact_production` 0 (default) at any `k_epsilon_c_mu` (default 0.09); with a
  positive share of the Coulomb work producing k the friction grows faster with speed. Follows the
  critique of random kinetic energy friction by Issler, Jenkins & McElwaine (2017): friction
  increases with the fluctuation energy, dissipation scales as k^(3/2), algebraic closure. Equations
  and the reason for a diagnosed instead of transported epsilon in `docs/dampm_global-cartesian.md`;
  `verification/run_k_epsilon_friction_test.py` checks an accelerating slab against the
  sliding-block ODE (within 1 % at CFL 0.1).
- Wasm `update_settings`: applies settings to the loaded simulation without reloading its data,
  like the Python method; keys that are not set keep their value, input data keys are rejected.
  Takes effect with the next `prepare()`.
- Wasm `store_initial_state`, `restore_initial_state` and the `has_initial_state` getter, as in
  Python: the kept particles start further runs, and only the preparation stages that settings
  changed with `update_settings` affect run again.

### Changed

- The web frontend applies changed settings with `update_settings` instead of rebuilding the
  engine, so re-running an example or an uploaded DEM with other settings neither reloads the
  data nor re-attaches the 3D view. "Load & run example" only runs when the selected example is
  already loaded. Unsetting the release thickness override still rebuilds the engine, as a patch
  cannot unset a key. Every run after the first on a data set restores the kept initial
  particles, so an unchanged re-run or one with other friction parameters neither reloads the
  release areas nor seeds particles again.

### Fixed

- `prepare()` and a `run()` that seeds particles drop the state kept by `store_initial_state()`:
  it described the particles of the previous seeding, and `restore_initial_state()` failed on
  them with "No initial particles stored". Store again after preparing; `has_initial_state`
  reports it.

## [0.3.0] - 2026-11-28

### Added

- Snow entrainment for the DAMPM global model with the erosion-energy law of AvaFrame com1DFA /
  SamosAT: the basal frictional power erodes q = tau_b |u| / `erosion_energy` (default 5000 J/kg)
  kg per m^2 and second, at most the remaining erodible snow `entrainment_density` (default
  100 kg/m^3) times its depth. The entrained snow is at rest, so the node keeps its momentum.
  The erodible depth comes from `entrainment_area_path` (.asc/.tif in m, .png in cm in the alpha
  channel; Python `set_entrainment_area`) or is `entrainment_thickness` (default 0.3 m)
  everywhere. A new pass between grid physics and g2p adds the entrained mass of each node to
  its particles with the p2g weights, so particle mass grows by exactly the eroded snow. Physics
  in `entrainment.wgsl` and `entrain_particles.wgsl`. Python getters `entrainment_depth`
  (remaining) and `entrained_depth`; `write_asc` layers of the same names.
- Further entrainment rate laws, selected with `entrainment_model`: `erosion-energy` (default,
  above), `excess-shear-stress` q = `shear_erosion_coefficient` (default 0.01 s/m) times
  max(tau_b - `critical_shear_stress`, 0) (default 300 Pa), after Naaim et al. (2003), and
  `velocity-proportional` q = `entrainment_velocity_coefficient` (kappa, default 0.5) times
  rho_e |u|, as in RAMMS.
- `verification/run_entrainment_test.py`: entrainment compared with AvaFrame com1DFA on the
  avaHockeyChannel test (`avaHockeyChannelEntTest`) with the benchmark 0.3 m cover and a 3 m cover
  that is not stripped completely: entrained mass over time, ent - null peak fields, entrained depth
  map. com1DFA runs through `verification/entrainment_com1dfa_runner.py` in an AvaFrame environment
  (`--avaframe-python`); results are cached. The erosion-energy law entrains 0.94 times the com1DFA
  mass in both scenarios, with the same timing.
- Python getter `total_mass` (particle mass, grows with entrainment); the total mass is now summed
  in f64.
- Forest model (NAKSIN / MoT-Voellmy type) for the DAMPM global model. A canopy cover raster
  (`forest_cover_path`: .asc, .tif or .png with percent in the alpha channel; Python
  `set_forest_cover`) gives the stem density n = cover / (pi/4 `forest_crown_diameter`^2) of stems of
  `forest_trunk_diameter`. The stems decelerate the flow by 1/2 C_D n D min(h, H)/h u^2 and break
  once the bending moment exceeds the `forest_modulus_of_rupture` (default 50 MPa); the standing
  cover then decays at the rate `forest_decay_coefficient` / D. The physics lives in `forest.wgsl`.
  The cover also suppresses release above `forest_release_max_cover` with every model.
  `enable_forest: false` runs without the loaded forest. Python getters `forest_cover` and
  `forest_standing`.
- Live and web viewer overlays for the forest (key `9` toggles them): the forest damage, i.e. the
  destroyed fraction 1 - standing / initial cover (green intact to brown destroyed), which changes
  live as the avalanche breaks the stems, and the initial forest cover (green ramp). The live
  viewer's headless snapshot takes `LIVE_SIM_SNAPSHOT_OVERLAY` (an overlay label).
- `data/landcover/forest_cover_from_clcplus.py` derives the cover raster from CLCplus Backbone.
- `verification/run_forest_parabola_test.py`: forest band on half the width of a parabolic slope,
  so the same avalanche runs with and without forest side by side (runout per half, inertness of
  zero cover, breaking criterion), with `--export` for the live viewer.
- Orthophoto basemap in the live viewer (key `O` or the panel's "basemap"): swisstopo SWISSIMAGE
  in Switzerland and the basemap.at orthofoto in Austria, draped over the terrain in place of the
  elevation colours. The DEM's coordinate system (LV95, LV03, MGI GK West/Central/East, MGI
  Lambert, ETRS89-LAEA, UTM 32N/33N) is detected from its coordinates and can be overridden in the
  panel. Tiles are cached in `ortho_cache/` and honour `AVALANCHERS_TILES_OFFLINE` and
  `AVALANCHERS_TILE_DELAY_MS`. `data_processor::orthophoto` fetches and resamples the imagery
  (new dependency `proj4rs`), and `Renderer::set_orthophoto` drapes any RGBA image.
- The web app has a gully wall reference length control (`reference_surface_length`, 0 = off).
- The web app shows engine warnings as yellow notifications that fade after 5 s and errors (also
  engine crashes) as red notifications that stay until closed. Repeated messages count up
  instead of stacking. Programs embedding the web package receive the messages with
  `onLogMessage(callback)`, Rust programs with `simulation::set_message_listener`.
- `integer_atomics` (CLI `--integer-atomics`, verification `run_all_tests.py --integer-atomics`)
  accumulates the grid with integer atomics also on GPUs with float atomics, to reproduce browser
  results or test the WebGPU path natively. Switching it on a prepared simulation rebuilds the
  shader pipelines and prepares the simulation again.
- The dam break verification test runs on a refined grid: `--refine N` (default 4, cell size
  1.25 m instead of the DEM's 5 m) interpolates the plane DEM and splits every release cell. At 64
  particles per cell the thickness error at 15 s drops from 7.4 % to 2.5 % and the front lag at
  h = 1 mm from 25 m to 7 m; the 5 m grid smeared the initial step over 3-4 cells.
- Every build names its commit: the version string written to result stores and shown by
  `cli --version` is `<version>+<short commit>`, with `.dirty` when the build sources (`crates/`,
  `Cargo.toml`, `Cargo.lock`) differed from the commit. New stores also get the full hash in the
  root attributes `avalanchers_git_commit`, `avalanchers_git_dirty` and
  `avalanchers_software_version`. Python: `avalanchers.build_info()`, `__git_commit__`,
  `__software_version__`, `__git_dirty__`. Builds without a git checkout take the commit from
  the environment variables `AVALANCHERS_GIT_COMMIT` and `AVALANCHERS_GIT_DIRTY`. Release builds
  track the dirty flag exactly; debug builds only update it on commits, checkouts and staging.
- Runs can carry a label that tells them apart within a scenario, e.g. a calibrated optimum and a
  predicted run: `Simulation::save_labeled` / `save_with_path_labeled`, and
  `PySimulation.save(path, label=...)` in Python. The scenario attribute `run_labels` lists the
  labels and the new `run_label` column indexes into it, like `software_version`; the empty label
  marks a run saved without one. `AvalanchersScenario.run_labels`, `.labels` and
  `.runs_labeled(label)` read them back. The store format stays 0.2.0: older stores have no
  `run_label` column, and their runs count as unlabeled.
- Result stores keep the outline: a scenario run from an outline gets an `outline` array (`uint8`,
  1 inside) and its `outline_hash`. A run with another outline is not appended to that scenario,
  and a scenario loaded from a store brings its outline back as the region of interest. DEM-only
  runs store none. The store format stays 0.2.0.
- A simulation created from an outline with a DEM fetched from swissALTI3D tiles names its site
  after the outline file (`polygon-10720_<hash>`) instead of `default-site_<hash>`.
- `save` returns the `store`, `site`, `scenario` and `run` it wrote to. Python also gets the
  `sim_info` and `adapter_info` getters and `run_summary()`, which gives the release volume and the
  center-of-mass travel length and angle without the grid readbacks of a save.
- `AVALANCHERS_TILES_OFFLINE=1` turns a missing swissALTI3D tile into a `tile_missing` error
  instead of a download, so many concurrent jobs only read a prefilled cache.
  `AVALANCHERS_TILE_DELAY_MS` pauses after each downloaded tile. Tiles are still downloaded one
  after another, and a request the server throttles (HTTP 429 or 503) is retried after its
  `Retry-After`, up to five times.
- `Simulation::release_area_terrain` and the Python getters `release_mean_slope_angle`,
  `release_max_slope_angle`, `release_mean_aspect` and `release_mean_elevation` give the mean
  terrain and the largest slope angle of the release cells.
  The aspect is a circular mean.
- `release_swe` (`--release-swe` in the CLI) sets the release by snow water equivalent in kg/m²
  instead of `release_thickness`; setting both is an error. It is the mass per horizontal area, so
  a release cell holds `release_swe * cell_size²` whatever its slope. It must be positive, and
  `release_swe / density` must be above 0.01 m. Result stores keep it as `release_swe`, NaN if unset.
- CLI flags `--release-max-elevation` and `--enable-particle-relaxation`.
- `release_areas_path` accepts polygon shapefiles (`.shp`, native and Python). All features are
  rasterized onto the DEM grid; holes stay free. As in AvaFrame, the thickness of each feature comes
  from its `thickness` or `d0` attribute, either all features or none must have one, and features
  must not overlap. Without these attributes the thickness is 1 m.
- `dem_path` and `release_areas_path` accept paths into a result store, such as
  `avalanchers.zarr/avaWog/avaWogreleaseTexture`, so the DEM and, if present, the release areas
  of an earlier run can be reused. Saving into the same store continues the scenario.
- `sim.write_asc(layer, path)` writes `peak_velocity`, `peak_flow_thickness` or `release_areas` as an
  ESRI ASCII grid, north row first and georeferenced by the DEM.
- Reusable initial state for back calibration (Rust `Simulation` and Python `PySimulation`):
  `store_initial_state()` prepares once and keeps the seeded, relaxed particle positions and
  masses on the GPU; `update_settings(dict)` changes settings without reloading the data;
  `restore_initial_state()` resets particle state and the peak fields for the next `run()`.
  Changed settings re-run only the preparation stage they affect: model or reference surface
  the full preparation, release thresholds, particles per cell or crown settings the release
  and seeding, density or a changed uniform `release_thickness` a mass rescale.
- `run()` no longer repeats terrain analysis, release areas and particle seeding when the
  particles are already initialized (after `prepare()` or `restore_initial_state()`).
- `sliding-block` (model 3): the previous per-particle terrain-following model.
- `3d-depth-averaged` (model 4, alias `3d`): the terrain-following model with a full 3D Cartesian velocity through P2G and G2P.
  Slower than `terrain-following` but keeps the z velocity and affine state on the particles.
- Optional particle elevation jitter in the renderer (live viewer key `J`).
- `particle_sort_interval` (CLI `--particle-sort-interval`, default 25): curvilinear,
  terrain-following and 3D P2G over particles sorted by 8x8-cell tiles, accumulating each workgroup in shared memory before the
  global atomics; 0 disables it. Results are identical to the direct P2G on the integer-atomic
  grid. Devices with float atomics do not sort and always use the direct P2G, which does not
  quantize.
- `momentum_stop_fraction` (CLI `--momentum-stop-fraction`, default 0 = off): stops a curvilinear,
  terrain-following or 3D run once the total grid momentum falls below this fraction of its peak (flag `LOW_MOMENTUM`).
- `reference_surface_length` (CLI `--reference-surface-length`, default 0 = off): gully
  confinement in the curvilinear, terrain-following and 3d-depth-averaged models. Bed inclined by beta against a Gaussian-smoothed reference surface of this
  width counts as a gully wall: the snow beside it presses it with its lateral stress, so the
  normal load of the basal friction grows by `1 + K tan^2 beta` (K = 1, or the cross-slope
  earth pressure coefficient when enabled). All other terms stay on the real bed. (Moving the
  metric, gravity and pressure onto the reference surface, as in Gray et al. 1999, made deposits
  creep on gorge floors below steep walls and dropped the centrifugal load of narrow bends.)
  The live viewer exposes the setting under "terrain & release" (0 = off).
  `verification/run_gully_test.py` checks the V-channel friction factor against the wedge limit
  (`--sim-model` selects the model). All grid models load the walls with the cross-slope earth
  pressure coefficient when it is enabled, otherwise with K = 1.
- `enable_earth_pressure_coefficient` is off by default in all models (engine, live viewer, web
  frontend, Python defaults): Voellmy-type parameters are calibrated with hydrostatic pressure.
- Curvilinear: `enable_earth_pressure_coefficient` now applies the Savage-Hutter
  earth pressure coefficients of Hutter et al. (1993) to the hydrostatic pressure gradient:
  `k_x` along the fall line of the (reference) surface and `k_y` across it, each active or
  passive by the sign of the strain rate in its direction, from `internal_friction_angle` and
  `basal_friction_angle`. Previously the flag had no effect in this model. The strain rates use
  each node's own mass (the old `div_u` divided neighbour momentum by the centre mass) and turn
  one-sided at the flow edge. `run_similarity_solution_test.py --earth-pressure` compares it
  with the analytic solution; the dam break, similarity and gully tests pin the flag to match
  their references.
- Terrain-following and 3d-depth-averaged: the optional earth pressure coefficients (off by
  default) act on the pressure gradient and the gully wall load like in the curvilinear model.
  The helpers moved into the shared `earth_pressure.wgsl`. On the similarity solution with earth
  pressure the relative thickness error at 20 s is 0.075 (0.066 with K = 1).
- Sliding block: `div_u` for the earth pressure coefficient uses each node's own mass (it divided
  neighbour momentum by the centre mass), turns one-sided at the flow edge and reads float-atomic
  momentum correctly.

### Changed

- `enable_entrainment` now defaults to false (it had no effect before entrainment existed), and
  all verification scripts, settings files, examples and notebooks set it to false explicitly.
- Grid models renamed: `3d-depth-averaged` is now **DAMPM global** (`dampm-global-cartesian`, short `global`),
  `terrain-following` is **DAMPM terrain-following** (`dampm-terrain-following`, short `terrain-following`
  or `terrain`) and `curvilinear` is **DAMPM curvilinear** (`dampm-curvilinear`, short `curvilinear` or
  `curvi`). Settings and stores record the new names; the old strings, including `3d-depth-averaged`
  and `3d`, are still accepted. The Rust enum variant `SimModel::ThreeDDepthAveraged` is now `SimModel::Global`.
- `post_process` is removed; `evaluate` takes the thresholds instead:
  `evaluate(min_peak_flow_thickness, min_peak_velocity)` (Python: both optional, defaulting to the
  `peak_flow_thickness_threshold` setting and 0). The evaluation shaders apply the thresholds when
  they read the peak fields, so `peak_flow_thickness` and `peak_velocity` are no longer zeroed on the
  GPU and are saved unthresholded, which lets a stored run be evaluated again with other thresholds.
  `evaluate` only needs a finished simulation; the `PostProcessed` state is gone.
  The Python `evaluate` also takes `min_peak_flow_pressure` (Pa), a threshold on
  `density * peak_velocity**2` (default 0).
- Logging reports only warnings and errors in release builds (info in debug builds). The level is
  set with `--log-level` (command line), `avalanchers.set_log_level()` (Python), the `log` URL
  parameter or `setLogLevel()` (web app), or the `AVALANCHERS_LOG` environment variable, which
  also takes filter directives such as `info,compute_core=debug`. It applies to the avalanchers
  crates; wgpu and other dependencies only report warnings unless `AVALANCHERS_LOG` names them.
  All messages were reviewed for their level and rewritten in one style: what happened, then what
  follows or what to change. The duration of every stage of a run (GPU setup, terrain analysis,
  release, particles, simulation) is logged at info. Native builds log to stderr. The Python
  module writes to `sys.stderr`, so Jupyter notebooks show the messages in the cell output
  (before, they only reached the server console); it no longer goes through the Python `logging`
  module (removes the `pyo3-log` dependency). Messages of GPU and worker threads follow the next
  message of the calling thread, so logging can no longer deadlock on the GIL.
- Particles faster than 150 m/s are stopped and flag the run with `UNPHYSICAL_SPEED` (dense
  avalanches reach about 60-80 m/s, so faster particles come from a numerical blow-up). After a
  run, warnings give the number of particles stopped for an unphysical speed, an invalid (NaN)
  state, missing elevation data or the DEM edge, and the command line summary lists them.
- The command line tool prints a summary to stdout at every log level: the setup (DEM, model,
  friction, release area, volume and mass, release terrain, particles, steps and why the run
  stopped), the results (peak velocity and flow thickness, affected area, runout distance, drop
  and angle, center-of-mass travel length (3D, with the horizontal length) and angle) and, with an outline, the overlap and the
  outline's runout, followed by a peak velocity map. It reads the particle debug data from the
  GPU only at debug level, and stops with an error when the given settings file does not exist
  instead of falling back to `settings.json`.
- The GPU context starts in about 0.25 s instead of 0.5-1.5 s. The adapter is looked up on Vulkan
  alone first (all backends only when Vulkan has no discrete GPU, or as set with `WGPU_BACKEND`),
  which skips starting DX12 on Windows. Shader pipelines are built on first use instead of all 43
  at start, one module per WGSL file; the shader sources are expanded once per process (in
  parallel) without regular expressions, and
  debug builds still write changed imports back into the files. Creating the shaders at start
  takes 2 ms in release and 5 ms in debug (was 108 ms and 990 ms); debug builds compile `naga`
  optimized. `WGPU_VALIDATION` and `WGPU_DEBUG` now override the wgpu instance flags.
- Terrain analysis, release areas and particle seeding take 25 ms instead of 52 ms (debug builds
  47 ms instead of 216 ms). The reference surface is smoothed on the GPU (`smooth_reference.wgsl`,
  the same Gaussian as before, within 2 mm), the relaxation reuses one bind group per kernel and
  runs each iteration in one compute pass, and seeding no longer waits for the GPU to read back the
  estimated release volume.
- A simulation step of the grid models takes 40-50 % less GPU time (3D depth-averaged model: 0.13
  instead of 0.22 ms per step with 12 800 particles, 0.21 instead of 0.42 ms with 96 000). The
  whole-grid center of mass sums the grid per 16x16 tile in parallel before the single-workgroup
  reduction (15 instead of 100-170 us per step); the 3D model deposits mass, horizontal and
  vertical momentum in one pass over the stencil; GPUs with float atomics skip the zero momentum
  of resting particles.
- The reference surface and the gully wall friction only run when `reference_surface_length` is at
  least the cell size; a smaller positive value logs a warning and leaves them off.
- The Python bindings release the GIL while they create, prepare, run or restore a simulation.
- The integer-atomic grid (WebGPU, or `integer_atomics`) sizes its fixed point units per run from
  the cell size and density instead of fixed 0.1 kg and 0.01 kg m/s: the u32 mass and i32 momentum
  ranges hold a 30 m deep flow over a cell at 100 m/s with a safety factor of 2. A particle then
  holds the same number of units at every cell size (about 1.2 million mass units for a 1 m release
  at 64 particles per cell); 5 m cells resolve 7.5e-5 kg and 0.015 kg m/s, and large cells no
  longer overflow the momentum range of fast, deep flows. Nodes lighter than one momentum unit per
  1 m/s count as empty, and the run logs the units a release particle holds. On the float GPU of
  this machine the integer grid now matches the float grid in all verification tests (similarity
  solution 3.5 % thickness error at 20 s on both).
- **Breaking:** `enable_particle_relaxation` is replaced by `particle_placement` (CLI
  `--particle-placement`): `random`, `relaxed`, `uniform-random` or `uniform-relaxed`. The uniform
  placements split every release cell into one equal-area stratum per particle and draw each
  particle in its own stratum, which removes most of the sampling noise of random seeding in the
  grid thickness; the relaxed ones run the relaxation afterwards. The default is now
  `uniform-relaxed` (before: random seeding with relaxation, now `relaxed`), so results change
  slightly. `enable_particle_relaxation: true` becomes `relaxed`, `false` becomes `random`. At 64
  particles per cell the thickness error of the similarity solution (3D) drops from 5.1 % to 3.5 %
  at 20 s, that of the dam break from 2.5 % to 2.0 %, and their profiles no longer wiggle; the
  energy line, curvature and rotation tests are unchanged. Crown line detection keeps `random`, its
  entry counts are tuned to it.
- **Breaking:** `slope_aspect` is now the direction the slope faces (downhill), as in GIS and
  avalanche bulletins: a north-facing slope is 0 degrees. It used to be the uphill bearing, 180
  degrees off. Flat cells stay -1.
- **Breaking:** `grid_mass` and `grid_momentum` now return f32 in kg and kg m/s on every GPU instead
  of raw quantized integers, so callers no longer divide by `MASS_FACTOR` and `MOMENTUM_FACTOR`.
- **Breaking:** `slab_thickness_factor` is now `release_thickness` in metres
  (`--release-thickness` in the CLI) and the old key is rejected. It is unset by default: rasters,
  arrays, stores and shapefile attributes keep their thickness, all other release areas get 1 m.
  If set, it replaces the thickness of every release cell, with a warning for sources that have
  their own; rasters and arrays used to ignore it. It must be above 0.01 m. Result stores keep it
  as `release_thickness`, NaN if unset.
- **Breaking:** `terrain-following` (model 0) is now a depth-averaged grid MPM like the
  curvilinear model, with gravity, hydrostatic pressure and basal friction on the grid and the
  curvature-corrected arc step on the particles, which snap onto the DEM. Velocities stay in the
  surface plane and are transferred as 2D vectors: the tangent velocity rotated into the horizontal
  plane, so their magnitude is the true speed but their components are not `dx/dt`. There is no z
  velocity: `fetch_particles_velocity_z` returns an error and Python `particles_velocity` is
  `(n, 2)` for this model. It runs about as fast as the curvilinear model.
- The particle arc step no longer adds the displacement twice per step.
- Curvilinear, terrain-following, 3D: basal friction now also acts below `velocity_threshold`, so
  Coulomb friction holds material at rest while the driving force is below yield, independent of
  the timestep.
- Curvilinear, terrain-following, 3D: slow particles no longer freeze permanently. They rest after
  20 consecutive steps below `velocity_threshold` and are reactivated once the grid speed exceeds
  twice the threshold. Resting particles keep depositing mass but do not move.
- Curvilinear, terrain-following, 3D: the simulation also stops (`AT_REST` flag) once 99% of the
  particles rest or are stopped. The 40-step no-new-cells criterion is unchanged.
- Curvilinear, terrain-following, 3D: the CFL timestep follows the current maximum of
  `v + sqrt(g h)` instead of the run's all-time maximum, so dt grows again once the flow slows down.
- Curvilinear, terrain-following, 3D: the CFL wave speed uses the bed-normal gravity `g cos(theta)`
  instead of `g`.
- Curvilinear, terrain-following, 3D: grid nodes whose 3x3 neighbourhood holds no mass skip the
  grid update.
- Terrain-following, 3D: particles stopped for good no longer deposit their last velocity.
- P2G skips atomic adds of zero momentum, which removes most atomics of resting particles.
- Default `batch_compute_steps` is 50 (was 200).
- Default `cfl` is 0.9 (was 0.5).
- The no-new-cells stop window spans the steps the fastest material needs to travel
  `no_new_cells_travel` cells (CLI `--no-new-cells-travel`, default 65), i.e. round(65 / cfl)
  and at least 10 steps: 72 at CFL 0.9 instead of a fixed 40.
- Zarr store format 0.2.0, older stores are rejected on open. The native and browser writers
  now share one layout (`data_processor::store_schema`), so browser exports open everywhere.
  - `y` ascends with the rows. It was reversed against the data, so label based selection and
    plots in xarray were mirrored north-south. Row 0 of every grid is the south edge.
  - `x`/`y` (and `Dem::x`/`y`) are cell centers in float64. They spanned edge to edge, up to
    half a cell off.
  - Every setting is stored per run, named as in the settings (`mu` is now
    `friction_coefficient`, `xsi` is `drag_coefficient`), plus `release_volume_m3` (was a
    scenario attribute), `final_timestep`, `simulated_time`, `stop_flags`, `number_particles`,
    `created_at`, `software_version` and the per-step `time`.
  - Unwritten float values are NaN and integers 4294967295 instead of 0.
  - Scenarios have no fixed run or timestep capacity. Longer runs were silently cut off.
  - Run values share chunks of 1024 runs instead of one file each.
  - `run` and `timestep` have no coordinate arrays, `release_area` is float32, blosc uses
    zstd level 3 with byte shuffle.
  - CF: `Conventions`, valid `standard_name`s, `flag_values`/`flag_masks`, and a `spatial_ref`
    variable with `grid_mapping` when the CRS is known.
  - Saves are locked per store and survive crashes: arrays are written first and a run only
    counts once `number_of_runs` is replaced atomically.
- `travel_length` and `travel_angle` skip steps without a center of mass record. They were NaN
  and 0 for every run since slot 0 is unused, and earlier inflated by a jump to the DEM origin.
  They are NaN when the center of mass is disabled.
- Scenario names hash the release areas that were actually run. The hash covered only releases
  passed as arrays, so every release from a file got the same one. It uses the stable DEM
  hasher, so it no longer depends on the Rust version. Site hashes change with the coordinates.
- The center of mass records carry the simulated time, stored as `time` in the result stores.
- Holes in outline polygons are no longer part of the region of interest. They were filled.
- `release_max_elevation` now limits the release areas. It had no effect before, cells above it
  were released.
- MPMDAC: the plastic compaction strain had the wrong sign, so compaction enlarged the particle
  volume in the internal force instead of shrinking it. Peak speeds drop by about 10 % at the
  default `bulk_modulus`.
- Sliding block: the timestep follows the CFL condition. It stayed at the value of the first step,
  so particles could move several cells per step. Runs now take about three times as many steps,
  and the `particle-simulation` crown line detection is affected as well.
- Sliding block: the fixed velocity damping of 1 % per step is gone. It depended on the timestep and
  shortened the runout: the energy line benchmark is now 5 m from its reference, not 307 m.

### Fixed

- GeoTIFF DEMs written by GDAL keep their no-data cells out of the simulation. The no-data tag
  (42113) is an ASCII string such as `"-9999"`, which was read as a number and ignored, so the
  cells counted as elevations of -9999 m and the flow fell off a 12 km cliff at the edge of the
  data (peak velocities up to 10^12 m/s on the Vals DEM). Elevations below -1000 m in a file
  without the tag are treated as no data too, with a warning.
- Terrain-following and 3D particles next to no-data cells are stopped there instead of being
  thrown across the grid. Bilinear sampling of a footprint that holds a NaN texel is undefined
  and returned NaN or degenerate normals and curvatures. The terrain analysis marks every texel
  whose normal or curvature touches missing data in the w channel of the terrain geometry
  texture (the unused profile curvature before), so the normal sample the particle needs anyway
  tells whether its footprint is valid, at no extra texture reads. Particles stopped at missing
  data also carry `out_of_dem_data` in every grid model, not only in the sliding block model.
- Release areas never include cells without elevation data, so the released volume and mass
  are always finite. The terrain-based release estimation compared NaN slopes, elevations and
  roughnesses with its thresholds, which is always false, so every no-data cell became a release
  cell with a NaN mass (62 % of the Vals DEM instead of 16 %). Release areas from files or arrays
  lose cells with a non-finite thickness or without valid terrain in or next to them, with a
  warning that gives their number.
- The flow front no longer stalls behind a steep wall on GPUs with float atomics when particles
  are light (many particles per cell, thin release margins). The tile-sorted P2G still rounded
  every contribution to 0.1 kg and dropped those that rounded to zero, and the grid treated nodes
  below 10 g as empty, so particles at the margin gathered zero velocity from their outer stencil
  nodes and lost a few percent of their speed every step. Float-atomic devices now use the direct
  P2G and treat only massless nodes as empty. The similarity solution test of the 3D model at 64
  particles per cell drops from 15.2 % to 5.1 % thickness error at 20 s, and centre-of-mass
  runouts no longer depend on the particle count.
- The Linux wheel imports on systems with an older glibc than the CI runner, e.g. Ubuntu 24.04. It
  is built in the manylinux_2_28 container and runs from glibc 2.28 on.
- Errors of the swissALTI3D tile manager now say what went wrong instead of only "Failed to create
  tile manager", also when the tiles were fetched for an existing manager.
- The simulation runs in Chrome again. The center of mass shader failed WGSL uniformity validation
  there, which Firefox does not enforce.
- The biggest-blob center of mass no longer risks reading stale blob labels or masses. Its phases
  only synchronized workgroup memory, not the storage buffers they hand over.
- GPUs with float atomics no longer produce NaN velocities on empty grid nodes in the curvilinear,
  MPMDAC and sliding block models, and show the particle height jitter again.
- The curvilinear model no longer produces NaN when the flow reaches the outermost grid nodes on
  GPUs that evaluate 0/0 strictly.
- Repeated GPU evaluations no longer grow GPU memory until the driver reports `Out of Memory`.
  `evaluate` records its passes into one command encoder instead of about 30 submissions, and the
  chamfer buffers are allocated once per grid instead of on every call. The particle relaxation
  records its 30 iterations the same way and reuses its buffers while the grid and particle count
  stay the same.
- Creating a simulation or a headless render context no longer leaves 16 MB of GPU memory behind
  after it is dropped. Only the primary backends (Vulkan, Metal, DX12, WebGPU) are used; the unused
  OpenGL backend caused this.

## [0.2.0] - 2026-05-20

### Added

- Particle interactions with a grid based flow height and resulting pressure force
- Criterion benchmark
- Internal friction angle as threshold for pressure force
- samosAT friction model is useful now with particle interaction enabled
- ESRI ASCII support

## [0.1.0] - 2026-05-04

### Added

- **Core:** Block avalanche model supporting:
  - Curvature effects.
  - Friction models: Coulomb, Voellmy, and VoellmyMinShear.
- **Bindings:** Python bindings for integration into data science workflows.
- **Web:** WASM build and a browser-based frontend.
- **CLI:** Command-line interface for batch processing simulation files.
