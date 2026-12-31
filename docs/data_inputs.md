# Data Inputs and Zarr Stores

## Zarr stores

Stores follow the layout in `data_processor::store_schema`, written by `data_processor::output` natively and by
`data_processor::zarr_writer` in the browser. New runs are saved only to stores of the current `avalanchers_format`
(0.4.0); stores of formats 0.2.0 and 0.3.0 can still be read and used as inputs, others are rejected:

```
<store>.zarr/
  <site>/            # group, one per site
    dem, x, y        # arrays: the terrain of the site
    <scenario>/      # group, one per scenario
      release_area   # array: the release areas of the scenario
      outline        # array (y, x), optional: the mapped outline the runs are evaluated against
      peak_flow      # (run, field, y, x): peak_flow_velocity, peak_flow_thickness, see below
      trajectory     # (run, quantity, timestep): center_of_mass_x, center_of_mass_y, time, see below
      run_values     # (run, value): every scalar of a run, see below
```

`run_values` holds the results, provenance and every setting of a run as one row: `travel_length_2d`,
`travel_length_3d`, `travel_vertical_drop`, `travel_angle` (the center-of-mass trajectory), `release_volume_m3`,
`created_at`, `run_label`, `friction_coefficient`, `cfl` and so on. Its attribute `values` names column `i` and gives the
data type and attributes to read it with. `AvalanchersScenario.dataset` unpacks it into one `(run)` variable per value,
so code reads `ds["friction_coefficient"]` whatever the format, and `AvalanchersScenario.run_value(name)` reads a single
one. Keeping the values in one array keeps a saved run at about 30 files, which matters on network filesystems; format
0.2.0 stored one array per value (about 160 files per run).

`peak_flow` holds the float16 grids of a run as two fields, `peak_flow_velocity` (m/s) and `peak_flow_thickness` (m);
its attribute `fields` names field `i` and gives its attributes. `trajectory` holds the center-of-mass track of a run as
three float32 rows: `center_of_mass_x`, `center_of_mass_y` (m) and `time` (s), indexed by step and NaN where a step has
no record (all NaN without `enable_center_of_mass`); its attribute `quantities` describes the rows the same way.
`AvalanchersScenario.dataset` unpacks both into one `(run, y, x)` variable per grid and one `(run, timestep)` variable
per series, as format 0.3.0 stored them. A run's grids are one chunk, and so is its trajectory (up to 8192 steps).

Chunk keys use `.` as separator (`peak_flow/c.0.0.0.0`), so each chunk is one file and needs no directories of its own;
formats 0.2.0 and 0.3.0 use `/` (`c/0/0/0`). A new site with one run is 25 files in 14 directories, and each further run
of a scenario adds two files.

The `run` dimension grows in blocks, so only the first `number_of_runs` entries (a scenario attribute) are runs;
`AvalanchersScenario.dataset` already cuts it to those. `x` and `y` are cell centers. Each save locks its site in the
file `<store>.zarr.locks/<site>.lock` next to the store, so several processes can write to one store and saves to
different sites go ahead side by side; creating the store locks `<store>.zarr.lock`. On a cluster filesystem the locks
only hold across nodes if it supports `flock` across nodes (e.g. Lustre mounted with `flock`, not `localflock`). A
process that is the only one saving to its sites can skip the site locks with `sim.site_locks = False` (Rust
`Simulation::set_site_locks`, `Output::without_site_locks`), which saves opening and locking a file per save; two
unlocked writers of one site can lose runs.

`sim.save_inputs(path)` writes the site and scenario a save would write to (DEM, release area, outline) without a run,
once the release areas are computed (after `sim.store_initial_state()`); the runs saved later only add their chunks.
`sim.save_inputs_in_background(path)` does the same on the writer thread of the site, ahead of its runs queued later.

`sim.save_in_background(path, label=...)` saves on a background thread: it returns once the results are read from the
GPU, so the next run can start while a slow (network) filesystem is written. Its `result()` waits and returns what
`sim.save` returns; `sim.wait_for_saves()` waits for all queued saves.

An ensemble (`sim.set_ensemble`) is saved with `sim.save_ensemble(path, labels=[...])`: every member becomes a run of
the scenario with its friction parameters, in member order (`result["runs"]` holds their run ids), as one save that
stores all members or none. It reads the results from the GPU at once, updates the scenario once and compresses the
members' chunks side by side on all cores, so it is much faster than `sim.member(k).save(...)` per member.
`sim.save_ensemble_in_background(path, labels=[...])` does the same on the writer thread while the next ensemble runs.

See [model conventions](model_conventions.md#center-of-mass-travel-metrics) for how the travel metrics are computed.

### Grid orientation

Grids keep row 0 at the south edge, so `y` ascends with the rows, in the store as well as in arrays such as
`sim.peak_velocity`. Formats that list the north row first are flipped when they are read and written, see
`sim.write_asc`. Use `.sortby("y", ascending=False)` on an xarray dataset before exporting it as a north-up raster.

### Stores as inputs

In the settings, `dem_path` accepts `<store>.zarr`, `<store>.zarr/<site>` or
`<store>.zarr/<site>/<scenario>`; a site or scenario can be named in full, without its hash, or by its hash, and may be
left out if it is the only one. The release areas of the selected scenario are used too, unless `release_areas_path` is
set, which can point into a store as well, or `release_area_fraction` is set and no scenario was named. A site with
several scenarios is an error unless one is named or another release is set; a site with none gets calculated release
areas and a warning. Saving into the same store continues the scenario.

```json
{ "dem_path": "avalanchers.zarr/avaWog/avaWogreleaseTexture" }
```

### Browser decoding

Directory uploads use the browser's `webkitdirectory` support, so the whole store folder has to be selected
(dropping the folder onto the drop zone works as well).

Chunks are decoded by the WASM build. The blosc codec (zstd compressor, with the byte-shuffle or bitshuffle
filter) is implemented in pure Rust in `data_processor::blosc`, using [`ruzstd`](https://crates.io/crates/ruzstd)
rather than the C `zstd` bindings, because `zstd-sys` needs a clang cross-compiler to target
`wasm32-unknown-unknown`. Half precision (`float16`) arrays are widened to `f32` when read.

## Release areas

`release_areas_path` also accepts a polygon shapefile (`.shp`) in the coordinate system of the DEM, native and Python
only. All its features are rasterized onto the DEM grid: cells whose center lies inside a polygon release, holes stay
free. As in AvaFrame, the thickness of each feature comes from its `thickness` or `d0` attribute, either all features
or none must have one, and features must not overlap. Without these attributes the thickness is 1 m.

`release_thickness` (m, unset by default) replaces the thickness of every release cell, whatever the release source,
and logs a warning if that source has a thickness of its own.

`release_swe` (kg/m², the same as mm of water, unset by default) can be set instead of `release_thickness`; setting
both is an error. It must be positive, and `release_swe / density` must be above 0.01 m. It is the mass per horizontal
area, so a release cell holds `release_swe * cell_size²` of snow whatever its slope, while `release_thickness` is
measured normal to the slope.

## Friction maps

The DAMPM global model (`dampm-global-cartesian`) can read its basal friction parameters per cell:
`sim.set_friction_map(friction_coefficient, drag_coefficient)` takes two `(height, width)` float32 arrays in the
DEM's grid orientation (or `None` for either). A cell with a value replaces the `friction_coefficient` (mu) or
`drag_coefficient` (xi, m/s²) setting there; NaN cells and a map that is not given keep the setting. The values are
read on the grid nodes and, for detached particles, at their landing position. Calling it without maps removes the
map. Other models reject a friction map when they are prepared.

Changing the values of a map keeps a stored initial state, so an ensemble can place copies of a terrain side by side
on one grid, separated by a few cells of missing DEM data (NaN), and give every copy its own parameters (see
`validation/brienz_benchmark2.py`). Saved runs record the scalar settings, not the map.
