# Model Conventions

## DAMPM curvilinear velocity convention

The DAMPM curvilinear solver (`curvilinear`, `curvi`) stores horizontal velocities `(dx/dt, dy/dt)`. Gravity,
pressure and friction use the full surface metric, including its cross term.
APIC transfers preserve affine velocity variations between particles and grid.
Geometric transport along curved terrain is always included.
`enable_curvature` controls the additional centripetal basal normal load;
the alpha-line energy benchmark disables that load correction to match its
reference assumption.
`enable_weak_pressure` (default off) takes the hydrostatic pressure gradient
from the MPM weak form, `m_i grad h = -sum_p m_p h_p / 2 grad N_i(x_p)`, in an
extra particle pass after P2G instead of the centred difference of the nodal
thickness. The small mass of a thin front node then receives the full push of
the particles behind it; on the dam break benchmark the front moves about 5 m
closer to the analytic solution at 5 m cells.
Particle xyz velocities reconstruct the vertical component from the terrain
slope; xy velocities and grid momentum are horizontal components. Analytical
comparisons convert these to surface-distance velocities where needed.

## DAMPM terrain-following velocity convention

The DAMPM terrain-following model (`terrain-following`, `terrain`) stores velocities in the surface plane: the 3D
tangent velocity rotated into the horizontal plane by the rotation that takes the
bed normal to z. The norm of `particles_velocity` is therefore the true speed, but
unlike curvilinear velocities the components are not `(dx/dt, dy/dt)`. A particle
reaching a differently inclined bed loses the velocity component normal to it, so
flows are deflected by side walls instead of running up them. There is no z velocity:
`particles_velocity` is `(n, 2)` and `fetch_particles_velocity_z` returns an
error. The DAMPM global model (`global`) carries the full Cartesian vector instead, at a higher cost; see [the DAMPM global model](dampm_global.md).

## Simulation timing

`SimInfo.elapsed_time` is particle time after the executed step; `SimInfo.dt`
is the next timestep. `SimInfo.grid_elapsed_time` timestamps the deposited
grid mass/momentum snapshot before that step's advection. Verification uses
the snapshot time and applies numerical regression guardrails instead of
treating successful execution as numerical acceptance.

## Curvature benchmark

The curvature benchmark reuses the energy-line parabola and release, compares
curvature-on/off runout against an analytical integrating-factor solution, and
plots the curved energy line. Run it with
`.venv\Scripts\python.exe verification\run_curvature_test.py`, or use
`verification\run_all_tests.py --tests curvature`. It is included in the full
curvilinear/Coulomb verification suite; other comparison configurations explicitly
skip this benchmark.

## Center-of-mass travel metrics

The center-of-mass shader accumulates horizontal `travel_length_2d`, `travel_length_3d`,
`travel_vertical_drop` and travel angle during each simulation step. These values live in the existing `SimInfo`
buffer and arrive with its normal batch readback: no post-simulation shader or additional metrics buffer is needed.
Both lengths sum the distances between consecutive valid center-of-mass records, in metres; the 3D length includes
elevation changes, not just the net vertical drop. Invalid slots remain NaN and are skipped across gaps.
Without valid records all metrics are NaN; a stationary trajectory has zero lengths and angle. The travel angle
still uses horizontal length and the first-to-last valid elevation drop (negative for a net rise).
`run_summary` (including Python) uses the already-read simulation info, without a trajectory readback.
Saves read the center-of-mass records only for coordinates and timestamps and add the DEM origin on the CPU.
All four metrics are saved in native and browser Zarr stores; appending
to an older native store adds missing length columns with NaN for prior runs; existing `travel_length` columns
are not renamed automatically. New summaries and saves use `travel_length_2d` only for horizontal length.
GPU parity tests require exact coordinates
and timestamps, each length within `1e-4 + 1e-4 * abs(CPU length)` and angle within `0.001` degrees.

## Active tiles

The DAMPM global model runs its grid passes (grid reset, grid physics and the
center-of-mass partial sums) only on the 16x16-cell tiles that hold particles,
`enable_active_tiles` (default true). Every step starts with two small passes
(`active_tiles.wgsl`):
- `mark_active_tiles` flags the tiles within 2 cells of each particle's cell;
- `build_active_tiles` lists the flagged tiles and those flagged in the last
  step.

The tiled passes are then dispatched indirectly over that list. A tile stays
listed one step after its particles left, so the reset clears what they
deposited. Every node a particle deposits on or gathers from therefore lies in
a listed tile, and every other node holds no mass or momentum.

The first step of a run uses the whole grid, which clears a grid left by an
earlier run. The results are the same as with the whole grid, bit for bit for a
single run. Only `GridVelocity` and `GridVelocityZ` keep stale values outside
the listed tiles, where nothing reads them.

The tiled grid physics and the grid-to-particle pass that marks the tiles bind
16 storage buffers each, so the device is requested with up to 16 per stage. On
GPUs that allow fewer, the passes fall back to the whole grid.

`profile_gpu_passes` times every pass with GPU timestamp queries (Python
`sim.gpu_pass_times`; the run logs a table at info level). It runs each
dispatch in its own compute pass, which adds some overhead.

## Ensembles

An ensemble runs K variants of one simulation together: same DEM, terrain
analysis and seeded release, but its own friction coefficient mu and drag
coefficient xi per member. Only the DAMPM global model supports it.

```python
sim.store_initial_state()
sim.set_ensemble(friction_coefficient=mus, drag_coefficient=xis)
sim.restore_initial_state()
sim.run()
for k in range(sim.ensemble_size):
    member = sim.member(k)
    member.sim_info.flags, member.run_summary(), member.evaluate()["iou"]
member.save("out.zarr", label=f"mu={member.friction_coefficient}")
sim.ensemble_peak_flow_thickness  # (K, height, width)
sim.set_ensemble()  # back to single runs
```

Every member has its own grid, particles, simulation info (time step,
simulated time, stop flags, center-of-mass travel) and active-tile list, and
the members are integrated in the same dispatches, with the member index as the
workgroup z coordinate. Each member stops by its own criteria, and the run ends
when all have stopped. A member's results equal those of the single run with
its parameters, bit for bit with integer atomics within the limits described
under [Repeatability](#repeatability) (with float atomics, the order of the
additions differs as between any two runs). The single run is the
ensemble of one, with the same buffers and dispatches as before.

Per-member values (`MemberParameters`) fall back to the settings where they
are NaN, and a friction map cell overrides both. The single-run getters
(`peak_*`, `evaluate`, `save`, `run_summary`, `sim_info`, ...) raise for K > 1;
read through `sim.member(k)` or the `ensemble_*` properties instead.

Buffer layout: each per-run buffer holds K slices, member-major, with a stride
of `grid_shape.x * grid_shape.y` nodes for the grid and
`SimInfo.particle_stride` (the release particle count) for the particles. On
the 5 m Brienz DEM a member takes about 3.5 MB, so 250 members need about
0.9 GB; the host checks the size against the device's buffer limits.

Not supported with K > 1: entrainment, the forest model, the weak-form
pressure, the biggest-blob center of mass and `enable_timestep_data`.
Seeding and relaxation run once; `restore_initial_state` copies the stored
particles into every member. `validation/brienz_benchmark2.py` runs its 1000
parameter pairs as ensembles of 250 (`--ensemble-size`) and writes one row per
run to `runs.csv`.

### Repeatability

With float atomics no two runs are bit-identical. With integer atomics a run or
ensemble repeats bit for bit, except on NVIDIA GPUs with Vulkan once a process
has stepped for about 3 s. From then on, later ensembles can differ from
earlier ones with the same parameters, and members from their single runs. A run
that is stepping at that moment can change partway.

The sums of the grid are not the cause. The driver most likely recompiles busy
shaders in the background and swaps the new versions in one by one. They fuse
other multiplications and additions into one rounding (`a * b + c`), which
Vulkan allows. Measured on an RTX 2080 with driver 616.92:

- The first difference came after 2.8 to 5.7 s of stepping, for 1 to 250
  members and 500 to 31,000 steps. Idle time did not count. Some processes
  later returned to the first results, others kept the new ones.
- It does not depend on the particle sort or the active tiles.
- Between two processes that each ran the 1000 Brienz runs in ensembles of 250,
  the first 500 runs were identical and the other 500 differed. The peak fields
  of a run differed by at most 0.3 % (relative L2 norm), and 0.006 % of the flow
  cells by more than 0.1 m. Rounding can grow locally: single cells differed by
  up to 2.4 m and 1.7 m/s. The outline at 0.1 m changed by at most 0.02 % of its
  cells.

This is about the difference between the float and the integer grid or less, so
it matters for bit-for-bit comparisons, hashes and single cells, not for the
statistics of an ensemble. For exact repeats:

- compare runs from the first 2 to 3 s of stepping of a process, and split
  longer sweeps over several processes, or
- use DX12 (`WGPU_BACKEND=dx12`), where no change showed up in 40 s of
  stepping, but the ensembles took more than twice as long.

Building the pipelines again at intervals only makes the change rarer.
Forbidding the fused operations (SPIR-V `NoContraction`) removed it, for about
1 % more time per step and slightly different results. It is not used, because
neither WGSL nor naga can express it and the shaders would have to bypass wgpu's
own compilation.

## Benchmarks

`cargo bench -p simulation`

Computation time of the DAMPM terrain-following, global and curvilinear models on the
avaWog test case, a full run until the simulation stops by itself:

`cargo bench -p simulation --bench model_benchmark`

Append `-- dampm-terrain-following` (or `dampm-global-cartesian`, `dampm-curvilinear`) to run one model only.
Criterion reports the change against the previous run and writes HTML reports to
`target/criterion`.
