// Chamfer distance between the simulated cells (passing the thresholds of
// evaluation_params, see evaluation_mask.wgsl)
// and the region-of-interest bitmask, in three kernels sharing this module:
// - chamfer_prepare: seeds the nearest-neighbor fields. Per cell, both fields
//   store the cell's own coordinates if it is a seed (region_of_interest bit
//   set, respectively a simulated cell), NO_SEED otherwise.
// - chamfer_flood: one pass of the jump flooding algorithm (Rong & Tan, "Jump
//   Flooding in GPU with Applications to Voronoi Diagram and Distance
//   Transform") on both nearest-seed fields. The run method dispatches this
//   kernel once per step size, with chamfer_params.step going n/2, n/4, ..., 1
//   for n the next power of two >= the larger grid dimension. The fields are
//   read from the snapshot buffers written by the previous pass, so every
//   invocation sees a consistent state and the result is the exact
//   nearest-seed Voronoi.
// - chamfer_reduce: accumulates the raw sums (sum/count of simulated cells to
//   their nearest region-of-interest cell and vice versa) into the unified
//   evaluation result buffer. Runs as a single workgroup with a strided loop,
//   so no atomics are needed. Dispatch exactly one workgroup; the CPU combines
//   the sums into the chamfer distance in metres (not normalized).
//   Release cells are left out of the sums, since they lie in both masks by
//   construction and would dilute the mean with the release area fraction.
//   They remain seeds, so a flow that never leaves the release area still
//   gets a finite distance from the region of interest beyond it.

struct ChamferParams {
    step: u32,
    _padding_a: u32,
    _padding_b: u32,
    _padding_c: u32,
}

// The first 32 bytes of the unified evaluation result buffer hold the mass
// movement counts written by the evaluate shaders; the chamfer sums follow.
struct ChamferDistanceResult {
    _evaluation_counts: array<u32, 8>,
    sum_sim_to_roi: f32,
    count_sim: f32,
    sum_roi_to_sim: f32,
    count_roi: f32,
    // 1 if the mask has any seed cell (release cells included), 0 otherwise
    roi_seeded: u32,
    sim_seeded: u32,
}

const NO_SEED: u32 = 0xFFFFFFFFu;
// must match RELEASE_THICKNESS_THRESHOLD in lib.rs and initialize_particles.wgsl
const RELEASE_THICKNESS_THRESHOLD: f32 = 0.01;
const MAX_DISTANCE_SQUARED: i32 = 2147483647;
const WG_SIZE: u32 = 256u;

@group(0) @binding(1) var<uniform> chamfer_params: ChamferParams;
@group(0) @binding(2) var<storage, read> grid_peak_flow_thickness: array<f32>;
@group(0) @binding(3) var<storage, read> region_of_interest: array<u32>;
@group(0) @binding(4) var<storage, read_write> chamfer_nearest_roi: array<vec2u>;
@group(0) @binding(5) var<storage, read> chamfer_nearest_roi_snapshot: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> chamfer_nearest_sim: array<vec2u>;
@group(0) @binding(7) var<storage, read> chamfer_nearest_sim_snapshot: array<vec2u>;
@group(0) @binding(8) var<storage, read_write> chamfer_result: ChamferDistanceResult;
@group(0) @binding(9) var<storage, read> release_areas: array<f32>;
@group(0) @binding(10) var<uniform> evaluation_params: EvaluationParams;
@group(0) @binding(11) var<storage, read> grid_peak_velocity: array<f32>;

fn bit_is_set(word: u32, index: u32) -> bool {
    return (word & (1u << (index % 32u))) != 0u;
}

fn distance_squared(cell: vec2i, seed: vec2i) -> i32 {
    let d = seed - cell;
    return d.x * d.x + d.y * d.y;
}

fn cell_distance(cell: vec2u, seed: vec2u) -> f32 {
    return length(vec2f(seed) - vec2f(cell)) * sim_settings.cell_size;
}

@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D, 1)
fn chamfer_prepare(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= sim_settings.grid_shape.x || id.y >= sim_settings.grid_shape.y {
        return;
    }
    let idx = xy_to_idx(id.xy);
    let no_seed = vec2u(NO_SEED);

    chamfer_nearest_roi[idx] = select(no_seed, id.xy, bit_is_set(region_of_interest[idx / 32u], idx));
    chamfer_nearest_sim[idx] = select(
        no_seed,
        id.xy,
        is_simulated_cell(idx),
    );
}

@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D, 1)
fn chamfer_flood(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= sim_settings.grid_shape.x || id.y >= sim_settings.grid_shape.y {
        return;
    }
    let cell = vec2i(id.xy);
    let step = i32(chamfer_params.step);
    let idx = xy_to_idx(id.xy);

    var best_roi = chamfer_nearest_roi_snapshot[idx];
    var best_roi_d = select(distance_squared(cell, vec2i(best_roi)), MAX_DISTANCE_SQUARED, best_roi.x == NO_SEED);
    var best_sim = chamfer_nearest_sim_snapshot[idx];
    var best_sim_d = select(distance_squared(cell, vec2i(best_sim)), MAX_DISTANCE_SQUARED, best_sim.x == NO_SEED);

    for (var dy = -step; dy <= step; dy = dy + step) {
        for (var dx = -step; dx <= step; dx = dx + step) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let n = cell + vec2i(dx, dy);
            if n.x < 0 || n.y < 0 || n.x >= i32(sim_settings.grid_shape.x) || n.y >= i32(sim_settings.grid_shape.y) {
                continue;
            }
            let nidx = u32(n.y) * sim_settings.grid_shape.x + u32(n.x);

            let neighbor_roi = chamfer_nearest_roi_snapshot[nidx];
            if neighbor_roi.x != NO_SEED {
                let d = distance_squared(cell, vec2i(neighbor_roi));
                if d < best_roi_d {
                    best_roi_d = d;
                    best_roi = neighbor_roi;
                }
            }

            let neighbor_sim = chamfer_nearest_sim_snapshot[nidx];
            if neighbor_sim.x != NO_SEED {
                let d = distance_squared(cell, vec2i(neighbor_sim));
                if d < best_sim_d {
                    best_sim_d = d;
                    best_sim = neighbor_sim;
                }
            }
        }
    }

    chamfer_nearest_roi[idx] = best_roi;
    chamfer_nearest_sim[idx] = best_sim;
}

var<workgroup> wg_partial: array<vec4f, WG_SIZE>;

@compute @workgroup_size(WG_SIZE, 1, 1)
fn chamfer_reduce(@builtin(local_invocation_index) li: u32) {
    let num_cells = sim_settings.grid_shape.x * sim_settings.grid_shape.y;

    // x: sum_sim_to_roi, y: count_sim, z: sum_roi_to_sim, w: count_roi
    var partial = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var i = li; i < num_cells; i = i + WG_SIZE) {
        if release_areas[i] > RELEASE_THICKNESS_THRESHOLD {
            continue;
        }
        let simulated = is_simulated_cell(i);
        let reference = bit_is_set(region_of_interest[i / 32u], i);

        if simulated {
            let seed = chamfer_nearest_roi[i];
            if seed.x != NO_SEED {
                partial.x = partial.x + cell_distance(idx_to_xy(i), seed);
            }
            partial.y = partial.y + 1.0;
        }
        if reference {
            let seed = chamfer_nearest_sim[i];
            if seed.x != NO_SEED {
                partial.z = partial.z + cell_distance(idx_to_xy(i), seed);
            }
            partial.w = partial.w + 1.0;
        }
    }
    wg_partial[li] = partial;
    workgroupBarrier();

    // tree reduction of the per-thread partial sums
    var stride_size = WG_SIZE / 2u;
    loop {
        if li < stride_size {
            wg_partial[li] = wg_partial[li] + wg_partial[li + stride_size];
        }
        workgroupBarrier();
        if stride_size == 1u {
            break;
        }
        stride_size = stride_size >> 1u;
    }

    if li == 0u {
        chamfer_result.sum_sim_to_roi = wg_partial[0].x;
        chamfer_result.count_sim = wg_partial[0].y;
        chamfer_result.sum_roi_to_sim = wg_partial[0].z;
        chamfer_result.count_roi = wg_partial[0].w;
        // after flooding every cell holds a seed iff the mask has one
        chamfer_result.roi_seeded = select(0u, 1u, chamfer_nearest_roi[0].x != NO_SEED);
        chamfer_result.sim_seeded = select(0u, 1u, chamfer_nearest_sim[0].x != NO_SEED);
    }
}

// import evaluation_mask.wgsl;
// BEGIN evaluation_mask.wgsl
// Simulated-avalanche mask shared by the evaluation shaders. A cell belongs to
// the simulated avalanche when its peak flow thickness reaches
// evaluation_params.min_peak_flow_thickness and its peak velocity reaches
// evaluation_params.min_peak_velocity. The peak fields themselves are never
// modified, so a stored run can be re-evaluated with other thresholds.
//
// The peak fields hold one grid per ensemble member (ensemble.wgsl);
// evaluation_params.member selects the evaluated one, 0 for a single run.
//
// The importing shader declares the evaluation_params uniform
// (EvaluationParams) and the grid_peak_flow_thickness / grid_peak_velocity
// storage buffers at its own binding slots, and imports sim_settings.wgsl.

struct EvaluationParams {
    min_peak_flow_thickness: f32,
    min_peak_velocity: f32,
    member: u32,
    _padding: u32,
}

// index of cell idx of the evaluated member in the peak fields
fn peak_index(idx: u32) -> u32 {
    return evaluation_params.member * sim_settings.grid_shape.x * sim_settings.grid_shape.y + idx;
}

fn is_simulated_cell(idx: u32) -> bool {
    let i = peak_index(idx);
    return grid_peak_flow_thickness[i] >= evaluation_params.min_peak_flow_thickness
        && grid_peak_velocity[i] >= evaluation_params.min_peak_velocity;
}

// END evaluation_mask.wgsl
// import constants.wgsl;
// BEGIN constants.wgsl
// Shared constants without dependencies.
const WG_SIZE_2D: u32 = 16u;

const g: f32 = 9.81;

// END constants.wgsl
// import sim_settings.wgsl;
// BEGIN sim_settings.wgsl
// Simulation settings uniform (group 0, binding 0) and the values derived from
// it. Must mirror the Rust POD layout of SimSettings.

// TODO precompute often used values on the cpu and pass them as uniforms to avoid redundant calculations on the gpu

struct SimSettings {
    num_steps: u32,
    model_type: u32,
    friction_model: u32,
    released_particles_per_cell: u32,
    grid_shape: vec2u,
    world_size: vec2f,
    snow_density: f32,
    release_thickness: f32,
    friction_coefficient: f32,
    drag_coefficient: f32,
    n0: f32,
    i0: f32,
    mu0: f32,
    mu2: f32,
    grain_diameter: f32,
    internal_friction_angle: f32,
    basal_friction_angle: f32,
    cfl: f32,
    cell_size: f32,
    min_slope_angle: f32,
    max_slope_angle: f32,
    min_elevation: f32,
    velocity_threshold: f32,
    roughness_threshold: f32,
    flags: u32,
    release_max_elevation: f32,
    peak_flow_thickness_threshold: f32,
    // MPMDAC constitutive model (must mirror the Rust POD layout)
    constitutive_model: u32,
    shear_modulus: f32,
    hardening_modulus: f32,
    // MPMDAC compressibility; bulk_modulus 0 = incompressible
    bulk_modulus: f32,
    compaction_pressure: f32,
    // stop once total momentum < fraction * its peak; 0 disables (curvilinear)
    momentum_stop_fraction: f32,
    // front travel in cells covered by the no-new-cells stop window
    no_new_cells_travel: f32,
    // Gaussian width (m) of the curvilinear reference surface; 0 disables it
    reference_surface_length: f32,
    // snow water equivalent (kg/m2) of the release cells; NaN if unset
    release_swe: f32,
    // 3D lift-off: terminal velocity (m/s) of the quadratic air drag in
    // flight; 0 disables the drag
    flight_terminal_velocity: f32,
    // forest model (forest.wgsl), read only with SIM_FLAG_FOREST
    forest_drag_coefficient: f32,
    forest_trunk_diameter: f32,
    forest_crown_diameter: f32,
    forest_tree_height: f32,
    forest_modulus_of_rupture: f32,
    forest_decay_coefficient: f32,
    forest_release_max_cover: f32,
    // entrainment (entrainment.wgsl), read only with SIM_FLAG_ENTRAINMENT by
    // the DAMPM global model: erosion energy e_b (J/kg), density (kg/m3) and
    // uniform depth (m) of the erodible snow cover
    erosion_energy: f32,
    entrainment_density: f32,
    entrainment_thickness: f32,
    // entrainment rate law (EntrainmentModel): 0 erosion energy, 1 excess
    // shear stress, 2 velocity-proportional, with their parameters tau_c (Pa),
    // k (s/m) and kappa (-)
    entrainment_model: u32,
    critical_shear_stress: f32,
    shear_erosion_coefficient: f32,
    entrainment_velocity_coefficient: f32,
    // k-epsilon basal friction (friction.wgsl, friction model 6): turbulence
    // constant c_mu and the fraction of the Coulomb work producing k
    k_epsilon_c_mu: f32,
    k_epsilon_contact_production: f32,
    // simulated time (s) at which the run ends; 0 disables it
    max_time: f32,
    // seed of the random particle positions (SimSettings::particle_seed)
    particle_seed: u32,
};

@group(0) @binding(0) var<uniform> sim_settings: SimSettings;

// SimFlags::WEAK_PRESSURE (settings.rs): the weak-form pressure pass
// deposits grid forces (p2g_weak_pressure.wgsl)
const SIM_FLAG_WEAK_PRESSURE: u32 = 1u << 5u;

// SimFlags::GRID_OCCUPIED (settings.rs): p2g marks the cells holding a
// depositing particle in grid_occupied and only those record peak maps
const SIM_FLAG_GRID_OCCUPIED: u32 = 1u << 9u;

// SimFlags::FOREST (settings.rs): a forest cover is loaded; the DAMPM global
// model decelerates the flow by the drag of the standing stems
const SIM_FLAG_FOREST: u32 = 1u << 10u;

fn forest_enabled() -> bool {
    return (sim_settings.flags & SIM_FLAG_FOREST) != 0u;
}

// SimFlags::FRICTION_MAP (settings.rs): the DAMPM global model reads mu and
// xi per cell from the friction map texture
const SIM_FLAG_FRICTION_MAP: u32 = 1u << 11u;

fn friction_map_enabled() -> bool {
    return (sim_settings.flags & SIM_FLAG_FRICTION_MAP) != 0u;
}

// SimFlags::TIMESTEP_DATA (settings.rs): the particle shaders record the
// tracked trajectories in out_timestep_data; without it the buffer has a
// single slot and must not be written
const SIM_FLAG_TIMESTEP_DATA: u32 = 1u << 12u;

// SimFlags::ENTRAINMENT (settings.rs): the DAMPM global model entrains the
// erodible snow cover (entrainment.wgsl)
const SIM_FLAG_ENTRAINMENT: u32 = 1u << 3u;

fn entrainment_enabled() -> bool {
    return (sim_settings.flags & SIM_FLAG_ENTRAINMENT) != 0u;
}

// Gully walls (reference surface, wall friction) need a reference surface at
// least one cell wide; must match SimSettings::gully_walls_enabled.
fn gully_walls_enabled() -> bool {
    return sim_settings.reference_surface_length >= sim_settings.cell_size;
}

// max_time 0 runs without an end time; must match SimSettings::max_time_enabled
fn max_time_enabled() -> bool {
    return sim_settings.max_time > 0.0;
}

// no_new_cells_travel <= 0 disables the no-new-cells stop criterion; must
// match SimSettings::no_new_cells_enabled
fn no_new_cells_enabled() -> bool {
    return sim_settings.no_new_cells_travel > 0.0;
}

// END sim_settings.wgsl
// import grid_index.wgsl;
// BEGIN grid_index.wgsl
// Conversions between world positions, cells, uv coordinates and flat grid
// indices. Needs sim_settings.

fn cell_to_uv(cell: vec2u) -> vec2f {
    return (vec2f(cell) + 0.5) / vec2f(sim_settings.grid_shape);
}

fn position_to_cell(position: vec2f) -> vec2u {
    return vec2u(
        floor(position.xy / sim_settings.cell_size)
    );
}

fn cell_center_xy(cell: vec2u) -> vec2f {
    return (vec2f(cell) + 0.5) * sim_settings.cell_size;
}

fn position_to_uv(position: vec2f) -> vec2f {
    return (position.xy) / (vec2f(sim_settings.world_size)); // add some padding to ensure particles outside the world bounds are still captured in the simulation info
}

fn position_to_idx(position: vec2f) -> u32 {
    let uv = position_to_uv(position);
    return uv_to_idx(uv);
}

fn uv_to_cell(uv: vec2f) -> vec2u {
    let epsilon = 1e-5f; // A tiny offset to counteract negative rounding bias
    let scaled_uv = uv * vec2f(sim_settings.grid_shape) + epsilon;
    let max_bound = vec2f(sim_settings.grid_shape - 1u);

    return vec2u(clamp(scaled_uv, vec2f(0.0), max_bound));
}

fn uv_to_idx(uv: vec2f) -> u32 {
    let cell = uv_to_cell(uv);
    // return cell.x * sim_settings.grid_shape.y + cell.y;
    return (cell.y % sim_settings.grid_shape.y * sim_settings.grid_shape.x +
              (cell.x % sim_settings.grid_shape.x));
}

fn x_y_to_idx(x: u32, y: u32) -> u32 {
    return y * sim_settings.grid_shape.x + x;
}

fn xy_to_idx(xy: vec2<u32>) -> u32 {
    return xy.y * sim_settings.grid_shape.x + xy.x;
}

fn idx_to_xy(idx: u32) -> vec2<u32> {
    let x = idx % sim_settings.grid_shape.x;
    let y = idx / sim_settings.grid_shape.x;
    return vec2u(x, y);
}

// END grid_index.wgsl
