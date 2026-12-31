// Computes the runout of the avalanche and of the region of interest, and
// the peak velocity of the avalanche. The avalanche cells are those with
// peak flow thickness and peak velocity at or above the thresholds of
// evaluation_params (see evaluation_mask.wgsl).
// For each mask, the cells with the maximum and the minimum terrain elevation
// (from the DEM) are the extreme points; the horizontal distance is measured
// between their cell centers, the vertical drop is their elevation
// difference and the beeline distance combines both in 3D. Non-finite
// elevations are skipped. The peak velocity is the maximum of
// grid_peak_velocity over the avalanche cells.
//
// Runs as a single workgroup with a strided loop over all cells, so the
// workgroup barriers provide full global synchronization and the elevation
// stays paired with its cell index during the reduction - no atomics needed.
// Dispatch exactly one workgroup.

// The unified evaluation result buffer starts with the mass movement counts
// (32 bytes) and the chamfer sums (24 bytes) written by the other evaluation
// shaders; the runout section follows.
struct RunoutResult {
    _evaluation_counts: array<u32, 8>,
    _chamfer: array<f32, 6>,
    distance: f32,
    min_elevation: f32,
    max_elevation: f32,
    min_cell: u32,
    max_cell: u32,
    peak_velocity: f32,
    horizontal_distance: f32,
    vertical_drop: f32,
    reference_distance: f32,
    reference_horizontal_distance: f32,
    reference_vertical_drop: f32,
    _padding: array<u32, 3>,
}

struct Extrema {
    max_elevation: f32,
    max_cell: u32,
    min_elevation: f32,
    min_cell: u32,
}

const NO_CELL: u32 = 0xFFFFFFFFu;
const WG_SIZE: u32 = 256u;

@group(0) @binding(1) var<storage, read> grid_peak_flow_thickness: array<f32>;
@group(0) @binding(2) var dem_texture: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> runout_result: RunoutResult;
@group(0) @binding(4) var<storage, read> region_of_interest: array<u32>;
@group(0) @binding(5) var<storage, read> grid_peak_velocity: array<f32>;
@group(0) @binding(6) var<uniform> evaluation_params: EvaluationParams;

var<workgroup> wg_max_elevation: array<f32, WG_SIZE>;
var<workgroup> wg_max_cell: array<u32, WG_SIZE>;
var<workgroup> wg_min_elevation: array<f32, WG_SIZE>;
var<workgroup> wg_min_cell: array<u32, WG_SIZE>;

fn is_avalanche_cell(i: u32) -> bool {
    return is_simulated_cell(i);
}

fn is_reference_cell(i: u32) -> bool {
    return ((region_of_interest[i / 32u] >> (i % 32u)) & 1u) == 1u;
}

// Highest and lowest cell of the avalanche (reference = false) or of the
// region of interest (reference = true). Every invocation must call it.
fn reduce_extrema(li: u32, reference: bool) -> Extrema {
    let num_cells = sim_settings.grid_shape.x * sim_settings.grid_shape.y;

    // per-thread extremes, elevation and cell index stay paired
    var max_elevation = -1e30;
    var max_cell = NO_CELL;
    var min_elevation = 1e30;
    var min_cell = NO_CELL;
    for (var i = li; i < num_cells; i = i + WG_SIZE) {
        let in_mask = select(is_avalanche_cell(i), is_reference_cell(i), reference);
        if !in_mask {
            continue;
        }
        let elevation = textureLoad(dem_texture, vec2<i32>(idx_to_xy(i)), 0).r;
        if !is_finite(elevation) {
            continue;
        }
        if elevation > max_elevation {
            max_elevation = elevation;
            max_cell = i;
        }
        if elevation < min_elevation {
            min_elevation = elevation;
            min_cell = i;
        }
    }
    wg_max_elevation[li] = max_elevation;
    wg_max_cell[li] = max_cell;
    wg_min_elevation[li] = min_elevation;
    wg_min_cell[li] = min_cell;
    workgroupBarrier();

    // tree reduction of both extremes with their paired cell indices
    var stride_size = WG_SIZE / 2u;
    loop {
        if li < stride_size {
            if wg_max_elevation[li + stride_size] > wg_max_elevation[li] {
                wg_max_elevation[li] = wg_max_elevation[li + stride_size];
                wg_max_cell[li] = wg_max_cell[li + stride_size];
            }
            if wg_min_elevation[li + stride_size] < wg_min_elevation[li] {
                wg_min_elevation[li] = wg_min_elevation[li + stride_size];
                wg_min_cell[li] = wg_min_cell[li + stride_size];
            }
        }
        workgroupBarrier();
        if stride_size == 1u {
            break;
        }
        stride_size = stride_size >> 1u;
    }
    let extrema = Extrema(
        wg_max_elevation[0u],
        wg_max_cell[0u],
        wg_min_elevation[0u],
        wg_min_cell[0u],
    );
    // the next reduction reuses the workgroup arrays
    workgroupBarrier();
    return extrema;
}

// Maximum peak velocity over the avalanche cells (0 without any).
fn reduce_peak_velocity(li: u32) -> f32 {
    let num_cells = sim_settings.grid_shape.x * sim_settings.grid_shape.y;
    var peak_velocity = 0.0;
    for (var i = li; i < num_cells; i = i + WG_SIZE) {
        if is_avalanche_cell(i) {
            peak_velocity = max(peak_velocity, grid_peak_velocity[peak_index(i)]);
        }
    }
    wg_max_elevation[li] = peak_velocity;
    workgroupBarrier();
    var stride_size = WG_SIZE / 2u;
    loop {
        if li < stride_size {
            wg_max_elevation[li] = max(wg_max_elevation[li], wg_max_elevation[li + stride_size]);
        }
        workgroupBarrier();
        if stride_size == 1u {
            break;
        }
        stride_size = stride_size >> 1u;
    }
    let result = wg_max_elevation[0u];
    workgroupBarrier();
    return result;
}

// Horizontal distance, vertical drop and 3D beeline distance between the
// extreme points; zero when the mask has no cell.
fn runout(extrema: Extrema) -> vec3f {
    if extrema.max_cell == NO_CELL || extrema.min_cell == NO_CELL {
        return vec3f(0.0);
    }
    let d = cell_center_xy(idx_to_xy(extrema.max_cell)) - cell_center_xy(idx_to_xy(extrema.min_cell));
    let horizontal = length(d);
    let drop = extrema.max_elevation - extrema.min_elevation;
    return vec3f(horizontal, drop, length(vec3f(d.x, d.y, drop)));
}

@compute @workgroup_size(WG_SIZE, 1, 1)
fn compute_beeline_distance(@builtin(local_invocation_index) li: u32) {
    let avalanche = reduce_extrema(li, false);
    let reference = reduce_extrema(li, true);
    let peak_velocity = reduce_peak_velocity(li);

    if li == 0u {
        runout_result.max_elevation = avalanche.max_elevation;
        runout_result.min_elevation = avalanche.min_elevation;
        runout_result.max_cell = avalanche.max_cell;
        runout_result.min_cell = avalanche.min_cell;
        let avalanche_runout = runout(avalanche);
        runout_result.horizontal_distance = avalanche_runout.x;
        runout_result.vertical_drop = avalanche_runout.y;
        runout_result.distance = avalanche_runout.z;
        let reference_runout = runout(reference);
        runout_result.reference_horizontal_distance = reference_runout.x;
        runout_result.reference_vertical_drop = reference_runout.y;
        runout_result.reference_distance = reference_runout.z;
        runout_result.peak_velocity = peak_velocity;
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
// import float_checks.wgsl;
// BEGIN float_checks.wgsl
// NaN / infinity checks on the bit pattern (comparisons may be optimized away).

fn is_nan(x: f32) -> bool {
    let bits: u32 = bitcast<u32>(x);
    return (bits & 0x7F800000u) == 0x7F800000u
          && (bits & 0x007FFFFFu) != 0u;
}

fn is_inf(x: f32) -> bool {
    let bits: u32 = bitcast<u32>(x);
    return (bits == 0x7F800000u || bits == 0xFF800000u);
}

fn is_finite(x: f32) -> bool {
    return !is_nan(x) && !is_inf(x);
}

// END float_checks.wgsl
