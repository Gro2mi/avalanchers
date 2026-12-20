// bit representation of 0 is the same for u32, i32, and f32, so no differentiation needed for f32 atomic compatibility 
@group(0) @binding(1) var<storage, read_write> grid_mass_atomic: array<u32>;
@group(0) @binding(2) var<storage, read_write> atomic_values: array<AtomicValues>;
@group(0) @binding(3) var<storage, read_write> grid_momentum_atomic: array<i32>;
@group(0) @binding(4) var<storage, read_write> grid_forces_atomic: array<i32>;
@group(0) @binding(5) var<storage, read_write> sim_info: array<SimInfo>;
@group(0) @binding(6) var<storage, read_write> grid_momentum_z_atomic: array<i32>;
// 3D model: cells that hold a depositing particle
@group(0) @binding(7) var<storage, read_write> grid_occupied: array<u32>;
// reset_grid_tiled only: the active tiles (active_tiles.wgsl)
@group(0) @binding(8) var<storage> active_tiles: array<u32>;

// The grid of the ensemble member global_id.z; its first invocation also
// resets the member's per-step values.
@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D, 1)
fn reset_grid(@builtin(global_invocation_id) global_id: vec3<u32>) {
    member = global_id.z;
    if (sim_info[member].flags & SIM_INFO_STOPPED) != 0u {
        return;
    }
    reset_cell(global_id.xy);
    if global_id.x == 0u && global_id.y == 0u {
        reset_step_globals();
    }
}

// The same reset on the active tiles only: the nodes outside them hold no
// mass or momentum (active_tiles.wgsl). The first workgroup of every member
// also resets the member's per-step values.
@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D, 1)
fn reset_grid_tiled(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
    member = workgroup.z;
    if workgroup.x >= active_tile_count() || member_stopped() {
        return;
    }
    reset_cell(active_tile_cell(workgroup.x, local.xy));
    if workgroup.x == 0u && local.x == 0u && local.y == 0u {
        reset_step_globals();
    }
}

fn reset_cell(cell: vec2u) {
    if cell.x < sim_settings.grid_shape.x && cell.y < sim_settings.grid_shape.y {
        let idx = node_index(cell);
        grid_mass_atomic[idx] = 0u; // Reset grid masses for the new timestep
        grid_momentum_atomic[idx * 2u] = 0; // Reset grid momentum (u) for the new timestep
        grid_momentum_atomic[idx * 2u + 1u] = 0; // Reset grid momentum (v) for the new timestep
        grid_momentum_z_atomic[idx] = 0; // Reset grid momentum (w) of the terrain-following model
        if (sim_settings.flags & SIM_FLAG_GRID_OCCUPIED) != 0u {
            grid_occupied[idx] = 0u;
        }
        // only MPMDAC and the weak pressure pass deposit grid forces
        if sim_settings.model_type == 2u || (sim_settings.flags & SIM_FLAG_WEAK_PRESSURE) != 0u {
            grid_forces_atomic[idx * 2u] = 0; // Reset grid forces (x) for the new timestep
            grid_forces_atomic[idx * 2u + 1u] = 0; // Reset grid forces (y) for the new timestep
        }
    }
}

// the diagnostics of the step and the integer-atomic grid ranges
fn reset_step_globals() {
    atomicStore(&atomic_values[member].peak_velocity, 0u); // reset peak velocity for diagnostics
    atomicStore(&atomic_values[member].peak_flow_thickness, 0u); // reset peak flow thickness for diagnostics
    adapt_quantization(); // no_atomic_float
}

// Adapts the integer-atomic grid ranges to the fullest node of the last step
// (quantization.wgsl). The grid starts empty in every step, so the new ranges
// only apply to what this step deposits; everything that decodes the grid
// reads the scales after this pass.
fn adapt_quantization() {
    let mass_units = atomicExchange(&atomic_values[member].max_mass_units, 0u);
    let momentum_units = atomicExchange(&atomic_values[member].max_momentum_units, 0u);
    sim_info[member].previous_mass_scale = sim_info[member].mass_scale;
    // an empty grid (before the first step, all mass airborne) tells nothing
    if mass_units == 0u {
        return;
    }
    let mass_fill = f32(mass_units) / QUANTIZATION_U32_RANGE;
    let momentum_fill = f32(momentum_units) / QUANTIZATION_I32_RANGE;
    if max(mass_fill, momentum_fill) > QUANTIZATION_OVERFLOW_FILL {
        sim_info[member].flags |= SIM_INFO_QUANTIZATION_OVERFLOW;
    }
    let mass_scale = clamp(
        adapted_quantization_scale(sim_info[member].mass_scale, mass_fill),
        MIN_MASS_SCALE,
        MAX_QUANTIZATION_SCALE
    );
    sim_info[member].mass_scale = mass_scale;
    sim_info[member].momentum_scale = clamp(
        adapted_quantization_scale(sim_info[member].momentum_scale, momentum_fill),
        mass_scale * MIN_MOMENTUM_PER_MASS_SCALE,
        MAX_QUANTIZATION_SCALE
    );
}

// import active_tile_index.wgsl;
// BEGIN active_tile_index.wgsl
// Active tiles: the grid passes of the DAMPM global model run only on the
// WG_SIZE_2D x WG_SIZE_2D tiles that hold particles
// (or held them in the last step), one workgroup per entry of a member's
// tile list, dispatched indirectly with the counts that active_tiles.wgsl
// builds. The ActiveTiles buffer holds the indirect dispatch arguments in its
// first ACTIVE_TILE_LISTS words (x = the largest tile count of the ensemble
// members, y = 1, z = the number of members), then one list per member: its
// tile count followed by number_of_tiles() slots for its tiles.
// Pure library module: the importing shader imports constants.wgsl,
// sim_settings.wgsl and sim_info.wgsl (member).

// words of the indirect dispatch arguments ahead of the tile lists
const ACTIVE_TILE_LISTS: u32 = 3u;

// tiles per grid row
fn active_tiles_per_row() -> u32 {
    return (sim_settings.grid_shape.x + WG_SIZE_2D - 1u) / WG_SIZE_2D;
}

// number of tiles of the grid
fn number_of_tiles() -> u32 {
    let rows = (sim_settings.grid_shape.y + WG_SIZE_2D - 1u) / WG_SIZE_2D;
    return active_tiles_per_row() * rows;
}

// tile coordinates of the tile index `tile`
fn tile_coordinates(tile: u32) -> vec2u {
    let per_row = active_tiles_per_row();
    return vec2u(tile % per_row, tile / per_row);
}

// word of this invocation's member's tile count in ActiveTiles; its tiles
// follow it
fn active_tile_list() -> u32 {
    return ACTIVE_TILE_LISTS + member * (number_of_tiles() + 1u);
}

// END active_tile_index.wgsl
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
// import sim_info.wgsl;
// BEGIN sim_info.wgsl
// Simulation state shared between the passes: the SimInfo buffer with its
// status flags and the atomic accumulators. Must mirror the Rust layouts.
// Both buffers hold one entry per ensemble member (ensemble.wgsl), bound as
// array<SimInfo> and array<AtomicValues> and read at [member].

// Ensemble member of this invocation: the entry points of the ensemble passes
// set it from the workgroup z coordinate before anything else; every other
// pass works on member 0. A private variable counts as non-uniform, so no
// branch ahead of a barrier may depend on it.
var<private> member: u32 = 0u;

struct SimInfo {
    timestep: u32,
    dt: f32,
    elapsed_time: f32,
    number_particles: u32,
    elevation_threshold: f32,
    max_velocity: f32,
    max_flow_thickness: f32,
    flags: u32,
    grid_elapsed_time: f32,
    travel_length_2d: f32,
    travel_length_3d: f32,
    travel_vertical_drop: f32,
    travel_angle: f32,
    _first_center_of_mass_timestep: u32,
    _last_center_of_mass_timestep: u32,
    // ranges of the integer-atomic grid in units of the reference node (see
    // quantization.wgsl); previous_mass_scale quantized the last step's grid
    mass_scale: f32,
    momentum_scale: f32,
    previous_mass_scale: f32,
    // length in steps of the no-new-cells rolling window, set by the CPU
    // (SimSettings::no_new_cells_window), which also sizes the buffer:
    // travel / cfl on the GPU may round the other way on a tie
    no_new_cells_window: u32,
    // particles per ensemble member: member k's particles start at
    // k * particle_stride in every particle buffer (ensemble.wgsl); set by the
    // CPU, equal in all members
    particle_stride: u32,
};

const SIM_INFO_OUT_OF_BOUNDS: u32 = 1u << 0u;
const SIM_INFO_CFL_EXCEEDED: u32 = 1u << 1u;
const SIM_INFO_IS_NAN: u32 = 1u << 2u;
const SIM_INFO_PARTICLE_OUT_OF_DEM_DATA: u32 = 1u << 3u;
// a particle exceeded MAX_PARTICLE_SPEED and was stopped
const SIM_INFO_UNPHYSICAL_SPEED: u32 = 1u << 4u;
// a node filled more than QUANTIZATION_OVERFLOW_FILL of an integer-atomic
// grid range, which it may have overflowed (see quantization.wgsl)
const SIM_INFO_QUANTIZATION_OVERFLOW: u32 = 1u << 5u;
const SIM_INFO_STOPPED: u32 = 1u << 31u;
const SIM_INFO_ALL_PARTICLES_STOPPED: u32 = 1u << 30u;
const SIM_INFO_NO_NEW_CELLS: u32 = 1u << 29u;
// almost all particles are resting or terminally stopped
const SIM_INFO_AT_REST: u32 = 1u << 28u;
// total momentum fell below momentum_stop_fraction of its peak
const SIM_INFO_LOW_MOMENTUM: u32 = 1u << 27u;
// the simulated time reached max_time
const SIM_INFO_MAX_TIME: u32 = 1u << 26u;

struct AtomicValues {
    peak_velocity: atomic<u32>,
    peak_flow_thickness: atomic<u32>,
    expected_max_velocity: atomic<u32>,
    travel_length: atomic<u32>,
    release_volume: atomic<u32>,
    number_release_cells: atomic<u32>,
    number_release_particles: atomic<u32>,
    stopped_particles: atomic<u32>,
    // resting particles counted during the current step, reset by update_sim_info
    resting_particles: atomic<u32>,
    // total grid momentum (kg m/s) of the current step as a 64-bit sum, reset by update_sim_info
    momentum_lo: atomic<u32>,
    momentum_hi: atomic<u32>,
    // f32 bits of the largest total momentum so far
    peak_momentum: atomic<u32>,
    // largest node mass (u32 units) and momentum component (|i32| units) of
    // the integer-atomic grid this step, read and reset by reset_grid
    max_mass_units: atomic<u32>,
    max_momentum_units: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
};

// END sim_info.wgsl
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

// import quantization.wgsl;
// BEGIN quantization.wgsl
// Integer-atomic grid (no_atomic_float): node masses and momenta are fixed
// point numbers in u32 / i32, quantized per particle->node contribution before
// atomicAdd. The ranges adapt to the flow. reset_grid doubles a range once the
// fullest node of the last step filled half of it, and halves it once that
// node stayed below an eighth, so the integers resolve thin flows finely and
// still hold deep deposits. sim_info.mass_scale counts the mass range in
// reference nodes: a MAX_FLOW_THICKNESS deep column over a cell (density *
// thickness * cell_size^2); sim_info.momentum_scale counts the momentum range
// in that column moving at MAX_FLOW_VELOCITY. Both start at 1. Needs
// sim_settings and sim_info; must match settings.rs.
const MAX_FLOW_THICKNESS: f32 = 50.0;
const MAX_FLOW_VELOCITY: f32 = 100.0;
// below 2^32 and 2^31, so a rounded maximum still converts without saturating
const QUANTIZATION_U32_RANGE: f32 = 4.0e9;
const QUANTIZATION_I32_RANGE: f32 = 2.0e9;
// fill of the fullest node at which a range doubles, and below which it halves
const QUANTIZATION_GROW_FILL: f32 = 0.5;
const QUANTIZATION_SHRINK_FILL: f32 = 0.125;
// fill at which the fullest node probably wrapped around
const QUANTIZATION_OVERFLOW_FILL: f32 = 0.9;
const MIN_MASS_SCALE: f32 = 1.0 / 256.0;
const MAX_QUANTIZATION_SCALE: f32 = 256.0;
// Smallest momentum range relative to the mass range: the full mass range at
// MAX_FLOW_VELOCITY / 8 = 12.5 m/s. A flow starting from rest (no momentum to
// measure) cannot outgrow it within one step.
const MIN_MOMENTUM_PER_MASS_SCALE: f32 = 0.125;

// mass (kg) of the reference node, a MAX_FLOW_THICKNESS deep column
fn reference_node_mass() -> f32 {
    return MAX_FLOW_THICKNESS * sim_settings.snow_density
        * sim_settings.cell_size * sim_settings.cell_size;
}
// largest node mass (kg) and momentum component (kg m/s) the integers hold
fn max_node_mass() -> f32 {
    return sim_info[member].mass_scale * reference_node_mass();
}
fn max_node_momentum() -> f32 {
    return sim_info[member].momentum_scale * reference_node_mass() * MAX_FLOW_VELOCITY;
}
// integer units per kg
fn mass_factor() -> f32 {
    return QUANTIZATION_U32_RANGE / max_node_mass();
}
fn inv_mass_factor() -> f32 {
    return max_node_mass() / QUANTIZATION_U32_RANGE;
}
// kg per unit of the last step's grid mass (MPMDAC's grid_mass_previous)
fn previous_inv_mass_factor() -> f32 {
    return sim_info[member].previous_mass_scale * reference_node_mass() / QUANTIZATION_U32_RANGE;
}
// integer units per kg m/s
fn momentum_factor() -> f32 {
    return QUANTIZATION_I32_RANGE / max_node_momentum();
}
fn inv_momentum_factor() -> f32 {
    return max_node_momentum() / QUANTIZATION_I32_RANGE;
}
// Lightest node whose velocity momentum / mass is resolved: one momentum unit
// changes it by 1 m/s (12.5 g for 5 m cells and 200 kg/m3 at the start
// range). Lighter nodes count as empty.
fn min_node_mass() -> f32 {
    return inv_momentum_factor(); // momentum unit / (1 m/s)
}
// next range scale for a fullest node filling `fill` of the current range
fn adapted_quantization_scale(scale: f32, fill: f32) -> f32 {
    if fill >= QUANTIZATION_GROW_FILL {
        return scale * 2.0;
    }
    if fill < QUANTIZATION_SHRINK_FILL {
        return scale * 0.5;
    }
    return scale;
}

// END quantization.wgsl
// import active_tile_list.wgsl;
// BEGIN active_tile_list.wgsl
// The active tile list of this invocation's member (active_tile_index.wgsl),
// read by the tiled grid passes: one workgroup per entry, the member in the
// workgroup z coordinate. The dispatch covers the longest list of the
// ensemble, so the workgroups beyond the member's count have no tile.
// Pure library module: the importing shader declares
// active_tiles: array<u32> and imports active_tile_index.wgsl.

// number of active tiles of this invocation's member
fn active_tile_count() -> u32 {
    return active_tiles[active_tile_list()];
}

// grid cell of invocation `local` in the workgroup of tile list entry `entry`;
// cells beyond the grid edge belong to partial edge tiles
fn active_tile_cell(entry: u32, local: vec2u) -> vec2u {
    return tile_coordinates(active_tile(entry)) * WG_SIZE_2D + local;
}

// tile index of tile list entry `entry`
fn active_tile(entry: u32) -> u32 {
    return active_tiles[active_tile_list() + 1u + entry];
}

// END active_tile_list.wgsl
// import ensemble.wgsl;
// BEGIN ensemble.wgsl
// Ensemble members: K runs of the DAMPM global model share the DEM, its
// textures and the seeded release, and are integrated in the same dispatches
// with the member index in the workgroup z coordinate (see
// ComputeOrchestrator::set_ensemble). Every per-run buffer holds one slice per
// member, member-major: node buffers grid_shape.x * grid_shape.y nodes,
// particle buffers SimInfo.particle_stride particles, SimInfo and
// AtomicValues one entry each. A single run is an ensemble of one.
// Pure library module: the importing shader declares sim_info and imports
// sim_settings.wgsl, sim_info.wgsl (member) and grid_index.wgsl.

// nodes of one member's grid
fn nodes_per_member() -> u32 {
    return sim_settings.grid_shape.x * sim_settings.grid_shape.y;
}

// index of node xy of this invocation's member in a node buffer
fn node_index(xy: vec2u) -> u32 {
    return member * nodes_per_member() + xy_to_idx(xy);
}

// index of node (x, y) of this invocation's member in a node buffer
fn node_index_xy(x: u32, y: u32) -> u32 {
    return member * nodes_per_member() + x_y_to_idx(x, y);
}

// index of particle `local` of this invocation's member in a particle buffer
fn particle_index(local: u32) -> u32 {
    return member * sim_info[member].particle_stride + local;
}

// whether this invocation's member has stopped: its passes leave its grid,
// particles and records as they are
fn member_stopped() -> bool {
    return (sim_info[member].flags & SIM_INFO_STOPPED) != 0u;
}

// index of slot `slot` of this invocation's member in the no-new-cells
// rolling window: no_new_cells_window step slots and the running sum per member
fn new_cells_slot(slot: u32) -> u32 {
    return member * (sim_info[member].no_new_cells_window + 1u) + slot;
}

// END ensemble.wgsl
