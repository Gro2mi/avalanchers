// Active-tile lists of the DAMPM global model, rebuilt at the start of every
// step, one per ensemble member (see active_tile_index.wgsl):
// - mark_active_tiles: every particle flags the tiles within
//   TILE_MARK_RADIUS cells of its cell as holding particles. A particle
//   deposits on the nodes of cells c-1..c+1 and gathers from them, so the
//   radius of 2 leaves a cell of margin. The flag is a plain store of 1, no
//   read-modify-write, as most particles share their tiles. The particles of
//   a stopped member flag no tiles, so its list empties.
// - build_active_tiles: appends every tile that holds particles now or held
//   them in the last step to the member's list, raises the x of the indirect
//   dispatch arguments to the longest list, and moves the flag of this step to
//   the last step. A tile stays active for one step after its particles left,
//   so the grid reset clears what they deposited there before the tile drops
//   out; nodes outside the active tiles therefore always hold no mass or
//   momentum.
// Without the center of mass, g2p_3d_mark (g2p_terrain_following.wgsl) marks
// the tiles at the end of the previous step instead of mark_active_tiles, and
// build_active_tiles_update also ends the previous step on the SimInfo in
// place of the update_sim_info pass. Every pass runs the member of its
// workgroup z coordinate.

@group(0) @binding(1) var<storage, read_write> sim_info: array<SimInfo>;
@group(0) @binding(2) var<storage> particles_position: array<vec2<f32>>;
// per member: [0, tiles) the tile holds particles this step; [tiles, 2 tiles)
// it held them in the last step
@group(0) @binding(3) var<storage, read_write> tile_flags: array<atomic<u32>>;
// the indirect dispatch arguments of the tiled passes and every member's tile
// list (active_tile_index.wgsl)
@group(0) @binding(4) var<storage, read_write> active_tiles: array<atomic<u32>>;
// build_active_tiles_update only: the step end of advance_sim_info.wgsl
@group(0) @binding(5) var<storage, read_write> atomic_values: array<AtomicValues>;
@group(0) @binding(6) var<storage, read_write> new_cells_rolling_window: array<u32>;

override WG_SIZE_1D: u32 = 1u;

@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn mark_active_tiles(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) li: u32) {
    member = id.z;
    clear_tile_set(li);
    workgroupBarrier();
    // build_active_tiles counts from zero; the previous step's indirect
    // dispatches have read the counts already
    restart_tile_lists(id.x);
    if id.x >= sim_info[member].number_particles || member_stopped() {
        return;
    }
    mark_particle_tiles(particles_position[particle_index(id.x)]);
}

@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn build_active_tiles(@builtin(global_invocation_id) id: vec3u) {
    member = id.z;
    build_tile_entry(id.x);
}

// build_active_tiles, with the update_sim_info of the previous step in the
// first invocation of every member: no other invocation reads the SimInfo
@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn build_active_tiles_update(@builtin(global_invocation_id) id: vec3u) {
    member = id.z;
    if id.x == 0u {
        advance_sim_info();
    }
    build_tile_entry(id.x);
}

fn build_tile_entry(tile: u32) {
    let tiles = number_of_tiles();
    if tile >= tiles {
        return;
    }
    let flags = member_tile_flags();
    let has_particles = atomicLoad(&tile_flags[flags + tile]);
    let had_particles = atomicLoad(&tile_flags[flags + tiles + tile]);
    if (has_particles | had_particles) != 0u {
        let list = active_tile_list();
        let entry = atomicAdd(&active_tiles[list], 1u);
        atomicStore(&active_tiles[list + 1u + entry], tile);
        if entry + 1u > atomicLoad(&active_tiles[0]) {
            atomicMax(&active_tiles[0], entry + 1u);
        }
    }
    atomicStore(&tile_flags[flags + tiles + tile], has_particles);
    atomicStore(&tile_flags[flags + tile], 0u);
}

// import tile_marking.wgsl;
// BEGIN tile_marking.wgsl
// Marking of the active tiles (active_tiles.wgsl) around particle positions,
// shared by mark_active_tiles and g2p_3d_mark. Every particle flags the tiles
// within TILE_MARK_RADIUS cells of its cell as holding particles. A particle
// deposits on the nodes of cells c-1..c+1 and gathers from them, so the radius
// of 2 leaves a cell of margin. The flag is a plain store of 1, no
// read-modify-write, as most particles share their tiles.
// Every ensemble member has its own 2 * number_of_tiles() flags in tile_flags
// ([0, tiles) this step, [tiles, 2 tiles) the last step) and its own tile list
// in active_tiles (active_tile_index.wgsl).
// Pure library module: the importing shader declares tile_flags and
// active_tiles (both array<atomic<u32>>) and the WG_SIZE_1D override, and
// imports constants.wgsl, sim_settings.wgsl, sim_info.wgsl and
// active_tile_index.wgsl.

const TILE_MARK_RADIUS: i32 = 2;
// Neighbouring particles mostly share their tiles, and thousands of threads
// storing to the same few flags serialize. Each workgroup therefore collects
// its tiles in a small hash set first; only the thread that adds a tile
// stores its flag.
const TILE_SET_SIZE: u32 = 128u;
const NO_TILE: u32 = 0xFFFFFFFFu;

var<workgroup> tile_set: array<atomic<u32>, TILE_SET_SIZE>;

// first tile flag of this invocation's member
fn member_tile_flags() -> u32 {
    return member * 2u * number_of_tiles();
}

// Starts the tile lists of the next step, as the indirect dispatches of this
// step have read them: invocation `local` 0 of every member zeroes the
// member's tile count, that of member 0 also the dispatch width x, which
// build_active_tiles raises to the longest list again.
fn restart_tile_lists(local: u32) {
    if local == 0u {
        atomicStore(&active_tiles[active_tile_list()], 0u);
        if member == 0u {
            atomicStore(&active_tiles[0], 0u);
        }
    }
}

// Empties the workgroup's tile set; a workgroupBarrier must follow before
// the first mark_particle_tiles.
fn clear_tile_set(li: u32) {
    for (var slot = li; slot < TILE_SET_SIZE; slot += WG_SIZE_1D) {
        atomicStore(&tile_set[slot], NO_TILE);
    }
}

// Flags the tiles around `position`; NaN positions (terminally stopped
// particles) deposit nothing and flag none.
fn mark_particle_tiles(position: vec2f) {
    if !all(position == position) {
        return;
    }
    let shape = vec2i(sim_settings.grid_shape);
    let cell = vec2i(floor(position / sim_settings.cell_size));
    let low = clamp(cell - vec2i(TILE_MARK_RADIUS), vec2i(0), shape - vec2i(1));
    let high = clamp(cell + vec2i(TILE_MARK_RADIUS), vec2i(0), shape - vec2i(1));
    let first = vec2u(low) / WG_SIZE_2D;
    let last = vec2u(high) / WG_SIZE_2D;
    let per_row = active_tiles_per_row();
    let flags = member_tile_flags();
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            let tile = y * per_row + x;
            if add_to_tile_set(tile) {
                atomicStore(&tile_flags[flags + tile], 1u);
            }
        }
    }
}

// Adds `tile` to the workgroup's tile set; false if it was there already.
// A full set (more distinct tiles than slots) reports every tile as new.
fn add_to_tile_set(tile: u32) -> bool {
    var slot = (tile * 2654435761u) % TILE_SET_SIZE;
    for (var probe = 0u; probe < 2u * TILE_SET_SIZE; probe++) {
        let current = atomicLoad(&tile_set[slot]);
        if current == tile {
            return false;
        }
        if current == NO_TILE {
            let result = atomicCompareExchangeWeak(&tile_set[slot], NO_TILE, tile);
            if result.exchanged {
                return true;
            }
            if result.old_value == tile {
                return false;
            }
            // a spurious failure retries the slot; another tile moves on
            if result.old_value == NO_TILE {
                continue;
            }
        }
        slot = (slot + 1u) % TILE_SET_SIZE;
    }
    return true;
}

// END tile_marking.wgsl
// import advance_sim_info.wgsl;
// BEGIN advance_sim_info.wgsl
// The end of a simulation step on the SimInfo: advances the time, sets the
// stop flags and computes the dt of the next step. Run by one invocation
// after g2p: update_sim_info.wgsl, or build_active_tiles_update
// (active_tiles.wgsl) at the start of the next step, for the ensemble member
// `member`. Pure library module: the importing shader declares sim_info,
// atomic_values and new_cells_rolling_window and imports constants.wgsl,
// sim_settings.wgsl, sim_info.wgsl, float_checks.wgsl, grid_index.wgsl and
// ensemble.wgsl.

// relative tolerance of the max_time stop, ~10 f32 ulps
const MAX_TIME_TOLERANCE: f32 = 1e-6;

fn advance_sim_info() {
    if (sim_info[member].flags & SIM_INFO_STOPPED) != 0u {
        return;
    }
    sim_info[member].grid_elapsed_time = sim_info[member].elapsed_time;
    sim_info[member].elapsed_time = sim_info[member].elapsed_time + sim_info[member].dt;
    // The last step is shortened to land on max_time (see the dt below); the
    // tolerance absorbs the f32 rounding of elapsed_time + (max_time - elapsed_time).
    if max_time_enabled() && sim_info[member].elapsed_time >= sim_settings.max_time * (1.0 - MAX_TIME_TOLERANCE) {
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_MAX_TIME;
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
        return;
    }
    if atomicLoad(&atomic_values[member].stopped_particles) == sim_info[member].number_particles {
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_ALL_PARTICLES_STOPPED;
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
        return;
    }
    // Grid flow models (terrain-following, curvilinear, 3D)
    let grid_flow_model = sim_settings.model_type <= 1u || sim_settings.model_type == 4u;
    // Stop once 99% of the particles rest or are stopped; the remaining few
    // moving particles do not change the outline materially.
    let resting = atomicLoad(&atomic_values[member].resting_particles);
    atomicStore(&atomic_values[member].resting_particles, 0u);
    let settled = atomicLoad(&atomic_values[member].stopped_particles) + resting;
    if grid_flow_model && f32(settled) >= 0.99 * f32(sim_info[member].number_particles) {
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_AT_REST;
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
        return;
    }
    // Optional: stop once the total momentum of this step falls
    // below momentum_stop_fraction of the largest total momentum so far.
    let momentum = f32(atomicLoad(&atomic_values[member].momentum_hi)) * 4294967296.0
        + f32(atomicLoad(&atomic_values[member].momentum_lo));
    atomicStore(&atomic_values[member].momentum_lo, 0u);
    atomicStore(&atomic_values[member].momentum_hi, 0u);
    if grid_flow_model && sim_settings.momentum_stop_fraction > 0.0 {
        let peak_momentum = max(bitcast<f32>(atomicLoad(&atomic_values[member].peak_momentum)), momentum);
        atomicStore(&atomic_values[member].peak_momentum, bitcast<u32>(peak_momentum));
        if peak_momentum > 0.0 && momentum < sim_settings.momentum_stop_fraction * peak_momentum {
            sim_info[member].flags = sim_info[member].flags | SIM_INFO_LOW_MOMENTUM;
            sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
            return;
        }
    }
    // New cells within the window, O(1) per step: the slot after the last one
    // holds the running sum of every slot except the current step's, which the
    // grid shaders fill during this step.
    if no_new_cells_enabled() {
        let window = sim_info[member].no_new_cells_window;
        let sum_new_cells = new_cells_rolling_window[new_cells_slot(window)]
            + new_cells_rolling_window[new_cells_slot(sim_info[member].timestep % window)];
        if sum_new_cells < 4u {
            sim_info[member].flags = sim_info[member].flags | SIM_INFO_NO_NEW_CELLS;
            sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
            return;
        }
        // the oldest step leaves the window; its slot counts the next step from 0
        let next_slot = (sim_info[member].timestep + 1u) % window;
        new_cells_rolling_window[new_cells_slot(window)] = sum_new_cells - new_cells_rolling_window[new_cells_slot(next_slot)];
        new_cells_rolling_window[new_cells_slot(next_slot)] = 0u;
    }

    let max_flow_thickness = bitcast<f32>(atomicLoad(&atomic_values[member].peak_flow_thickness));
    sim_info[member].timestep = sim_info[member].timestep + 1u;
    sim_info[member].max_velocity = bitcast<f32>(atomicLoad(&atomic_values[member].peak_velocity));
    // MPM case
    var expected_max_velocity = bitcast<f32>(atomicLoad(&atomic_values[member].expected_max_velocity));
    // Particle case: no grid shader tracks the CFL speed of the sliding block,
    // so its run maximum is kept here
    if sim_settings.model_type == 3u || expected_max_velocity < 1e-6 {
        expected_max_velocity = max(expected_max_velocity, sim_info[member].max_velocity + sqrt(g * max_flow_thickness));
        atomicStore(&atomic_values[member].expected_max_velocity, bitcast<u32>(expected_max_velocity));
    }
    let expected_dt = sim_settings.cfl * sim_settings.cell_size / expected_max_velocity;
    if !is_finite(expected_dt) {
        sim_info[member].dt = 0.05;
    } else {
        sim_info[member].dt = expected_dt;
    }
    // End exactly at max_time; within two steps of it, split the rest in
    // halves so the final step is not a tiny remainder.
    if max_time_enabled() {
        let remaining = sim_settings.max_time - sim_info[member].elapsed_time;
        if remaining <= sim_info[member].dt {
            sim_info[member].dt = remaining;
        } else if remaining < 2.0 * sim_info[member].dt {
            sim_info[member].dt = 0.5 * remaining;
        }
    }
    // The CFL speed follows the current flow instead of the run's all-time
    // maximum, so dt grows again once the flow slows down.
    if grid_flow_model {
        atomicStore(&atomic_values[member].expected_max_velocity, 0u);
    }
    sim_info[member].max_flow_thickness = max_flow_thickness;
}

// END advance_sim_info.wgsl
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
