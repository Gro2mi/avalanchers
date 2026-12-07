struct DiagnosticInput {
    physical_position: vec3f,
    target_cell: vec2u,
};

struct TestSamplingOutput {
    position_x: f32,
    position_y: f32,
    u: f32,
    v: f32,
    cell_x: u32,
    cell_y: u32,
    
    // Continuous sampled data (Filtered via sampler)
    dem_sampled: f32,
    dem_sampled_as_expected: i32,
    
    // Exact cell data (Unfiltered via textureLoad)
    dem_loaded: f32,
    dem_loaded_as_expected: i32,
};

@group(0) @binding(1) var dem_texture: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> test_outputs: array<TestSamplingOutput>;


@compute @workgroup_size(64)
fn test_sampling(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.x;
    // Assuming array size check is handled host-side or via dynamic array length
    if (idx > sim_settings.grid_shape.x * sim_settings.model_type) { return; }

    
    var output: TestSamplingOutput;
    output.dem_loaded_as_expected = -1;
    output.dem_sampled_as_expected = -1;
    
    // --- METHOD A: Continuous Sampling (Good for moving particles) ---
    // Map physical positions straight to UV without arbitrary half-cell padding additions
    let step = 1.0 / f32(sim_settings.model_type) * sim_settings.cell_size; // arbitrary small step to test sampling around the position
    let position = vec2f(step * f32(idx), 0.0);
    let uv = position_to_uv(position);
    output.position_x = position.x;
    output.position_y = position.y;
    output.u = uv.x;
    output.v = uv.y;
    
    output.dem_sampled = textureSampleLevel(dem_texture, tex_sampler, uv, 0.0).x;
    
    // --- METHOD B: Discrete Loading (Good for grid-locked cellular updates) ---
    // Directly target integer pixel units without interpolation artifacts
    let cell_idx = uv_to_cell(uv);
    output.cell_x = cell_idx.x;
    output.cell_y = cell_idx.y;
    
    // textureLoad takes absolute integer coordinates (vec2u/vec2i) and an explicit mip level (0)
    output.dem_loaded = textureLoad(dem_texture, cell_idx, 0).x;
    
    // Write back findings to CPU-readable buffer
    test_outputs[idx] = output;
}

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

// length in steps of the no-new-cells rolling window: the fastest material
// moves at most cfl cells per step, so round(travel / cfl) steps cover the same
// front travel at any cfl; at least 10 steps. The rolling window buffer holds
// one slot per step plus the running sum at index no_new_cells_window().
fn no_new_cells_window() -> u32 {
    return max(10u, u32(round(max(sim_settings.no_new_cells_travel, 0.0) / sim_settings.cfl)));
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