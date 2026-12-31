// MPMDAC (MPM depth-averaged curvilinear) particle-to-grid transfer: mass,
// APIC momentum and internal forces from the per-particle constitutive stress.
@group(0) @binding(1) var<storage, read_write> sim_info: array<SimInfo>;
@group(0) @binding(2) var<storage> particles_position: array<vec2<f32>>;
@group(0) @binding(3) var<storage> particles_velocity: array<vec2<f32>>;
@group(0) @binding(4) var<storage> particles_mass: array<f32>;
// atomic_float @group(0) @binding(5) var<storage, read_write> grid_mass_atomic: array<atomic<f32>>;
@group(0) @binding(5) var<storage, read_write> grid_mass_atomic: array<atomic<u32>>; // no_atomic_float
// atomic_float @group(0) @binding(6) var<storage, read_write> grid_momentum_atomic: array<atomic<f32>>;
@group(0) @binding(6) var<storage, read_write> grid_momentum_atomic: array<atomic<i32>>; // no_atomic_float
@group(0) @binding(7) var<storage> particles_affine_matrix: array<mat2x2<f32>>;
// atomic_float @group(0) @binding(8) var<storage, read_write> grid_forces_atomic: array<atomic<f32>>;
@group(0) @binding(8) var<storage, read_write> grid_forces_atomic: array<atomic<i32>>; // no_atomic_float
@group(0) @binding(9) var terrain_geometry_texture: texture_2d<f32>;
@group(0) @binding(10) var curvature_texture: texture_2d<f32>;
@group(0) @binding(11) var<storage> grid_mass_previous: array<u32>;
// per-particle stress state: column 0 = (tau_xx, tau_xy), column 1 =
// (tau_yy, cumulative plastic strain); the deviatoric stress is symmetric
@group(0) @binding(12) var<storage, read_write> particles_stress: array<mat2x2<f32>>;
// per-particle volumetric state: (elastic volumetric strain, plastic
// compaction strain); compaction strain > 0 means the material densified
@group(0) @binding(13) var<storage, read_write> particles_volumetric_strain: array<vec2<f32>>;

override WG_SIZE_1D: u32 = 1u;
@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn p2g_mpmdac(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= sim_info[member].number_particles {
        return;
    }
    if (sim_info[member].flags & SIM_INFO_STOPPED) != 0u {
        return;
    }
    let cell = position_to_cell(particles_position[id.x]);
    if cell.x < 1 || cell.x >= (sim_settings.grid_shape.x - 1) || cell.y < 1 || cell.y >= (sim_settings.grid_shape.y - 1) {
        return;
    }

    transfer_p2g_mpmdac(id.x, cell);
}

fn quantize_i32(value: f32) -> i32 {
    // Keep conversion inside i32 range before atomicAdd.
    let i32_max_f = 2147483647.0;
    let clamped = clamp(value, -i32_max_f, i32_max_f);
    return i32(round(clamped));
}

fn transfer_p2g_mpmdac(p_idx: u32, cell: vec2u) {
    // the stencil is offset by half a cell as it is in the middle of the cell
    let grid_pos = particles_position[p_idx] / sim_settings.cell_size - vec2f(0.5);
    let base_node = vec2u(floor(grid_pos - vec2f(0.5)));

    let p_mass = particles_mass[p_idx];
    let p_velocity = particles_velocity[p_idx];
    let affine_matrix = particles_affine_matrix[p_idx];

    // terrain metrics at the particle cell (terrain analysis of the
    // terrain-following model: xyz = surface normal)
    let terrain_data = textureLoad(terrain_geometry_texture, vec2<i32>(cell), 0);
    let normal = normalize(terrain_data.xyz);
    let n_z = max(normal.z, 0.2);
    // surface area per horizontal area
    let J = 1.0 / n_z;

    // MPMDAC particle depth from the previous step's grid mass, gathered with the
    // same B-spline weights over the 3x3 node stencil. Unlike a per-particle
    // depth from det(F) this sees sub-cell clumping: particles that bunch up
    // sit on locally higher column mass and receive the spreading pressure
    // gradient, instead of accumulating invisible compression that releases
    // in bursts.
    var gathered_mass = 0.0;
    for (var i: u32 = 0; i < 3; i++) {
        for (var j: u32 = 0; j < 3; j++) {
            let node_coords = base_node + vec2u(i, j);
            let distance = calculate_distance_to_node(grid_pos, node_coords);
            let weight = calculate_weight(distance);
            gathered_mass += weight * f32(grid_mass_previous[xy_to_idx(node_coords)]) * previous_inv_mass_factor();
        }
    }
    let h_p = gathered_mass / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size * J);

    // effective bed-normal acceleration, with optional centrifugal curvature
    // correction: convex along-flow curvature (kappa < 0) lifts the flow
    let use_curvature: bool = (sim_settings.flags & (1u << 0u)) != 0u;
    var g_perp = g * n_z;
    if use_curvature {
        let speed = length(p_velocity);
        if speed > 1e-4 {
            let flow_direction = p_velocity / speed;
            let curvature_data = textureLoad(curvature_texture, vec2<i32>(cell), 0);
            let kappa = flow_direction.x * flow_direction.x * curvature_data.x
                + 2.0 * flow_direction.x * flow_direction.y * curvature_data.y
                + flow_direction.y * flow_direction.y * curvature_data.z;
            g_perp = max(g_perp + speed * speed * kappa, 0.1);
        }
    }

    // Drucker-Prager / mu(I) elastic predictor-corrector. The stored affine
    // matrix is the velocity gradient in cell units -> convert to 1/s.
    let velocity_gradient = affine_matrix * (1.0 / sim_settings.cell_size);
    let eps_dot = strain_rate_tensor(velocity_gradient);
    let eps_dot_dev = mat2_deviatoric(eps_dot);

    // Volumetric (compressible) response: the elastic volumetric strain
    // evolves with the APIC divergence; its stress adds to the lithostatic
    // pressure so compression stiffens and dilation relieves the flow.
    // One-sided plastic compaction: above the compaction pressure the
    // material densifies irreversibly (the elastic part relaxes onto the
    // compaction plateau), dilation stays elastic and clamped.
    let volumetric_state = particles_volumetric_strain[p_idx];
    var eps_v_e = volumetric_state.x;
    var eps_v_p = volumetric_state.y;
    var p_vol = 0.0;
    if sim_settings.bulk_modulus > 0.0 {
        let divergence = velocity_gradient[0][0] + velocity_gradient[1][1];
        let d_eps_v = clamp(sim_info[member].dt * divergence, -0.5, 0.5);
        eps_v_e = eps_v_e + d_eps_v;
        p_vol = -sim_settings.bulk_modulus * eps_v_e;
        if p_vol > sim_settings.compaction_pressure {
            // eps_v_e is negative in compression, the compaction strain positive
            let plateau = -sim_settings.compaction_pressure / sim_settings.bulk_modulus;
            eps_v_p = eps_v_p + (plateau - eps_v_e);
            eps_v_e = plateau;
            p_vol = sim_settings.compaction_pressure;
        }
        if eps_v_e > 0.5 {
            eps_v_e = 0.5;
            p_vol = -sim_settings.bulk_modulus * eps_v_e;
        }
        if is_nan(eps_v_e) {
            eps_v_e = 0.0;
            p_vol = 0.0;
        }
    }
    particles_volumetric_strain[p_idx] = vec2f(eps_v_e, eps_v_p);

    // plastic compaction densifies the material; the particle volume in the
    // force scatter shrinks accordingly
    let density_ratio = 1.0 + eps_v_p;
    let particle_volume = p_mass / (sim_settings.snow_density * density_ratio);

    // total mean pressure: lithostatic (from the grid depth) plus the elastic
    // volumetric response, floored at zero (no tension)
    let pressure = max(
        0.5 * sim_settings.snow_density * g_perp * h_p + p_vol,
        0.0
    );

    // 1. elastic predictor: trial stress = old stress + 2G * dt * eps_dot_dev
    let stress_state = particles_stress[p_idx];
    let tau_old = mat2x2<f32>(
        vec2f(stress_state[0][0], stress_state[0][1]),
        vec2f(stress_state[1][0], 0.0)
    );
    let plastic_strain = stress_state[1][1];
    let tau_trial = tau_old + (2.0 * sim_settings.shear_modulus * sim_info[member].dt) * eps_dot_dev;
    // equivalent shear stress tau_eq = sqrt(1/2 tau:tau); in these measures
    // the elastic response is tau_eq = G * gamma
    let tau_trial_magnitude = equivalent_shear_stress(tau_trial);

    // 2. yield stress on tau_eq: Drucker-Prager (pressure-dependent) or mu(I)
    // (rate-dependent), both with linear isotropic hardening on the
    // accumulated plastic shear strain
    var yield_stress = 0.0;
    if sim_settings.constitutive_model == 1u {
        let mu_i = mu_inertial(equivalent_shear_rate(eps_dot_dev), pressure);
        yield_stress = sim_settings.n0 + mu_i * pressure + sim_settings.hardening_modulus * plastic_strain;
    } else {
        yield_stress = sim_settings.n0
            + pressure * tan(radians(sim_settings.internal_friction_angle))
            + sim_settings.hardening_modulus * plastic_strain;
    }

    // 3. plastic corrector: radial return to the yield surface
    var tau_new = tau_trial;
    var delta_plastic_strain = 0.0;
    if tau_trial_magnitude > yield_stress {
        tau_new = tau_trial * (yield_stress / tau_trial_magnitude);
        delta_plastic_strain = (tau_trial_magnitude - yield_stress)
            / (sim_settings.shear_modulus + sim_settings.hardening_modulus);
    }
    if is_nan(tau_new[0][0]) || is_nan(tau_new[0][1]) || is_nan(tau_new[1][0]) {
        tau_new = mat2x2<f32>(vec2f(0.0), vec2f(0.0));
        delta_plastic_strain = 0.0;
    }
    particles_stress[p_idx] = mat2x2<f32>(
        vec2f(tau_new[0][0], tau_new[0][1]),
        vec2f(tau_new[1][0], plastic_strain + delta_plastic_strain)
    );

    // total stress = deviatoric + mean compression, depth-integrated
    let sigma = tau_new - pressure * identity_2x2();
    let stress_integral = h_p * sigma;

    for (var i: u32 = 0; i < 3; i++) {
        for (var j: u32 = 0; j < 3; j++) {
            let node_coords = base_node + vec2u(i, j);
            let distance = calculate_distance_to_node(grid_pos, node_coords);
            let weight = calculate_weight(distance);
            let idx = xy_to_idx(node_coords);

            let affine_velocity = p_velocity + (affine_matrix * distance);
            // atomic_float atomicAdd(&grid_mass_atomic[idx], p_mass * weight);
            // atomic_float atomicAdd(&grid_momentum_atomic[idx * 2u], p_mass * affine_velocity.x * weight);
            // atomic_float atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], p_mass * affine_velocity.y * weight);
            atomicAdd(&grid_mass_atomic[idx], u32(round(p_mass * weight * mass_factor()))); // no_atomic_float
            let momentum_x = p_mass * affine_velocity.x * weight * momentum_factor(); // no_atomic_float
            let momentum_y = p_mass * affine_velocity.y * weight * momentum_factor(); // no_atomic_float
            atomicAdd(&grid_momentum_atomic[idx * 2u], quantize_i32(momentum_x)); // no_atomic_float
            atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], quantize_i32(momentum_y)); // no_atomic_float

            // internal elastic/plastic force f_i -= V_p * (h_p * sigma_p) * grad_w_ip
            let grad_w = calculate_weight_gradient(distance);
            let internal_force = (-particle_volume) * stress_integral * grad_w;
            // atomic_float atomicAdd(&grid_forces_atomic[idx * 2u], internal_force.x);
            // atomic_float atomicAdd(&grid_forces_atomic[idx * 2u + 1u], internal_force.y);
            atomicAdd(&grid_forces_atomic[idx * 2u], quantize_i32(internal_force.x * FORCE_FACTOR)); // no_atomic_float
            atomicAdd(&grid_forces_atomic[idx * 2u + 1u], quantize_i32(internal_force.y * FORCE_FACTOR)); // no_atomic_float
        }
    }
}

// import constitutive.wgsl;
// BEGIN constitutive.wgsl
// Drucker-Prager / Mohr-Coulomb elastic predictor-corrector with mu(I)
// option for the MPMDAC (MPM depth-averaged curvilinear) model. Stresses are
// evaluated per particle from the APIC velocity gradient; the yield stress
// scales with the lithostatic pressure so active/passive earth-pressure
// behaviour emerges naturally.

fn identity_2x2() -> mat2x2<f32> {
    return mat2x2<f32>(vec2f(1.0, 0.0), vec2f(0.0, 1.0));
}

// symmetric strain-rate tensor from the velocity gradient
fn strain_rate_tensor(velocity_gradient: mat2x2<f32>) -> mat2x2<f32> {
    return 0.5 * (velocity_gradient + transpose(velocity_gradient));
}

fn mat2_deviatoric(m: mat2x2<f32>) -> mat2x2<f32> {
    let trace = m[0][0] + m[1][1];
    return m - (0.5 * trace) * identity_2x2();
}

fn frobenius_norm(m: mat2x2<f32>) -> f32 {
    return sqrt(max(
        m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[1][0] * m[1][0] + m[1][1] * m[1][1],
        0.0
    ));
}

// Equivalent shear measures of 2D deviatoric tensors (Jop et al. 2006),
// which reduce to tau_xy and the shear rate gamma_dot in simple shear, so
// literature friction coefficients and mu(I) parameters apply directly:
//   tau_eq = sqrt(1/2 tau:tau),  gamma_dot = sqrt(2 eps_dot_dev:eps_dot_dev)
fn equivalent_shear_stress(tau_dev: mat2x2<f32>) -> f32 {
    return frobenius_norm(tau_dev) / sqrt(2.0);
}

fn equivalent_shear_rate(eps_dot_dev: mat2x2<f32>) -> f32 {
    return sqrt(2.0) * frobenius_norm(eps_dot_dev);
}

// Rate-dependent mu(I) inertial rheology: the friction coefficient grows
// from mu0 at rest towards mu2 with the inertial number
//   I = gamma_dot * d / sqrt(P / rho)
fn mu_inertial(shear_rate: f32, pressure: f32) -> f32 {
    let inertial_number = shear_rate * sim_settings.grain_diameter
        / sqrt(max(pressure / sim_settings.snow_density, 1e-6));
    return sim_settings.mu0
        + (sim_settings.mu2 - sim_settings.mu0)
            / (sim_settings.i0 / max(inertial_number, 1e-9) + 1.0);
}

// END constitutive.wgsl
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
// import bspline.wgsl;
// BEGIN bspline.wgsl
// Quadratic B-spline weights of the particle <-> grid transfers. Needs
// sim_settings (calculate_weight_gradient).

fn quadratic_weight(d: f32) -> f32 {
    let abs_d = abs(d);
    if abs_d < 0.5 {
        return 0.75 - abs_d * abs_d;
    } else if abs_d < 1.5 {
        return 0.5 * pow(1.5 - abs_d, 2.0);
    }
    return 0.0;
}

fn calculate_weight(distance: vec2f) -> f32 {
    return quadratic_weight(distance.x) * quadratic_weight(distance.y);
}

// derivative of quadratic_weight with respect to its (cell-unit) argument
fn quadratic_weight_gradient(d: f32) -> f32 {
    let abs_d = abs(d);
    if abs_d < 0.5 {
        return -2.0 * d;
    } else if abs_d < 1.5 {
        return -sign(d) * (1.5 - abs_d);
    }
    return 0.0;
}

// physical gradient of the 2D B-spline weight, in 1/m
fn calculate_weight_gradient(distance: vec2f) -> vec2f {
    return vec2f(
        quadratic_weight_gradient(distance.x) * quadratic_weight(distance.y),
        quadratic_weight(distance.x) * quadratic_weight_gradient(distance.y)
    ) / sim_settings.cell_size;
}

fn calculate_distance_to_node(particle_position: vec2f, node_position: vec2u) -> vec2f {
    return particle_position - vec2f(node_position);
}

fn get_base_node(grid_pos: vec2f) -> vec2u {
    return vec2u(floor(grid_pos - vec2f(0.5)));
}

// END bspline.wgsl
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
// import force_quantization.wgsl;
// BEGIN force_quantization.wgsl
// Fixed-point factors of the integer-atomic force and pressure sums (the mass
// and momentum factors live in quantization.wgsl).

// depth-integrated internal force (h * sigma * grad_w * area, ~1e4..1e5 N per node contribution)
const FORCE_FACTOR: f32 = 1e-3; // i32 limit is 2.1e6 N per node
const INV_FORCE_FACTOR: f32 = 1 / FORCE_FACTOR;
// weak-form pressure sum m_p h_p / 2 grad_w (kg) of the curvilinear model,
// node sum = node_mass * |grad h|: 0.001 kg resolves thin front nodes
//   (rho*cell^2*h*J ~ 6e4 kg * 1 * 1e3 = 6e7 < 2.1e9)
const PRESSURE_FACTOR: f32 = 1e3;
const INV_PRESSURE_FACTOR: f32 = 1 / PRESSURE_FACTOR;

// END force_quantization.wgsl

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
