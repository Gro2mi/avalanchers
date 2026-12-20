struct TimestepDataArray {
    trajectories: array<TimestepData, 3>,
};

struct TimestepData {
    velocity: vec3f,
    dt: f32,
    acceleration_tangential: vec3f,
    acceleration_friction_magnitude: f32,
    position: vec3f,
    elevation: f32,
    normal: vec3f,
    g_eff: f32,
    acceleration_normal: vec3f,
    _pad1: f32,
    uv: vec2f,
    _pad2: vec2f,
};

// @group(0) @binding(0) var<uniform> sim_settings: sim_settings;
@group(0) @binding(1) var<storage, read_write> sim_info: array<SimInfo>;
@group(0) @binding(2) var terrain_metrics: texture_2d<f32>;
@group(0) @binding(3) var tex_sampler: sampler;
@group(0) @binding(4) var<storage, read_write> particles_position: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> particles_velocity: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> particles_state: array<u32>;
@group(0) @binding(7) var<storage, read> grid_velocity: array<vec2<f32>>;

@group(0) @binding(8) var<storage, read_write> atomic_values: array<AtomicValues>;
@group(0) @binding(9) var<storage, read_write> out_timestep_data: array<TimestepDataArray>; // trajectory data, fixed size 3

// @group(0) @binding(10) var velocity_stretch_factor_texture: texture_2d<f32>;
@group(0) @binding(10) var<storage, read_write> out_debug: array<f32>;
@group(0) @binding(11) var<storage, read_write> particles_affine_matrix: array<mat2x2<f32>>;

@group(0) @binding(12) var dem_texture: texture_2d<f32>;
@group(0) @binding(13) var<storage, read_write> particles_elevation: array<f32>;
@group(0) @binding(14) var<storage, read_write> particles_velocity_z: array<f32>;

const density: f32 = 200.0;
override WG_SIZE_1D: u32 = 1u;
@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn g2p(
    @builtin(global_invocation_id) pId: vec3<u32>,
    @builtin(local_invocation_id) lId: vec3<u32>
) {
    let particleId = pId.x;
    let localId = lId.x;

    if particleId >= sim_info[member].number_particles {
        return;
    }
    if (sim_info[member].flags & SIM_INFO_STOPPED) != 0u {
        return;
    }
    let previous_state = particles_state[particleId];
    if (previous_state & PARTICLE_STOPPED) != 0u {
        return;
    }
    var position = particles_position[particleId];
    var velocity = particles_velocity[particleId];
    let uv = position_to_uv(position);
    // let grid_values = textureSampleLevel(velocity_stretch_factor_texture, tex_sampler, uv, 0);
    // let u_contravariant = grid_values.x;
    // let v_contravariant = grid_values.y;
    // let l_x = grid_values.z;
    // let l_y = grid_values.w;
    let terrain_data = textureSampleLevel(terrain_metrics, tex_sampler, uv, 0);
    let l_x = terrain_data.x;
    let l_y = terrain_data.y;
    let slope = terrain_slope_at_uv(uv);

    if is_nan(l_x) {
        var state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED | PARTICLE_OUT_OF_DEM_DATA;
        particles_state[particleId] = state;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        sim_info[member].flags |= SIM_INFO_PARTICLE_OUT_OF_DEM_DATA;
        return;
    }
    let update = transfer_g2p(particleId);
    let interpolated_velocity = update.velocity;
    var dt = sim_info[member].dt;

    let speed = surface_speed(slope, interpolated_velocity);
    if speed > MAX_PARTICLE_SPEED {
        particles_state[particleId] = sim_info[member].timestep | PARTICLE_STOPPED | PARTICLE_UNPHYSICAL_SPEED;
        particles_velocity[particleId] = vec2f(0.0);
        particles_velocity_z[particleId] = 0.0;
        particles_affine_matrix[particleId] = mat2x2<f32>(vec2f(0.0), vec2f(0.0));
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        sim_info[member].flags |= SIM_INFO_UNPHYSICAL_SPEED;
        return;
    }
    let new_state = next_rest_state(previous_state, speed, sim_info[member].timestep);
    particles_state[particleId] = new_state;
    let resting = (new_state & PARTICLE_RESTING) != 0u;
    if resting {
        particles_velocity[particleId] = vec2f(0.0);
        particles_velocity_z[particleId] = 0.0;
        particles_affine_matrix[particleId] = mat2x2<f32>(vec2f(0.0), vec2f(0.0));
        atomicAdd(&atomic_values[member].resting_particles, 1u);
        return;
    }

    let new_velocity = interpolated_velocity;
    position = position + new_velocity * dt;

    particles_position[particleId] = position;
    particles_velocity[particleId] = new_velocity;
    let uv_new = position_to_uv(position);
    let elevation = get_elevation(uv_new);
    particles_elevation[particleId] = elevation;
    let slope_new = terrain_slope_at_uv(uv_new);
    particles_velocity_z[particleId] = dot(slope_new, new_velocity);

    // The shared gather uses particle-minus-node offsets; C uses node-minus-particle.
    particles_affine_matrix[particleId] = update.affine_matrix * -1.0;

    if particleId == sim_info[member].number_particles / 2u {
        var current: TimestepData;
        current.position = vec3f(position, elevation);
        current.velocity = surface_velocity(slope_new, new_velocity);
        current.uv = uv;
        current.dt = dt;
        current.acceleration_tangential = vec3f(0.0);
        current.acceleration_friction_magnitude = 0.0;
        current.elevation = 0.0;
        current.normal = vec3f(0.0, 0.0, 0.0);
        current.g_eff = 0.0;
        current.acceleration_normal = vec3f(0.0);
        current._pad1 = 0.0;
        current._pad2 = vec2f(0.0);
        update_output_data(0u, sim_info[member].timestep - 1, current);

        // out_debug[2] = f32(p.position.x);
    }
    if particleId == sim_info[member].number_particles / 2u {
        // atomicMax(&atomicBuffer.counter, step_count);
        out_debug[0] = f32(position.x);
        out_debug[1] = f32(position.y);
        out_debug[2] = f32(uv.x);
        out_debug[3] = f32(uv.y);
        out_debug[5] = f32(sim_info[member].timestep);
        out_debug[6] = f32(sim_info[member].number_particles);
        out_debug[7] = f32(sim_settings.released_particles_per_cell);
        out_debug[8] = f32(sim_settings.grid_shape.x);
        out_debug[9] = f32(sim_settings.grid_shape.y);
        out_debug[10] = f32(sim_settings.world_size.x);
        out_debug[11] = f32(sim_settings.world_size.y);
        out_debug[12] = f32(sim_settings.friction_coefficient);
    }

    if is_nan(position.x) {
        var state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
        state |= PARTICLE_OUT_OF_DEM_DATA;
        particles_state[particleId] = state;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        sim_info[member].flags |= SIM_INFO_IS_NAN;
        sim_info[member].flags |= SIM_INFO_PARTICLE_OUT_OF_DEM_DATA;
        return;
    }
    if is_nan(velocity.x) {
        var state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
        state |= PARTICLE_OUT_OF_DEM_DATA;
        particles_state[particleId] = state;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        sim_info[member].flags |= SIM_INFO_IS_NAN;
        return;
    }

    // we leave a two cell boundary
    if position.x < 2.0 * sim_settings.cell_size 
        || position.x > sim_settings.world_size.x - 2.0 * sim_settings.cell_size
        || position.y < 2.0 * sim_settings.cell_size 
        || position.y > sim_settings.world_size.y - 2.0 * sim_settings.cell_size {//|| elevation < sim_info.elevation_threshold {
        var state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
        state |= PARTICLE_OUT_OF_BOUNDS;
        particles_state[particleId] = state;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        sim_info[member].flags |= SIM_INFO_OUT_OF_BOUNDS;
        return;
    }
}

fn get_elevation(uv: vec2f) -> f32 {
    // TODO: fix interpolation at the edges of the texture
    return textureSampleLevel(dem_texture, tex_sampler, uv, 0).x;
}
fn update_output_data(trajectory: u32, timestep: u32, timestep_data: TimestepData) {
    if (sim_settings.flags & SIM_FLAG_TIMESTEP_DATA) != 0u {
        out_timestep_data[timestep].trajectories[trajectory] = timestep_data;
    }
}

// fn acceleration_by_normal_friction(effective_acceleration_normal: vec3f, particle: Particle, h: f32) -> f32 {
//     let mass_per_area = particle.mass / (sim_settings.cell_size * sim_settings.cell_size) * f32(sim_settings.released_particles_per_cell);
//     let velocity_magnitude = length(particle.velocity);
//     let model = sim_settings.friction_model;
//     if velocity_magnitude < sim_settings.velocity_threshold || model >= 6u {
//         return 0.0f;
//     }
//     // standard 0.155, samos: standard 0.155, small 0.22, medium 0.17
//     let friction_coefficient = sim_settings.friction_coefficient;
//     let normal_stress = length(effective_acceleration_normal) * mass_per_area;
//     const min_shear_stress = 70f;
//     var shear_stress = 0.0f;
//     //actually: friction model: 0 coulomb, 1 voellmy, 2 voellmy minshear, 3 samosAt, 4 voellmy with cohesion
//     // Coulomb friction model
//     if model == 0u || model == 1u || model == 2u {
//         shear_stress = friction_coefficient * normal_stress;
//     }
//     // samosAT friction model
//     else if model == 3 {
//         let rs0 = 0.222;
//         let rs = density * velocity_magnitude * velocity_magnitude / (normal_stress + 0.001);
//         shear_stress = normal_stress * friction_coefficient * (1.0 + rs0 / (rs0 + rs));
//     }
//     // check https://ramms.ch/ramms-avalanche/friction-parameters/
//     else if model == 4u {
//         // let n0 = sim_settings.n0;
//         // shear_stress = friction_coefficient * normal_stress + (1 - friction_coefficient) * n0 - (1 - friction_coefficient) * n0 * exp(-normal_stress / n0);
//     }
//     // mu(I) friction model
//     else if model == 5u {
//         let grain_diameter = sim_settings.grain_diameter;
//         let i0 = sim_settings.i0;
//         let mu0 = sim_settings.mu0;
//         let mu2 = sim_settings.mu2;
//         let inertial_number = 2.5*sqrt(velocity_magnitude) / h * grain_diameter / sqrt(max(length(effective_acceleration_normal), 1e-6) * h);
//         let muI = mu0 + (mu2 - mu0) / (i0 / inertial_number + 1.0);
//         shear_stress = muI * normal_stress;
//     }
//     let acceleration_magnitude = shear_stress / max(mass_per_area, 1e-6);
//     return acceleration_magnitude;
// }

// fn acceleration_by_drag_friction(effective_acceleration_normal: vec3f, particle: Particle, h: f32) -> f32 {
//     let model = sim_settings.friction_model;
//     if model == 0u || model >= 4u {
//         return 0.0f;
//     }
//     let velocity_magnitude2 = dot(particle.velocity, particle.velocity);
//     if velocity_magnitude2 < sim_settings.velocity_threshold * sim_settings.velocity_threshold {
//         return 0.0f;
//     }
//     let mass_per_area = particle.mass / (sim_settings.cell_size * sim_settings.cell_size) * f32(sim_settings.released_particles_per_cell);
//     var shear_stress = 0.0f;
//     let density_velocity_magnitude2 = sim_settings.snow_density * velocity_magnitude2;
//     // friction model: 0 coulomb, 1 voellmy, 2 voellmy minshear, 3 samosAt
//     // Voellmy friction model
//     if model == 1u {
//         shear_stress = density_velocity_magnitude2 * g / sim_settings.drag_coefficient;
//     }
//     // Voellmy min shear friction model
//     else if model == 2u {
//         const min_shear_stress = 70f;
//         shear_stress = min_shear_stress + density_velocity_magnitude2 * g / sim_settings.drag_coefficient;
//     }
//     // samosAT friction model
//     else if model == 3u {
//         let min_shear_stress_samosat = 0f;
//         let rs0 = 0.222;
//         let kappa_inv = 2.32558; // 1/kappa, standard kappa = 0.43
//         let r_inv = 20.0; // 1/r, standard r = 0.05
//         let b = 4.13;
//         let normal_stress = length(effective_acceleration_normal) * mass_per_area;
//         let rs = density_velocity_magnitude2 / (normal_stress + 0.001);
//         var div = max(h * r_inv, 1.0);
//         div = log(div) * kappa_inv + b;
//         shear_stress = min_shear_stress_samosat + density_velocity_magnitude2 / (div * div);
//     }
//     let acceleration_magnitude = shear_stress / mass_per_area;
//     return acceleration_magnitude;
// }

// import curvilinear_geometry.wgsl;
// BEGIN curvilinear_geometry.wgsl
// Velocities are horizontal contravariant components q = (dx/dt, dy/dt).
// For z = B(x,y), G = I + grad(B) grad(B)^T.
fn surface_inverse_metric(slope: vec2f, covector: vec2f) -> vec2f {
    return covector - slope * dot(slope, covector) / (1.0 + dot(slope, slope));
}

fn surface_velocity(slope: vec2f, velocity: vec2f) -> vec3f {
    return vec3f(velocity, dot(slope, velocity));
}

fn surface_speed(slope: vec2f, velocity: vec2f) -> f32 {
    return length(surface_velocity(slope, velocity));
}

fn terrain_slope_at_uv(uv: vec2f) -> vec2f {
    let offset = 1.0 / vec2f(sim_settings.grid_shape);
    return vec2f(
        textureSampleLevel(dem_texture, tex_sampler, uv + vec2f(offset.x, 0.0), 0).x
            - textureSampleLevel(dem_texture, tex_sampler, uv - vec2f(offset.x, 0.0), 0).x,
        textureSampleLevel(dem_texture, tex_sampler, uv + vec2f(0.0, offset.y), 0).x
            - textureSampleLevel(dem_texture, tex_sampler, uv - vec2f(0.0, offset.y), 0).x
    ) / (2.0 * sim_settings.cell_size);
}

// END curvilinear_geometry.wgsl
// import transfer_g2p_affine.wgsl;
// BEGIN transfer_g2p_affine.wgsl
struct G2PUpdate {
    velocity: vec2f,
    affine_matrix: mat2x2<f32>,
};

fn transfer_g2p(p_idx: u32) -> G2PUpdate {
    let grid_pos = particles_position[p_idx] / sim_settings.cell_size - vec2f(0.5);
    let base_node = vec2u(floor(grid_pos - vec2f(0.5)));
    
    var interpolated_velocity = vec2f(0.0);
    var new_affine_matrix = mat2x2<f32>(vec2<f32>(0.0), vec2<f32>(0.0));

    for (var i: u32 = 0; i < 3; i++) {
        for (var j: u32 = 0; j < 3; j++) {
            let node_coords = base_node + vec2u(i, j);
            let distance = calculate_distance_to_node(grid_pos, node_coords);
            let weight = calculate_weight(distance);
            let idx = xy_to_idx(node_coords);
            let grid_vel = grid_velocity[idx];
            interpolated_velocity += weight * grid_vel;
            new_affine_matrix += 4.0 * weight * mat2x2<f32>(
                grid_vel * distance.x,
                grid_vel * distance.y
            );
        }
    }
    return G2PUpdate(interpolated_velocity, new_affine_matrix);
}

// END transfer_g2p_affine.wgsl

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
// import particle_state.wgsl;
// BEGIN particle_state.wgsl
// Particle state flags and the reversible resting state. Needs sim_settings.

// Fastest particle speed (m/s) taken as physical. Dense flow avalanches reach
// about 60-80 m/s and the integer atomic grid holds momentum up to
// MAX_FLOW_VELOCITY = 100 m/s for a full MAX_FLOW_THICKNESS node (faster for
// thinner nodes); a faster particle comes from a numerical blow-up (e.g. a cliff of no-data elevations) and is stopped.
// Mirrors compute_core::MAX_PARTICLE_SPEED.
const MAX_PARTICLE_SPEED: f32 = 150.0;
// stopped for exceeding MAX_PARTICLE_SPEED
const PARTICLE_UNPHYSICAL_SPEED: u32 = 1u << 25u;
// reversible low-speed state; the low bits (below PARTICLE_UNPHYSICAL_SPEED)
// hold the rest start step while resting and the consecutive slow-step count
// while moving
const PARTICLE_RESTING: u32 = 1u << 26u;
// consecutive slow steps before a particle rests
const REST_STEPS: u32 = 20u;
const PARTICLE_FLYING: u32 = 1u << 27u;
const PARTICLE_OUT_OF_BOUNDS: u32 = 1u << 28u;
const PARTICLE_IS_NAN: u32 = 1u << 29u;
const PARTICLE_OUT_OF_DEM_DATA: u32 = 1u << 30u;
const PARTICLE_STOPPED: u32 = 1u << 31u;

// Reversible resting: a particle rests after REST_STEPS consecutive slow steps
// and wakes once the gathered grid speed exceeds twice the threshold. Resting
// particles keep depositing mass but no momentum and do not move, which removes
// sub-threshold creep inside deposits. Returns the new state: its low bits hold
// the slow-step counter while moving and the rest start step while resting.
fn next_rest_state(previous_state: u32, speed: f32, timestep: u32) -> u32 {
    let low_mask = PARTICLE_UNPHYSICAL_SPEED - 1u;
    var resting = (previous_state & PARTICLE_RESTING) != 0u;
    var low_bits = previous_state & low_mask;
    if resting {
        if speed > 2.0 * sim_settings.velocity_threshold {
            resting = false;
            low_bits = 0u;
        }
    } else if speed < sim_settings.velocity_threshold {
        low_bits = min(low_bits + 1u, REST_STEPS);
        if low_bits >= REST_STEPS {
            resting = true;
            low_bits = timestep & low_mask;
        }
    } else {
        low_bits = 0u;
    }
    return (previous_state & ~(PARTICLE_RESTING | low_mask))
        | select(0u, PARTICLE_RESTING, resting)
        | low_bits;
}

// END particle_state.wgsl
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