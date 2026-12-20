struct TimestepDataArray {
    trajectories: array<TimestepData, 3>,
};

struct TimestepData {
    velocity: vec3f,                        // 12 bytes     12
    dt: f32,                          //  4 bytes     16
    acceleration_tangential: vec3f,         // 12 bytes     28
    acceleration_friction_magnitude: f32,   //  4 bytes     32
    position: vec3f,                        // 12 bytes     44
    elevation: f32,                         //  4 bytes     48
    normal: vec3f,                          // 12 bytes     60
    g_eff: f32,                             //  4 bytes     64
    acceleration_normal: vec3f,             // 12 bytes     76
    // padding                                  4 bytes     80
    uv: vec2f,                              //  8 bytes     88
    // padding                                  12 bytes    96
};

// @group(0) @binding(0) var<uniform> sim_settings: sim_settings;
@group(0) @binding(1) var<storage, read_write> sim_info: array<SimInfo>;
@group(0) @binding(2) var dem_texture: texture_2d<f32>;
@group(0) @binding(3) var normals_texture: texture_2d<f32>;
@group(0) @binding(4) var tex_sampler: sampler;
@group(0) @binding(5) var<storage, read_write> particles_position: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> particles_elevation: array<f32>;
@group(0) @binding(7) var<storage, read_write> particles_velocity: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> particles_velocity_z: array<f32>;
@group(0) @binding(9) var<storage, read_write> particles_mass: array<f32>;
@group(0) @binding(10) var<storage, read_write> particles_state: array<u32>;

@group(0) @binding(11) var<storage, read_write> atomic_values: array<AtomicValues>;

@group(0) @binding(12) var<storage, read_write> grid_peak_velocity_buffer: array<atomic<u32>>; // trajectory texture
@group(0) @binding(13) var<storage, read_write> out_timestep_data: array<TimestepDataArray>; // trajectory data, fixed size 3

@group(0) @binding(14) var curvature_texture: texture_2d<f32>;
@group(0) @binding(15) var<storage, read_write> out_debug: array<f32>;
@group(0) @binding(16) var<storage, read_write> grid_mass_atomic: array<u32>; // no_atomic_float
// atomic_float @group(0) @binding(16) var<storage, read_write> grid_mass_atomic: array<f32>; // atomic_float
@group(0) @binding(17) var<storage, read> grad_h: array<vec2f>;
@group(0) @binding(18) var<storage, read> grid_velocity_buffer: array<vec2f>;
// @group(0) @binding(11) var<storage, read_write> atomicBuffer: AtomicData;

override WG_SIZE_1D: u32 = 1u;
@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn compute_particles(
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
    var state = particles_state[particleId];
    if (state & PARTICLE_STOPPED) != 0u {
        return;
    }
    let p = particles_position[particleId];
    var position = vec3f(p.x, p.y, particles_elevation[particleId]);
    let uv = position_to_uv(position.xy);

    // Missing DEM data makes the sampled normal NaN. Check the sample, not
    // the normalized vector: NVIDIA drops NaN checks of computed values, and
    // the particle then went on with NaN friction and a NaN position (flagged
    // is_nan instead of out_of_dem_data).
    let normal_sample = textureSampleLevel(normals_texture, tex_sampler, uv, 0).xyz;
    let normal = normalize(normal_sample);

    if is_nan(normal_sample.x) || is_nan(normal_sample.y) || is_nan(normal_sample.z) {
        state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
        state |= PARTICLE_OUT_OF_DEM_DATA;
        particles_state[particleId] = state;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        sim_info[member].flags |= SIM_INFO_PARTICLE_OUT_OF_DEM_DATA;
        return;
    }

    let use_curvature: bool = (sim_settings.flags & (1u << 0u)) != 0u;
    let use_particle_interaction: bool = (sim_settings.flags & (1u << 1u)) != 0u;
    let use_earth_pressure_coefficient: bool = (sim_settings.flags & (1u << 2u)) != 0u;
    let use_entrainment: bool = (sim_settings.flags & (1u << 3u)) != 0u;

    let mass = particles_mass[particleId];
    let velocity_xy = particles_velocity[particleId];
    let velocity_z = particles_velocity_z[particleId];
    var velocity = vec3f(velocity_xy.x, velocity_xy.y, velocity_z);
    // --- project velocity onto tangent plane ---
    velocity = velocity - dot(velocity, normal) * normal;
    let v_prev = velocity;
    let v = velocity;

    // --- compute driving accelerations ---
    const acceleration_gravity = vec3f(0.0, 0.0, -g);
    let acceleration_normal = g * normal.z * normal;
    let acceleration_tangential = acceleration_gravity + acceleration_normal;
    // uKu, K curvature matrix
    var centrifugal_acceleration = 0f;
    if use_curvature {
        centrifugal_acceleration = normal.z * get_bed_curvature(position, velocity) * dot(velocity, velocity);
    }
    let effective_acceleration_normal = max(0f, centrifugal_acceleration + length(acceleration_normal));

    // pressure acceleration, G2P step, TODO account for slope angle in P2G and G2P
    var interpolated_grad_h = vec2f(0.0);
    var interpolated_h = 0.0;

    let cell_pos = position.xy / sim_settings.cell_size;
    let base_node = get_base_node(cell_pos);

    var accel_lateral = vec3f(0.0, 0.0, 0.0);
    if use_particle_interaction {
        var interpolated_mass = 0.0;
        let safe_normal_z = max(1e-3, normal.z);
        let grid_pos = position.xy / sim_settings.cell_size - vec2f(0.5);
        let base_node = vec2u(floor(grid_pos - vec2f(0.5)));
        let inv_factor = 1 / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size) * safe_normal_z;
        for (var i: u32 = 0; i < 3; i++) {
            for (var j: u32 = 0; j < 3; j++) {
                let node_coords = base_node + vec2u(i, j);
                let distance = calculate_distance_to_node(grid_pos, node_coords);
                let weight = calculate_weight(distance);
                let node_idx = xy_to_idx(node_coords);
                interpolated_grad_h += weight * grad_h[node_idx];
                
                interpolated_mass += weight * f32(grid_mass_atomic[node_idx]) * inv_mass_factor(); // no_atomic_float
                // atomic_float interpolated_mass += weight * grid_mass_atomic[node_idx];
            }
        }
        interpolated_h = interpolated_mass / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size) * safe_normal_z;
        accel_lateral = vec3f(interpolated_grad_h.x, interpolated_grad_h.y, (normal.x * interpolated_grad_h.x + normal.y * interpolated_grad_h.y) / safe_normal_z) * min(g*normal.z, effective_acceleration_normal);
        // accel_lateral = vec3f(interpolated_grad_h.x, interpolated_grad_h.y, (normal.x * interpolated_grad_h.x + normal.y * interpolated_grad_h.y) / safe_normal_z);


        // accel_lateral = force_local_to_world(interpolated_grad_h, normal) * effective_acceleration_normal;
        // accel_lateral = vec3interpolated_grad_h * effective_acceleration_normal;
        // accel_lateral = (accel_lateral - dot(accel_lateral, normal) * normal);
    }
    // var dt = sim_settings.cfl * sim_settings.cell_size / (sim_info.max_velocity + sim_settings.velocity_threshold);
    var dt = sim_info[member].dt;

    // --- update velocity with driving accelerations ---
    velocity = velocity + (acceleration_tangential + accel_lateral) * dt;
    let grid_velocity_buffer_value = grid_velocity_buffer[position_to_idx(position.xy)];
    let visc_factor = 0.001 * (length(velocity) - length(grid_velocity_buffer_value));
    // velocity = velocity * (1 - visc_factor);

    // --- compute resisting accelerations ---
    // particle-equivalent flow depth: density * h_particle reproduces the
    // particle's share of the local column mass per unit area
    let h_particle = mass / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size)
        * f32(sim_settings.released_particles_per_cell);
    let velocity_magnitude = length(velocity);
    let acceleration_friction_magnitude = basal_friction_acceleration(effective_acceleration_normal, sim_settings.snow_density, velocity_magnitude, h_particle, sim_settings.friction_model, settings_friction_parameters());

    // --- update velocity with resisting accelerations ---
    let velocity_length = length(velocity);
    if velocity_length < acceleration_friction_magnitude * dt {
        dt = velocity_length / max(acceleration_friction_magnitude, 1e-6);
        state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
    }
    if velocity_length > sim_settings.velocity_threshold {
        velocity -= acceleration_friction_magnitude * (velocity / velocity_length) * dt;
    }
    // --- update position: curvature-corrected trapezoidal arc step ---
    let v_step = arc_step_velocity(v_prev, velocity);
    let kappa = normal.z * get_bed_curvature(position, v_step);
    var new_position = arc_step(position, v_step, normal, kappa, dt);
    var new_uv = position_to_uv(new_position.xy);
    var elevation = get_elevation(new_uv);
    position = new_position;
    // TODO more sophisticated projection methods
    
    let seed = 42u;
    var rng_seed = pcg_hash((pId.x * 73856093u) ^
    (pId.y * 19349663u) ^
    seed);
    // randomize the height within the interpolated_h range for viz
    position.z = elevation + interpolated_h * rand1(&rng_seed)*1;

    if particleId == sim_info[member].number_particles / 2u {
        var current: TimestepData;
        current.position = position;
        current.velocity = velocity;
        current.dt = dt;
        current.acceleration_tangential = acceleration_tangential;
        current.acceleration_friction_magnitude = acceleration_friction_magnitude;
        current.normal = normal;
        current.acceleration_normal = acceleration_normal;
        current.elevation = elevation;
        current.uv = new_uv;
        current.g_eff = length(accel_lateral);
        update_output_data(0u, sim_info[member].timestep - 1, current);

        // out_debug[2] = f32(p.position.x);
    }

    // --- update output ---
    let v_mag = length(velocity);

    if is_finite(v_mag) && bitcast<u32>(v_mag) > atomicLoad(&atomic_values[member].peak_velocity) {
        atomicMax(&atomic_values[member].peak_velocity, bitcast<u32>(v_mag));
    }

    let cell_index = uv_to_idx(new_uv);
    // atomicAdd(&grid_cell_count_buffer[cell_index], 1u);
    // the host reads this buffer as f32, positive floats keep their ordering when bitcast to u32
    if is_finite(v_mag) && bitcast<u32>(v_mag) > atomicLoad(&grid_peak_velocity_buffer[cell_index]) {
            atomicMax(&grid_peak_velocity_buffer[cell_index], bitcast<u32>(v_mag)); 
        }
   
    if particleId == sim_info[member].number_particles / 2u {
        // atomicMax(&atomicBuffer.counter, step_count);
        out_debug[0] = f32(position.x);
        out_debug[1] = f32(position.y);
        out_debug[2] = f32(new_uv.x);
        out_debug[3] = f32(new_uv.y);
        out_debug[5] = f32(sim_info[member].timestep);
        out_debug[6] = f32(sim_info[member].number_particles);
        out_debug[7] = f32(sim_settings.released_particles_per_cell);
        out_debug[8] = f32(sim_settings.grid_shape.x);
        out_debug[9] = f32(sim_settings.grid_shape.y);
        out_debug[10] = f32(sim_settings.world_size.x);
        out_debug[11] = f32(sim_settings.world_size.y);
        out_debug[12] = f32(sim_settings.friction_coefficient);
        out_debug[13] = bitcast<f32>(atomicLoad(&atomic_values[member].peak_flow_thickness));
        out_debug[14] = f32(uv_to_cell(new_uv).x);
        out_debug[15] = f32(uv_to_cell(new_uv).y);
        out_debug[16] = f32(uv_to_idx(new_uv));
    }

    if is_nan(position.x) {
        state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
        state |= PARTICLE_IS_NAN;
        position.z = elevation;
        particles_state[particleId] = state;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        sim_info[member].flags |= SIM_INFO_IS_NAN;
        sim_info[member].flags |= SIM_INFO_PARTICLE_OUT_OF_DEM_DATA;
        return;
    }
    if is_nan(velocity.x) {
        state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
        state |= PARTICLE_IS_NAN;
        position.z = elevation;
        particles_state[particleId] = state;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        sim_info[member].flags |= SIM_INFO_IS_NAN;
        return;
    }

    if length(velocity) > MAX_PARTICLE_SPEED {
        state = sim_info[member].timestep | PARTICLE_STOPPED | PARTICLE_UNPHYSICAL_SPEED;
        position.z = elevation;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        update_particle(particleId, position, vec3f(0.0), state);
        sim_info[member].flags |= SIM_INFO_UNPHYSICAL_SPEED;
        return;
    }
    // stop criterion friction
    if (state & PARTICLE_STOPPED) != 0u || length(velocity) < sim_settings.velocity_threshold {
        state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
        position.z = elevation;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        update_particle(particleId, position, velocity, state);
        return;
    }
    // we leave two cells boundary
    if position.x < 2.1 * sim_settings.cell_size 
        || position.x > sim_settings.world_size.x - 2.1 * sim_settings.cell_size
        || position.y < 2.1 * sim_settings.cell_size 
        || position.y > sim_settings.world_size.y - 2.1 * sim_settings.cell_size {//|| elevation < sim_info.elevation_threshold {
        state = sim_info[member].timestep;
        state |= PARTICLE_STOPPED;
        state |= PARTICLE_OUT_OF_BOUNDS;
        position.z = elevation;
        atomicAdd(&atomic_values[member].stopped_particles, 1u);
        update_particle(particleId, position, velocity, state);
        sim_info[member].flags |= SIM_INFO_OUT_OF_BOUNDS;
        return;
    }
    update_particle(particleId, position, velocity, state);
}

fn get_bed_curvature(position: vec3f, velocity: vec3f) -> f32 {
    // a particle at rest has no flow direction: normalize(0) is undefined in
    // WGSL (NaN on llvmpipe), and max(0, NaN) in the caller then gives 0 on
    // some drivers and NaN on others
    let speed = length(velocity);
    if speed < 1e-6 {
        return 0.0;
    }
    let uv = position_to_uv(position.xy);
    // Hessian (B_xx, B_xy, B_yy) as written by analyze_terrain.wgsl
    let hessian = textureSampleLevel(curvature_texture, tex_sampler, uv, 0.0).xyz;
    // Next to missing DEM data the sample is NaN. Check it here, on the
    // sampled value: NVIDIA drops the is_finite check of the product in
    // arc_step, so a NaN curvature turned the position NaN and the particle
    // was flagged is_nan instead of reaching the gap (out_of_dem_data).
    if is_nan(hessian.x) || is_nan(hessian.y) || is_nan(hessian.z) {
        return 0.0;
    }
    let t_hat = velocity / speed;
    return hessian_quadratic_form(hessian, t_hat.xy);
}
fn force_local_to_world(
    force_local: vec2<f32>,
    normal: vec3<f32>
) -> vec3<f32> {
    // Choose a reference axis that is not parallel to the normal.
    var reference = vec3<f32>(1.0, 0.0, 0.0);

    if abs(normal.x) > 0.9 {
        reference = vec3<f32>(0.0, 0.0, 1.0);
    }

    // First tangent direction in the plane.
    let e1 = normalize(cross(reference, normal));

    // Second tangent direction in the plane.
    let e2 = cross(normal, e1);

    // Transform from local plane coordinates to world coordinates.
    return force_local.x * e1
         + force_local.y * e2
         + 0f * normal;
}

fn update_particle(particleId: u32, position: vec3f, velocity: vec3f, state: u32) {
    particles_position[particleId] = position.xy;
    particles_elevation[particleId] = position.z;
    particles_velocity[particleId] = velocity.xy;
    particles_velocity_z[particleId] = velocity.z;
    particles_state[particleId] = state;
    // mass is constant for now
    // particles_mass[particleId] = mass; 
}

fn update_output_data(trajectory: u32, timestep: u32, timestep_data: TimestepData) {
    if (sim_settings.flags & SIM_FLAG_TIMESTEP_DATA) != 0u {
        out_timestep_data[timestep].trajectories[trajectory] = timestep_data;
    }
}

const TEXTURE_GATHER_OFFSET = 1.0f / 512.0f;
// Samples height texture with bilinear filtering.
fn get_elevation(uv: vec2f) -> f32 {
    return textureSampleLevel(dem_texture, tex_sampler, uv, 0).x;
}

fn get_normal(uv: vec2f) -> vec3f {
    return normalize(textureSampleLevel(normals_texture, tex_sampler, uv, 0).xyz);
}

fn get_curvature(uv: vec2f) -> vec3f {
    return textureSampleLevel(curvature_texture, tex_sampler, uv, 0).xyz;
}

// import cartesian_geometry.wgsl;
// BEGIN cartesian_geometry.wgsl
// Cartesian surface geometry for the terrain-following models.
// Pure library module: velocities are 3D Cartesian vectors (vx, vy, vz)
// tangent to the bed z = B(x, y) with unit normal n = (-grad(B), 1) / J.
// Hessian components are passed as (B_xx, B_xy, B_yy), the layout written by
// analyze_terrain.wgsl into the curvature texture.

// The terrain-following model stores velocities in the surface plane: the 3D
// tangent velocity rotated into the horizontal plane by the rotation that takes
// the bed normal to z. Unlike the horizontal projection this keeps the magnitude,
// so length(v2) is the true speed, and the map is linear on any plane, so grid
// averages and APIC stay exact there. The components are not dx/dt.
fn surface_to_tangent(v2: vec2f, n: vec3f) -> vec3f {
    let along_slope = dot(n.xy, v2);
    return vec3f(v2 - along_slope / (1.0 + n.z) * n.xy, -along_slope);
}

fn tangent_to_surface(v3: vec3f, n: vec3f) -> vec2f {
    return v3.xy - v3.z / (1.0 + n.z) * n.xy;
}

// Removes the bed-normal component.
fn tangent_project(v: vec3f, n: vec3f) -> vec3f {
    return v - dot(v, n) * n;
}

// Rotates v into the tangent plane while keeping its speed, so a particle
// moving onto a differently inclined bed does not lose kinetic energy.
fn tangent_project_preserve_speed(v: vec3f, n: vec3f) -> vec3f {
    let tangential = tangent_project(v, n);
    let tangential_speed = length(tangential);
    return select(tangential, tangential * (length(v) / tangential_speed), tangential_speed > 1e-6);
}

// Surface gradient of a scalar field given its horizontal gradient:
// P (grad_xy, 0) with P = I - n n^T. The xy part equals
// surface_inverse_metric(slope, grad_xy) of the curvilinear model.
fn surface_gradient(n: vec3f, grad_xy: vec2f) -> vec3f {
    return tangent_project(vec3f(grad_xy, 0.0), n);
}

// Bed curvature along a horizontal direction d: d^T H d.
fn hessian_quadratic_form(hessian: vec3f, d: vec2f) -> f32 {
    return hessian.x * d.x * d.x + 2.0 * hessian.y * d.x * d.y + hessian.z * d.y * d.y;
}

// Centripetal bed-normal acceleration kappa_n |v|^2 of a tangent velocity v.
// Equals the curvilinear K:qq with K = H / J and q = v.xy.
fn normal_curvature_acceleration(hessian: vec3f, v: vec3f, n: vec3f) -> f32 {
    return n.z * hessian_quadratic_form(hessian, v.xy);
}

// Velocity used for the trapezoidal position update.
fn arc_step_velocity(v_prev: vec3f, v_new: vec3f) -> vec3f {
    return 0.5 * (v_prev + v_new);
}

// Curvature-corrected trapezoidal step along the bed: arc length
// s = |v_step| dt along the tangent, bent by the normal curvature kappa.
// kappa > 0 on a concave bed (positive Hessian form), where the path bends
// towards the bed normal.
// The caller snaps the elevation back onto the DEM afterwards. Next to
// missing DEM data the curvature is undefined and the step stays straight,
// so the particle still reaches the data gap and is flagged there.
fn arc_step(position: vec3f, v_step: vec3f, n: vec3f, bed_kappa: f32, dt: f32) -> vec3f {
    let speed = length(v_step);
    let s = speed * dt;
    if s < 1e-9 {
        return position;
    }
    let kappa = select(0.0, bed_kappa, is_finite(bed_kappa));
    let tangent_scale = s - (kappa * kappa * s * s * s) / 6.0;
    let normal_scale = (kappa * s * s) / 2.0;
    return position + tangent_scale * (v_step / speed) + normal_scale * n;
}

// END cartesian_geometry.wgsl
// import friction.wgsl;
// BEGIN friction.wgsl
// Shared basal friction models.
// Pure library module: it is textually imported and relies on the importing
// module importing constants.wgsl, sim_settings.wgsl (sim_settings, g) and
// float_checks.wgsl (is_nan).
// Returns a deceleration magnitude (m/s^2) acting against the flow direction,
// given the effective bed-normal acceleration g_eff (m/s^2), the flow density
// (kg/m^3), the proposed flow speed (m/s) and the flow depth h (m).
// model: 0 coulomb, 1 voellmy, 2 voellmy minshear, 3 samosAT,
// 4 voellmy with cohesion (stub), 5 mu(I), 6 k-epsilon
// params holds the friction and drag coefficients at the flow's location:
// the settings, or the friction map of the DAMPM global model.
fn basal_friction_acceleration(g_eff: f32, density: f32, proposed_speed: f32, h: f32, model: u32,
                               params: FrictionParameters) -> f32 {
    if proposed_speed < sim_settings.velocity_threshold || model >= 7u {
        return 0.0;
    }
    // normal stress is a magnitude: some callers (curvilinear) pass the
    // bed-normal acceleration with a negative sign convention
    let g_eff_magnitude = abs(g_eff);

    let mass_per_area = density * max(h, 1e-3);
    let normal_stress = g_eff_magnitude * mass_per_area;
    let friction_coefficient = params.friction_coefficient;
    var shear_stress = 0.0;
    // Coulomb friction model
    if model == 0u || model == 1u || model == 2u {
        shear_stress = friction_coefficient * normal_stress;
    }
    // samosAT friction model: Coulomb-like shear term with a density/speed
    // dependent correction plus a runup-limited turbulent drag term
    else if model == 3u {
        let rs0 = 0.222;
        let rs = density * proposed_speed * proposed_speed / (normal_stress + 0.001);
        shear_stress = normal_stress * friction_coefficient * (1.0 + rs0 / (rs0 + rs));
        let kappa_inv = 2.32558; // 1/kappa, standard kappa = 0.43
        let r_inv = 20.0; // 1/r, standard r = 0.05
        let b = 4.13;
        var div = max(h * r_inv, 1.0);
        div = log(div) * kappa_inv + b;
        shear_stress = shear_stress + density * proposed_speed * proposed_speed / (div * div);
    }
    // check https://ramms.ch/ramms-avalanche/friction-parameters/
    else if model == 4u {
        // let n0 = sim_settings.n0;
        // shear_stress = friction_coefficient * normal_stress + (1 - friction_coefficient) * n0 - (1 - friction_coefficient) * n0 * exp(-normal_stress / n0);
    }
    // mu(I) friction model with the depth-averaged inertial number of a
    // Bagnold profile (shear rate 5u/2h): I = 5/2 d u / (h sqrt(g h))
    else if model == 5u {
        let grain_diameter = sim_settings.grain_diameter;
        let i0 = sim_settings.i0;
        let mu0 = sim_settings.mu0;
        let mu2 = sim_settings.mu2;
        let h_clamped = max(h, 1e-3);
        let inertial_number = 2.5 * grain_diameter * proposed_speed
            / (h_clamped * sqrt(max(g_eff_magnitude, 1e-6) * h_clamped));
        let mu_i = mu0 + (mu2 - mu0) / (i0 / max(inertial_number, 1e-9) + 1.0);
        shear_stress = mu_i * normal_stress;
    }
    // k-epsilon: Coulomb friction plus the fluctuation stress of the
    // equilibrium turbulent kinetic energy (see k_epsilon_sqrt_k_equilibrium)
    else if model == 6u {
        let h_clamped = max(h, 1e-3);
        let sqrt_k = k_epsilon_sqrt_k_equilibrium(proposed_speed, g_eff_magnitude, h_clamped, params);
        return k_epsilon_deceleration(g_eff_magnitude, h_clamped, sqrt_k * sqrt_k, params);
    }

    // Voellmy-style turbulent drag contribution
    if model == 1u || model == 2u {
        shear_stress = shear_stress + density * proposed_speed * proposed_speed * g / params.drag_coefficient;
    }
    // Voellmy min shear: a constant basal shear independent of load
    if model == 2u {
        shear_stress = shear_stress + 70.0;
    }

    return shear_stress / max(mass_per_area, 1e-6);
}

// Coulomb friction coefficient mu and Voellmy drag coefficient xi (m/s^2)
// the friction models read
struct FrictionParameters {
    friction_coefficient: f32,
    drag_coefficient: f32,
};

// the uniform friction parameters of the settings
fn settings_friction_parameters() -> FrictionParameters {
    return FrictionParameters(sim_settings.friction_coefficient, sim_settings.drag_coefficient);
}

// The friction map value of a cell (x = mu, y = xi) where it is set, the
// settings elsewhere: a NaN channel falls back to its setting.
fn friction_parameters_from_map(map_value: vec2f) -> FrictionParameters {
    return friction_parameters_or(map_value, settings_friction_parameters());
}

// `value` (x = mu, y = xi) where it is set, `fallback` elsewhere: a NaN
// channel falls back to the channel of `fallback`.
fn friction_parameters_or(value: vec2f, fallback: FrictionParameters) -> FrictionParameters {
    return FrictionParameters(
        select(value.x, fallback.friction_coefficient, is_nan(value.x)),
        select(value.y, fallback.drag_coefficient, is_nan(value.y)),
    );
}

// One-equation k-epsilon closure of the basal stress (friction model 6).
// k (m^2/s^2) is the depth-averaged turbulent (fluctuation) kinetic energy
// per unit mass. The bed carries the Coulomb stress plus the wall-function
// fluctuation stress,
//   tau_b = mu rho g_n h + rho c_mu^(1/2) k,
// and k obeys Dk/Dt = P - eps with the basal shear work as production and
// the k-epsilon dissipation of mixing length l = lambda h,
//   P   = (c_mu^(1/2) k + alpha_c mu g_n h) |u| / h,
//   eps = c_mu^(3/4) k^(3/2) / l,
// alpha_c = k_epsilon_contact_production. eps is diagnosed from l instead of
// transported: depth-averaged, a transported eps (or omega) gives no
// equilibrium, since P grows with k as in homogeneous shear; the flow depth
// caps l. lambda = sqrt(g / xi) with the Voellmy drag coefficient xi makes
// the equilibrium with alpha_c = 0 exactly Voellmy for any c_mu.

// mixing length l / h of the k-epsilon closure: Voellmy xi = g (h / l)^2
fn k_epsilon_length_ratio(params: FrictionParameters) -> f32 {
    return sqrt(g / params.drag_coefficient);
}

// sqrt(k) of the local equilibrium P = eps at speed `speed`, bed-normal
// acceleration g_n and depth h: the positive root of s^3 - A s^2 - B = 0 with
//   A = c_mu^(-1/4) lambda U,  B = alpha_c mu g_n lambda h U / c_mu^(3/4).
// It is unique (one sign change) and at least A. Newton from
// s0 = A + B^(1/3), where f(s0) >= 0 and f is convex for s >= A, decreases
// monotonically onto it.
fn k_epsilon_sqrt_k_equilibrium(speed: f32, g_n: f32, h: f32, params: FrictionParameters) -> f32 {
    let c_mu = sim_settings.k_epsilon_c_mu;
    let lambda = k_epsilon_length_ratio(params);
    let a = lambda * speed / sqrt(sqrt(c_mu));
    let b = sim_settings.k_epsilon_contact_production * params.friction_coefficient
        * g_n * lambda * h * speed / pow(c_mu, 0.75);
    if b <= 0.0 {
        return a;
    }
    var s = a + pow(b, 1.0 / 3.0);
    for (var i = 0; i < 6; i++) {
        let f = s * s * (s - a) - b;
        let df = s * (3.0 * s - 2.0 * a);
        s = max(s - f / max(df, 1e-12), a);
    }
    return s;
}

// basal friction deceleration (m/s^2) of the k-epsilon closure for the
// fluctuation energy k (m^2/s^2)
fn k_epsilon_deceleration(g_n: f32, h: f32, k: f32, params: FrictionParameters) -> f32 {
    return params.friction_coefficient * g_n
        + sqrt(sim_settings.k_epsilon_c_mu) * k / h;
}

// Gully confinement: snow filling a gully presses its walls (inclined by beta
// against the smoothed reference surface) with the cross-flow stress
// k_y sigma_zz of the material beside it. Relative to the bed-normal load of
// the column above, the wall normal stress grows by 1 + k_y tan^2(beta).
// The bed-normal h already equals the hydraulic radius, so the
// velocity-dependent drag needs no wetted-area correction.
// cos_beta = 1 (no reference surface) gives 1.
fn gully_wall_load_factor(cos_beta: f32, k_y: f32) -> f32 {
    let tan2_beta = 1.0 / (cos_beta * cos_beta) - 1.0;
    return 1.0 + k_y * tan2_beta;
}

// END friction.wgsl
// import random.wgsl;
// BEGIN random.wgsl
// A high-quality 32-bit hash (PCG)
fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Advances the seed and returns a float 0.0 -> 1.0
fn next_rand(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed) / f32(0xffffffffu);
}

fn rand1(seed: ptr<function, u32>) -> f32 {
    return next_rand(seed);
}

fn rand2(seed: ptr<function, u32>) -> vec2f {
    return vec2f(next_rand(seed), next_rand(seed));
}

fn rand3(seed: ptr<function, u32>) -> vec3f {
    return vec3f(next_rand(seed), next_rand(seed), next_rand(seed));
}

fn rand4(seed: ptr<function, u32>) -> vec4f {
    return vec4f(next_rand(seed), next_rand(seed), next_rand(seed), next_rand(seed));
}

// END random.wgsl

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
