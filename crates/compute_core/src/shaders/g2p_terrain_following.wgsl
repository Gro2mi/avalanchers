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

@group(0) @binding(1) var<storage, read_write> sim_info: array<SimInfo>;
// xyz = unit bed normal, w = profile curvature (analyze_terrain.wgsl)
@group(0) @binding(2) var terrain_geometry_texture: texture_2d<f32>;
@group(0) @binding(3) var tex_sampler: sampler;
@group(0) @binding(4) var<storage, read_write> particles_position: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> particles_velocity: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> particles_state: array<u32>;
@group(0) @binding(7) var<storage, read> grid_velocity: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> atomic_values: array<AtomicValues>;
@group(0) @binding(9) var<storage, read_write> out_timestep_data: array<TimestepDataArray>; // trajectory data, fixed size 3
@group(0) @binding(10) var<storage, read_write> out_debug: array<f32>;
@group(0) @binding(11) var<storage, read_write> particles_affine_matrix: array<mat2x2<f32>>;
@group(0) @binding(12) var dem_texture: texture_2d<f32>;
@group(0) @binding(13) var<storage, read_write> particles_elevation: array<f32>;
// xyz = Hessian (B_xx, B_xy, B_yy), w = plan curvature (analyze_terrain.wgsl)
@group(0) @binding(14) var curvature_texture: texture_2d<f32>;
// z components of the 3D model; the terrain-following layout ends at binding 14
@group(0) @binding(15) var<storage, read_write> particles_velocity_z: array<f32>;
@group(0) @binding(16) var<storage, read> grid_velocity_z: array<f32>;
@group(0) @binding(17) var<storage, read_write> particles_affine_z: array<vec2f>;
// friction map of the 3D model (see grid_physics_terrain_following.wgsl)
@group(0) @binding(18) var friction_map_texture: texture_2d<f32>;
// 3D model: mu and xi of every ensemble member (member_parameters.wgsl), for
// the landing friction
@group(0) @binding(19) var<storage> member_parameters: array<MemberParameters>;
// g2p_3d_mark only: the active tiles of the next step (active_tiles.wgsl)
@group(0) @binding(20) var<storage, read_write> tile_flags: array<atomic<u32>>;
@group(0) @binding(21) var<storage, read_write> active_tiles: array<atomic<u32>>;

override WG_SIZE_1D: u32 = 1u;

// Velocities live in the surface plane (see surface_to_tangent). A particle that
// reaches a differently inclined bed loses the velocity component normal to it,
// as the grid projection of the 3D model removes it: kept at full speed, a flow
// would run up steep side walls instead of being deflected by them.
@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn g2p_terrain_following(@builtin(global_invocation_id) pId: vec3<u32>) {
    let particleId = pId.x;
    if invocation_is_idle(particleId) {
        return;
    }
    // read once; the paths below write it at most once more
    let state = particles_state[particleId];
    if (state & PARTICLE_STOPPED) != 0u {
        return;
    }
    let position_xy = particles_position[particleId];
    let uv = position_to_uv(position_xy);
    let terrain = sample_terrain(uv);
    if !on_valid_terrain(terrain) || is_nan(particles_elevation[particleId]) {
        stop_outside_dem(particleId);
        return;
    }
    let normal = normalize(terrain.xyz);

    let update = transfer_g2p(particleId);
    if stop_if_too_fast(particleId, length(surface_to_tangent(update.velocity, normal))) {
        return;
    }
    if is_resting(update_rest_state(particleId, state, length(update.velocity))) {
        particles_velocity[particleId] = vec2f(0.0);
        particles_affine_matrix[particleId] = mat2x2<f32>(vec2f(0.0), vec2f(0.0));
        return;
    }

    let velocity = surface_to_tangent(update.velocity, normal);
    let v_prev = surface_to_tangent(particles_velocity[particleId], normal);
    let position = advance_on_bed(particleId, position_xy, uv, normal, v_prev, velocity);
    let uv_new = position_to_uv(position.xy);
    let terrain_new = sample_terrain(uv_new);
    let normal_new = normalize(terrain_new.xyz);
    // outside the DEM data the next step flags the particle
    let valid_new = on_valid_terrain(terrain_new);
    let new_velocity = select(velocity, tangent_project(velocity, normal_new), valid_new);
    let surface_velocity = select(update.velocity, tangent_to_surface(new_velocity, normal_new), valid_new);
    particles_velocity[particleId] = surface_velocity;
    // The gather uses particle-minus-node offsets; C uses node-minus-particle.
    particles_affine_matrix[particleId] = update.affine_matrix * -1.0;

    if particleId == sim_info[member].number_particles / 2u {
        record_output(position, new_velocity, normal_new, uv);
    }
    stop_if_invalid(particleId, position, surface_velocity.x);
}

// 3D APIC: the velocity is carried as a vector tangent to the bed and rotated
// into the tangent plane at the new position. The particles of the ensemble
// member pId.z gather from the member's grid.
@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn g2p_3d(@builtin(global_invocation_id) pId: vec3<u32>) {
    member = pId.z;
    g2p_3d_particle(pId.x);
}

// g2p_3d, then the mark_active_tiles of the next step on the new positions
// (active_tiles.wgsl). The indirect dispatches of this step have read the
// active tile counts, so the next build_active_tiles counts from zero again.
// The particles of a stopped member mark no tiles.
@compute @workgroup_size(WG_SIZE_1D, 1, 1)
fn g2p_3d_mark(@builtin(global_invocation_id) pId: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    member = pId.z;
    clear_tile_set(li);
    workgroupBarrier();
    restart_tile_lists(pId.x);
    g2p_3d_particle(pId.x);
    if pId.x < sim_info[member].number_particles && !member_stopped() {
        mark_particle_tiles(particles_position[particle_index(pId.x)]);
    }
}

// particle `local` of this invocation's member
fn g2p_3d_particle(local: u32) {
    if invocation_is_idle(local) {
        return;
    }
    let particleId = particle_index(local);
    // read once; the paths below write it at most once more
    let state = particles_state[particleId];
    if (state & PARTICLE_STOPPED) != 0u {
        return;
    }
    let position_xy = particles_position[particleId];
    let uv = position_to_uv(position_xy);
    let terrain = sample_terrain(uv);
    if !on_valid_terrain(terrain) || is_nan(particles_elevation[particleId]) {
        stop_outside_dem(particleId);
        clear_z(particleId);
        return;
    }
    let normal = normalize(terrain.xyz);

    // a detached particle moves under gravity alone, outside the grid
    if (state & PARTICLE_FLYING) != 0u {
        let start = vec3f(position_xy, particles_elevation[particleId]);
        let velocity = vec3f(particles_velocity[particleId], particles_velocity_z[particleId]);
        fly_step(particleId, state, flight_motion(start, velocity), uv);
        return;
    }

    // the shared xy gather is inlined here because the z component uses the
    // same stencil and weights
    let grid_pos = position_xy / sim_settings.cell_size - vec2f(0.5);
    let base_node = vec2u(floor(grid_pos - vec2f(0.5)));
    var interpolated_velocity_xy = vec2f(0.0);
    var interpolated_velocity_z = 0.0;
    var affine_matrix = mat2x2<f32>(vec2<f32>(0.0), vec2<f32>(0.0));
    var affine_z = vec2f(0.0);
    for (var i: u32 = 0; i < 3; i++) {
        for (var j: u32 = 0; j < 3; j++) {
            let node_coords = base_node + vec2u(i, j);
            let distance = calculate_distance_to_node(grid_pos, node_coords);
            let weight = calculate_weight(distance);
            let idx = node_index(node_coords);
            let grid_vel = grid_velocity[idx];
            let grid_vel_z = grid_velocity_z[idx];
            interpolated_velocity_xy += weight * grid_vel;
            interpolated_velocity_z += weight * grid_vel_z;
            affine_matrix += 4.0 * weight * mat2x2<f32>(
                grid_vel * distance.x,
                grid_vel * distance.y
            );
            affine_z += 4.0 * weight * grid_vel_z * distance;
        }
    }
    let interpolated_velocity = vec3f(interpolated_velocity_xy, interpolated_velocity_z);
    if stop_if_too_fast(particleId, length(interpolated_velocity)) {
        clear_z(particleId);
        return;
    }
    let rest_state = update_rest_state(particleId, state, length(interpolated_velocity));
    if is_resting(rest_state) {
        particles_velocity[particleId] = vec2f(0.0);
        particles_affine_matrix[particleId] = mat2x2<f32>(vec2f(0.0), vec2f(0.0));
        clear_z(particleId);
        return;
    }

    let tangent_velocity = tangent_project(interpolated_velocity, normal);
    let detachment = detachment_mode();
    if detachment != DETACHMENT_NONE {
        let start = vec3f(position_xy, particles_elevation[particleId]);
        let flight = flight_motion(start, tangent_velocity);
        if detaches(detachment, flight, uv, tangent_velocity, normal) {
            let flying_state = rest_state | PARTICLE_FLYING;
            particles_state[particleId] = flying_state;
            fly_step(particleId, flying_state, flight, uv);
            return;
        }
    }

    let v_prev = vec3f(particles_velocity[particleId], particles_velocity_z[particleId]);
    let position = advance_on_bed(particleId, position_xy, uv, normal, v_prev, interpolated_velocity);
    let uv_new = position_to_uv(position.xy);
    let terrain_new = sample_terrain(uv_new);
    let normal_new = normalize(terrain_new.xyz);
    // outside the DEM data the next step flags the particle
    let new_velocity = select(interpolated_velocity, tangent_project_preserve_speed(interpolated_velocity, normal_new), on_valid_terrain(terrain_new));
    particles_velocity[particleId] = new_velocity.xy;
    particles_velocity_z[particleId] = new_velocity.z;

    // The gather uses particle-minus-node offsets; C uses node-minus-particle.
    particles_affine_matrix[particleId] = affine_matrix * -1.0;
    particles_affine_z[particleId] = affine_z * -1.0;

    if particleId == sim_info[member].number_particles / 2u {
        record_output(position, new_velocity, normal_new, uv);
    }
    if stop_if_invalid(particleId, position, new_velocity.x) {
        clear_z(particleId);
    }
}

// Settings::detachment, from the SimFlags bits DETACHMENT_FREE_FALL (7) and
// DETACHMENT_CURVATURE (8)
const DETACHMENT_NONE: u32 = 0u;
const DETACHMENT_FREE_FALL: u32 = 1u;
const DETACHMENT_CURVATURE: u32 = 2u;
fn detachment_mode() -> u32 {
    if (sim_settings.flags & (1u << 8u)) != 0u {
        return DETACHMENT_CURVATURE;
    }
    if (sim_settings.flags & (1u << 7u)) != 0u {
        return DETACHMENT_FREE_FALL;
    }
    return DETACHMENT_NONE;
}

// Whether a particle on the bed with the tangent velocity v detaches.
// free-fall: the bed falls away faster than the particle could fall, i.e. one
// free-flight step from the bed ends above the DEM. On a plane the flight
// ends g dt^2 / 2 below the bed, and on concave terrain lower.
// curvature: the bed-normal load g_eff = g n_z + n_z H(v, v) of the DEM
// Hessian H (as in grid_physics_3d) is negative, so the bed would have to
// pull the particle down.
// Off the DEM data (NaN elevation or Hessian) the particle stays on the bed.
fn detaches(mode: u32, flight: FlightMotion, uv: vec2f, v: vec3f, n: vec3f) -> bool {
    if mode == DETACHMENT_CURVATURE {
        let hessian = textureSampleLevel(curvature_texture, tex_sampler, uv, 0.0).xyz;
        let g_eff = g * n.z + normal_curvature_acceleration(hessian, v, n);
        return g_eff < 0.0;
    }
    return flight.position.z > get_elevation(position_to_uv(flight.position.xy));
}

struct FlightMotion {
    position: vec3f,
    velocity: vec3f,
}

// One step of free flight under gravity and quadratic air drag
// a = -g |u| u / v_t^2 (terminal velocity v_t, none for v_t = 0). Gravity is
// explicit, drag implicit (stable at any dt); the trapezoidal position is the
// exact parabola without drag.
fn flight_motion(position: vec3f, velocity: vec3f) -> FlightMotion {
    let dt = sim_info[member].dt;
    var new_velocity = velocity + vec3f(0.0, 0.0, -g * dt);
    let terminal_velocity = sim_settings.flight_terminal_velocity;
    if terminal_velocity > 0.0 {
        new_velocity /= 1.0 + dt * g * length(new_velocity) / (terminal_velocity * terminal_velocity);
    }
    return FlightMotion(position + 0.5 * (velocity + new_velocity) * dt, new_velocity);
}

// Applies a flight step of a detached particle. It lands once it falls below
// the bed, keeping only the tangential part of its velocity (inelastic
// impact). It carries no APIC gradient and deposits nothing on the grid
// (p2g_3d), so its speed enters the CFL condition here. state is the
// particle's current (flying) state.
fn fly_step(particleId: u32, state: u32, flight: FlightMotion, uv: vec2f) {
    var position = flight.position;
    var new_velocity = flight.velocity;
    particles_affine_matrix[particleId] = mat2x2<f32>(vec2f(0.0), vec2f(0.0));
    particles_affine_z[particleId] = vec2f(0.0);

    let uv_new = position_to_uv(position.xy);
    let bed = get_elevation(uv_new);
    if stop_if_too_fast(particleId, length(new_velocity)) {
        particles_position[particleId] = position.xy;
        drop_to_bed(particleId, bed);
        clear_z(particleId);
        return;
    }
    let terrain_new = sample_terrain(uv_new);
    var normal_new = vec3f(0.0, 0.0, 1.0);
    // over missing DEM data it stays in flight, the next step flags it
    if position.z <= bed && on_valid_terrain(terrain_new) {
        normal_new = normalize(terrain_new.xyz);
        new_velocity = landing_velocity(new_velocity, normal_new, landing_friction_coefficient(position.xy));
        position.z = bed;
        particles_state[particleId] = state & ~PARTICLE_FLYING;
    }
    particles_position[particleId] = position.xy;
    particles_elevation[particleId] = position.z;
    particles_velocity[particleId] = new_velocity.xy;
    particles_velocity_z[particleId] = new_velocity.z;

    let speed = length(new_velocity);
    if is_finite(speed) && bitcast<u32>(speed) > atomicLoad(&atomic_values[member].expected_max_velocity) {
        atomicMax(&atomic_values[member].expected_max_velocity, bitcast<u32>(speed));
    }

    if particleId == sim_info[member].number_particles / 2u {
        record_output(position, new_velocity, normal_new, uv);
    }
    if stop_if_invalid(particleId, position, new_velocity.x) {
        drop_to_bed(particleId, bed);
        clear_z(particleId);
    }
}

// A flying particle that is stopped is put on the bed below it rather than
// left hanging in the air (not possible over missing DEM data).
fn drop_to_bed(particleId: u32, bed: f32) {
    if is_finite(bed) {
        particles_elevation[particleId] = bed;
    }
}

// Inelastic landing with Coulomb friction over the impact: the bed removes the
// normal velocity v_n with the impulse m |v_n|, and the friction it carries
// removes mu |v_n| of the tangential speed (without reversing it). This is
// the limit of a resolved concave bend, where the basal friction acts on the
// centrifugal load; velocity-dependent drag contributes nothing to an
// instantaneous impact.
fn landing_velocity(velocity: vec3f, normal: vec3f, friction_coefficient: f32) -> vec3f {
    let impact_speed = max(-dot(velocity, normal), 0.0);
    let tangential = tangent_project(velocity, normal);
    let tangential_speed = length(tangential);
    if tangential_speed < 1e-6 {
        return vec3f(0.0);
    }
    let remaining = max(tangential_speed - friction_coefficient * impact_speed, 0.0);
    return tangential * (remaining / tangential_speed);
}

// Coulomb coefficient of the basal friction model at the landing position:
// mu0 for mu(I), the member's friction coefficient (of the friction map, if
// any) for the others
fn landing_friction_coefficient(position: vec2f) -> f32 {
    if sim_settings.friction_model == 5u {
        return sim_settings.mu0;
    }
    var map_value = vec2f(0.0);
    if friction_map_enabled() {
        map_value = textureLoad(friction_map_texture, vec2<i32>(position_to_cell(position)), 0).xy;
    }
    return member_friction_parameters_at(map_value).friction_coefficient;
}

fn clear_z(particleId: u32) {
    particles_velocity_z[particleId] = 0.0;
    particles_affine_z[particleId] = vec2f(0.0);
}

// beyond the particle count or the run stopped; stopped particles are checked
// on the state the entry points read once
fn invocation_is_idle(particleId: u32) -> bool {
    return particleId >= sim_info[member].number_particles
        || (sim_info[member].flags & SIM_INFO_STOPPED) != 0u;
}

// Stopped particles keep depositing mass, but no stale momentum.
fn stop_particle(particleId: u32, state_flags: u32) {
    particles_state[particleId] = sim_info[member].timestep | PARTICLE_STOPPED | state_flags;
    particles_velocity[particleId] = vec2f(0.0);
    particles_affine_matrix[particleId] = mat2x2<f32>(vec2f(0.0), vec2f(0.0));
    atomicAdd(&atomic_values[member].stopped_particles, 1u);
}

// Stops a particle above MAX_PARTICLE_SPEED and flags the run; returns
// whether it did.
fn stop_if_too_fast(particleId: u32, speed: f32) -> bool {
    if speed <= MAX_PARTICLE_SPEED {
        return false;
    }
    stop_particle(particleId, PARTICLE_UNPHYSICAL_SPEED);
    sim_info[member].flags |= SIM_INFO_UNPHYSICAL_SPEED;
    return true;
}

fn stop_outside_dem(particleId: u32) {
    stop_particle(particleId, PARTICLE_OUT_OF_DEM_DATA);
    sim_info[member].flags |= SIM_INFO_PARTICLE_OUT_OF_DEM_DATA;
}

// Writes and returns the particle state after this step's rest update, from
// the state read at the start of the step.
fn update_rest_state(particleId: u32, state: u32, speed: f32) -> u32 {
    let new_state = next_rest_state(state, speed, sim_info[member].timestep);
    particles_state[particleId] = new_state;
    if is_resting(new_state) {
        atomicAdd(&atomic_values[member].resting_particles, 1u);
    }
    return new_state;
}

fn is_resting(state: u32) -> bool {
    return (state & PARTICLE_RESTING) != 0u;
}

// Curvature-corrected arc step, snapped onto the DEM.
fn advance_on_bed(particleId: u32, position_xy: vec2f, uv: vec2f, normal: vec3f, v_prev: vec3f, velocity: vec3f) -> vec3f {
    let dt = sim_info[member].dt;
    let v_step = arc_step_velocity(v_prev, velocity);
    let kappa = normal.z * get_bed_curvature(uv, v_step);
    var position = arc_step(vec3f(position_xy, particles_elevation[particleId]), v_step, normal, kappa, dt);
    let elevation = get_elevation(position_to_uv(position.xy));
    position.z = elevation;
    particles_position[particleId] = position.xy;
    particles_elevation[particleId] = elevation;
    return position;
}

fn record_output(position: vec3f, velocity: vec3f, normal: vec3f, uv: vec2f) {
    var current: TimestepData;
    current.position = position;
    current.velocity = velocity;
    current.uv = uv;
    current.dt = sim_info[member].dt;
    current.acceleration_tangential = vec3f(0.0);
    current.acceleration_friction_magnitude = 0.0;
    current.elevation = position.z;
    current.normal = normal;
    current.g_eff = 0.0;
    current.acceleration_normal = vec3f(0.0);
    current._pad1 = 0.0;
    current._pad2 = vec2f(0.0);
    update_output_data(0u, sim_info[member].timestep - 1, current);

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

// Stops particles that became invalid or left the grid; returns whether it did.
fn stop_if_invalid(particleId: u32, position: vec3f, velocity_x: f32) -> bool {
    if is_nan(position.x) {
        stop_particle(particleId, PARTICLE_IS_NAN | PARTICLE_OUT_OF_DEM_DATA);
        sim_info[member].flags |= SIM_INFO_IS_NAN;
        sim_info[member].flags |= SIM_INFO_PARTICLE_OUT_OF_DEM_DATA;
        return true;
    }
    if is_nan(velocity_x) {
        stop_particle(particleId, PARTICLE_IS_NAN);
        sim_info[member].flags |= SIM_INFO_IS_NAN;
        return true;
    }

    // we leave a two cell boundary
    if position.x < 2.0 * sim_settings.cell_size
        || position.x > sim_settings.world_size.x - 2.0 * sim_settings.cell_size
        || position.y < 2.0 * sim_settings.cell_size
        || position.y > sim_settings.world_size.y - 2.0 * sim_settings.cell_size {
        stop_particle(particleId, PARTICLE_OUT_OF_BOUNDS);
        sim_info[member].flags |= SIM_INFO_OUT_OF_BOUNDS;
        return true;
    }
    return false;
}

// bed curvature d^T H d along the horizontal part of the unit velocity
fn get_bed_curvature(uv: vec2f, velocity: vec3f) -> f32 {
    let speed = length(velocity);
    if speed < 1e-6 {
        return 0.0;
    }
    let hessian = textureSampleLevel(curvature_texture, tex_sampler, uv, 0.0).xyz;
    // a no-data texel with zero bilinear weight still makes the sample NaN
    if is_nan(hessian.x) || is_nan(hessian.y) || is_nan(hessian.z) {
        return 0.0;
    }
    return hessian_quadratic_form(hessian, velocity.xy / speed);
}

fn get_elevation(uv: vec2f) -> f32 {
    return textureSampleLevel(dem_texture, tex_sampler, uv, 0).x;
}

// The filtered terrain geometry (normal, validity in w) at uv.
fn sample_terrain(uv: vec2f) -> vec4f {
    return textureSampleLevel(terrain_geometry_texture, tex_sampler, uv, 0);
}

// Whether a sample of sample_terrain read only valid terrain. Filtering a
// footprint that holds a NaN texel is undefined: the sample can be NaN or
// finite garbage, e.g. a normal with n.z <= 0, where surface_to_tangent
// divides by 1 + n.z ~ 0 and throws the particle across the grid. The normal
// and curvature are NaN one cell into the data from a no-data cell, so
// analyze_terrain marks those texels with w = 1 and the valid ones with
// w = 0; filtered zeros stay exactly zero, so any invalid texel in the
// footprint makes w > 0. A texel whose bilinear weight rounds to zero adds
// nothing to w but still turns the filtered normal into NaN (0 * NaN), so
// the sampled n.z is tested too; on the sampled value, because the compiler
// may assume arithmetic results are never NaN.
fn on_valid_terrain(terrain: vec4f) -> bool {
    return terrain.w == 0.0 && !is_nan(terrain.z) && terrain.z > 0.0;
}

fn update_output_data(trajectory: u32, timestep: u32, timestep_data: TimestepData) {
    if (sim_settings.flags & SIM_FLAG_TIMESTEP_DATA) != 0u {
        out_timestep_data[timestep].trajectories[trajectory] = timestep_data;
    }
}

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
// import member_parameters.wgsl;
// BEGIN member_parameters.wgsl
// Friction parameters of each ensemble member (MemberParameters in
// buffers.rs), one entry per member: mu and xi of the member's run. A NaN
// value falls back to the setting; a cell of the friction map overrides both.
// Pure library module: the importing shader declares
// member_parameters: array<MemberParameters> and imports friction.wgsl and
// sim_info.wgsl (member).

struct MemberParameters {
    friction_coefficient: f32,
    drag_coefficient: f32,
};

// the friction parameters of this invocation's member
fn member_friction_parameters() -> FrictionParameters {
    let parameters = member_parameters[member];
    return friction_parameters_or(
        vec2f(parameters.friction_coefficient, parameters.drag_coefficient),
        settings_friction_parameters()
    );
}

// the friction parameters of this invocation's member at a node whose
// friction map value is `map_value` (only read with SIM_FLAG_FRICTION_MAP)
fn member_friction_parameters_at(map_value: vec2f) -> FrictionParameters {
    let parameters = member_friction_parameters();
    if friction_map_enabled() {
        return friction_parameters_or(map_value, parameters);
    }
    return parameters;
}

// END member_parameters.wgsl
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
