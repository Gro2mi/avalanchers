@group(0) @binding(1) var<storage> grid_mass_atomic: array<u32>; // no_atomic_float
// atomic_float @group(0) @binding(1) var<storage> grid_mass_atomic: array<f32>;
@group(0) @binding(2) var terrain_geometry_texture: texture_2d<f32>;
@group(0) @binding(3) var curvature_texture: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> peak_flow_thickness: array<f32>;
@group(0) @binding(5) var<storage, read_write> atomic_values: array<AtomicValues>;
@group(0) @binding(6) var<storage> grid_momentum_atomic: array<i32>; // no_atomic_float
// atomic_float @group(0) @binding(6) var<storage> grid_momentum_atomic: array<f32>; // Combined u, v
@group(0) @binding(7) var<storage, read_write> new_cells_rolling_window: array<atomic<u32>>; // atomic: many cells count into one slot per step
@group(0) @binding(8) var<storage, read_write> sim_info: array<SimInfo>;
@group(0) @binding(9) var<storage, read_write> grid_velocity: array<vec2f>;
@group(0) @binding(10) var<storage, read_write> grid_peak_velocity: array<f32>;

// x = cos(beta) between the bed and the smoothed reference surface
@group(0) @binding(11) var basal_topography_texture: texture_2d<f32>;
// weak-form pressure sum -sum_p m_p h_p / 2 grad N_i of p2g_weak_pressure
@group(0) @binding(12) var<storage> grid_forces: array<i32>; // no_atomic_float
// atomic_float @group(0) @binding(12) var<storage> grid_forces: array<f32>;
// declared for curvilinear_geometry.wgsl, unused by this entry point
@group(0) @binding(13) var dem_texture: texture_2d<f32>;
@group(0) @binding(14) var tex_sampler: sampler;
@group(0) @binding(15) var<storage, read_write> particles_elevation: array<f32>;


@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D, 1)
fn grid_physics_curvilinear(@builtin(global_invocation_id) id: vec3u) {
    if id.x < 1 || id.x >= (sim_settings.grid_shape.x - 1) || id.y < 1 || id.y >= (sim_settings.grid_shape.y - 1) {
        return;
    }
    if (sim_info[member].flags & SIM_INFO_STOPPED) != 0u {
        return;
    }

    let use_curvature: bool = (sim_settings.flags & (1u << 0u)) != 0u;
    let use_particle_interaction: bool = (sim_settings.flags & (1u << 1u)) != 0u;
    let use_earth_pressure_coefficient: bool = (sim_settings.flags & (1u << 2u)) != 0u;
    let use_entrainment: bool = (sim_settings.flags & (1u << 3u)) != 0u;
    let use_weak_pressure: bool = (sim_settings.flags & (1u << 5u)) != 0u;

    let idx = xy_to_idx(id.xy);
    record_quantization_fill(grid_mass_atomic[idx], vec3i(grid_momentum_atomic[idx * 2u], grid_momentum_atomic[idx * 2u + 1u], 0)); // no_atomic_float
    // No particle gathers from a node whose 3x3 neighbourhood holds no mass:
    // each particle deposits at least a quarter of its mass onto its stencil
    // centre, which neighbours all nine nodes the particle gathers from.
    if neighbourhood_is_empty(id.xy) {
        grid_velocity[idx] = vec2f(0.0);
        return;
    }
    let terrain_geometry_texture_data = textureLoad(terrain_geometry_texture, vec2<i32>(id.xy), 0);

    // 2. Unpack precalculated elements
    let l_x = terrain_geometry_texture_data.x;
    let l_y = terrain_geometry_texture_data.y;
    let J = terrain_geometry_texture_data.z;
    let g_y = terrain_geometry_texture_data.w;

    let curvature_texture_data = textureLoad(curvature_texture, vec2<i32>(id.xy), 0);
    let K_xx = curvature_texture_data.x;
    let K_yy = curvature_texture_data.y;
    let K_xy = curvature_texture_data.z;
    let g_x = curvature_texture_data.w;
    let slope = -vec2f(g_x * l_x, g_y * l_y) / g;

    // 1. Decode height and velocity
    let mass = f32(grid_mass_atomic[idx]) * inv_mass_factor(); // no_atomic_float
    // atomic_float let mass = grid_mass_atomic[idx];
    // On the integer grid, nodes below the p2g mass quantum carry no
    // meaningful velocity (this feeds straight into the PIC transfer); treat
    // them as empty. The float grid is not quantized: momentum / mass is
    // exact for any deposited mass, and treating light margin nodes as empty
    // would drag the particles that gather from them.
    let node_is_empty = mass < min_node_mass(); // no_atomic_float
    // atomic_float let node_is_empty = mass <= 0.0;
    var u = select(f32(grid_momentum_atomic[idx * 2]) * inv_momentum_factor() / (mass + 1e-6), 0.0, node_is_empty); // no_atomic_float
    var v = select(f32(grid_momentum_atomic[idx * 2 + 1]) * inv_momentum_factor() / (mass + 1e-6), 0.0, node_is_empty); // no_atomic_float
    // atomic_float var u = select(grid_momentum_atomic[idx * 2] / mass, 0.0, node_is_empty);
    // atomic_float var v = select(grid_momentum_atomic[idx * 2 + 1] / mass, 0.0, node_is_empty);

    // Geometric transport is required even when the curvature correction
    // to basal normal load is disabled.
    let centripetal_acceleration = K_xx * u * u + 2.0 * K_xy * u * v + K_yy * v * v;
    let curvature_acceleration = -slope * centripetal_acceleration / J;
    var g_normal_magnitude = g / J;
    if use_curvature {
        g_normal_magnitude = max(g_normal_magnitude + centripetal_acceleration, 0.0);
    }
    let g_normal = -g_normal_magnitude;

    let h =  mass / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size * J);
    let current_peak_flow_thickness = peak_flow_thickness[idx];
    if current_peak_flow_thickness < h {
        // only if previously cell was empty, we count it as a new cell for diagnostics
        if no_new_cells_enabled() && current_peak_flow_thickness < 1e-5 {
            atomicAdd(&new_cells_rolling_window[sim_info[member].timestep % sim_info[member].no_new_cells_window], 1u); // update new cell count for diagnostics
        }
        peak_flow_thickness[idx] = h;
    }
    if bitcast<u32>(h) > atomicLoad(&atomic_values[member].peak_flow_thickness) {
        if !is_nan(h) {
            atomicMax(&atomic_values[member].peak_flow_thickness, bitcast<u32>(h));
        }
    }

    // let grad_h2 = vec2f(
    //     (get_h2(id.x + 1, id.y) - get_h2(id.x - 1, id.y)) / (2.0 * sim_settings.cell_size / l_x),
    //     (get_h2(id.x, id.y + 1) - get_h2(id.x, id.y - 1)) / (2.0 * sim_settings.cell_size / l_y)
    // );
    // let k = 1.0;
    // let grad_h = grad_h2 * 0.5 / (h + 1e-5);
    var grad_h = vec2f(
        (get_h(id.x + 1, id.y) - get_h(id.x - 1, id.y)) / (2.0 * sim_settings.cell_size),
        (get_h(id.x, id.y + 1) - get_h(id.x, id.y - 1)) / (2.0 * sim_settings.cell_size)
    );
    if use_weak_pressure {
        // weak form: m_i grad h = -sum_p m_p h_p / 2 grad N_i(x_p); the small
        // mass of a thin front node lets the pressure behind it accelerate it
        let weak_sum = vec2f(f32(grid_forces[idx * 2u]), f32(grid_forces[idx * 2u + 1u])) * INV_PRESSURE_FACTOR; // no_atomic_float
        // atomic_float let weak_sum = vec2f(grid_forces[idx * 2u], grid_forces[idx * 2u + 1u]);
        grad_h = select(weak_sum / mass, vec2f(0.0), node_is_empty);
    }
    // Savage-Hutter earth pressure (Hutter et al. 1993): k_x along the fall
    // line, k_y across it, each active where the flow stretches in that
    // direction and passive where it is compressed; hydrostatic when disabled
    var k_grad_h = grad_h;
    var k_y = 1.0;
    if use_earth_pressure_coefficient {
        let earth = earth_pressure(id.xy, slope, vec2f(u, v), grad_h);
        k_grad_h = earth.k_grad_h;
        k_y = earth.k_y;
    }
    let pressure_gradient = select(vec2f(0.0), k_grad_h, use_particle_interaction);
    let hydrostatic_pressure_acceleration = -g_normal * surface_inverse_metric(slope, pressure_gradient);
    let gravity_acceleration = -g * slope / (J * J);

    // 1. Calculate velocity update from gravity alone first
    // var proposed_u = u + sim_info.dt * g  * sin(degrees(34f));//g_x;
    var proposed_u = u + sim_info[member].dt * (gravity_acceleration.x + curvature_acceleration.x - hydrostatic_pressure_acceleration.x);
    var proposed_v = v + sim_info[member].dt * (gravity_acceleration.y + curvature_acceleration.y - hydrostatic_pressure_acceleration.y);
    var proposed_V_mag = surface_speed(slope, vec2f(proposed_u, proposed_v));

    let g_eff = g_normal;

    // Friction is applied at every speed, so Coulomb resistance also acts as
    // static friction: a node at rest stays at rest while the driving
    // acceleration is below the yield value, independent of dt. Evaluating at
    // no less than velocity_threshold keeps the low-speed gate of the shared
    // friction model from switching it off.
    let friction_speed = max(proposed_V_mag, sim_settings.velocity_threshold);
    // gully walls, inclined by beta against the smoothed reference surface
    var wall_load_factor = 1.0;
    if gully_walls_enabled() {
        let cos_beta = textureLoad(basal_topography_texture, vec2<i32>(id.xy), 0).x;
        wall_load_factor = gully_wall_load_factor(cos_beta, k_y);
    }
    let friction_acceleration = basal_friction_acceleration(g_eff * wall_load_factor, sim_settings.snow_density, friction_speed, h, sim_settings.friction_model, settings_friction_parameters());

    // If friction would reverse or completely zero out the momentum this step
    if (friction_acceleration * sim_info[member].dt) >= proposed_V_mag {
        u = 0.0;
        v = 0.0;
    } else {
        // Apply friction cleanly as a scaling factor
        let friction_scale = 1.0 - (friction_acceleration * sim_info[member].dt / proposed_V_mag);
        u = proposed_u * friction_scale;
        v = proposed_v * friction_scale;
    }

    // u = 

    grid_velocity[idx] = vec2f(u, v);

    let v_mag = surface_speed(slope, vec2f(u, v));
    if !is_nan(v_mag) && h > 1e-3 && bitcast<u32>(v_mag) > atomicLoad(&atomic_values[member].peak_velocity) {
        atomicMax(&atomic_values[member].peak_velocity, bitcast<u32>(v_mag));
    }
    if !is_nan(v_mag) && h > 1e-3 {
        grid_peak_velocity[idx] = max(grid_peak_velocity[idx], v_mag);
    }
    if sim_settings.momentum_stop_fraction > 0.0 && !is_nan(v_mag) {
        // total momentum in kg m/s as a 64-bit sum of two u32 atomics
        let node_momentum = u32(round(mass * v_mag));
        if node_momentum > 0u {
            let previous = atomicAdd(&atomic_values[member].momentum_lo, node_momentum);
            if previous > 0xFFFFFFFFu - node_momentum {
                atomicAdd(&atomic_values[member].momentum_hi, 1u);
            }
        }
    }

    // gravity waves travel at sqrt(g cos(theta) h) on the inclined bed;
    // cos(theta) = 1 / J
    let expected_cell_velocity = v_mag + sqrt(g * h / J);
    if !is_nan(expected_cell_velocity) && h > 1e-3 && bitcast<u32>(expected_cell_velocity) > atomicLoad(&atomic_values[member].expected_max_velocity) {
        atomicMax(&atomic_values[member].expected_max_velocity, bitcast<u32>(expected_cell_velocity));
    }
    // if !is_nan(V_mag) {
    //     grid_peak_velocity[idx] = max(grid_peak_velocity[idx], V_mag);
    // }
    //  grid_peak_velocity[idx] = V_mag;
    // V_mag = 2f;
    // if V_mag > 1f {
    //     grid_peak_velocity[idx] = max(grid_peak_velocity[idx], V_mag);
    // }
}

fn neighbourhood_is_empty(xy: vec2u) -> bool {
    for (var y = xy.y - 1u; y <= xy.y + 1u; y++) {
        for (var x = xy.x - 1u; x <= xy.x + 1u; x++) {
            if f32(grid_mass_atomic[x_y_to_idx(x, y)]) > 0.0 {
                return false;
            }
        }
    }
    return true;
}

fn get_h2(x: u32, y: u32) -> f32 {
    let idx = x_y_to_idx(x, y);
    // return pow(f32(grid_mass_atomic[idx]) * inv_mass_factor() / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size), 2.0);
    return pow(f32(grid_mass_atomic[idx]) / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size), 2.0);
}
fn get_h(x: u32, y: u32) -> f32 {
    let idx = x_y_to_idx(x, y);
    let J = textureLoad(terrain_geometry_texture, vec2i(i32(x), i32(y)), 0).z;
    let mass = f32(grid_mass_atomic[idx]) * inv_mass_factor(); // no_atomic_float
    // atomic_float let mass = grid_mass_atomic[idx];
    // the terrain metrics of the outermost nodes are 0, where this would be 0/0
    return select(0.0, mass / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size * J), J > 0.0);
}

fn minmod(a: f32, b: f32) -> f32 {
    // Returns the smallest magnitude slope if signs match, otherwise 0.0
    return 0.5 * (sign(a) + sign(b)) * min(abs(a), abs(b));
}

// import earth_pressure.wgsl;
// BEGIN earth_pressure.wgsl
// Savage-Hutter earth pressure coefficients (Hutter et al. 1993) for the grid
// physics of the depth-averaged models.
// Pure library module: it is textually imported and relies on the importing
// module providing grid_mass_atomic, grid_momentum_atomic, sim_settings.wgsl,
// grid_index.wgsl and ensemble.wgsl (node_index_xy) and quantization.wgsl
// (inv_mass_factor(), inv_momentum_factor()).

struct EarthPressure {
    // pressure gradient weighted with k_x along the fall line, k_y across it
    k_grad_h: vec2f,
    // cross-slope coefficient, also the lateral stress loading gully walls
    k_y: f32,
}

// Earth pressure at node xy from the horizontal bed gradient `slope`, the
// horizontal node velocity q and the horizontal gradient of the flow thickness.
// Each coefficient is active where the flow stretches in its direction and
// passive where it is compressed. The fall line is an eigenvector of the
// surface metric, so the weighting commutes with projecting onto the bed.
fn earth_pressure(xy: vec2u, slope: vec2f, q: vec2f, grad_h: vec2f) -> EarthPressure {
    let e_x = earth_pressure_axis(slope, q);
    let e_y = vec2f(-e_x.y, e_x.x);
    let grad_q = velocity_gradient(xy.x, xy.y);
    let k = earth_pressure_coefficients(
        radians(sim_settings.internal_friction_angle),
        radians(sim_settings.basal_friction_angle),
        dot(e_x, grad_q * e_x),
        dot(e_y, grad_q * e_y)
    );
    return EarthPressure(k.x * dot(e_x, grad_h) * e_x + k.y * dot(e_y, grad_h) * e_y, k.y);
}

// Horizontal velocity q of node (x, y) from the node's own mass and momentum;
// z = 1 when the node holds mass, 0 when it holds none (on the integer grid:
// below the p2g mass quantum, where q is meaningless).
fn node_velocity(x: u32, y: u32) -> vec3f {
    let idx = node_index_xy(x, y);
    let mass = f32(grid_mass_atomic[idx]) * inv_mass_factor(); // no_atomic_float
    // atomic_float let mass = grid_mass_atomic[idx];
    let node_is_empty = mass < min_node_mass(); // no_atomic_float
    // atomic_float let node_is_empty = mass <= 0.0;
    if node_is_empty {
        return vec3f(0.0);
    }
    let q = vec2f(
        f32(grid_momentum_atomic[idx * 2]) * inv_momentum_factor(), // no_atomic_float
        f32(grid_momentum_atomic[idx * 2 + 1]) * inv_momentum_factor() // no_atomic_float
        // atomic_float grid_momentum_atomic[idx * 2],
        // atomic_float grid_momentum_atomic[idx * 2 + 1]
    ) / mass;
    return vec3f(q, 1.0);
}

// Derivative of q along one grid axis: central where both neighbours hold
// mass, one-sided against the centre at the flow edge, zero for an isolated
// node. Empty nodes carry no velocity, so a spreading front is not mistaken
// for a compressed one.
fn edge_aware_derivative(low: vec3f, centre: vec2f, high: vec3f) -> vec2f {
    let dx = sim_settings.cell_size;
    if low.z > 0.0 && high.z > 0.0 {
        return (high.xy - low.xy) / (2.0 * dx);
    }
    if high.z > 0.0 {
        return (high.xy - centre) / dx;
    }
    if low.z > 0.0 {
        return (centre - low.xy) / dx;
    }
    return vec2f(0.0);
}

// Horizontal velocity gradient, columns dq/dx and dq/dy: grad_q * e is the
// derivative of q along e, dot(e, grad_q * e) the strain rate along e.
fn velocity_gradient(x: u32, y: u32) -> mat2x2f {
    let centre = node_velocity(x, y).xy;
    return mat2x2f(
        edge_aware_derivative(node_velocity(x - 1u, y), centre, node_velocity(x + 1u, y)),
        edge_aware_derivative(node_velocity(x, y - 1u), centre, node_velocity(x, y + 1u))
    );
}

// Savage-Hutter downslope axis: the fall line, the flow direction on flat
// ground.
fn earth_pressure_axis(slope: vec2f, q: vec2f) -> vec2f {
    if length(slope) > 1e-3 {
        return -normalize(slope);
    }
    if length(q) > 1e-6 {
        return normalize(q);
    }
    return vec2f(1.0, 0.0);
}

// Earth pressure coefficients (k_x, k_y) of Hutter et al. (1993) from the
// internal and bed friction angles and the strain rates along and across the
// downslope axis; >= 0 (stretching) selects the active state.
fn earth_pressure_coefficients(phi: f32, delta: f32, strain_x: f32, strain_y: f32) -> vec2f {
    let cos2_phi = cos(phi) * cos(phi);
    let cos2_delta = cos(delta) * cos(delta);
    let tan2_delta = tan(delta) * tan(delta);
    // delta > phi has no Mohr-Coulomb limit state; clamp to the phi = delta case
    let root = sqrt(max(1.0 - cos2_phi / cos2_delta, 0.0));
    let k_x = select(
        2.0 / cos2_phi * (1.0 + root) - 1.0,
        2.0 / cos2_phi * (1.0 - root) - 1.0,
        strain_x >= 0.0
    );
    let root_y = sqrt((1.0 - k_x) * (1.0 - k_x) + 4.0 * tan2_delta);
    let k_y = select(0.5 * (k_x + 1.0 + root_y), 0.5 * (k_x + 1.0 - root_y), strain_y >= 0.0);
    return vec2f(k_x, k_y);
}

// END earth_pressure.wgsl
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

// import quantization_fill.wgsl;
// BEGIN quantization_fill.wgsl
// Records how full the integer-atomic grid ranges are (quantization.wgsl):
// the largest node mass (u32 units) and momentum component (|i32| units) of
// this step, which reset_grid reads at the start of the next one. Needs
// atomic_values; called from the grid physics on the integer grid only.
fn record_quantization_fill(mass_units: u32, momentum_units: vec3<i32>) {
    // an empty node cannot raise a maximum: skip the loads of the hot atomics
    if mass_units == 0u && all(momentum_units == vec3i(0)) {
        return;
    }
    if mass_units > atomicLoad(&atomic_values[member].max_mass_units) {
        atomicMax(&atomic_values[member].max_mass_units, mass_units);
    }
    // i32 -> u32 keeps the bits, so abs(i32 min) still reads as 2^31
    let momentum = u32(max(max(abs(momentum_units.x), abs(momentum_units.y)), abs(momentum_units.z)));
    if momentum > atomicLoad(&atomic_values[member].max_momentum_units) {
        atomicMax(&atomic_values[member].max_momentum_units, momentum);
    }
}

// END quantization_fill.wgsl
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
