@group(0) @binding(1) var<storage> grid_mass_atomic: array<u32>; // no_atomic_float
// atomic_float @group(0) @binding(1) var<storage> grid_mass_atomic: array<f32>;
// xyz = unit bed normal, w = profile curvature (analyze_terrain.wgsl)
@group(0) @binding(2) var terrain_geometry_texture: texture_2d<f32>;
// xyz = Hessian (B_xx, B_xy, B_yy), w = plan curvature (analyze_terrain.wgsl)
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
// z components of the 3D model; the terrain-following layout ends at binding 11
@group(0) @binding(12) var<storage> grid_momentum_z_atomic: array<i32>; // no_atomic_float
// atomic_float @group(0) @binding(12) var<storage> grid_momentum_z_atomic: array<f32>;
@group(0) @binding(13) var<storage, read_write> grid_velocity_z: array<f32>;
// 3D model: nonzero where a depositing particle lies in the node's cell
@group(0) @binding(14) var<storage> grid_occupied: array<u32>;
// 3D model: weak-form pressure sum -sum_p m_p h_p / 2 grad N_i of
// p2g_weak_pressure_3d (enable_weak_pressure)
@group(0) @binding(15) var<storage> grid_forces: array<i32>; // no_atomic_float
// atomic_float @group(0) @binding(15) var<storage> grid_forces: array<f32>;
// 3D model: standing canopy cover per node (forest.wgsl), lowered where the
// flow breaks the stems; a 4-byte placeholder without SIM_FLAG_FOREST
@group(0) @binding(16) var<storage, read_write> forest_standing: array<f32>;
// 3D model: entrainment state per node (entrainment.wgsl), x = remaining
// erodible depth, y = mass entrained this step / node mass
@group(0) @binding(17) var<storage, read_write> entrainment_state: array<vec2f>;
// DAMPM global model: friction map, x = mu and y = xi per cell (NaN = the
// setting); a 1x1 placeholder without SIM_FLAG_FRICTION_MAP
@group(0) @binding(18) var friction_map_texture: texture_2d<f32>;
// DAMPM global model: mu and xi of every ensemble member (member_parameters.wgsl)
@group(0) @binding(19) var<storage> member_parameters: array<MemberParameters>;
// grid_physics_3d_tiled only: the active tiles (active_tile_index.wgsl)
@group(0) @binding(20) var<storage> active_tiles: array<u32>;

// Cartesian counterpart of grid_physics_curvilinear: forces act on a 3D velocity
// tangent to the bed and are projected with the bed normal. The node keeps the
// velocity in the surface plane (see surface_to_tangent).
@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D, 1)
fn grid_physics_terrain_following(@builtin(global_invocation_id) id: vec3u) {
    if node_is_skipped(id.xy) {
        return;
    }
    let idx = node_index(id.xy);
    record_quantization_fill(grid_mass_atomic[idx], vec3i(grid_momentum_atomic[idx * 2u], grid_momentum_atomic[idx * 2u + 1u], 0)); // no_atomic_float
    if neighbourhood_is_empty(id.xy) {
        grid_velocity[idx] = vec2f(0.0);
        return;
    }
    let n = textureLoad(terrain_geometry_texture, vec2<i32>(id.xy), 0).xyz;
    if !is_finite(n.z) {
        grid_velocity[idx] = vec2f(0.0);
        return;
    }
    let mass = node_mass(idx);
    let velocity = surface_to_tangent(node_velocity_xy(idx, mass), n);
    grid_velocity[idx] = tangent_to_surface(update_node(id.xy, n, velocity, mass, true, false, vec2f(0.0), 0.0, settings_friction_parameters(), node_loads(id.xy)).velocity, n);
}

// The same update on a node velocity carried as a full 3D vector, on the grid
// of the ensemble member id.z with the member's friction parameters.
@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D, 1)
fn grid_physics_3d(@builtin(global_invocation_id) id: vec3u) {
    member = id.z;
    grid_physics_3d_node(id.xy);
}

// The same update on the active tiles only (active_tiles.wgsl): every node a
// particle deposits on or gathers from lies in one.
@compute @workgroup_size(WG_SIZE_2D, WG_SIZE_2D, 1)
fn grid_physics_3d_tiled(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
    member = workgroup.z;
    if workgroup.x >= active_tile_count() {
        return;
    }
    grid_physics_3d_node(active_tile_cell(workgroup.x, local.xy));
}

fn grid_physics_3d_node(xy: vec2u) {
    if node_is_skipped(xy) {
        return;
    }
    let idx = node_index(xy);
    record_quantization_fill(grid_mass_atomic[idx], vec3i(grid_momentum_atomic[idx * 2u], grid_momentum_atomic[idx * 2u + 1u], grid_momentum_z_atomic[idx])); // no_atomic_float
    let use_entrainment = entrainment_enabled();
    if use_entrainment {
        // no growth unless this node entrains below; the particle mass pass
        // reads the growth of every node in its stencil
        entrainment_state[idx].y = 0.0;
    }
    let neighbourhood = load_neighbourhood(xy);
    var friction_map_value = vec2f(0.0);
    if friction_map_enabled() {
        friction_map_value = textureLoad(friction_map_texture, vec2<i32>(xy), 0).xy;
    }
    if neighbourhood.empty {
        grid_velocity[idx] = vec2f(0.0);
        grid_velocity_z[idx] = 0.0;
        return;
    }
    let n = neighbourhood.n;
    if !is_finite(n.z) {
        grid_velocity[idx] = vec2f(0.0);
        grid_velocity_z[idx] = 0.0;
        return;
    }
    let mass = node_mass(idx);
    let w = select(f32(grid_momentum_z_atomic[idx]) * inv_momentum_factor() / (mass + 1e-6), 0.0, mass < min_node_mass()); // no_atomic_float
    // atomic_float let w = select(grid_momentum_z_atomic[idx] / mass, 0.0, mass <= 0.0);
    // particles on differently inclined beds scatter into this node
    let velocity = tangent_project(vec3f(node_velocity_xy(idx, mass), w), n);
    // weak form: m_i grad h = -sum_p m_p h_p / 2 grad N_i(x_p)
    let use_weak_pressure = (sim_settings.flags & (1u << 5u)) != 0u;
    var weak_sum = vec2f(0.0);
    if use_weak_pressure {
        weak_sum = vec2f(f32(grid_forces[idx * 2u]), f32(grid_forces[idx * 2u + 1u])) * INV_PRESSURE_FACTOR; // no_atomic_float
        // atomic_float weak_sum = vec2f(grid_forces[idx * 2u], grid_forces[idx * 2u + 1u]);
    }
    // with enable_grid_occupied only cells that hold a particle enter the peak
    // maps, so the B-spline spread of the flow edge does not mark untouched
    // neighbour cells; otherwise every node with mass records peaks
    let use_grid_occupied = (sim_settings.flags & SIM_FLAG_GRID_OCCUPIED) != 0u;
    let record_peaks = !use_grid_occupied || grid_occupied[idx] != 0u;
    var forest_cover = 0.0;
    if forest_enabled() {
        forest_cover = forest_standing[idx];
    }
    let friction = member_friction_parameters_at(friction_map_value);
    let update = update_node(xy, n, velocity, mass, record_peaks, use_weak_pressure, weak_sum, forest_cover, friction, neighbourhood.loads);
    var new_velocity = update.velocity;
    if use_entrainment && mass >= min_node_mass() {
        let state = entrainment_state[idx];
        let dm = entrainment_mass(mass, get_h(xy.x, xy.y), update.basal_friction, length(new_velocity), n.z, state.x, sim_info[member].dt);
        if dm > 0.0 {
            // the entrained snow is at rest: the node keeps its momentum
            new_velocity = new_velocity * (mass / (mass + dm));
            entrainment_state[idx] = vec2f(entrainment_deplete(state.x, dm, n.z), dm / mass);
        }
    }
    grid_velocity[idx] = new_velocity.xy;
    grid_velocity_z[idx] = new_velocity.z;
    // stems loaded beyond their rupture moment by the flow of this step (the
    // velocity the drag acted on, as recorded in the peak velocity map)
    // break; one thread per node, so the read-modify-write needs no atomics
    if forest_cover > 0.0 && forest_breaks(get_h(xy.x, xy.y), length(new_velocity)) {
        forest_standing[idx] = forest_decay(forest_cover, sim_info[member].dt);
    }
}

fn node_is_skipped(xy: vec2u) -> bool {
    return xy.x < 1 || xy.x >= (sim_settings.grid_shape.x - 1) || xy.y < 1 || xy.y >= (sim_settings.grid_shape.y - 1)
        || (sim_info[member].flags & SIM_INFO_STOPPED) != 0u;
}

// No particle gathers from a node whose 3x3 neighbourhood holds no mass: each
// particle deposits at least a quarter of its mass onto its stencil centre,
// which neighbours all nine nodes the particle gathers from.
fn neighbourhood_is_empty(xy: vec2u) -> bool {
    for (var y = xy.y - 1u; y <= xy.y + 1u; y++) {
        for (var x = xy.x - 1u; x <= xy.x + 1u; x++) {
            if f32(grid_mass_atomic[node_index_xy(x, y)]) > 0.0 {
                return false;
            }
        }
    }
    return true;
}

// Values update_node reads besides the node's mass and velocity.
struct NodeLoads {
    hessian: vec3f,
    // centred horizontal gradient of the bed-normal thickness
    grad_h: vec2f,
    peak_flow_thickness: f32,
    peak_velocity: f32,
}

// NodeLoads of node xy, loaded one after another (2D entry).
fn node_loads(xy: vec2u) -> NodeLoads {
    let idx = node_index(xy);
    return NodeLoads(
        textureLoad(curvature_texture, vec2<i32>(xy), 0).xyz,
        vec2f(
            (get_h(xy.x + 1, xy.y) - get_h(xy.x - 1, xy.y)) / (2.0 * sim_settings.cell_size),
            (get_h(xy.x, xy.y + 1) - get_h(xy.x, xy.y - 1)) / (2.0 * sim_settings.cell_size)
        ),
        peak_flow_thickness[idx],
        grid_peak_velocity[idx]
    );
}

struct Neighbourhood {
    // neighbourhood_is_empty
    empty: bool,
    // bed normal of the node
    n: vec3f,
    loads: NodeLoads,
}

// neighbourhood_is_empty, the bed normal and the NodeLoads of node xy. All
// loads are issued before any is used: the kernel waits on memory latency, and
// independent loads overlap theirs, where an early exit after every load would
// wait for one after the other.
fn load_neighbourhood(xy: vec2u) -> Neighbourhood {
    let row = sim_settings.grid_shape.x;
    let c = node_index(xy);
    let m_sw = f32(grid_mass_atomic[c - row - 1u]);
    let m_s = f32(grid_mass_atomic[c - row]);
    let m_se = f32(grid_mass_atomic[c - row + 1u]);
    let m_w = f32(grid_mass_atomic[c - 1u]);
    let m_c = f32(grid_mass_atomic[c]);
    let m_e = f32(grid_mass_atomic[c + 1u]);
    let m_nw = f32(grid_mass_atomic[c + row - 1u]);
    let m_n = f32(grid_mass_atomic[c + row]);
    let m_ne = f32(grid_mass_atomic[c + row + 1u]);
    let texel = vec2<i32>(xy);
    let n = textureLoad(terrain_geometry_texture, texel, 0).xyz;
    let n_z_w = textureLoad(terrain_geometry_texture, texel - vec2i(1, 0), 0).z;
    let n_z_e = textureLoad(terrain_geometry_texture, texel + vec2i(1, 0), 0).z;
    let n_z_s = textureLoad(terrain_geometry_texture, texel - vec2i(0, 1), 0).z;
    let n_z_n = textureLoad(terrain_geometry_texture, texel + vec2i(0, 1), 0).z;
    let hessian = textureLoad(curvature_texture, texel, 0).xyz;
    let peak_h = peak_flow_thickness[c];
    let peak_v = grid_peak_velocity[c];

    let largest = max(max(max(m_sw, m_s), max(m_se, m_w)),
                      max(max(m_c, m_e), max(max(m_nw, m_n), m_ne)));
    // get_h of the four neighbours
    let grad_h = vec2f(
        (thickness_of(m_e, n_z_e) - thickness_of(m_w, n_z_w)) / (2.0 * sim_settings.cell_size),
        (thickness_of(m_n, n_z_n) - thickness_of(m_s, n_z_s)) / (2.0 * sim_settings.cell_size)
    );
    return Neighbourhood(!(largest > 0.0), n, NodeLoads(hessian, grad_h, peak_h, peak_v));
}

// get_h from a grid_mass_atomic value and the bed normal's z component
fn thickness_of(raw_mass: f32, n_z: f32) -> f32 {
    return mass_of_raw(raw_mass) / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size) * n_z;
}

// node_mass of a grid_mass_atomic value
fn mass_of_raw(raw_mass: f32) -> f32 {
    return raw_mass * inv_mass_factor(); // no_atomic_float
    // atomic_float return raw_mass;
}

fn node_mass(idx: u32) -> f32 {
    return f32(grid_mass_atomic[idx]) * inv_mass_factor(); // no_atomic_float
    // atomic_float return grid_mass_atomic[idx];
}

// On the integer grid, nodes below the p2g mass quantum carry no meaningful
// velocity (see grid_physics_curvilinear). The float grid is not quantized:
// momentum / mass is exact for any deposited mass, and treating light margin
// nodes as empty would drag the particles that gather from them.
fn node_velocity_xy(idx: u32, mass: f32) -> vec2f {
    let node_is_empty = mass < min_node_mass(); // no_atomic_float
    // atomic_float let node_is_empty = mass <= 0.0;
    let u = select(f32(grid_momentum_atomic[idx * 2]) * inv_momentum_factor() / (mass + 1e-6), 0.0, node_is_empty); // no_atomic_float
    let v = select(f32(grid_momentum_atomic[idx * 2 + 1]) * inv_momentum_factor() / (mass + 1e-6), 0.0, node_is_empty); // no_atomic_float
    // atomic_float let u = select(grid_momentum_atomic[idx * 2] / mass, 0.0, node_is_empty);
    // atomic_float let v = select(grid_momentum_atomic[idx * 2 + 1] / mass, 0.0, node_is_empty);
    return vec2f(u, v);
}

// Applies gravity, pressure and friction to the tangent velocity of a node and
// records the node's diagnostics (peak velocity, peak flow thickness and the
// new-cell count) if record_peaks. With use_weak_pressure the horizontal
// thickness gradient is the weak-form sum weak_sum = m_i grad h divided by the
// node mass instead of the centred difference of the nodal thickness.
// forest_cover is the standing canopy cover of the node (0 without forest),
// whose stem drag adds to the basal friction. friction holds the basal
// friction parameters of the node.
// Returns the new tangent velocity and the basal friction deceleration of the
// bed alone (without wall and forest resistance), which drives entrainment.
struct NodeUpdate {
    velocity: vec3f,
    basal_friction: f32,
};

fn update_node(xy: vec2u, n: vec3f, velocity: vec3f, mass: f32, record_peaks: bool,
               use_weak_pressure: bool, weak_sum: vec2f, forest_cover: f32,
               friction: FrictionParameters, loads: NodeLoads) -> NodeUpdate {
    let use_curvature: bool = (sim_settings.flags & (1u << 0u)) != 0u;
    let use_particle_interaction: bool = (sim_settings.flags & (1u << 1u)) != 0u;
    let use_earth_pressure_coefficient: bool = (sim_settings.flags & (1u << 2u)) != 0u;

    let idx = node_index(xy);
    let hessian = loads.hessian;

    // get_h(xy) from the node's own mass and bed normal, without reloading them
    let h = mass / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size) * n.z;
    let current_peak_flow_thickness = loads.peak_flow_thickness;
    if record_peaks && current_peak_flow_thickness < h {
        // only if previously cell was empty, we count it as a new cell for diagnostics
        if no_new_cells_enabled() && current_peak_flow_thickness < 1e-5 {
            atomicAdd(&new_cells_rolling_window[new_cells_slot(sim_info[member].timestep % sim_info[member].no_new_cells_window)], 1u); // update new cell count for diagnostics
        }
        peak_flow_thickness[idx] = h;
    }
    if bitcast<u32>(h) > atomicLoad(&atomic_values[member].peak_flow_thickness) {
        if !is_nan(h) {
            atomicMax(&atomic_values[member].peak_flow_thickness, bitcast<u32>(h));
        }
    }

    // 2. Bed-normal load
    var g_normal = g * n.z;
    if use_curvature {
        g_normal = max(g_normal + normal_curvature_acceleration(hessian, velocity, n), 0.0);
    }

    // 3. Driving accelerations: tangential gravity and hydrostatic pressure
    let gravity_acceleration = vec3f(0.0, 0.0, -g) + g * n.z * n;
    var grad_h = loads.grad_h;
    if use_weak_pressure {
        let node_is_empty = mass < min_node_mass(); // no_atomic_float
        // atomic_float let node_is_empty = mass <= 0.0;
        grad_h = select(weak_sum / mass, vec2f(0.0), node_is_empty);
    }
    // Savage-Hutter earth pressure (Hutter et al. 1993): k_x along the fall
    // line, k_y across it, each active where the flow stretches in that
    // direction and passive where it is compressed; hydrostatic when disabled
    var k_grad_h = grad_h;
    var k_y = 1.0;
    if use_earth_pressure_coefficient {
        // horizontal bed gradient from the unit normal
        let slope = -n.xy / n.z;
        let earth = earth_pressure(xy, slope, velocity.xy, grad_h);
        k_grad_h = earth.k_grad_h;
        k_y = earth.k_y;
    }
    let pressure_acceleration = select(vec3f(0.0), -g_normal * surface_gradient(n, k_grad_h), use_particle_interaction);

    let proposed = tangent_project(velocity + sim_info[member].dt * (gravity_acceleration + pressure_acceleration), n);
    let proposed_speed = length(proposed);

    // 4. Basal friction, applied as a scaling factor that cannot reverse the
    // flow. It acts at every speed, so Coulomb resistance also acts as static
    // friction: a node at rest stays at rest while the driving acceleration is
    // below the yield value, independent of dt. Evaluating at no less than
    // velocity_threshold keeps the low-speed gate of the shared friction model
    // from switching it off.
    let friction_speed = max(proposed_speed, sim_settings.velocity_threshold);
    // gully walls, inclined by beta against the reference surface, carry the
    // cross-slope lateral stress k_y sigma_zz of the snow beside them
    var wall_load = g_normal;
    if gully_walls_enabled() {
        let cos_beta = textureLoad(basal_topography_texture, vec2<i32>(xy), 0).x;
        wall_load = g_normal * gully_wall_load_factor(cos_beta, k_y);
    }
    let wall_friction = basal_friction_acceleration(wall_load, sim_settings.snow_density, friction_speed, h, sim_settings.friction_model, friction);
    var basal_friction = wall_friction;
    if gully_walls_enabled() {
        basal_friction = basal_friction_acceleration(g_normal, sim_settings.snow_density, friction_speed, h, sim_settings.friction_model, friction);
    }
    let friction_acceleration = wall_friction + forest_drag_acceleration(forest_cover, h, friction_speed);
    var new_velocity = vec3f(0.0);
    if (friction_acceleration * sim_info[member].dt) < proposed_speed {
        new_velocity = proposed * (1.0 - friction_acceleration * sim_info[member].dt / proposed_speed);
    }

    let v_mag = length(new_velocity);
    if record_peaks && !is_nan(v_mag) && h > 1e-3 && bitcast<u32>(v_mag) > atomicLoad(&atomic_values[member].peak_velocity) {
        atomicMax(&atomic_values[member].peak_velocity, bitcast<u32>(v_mag));
    }
    if record_peaks && !is_nan(v_mag) && h > 1e-3 {
        grid_peak_velocity[idx] = max(loads.peak_velocity, v_mag);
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

    // gravity waves travel at sqrt(g cos(theta) h) on the inclined bed
    let expected_cell_velocity = v_mag + sqrt(g * h * n.z);
    if !is_nan(expected_cell_velocity) && h > 1e-3 && bitcast<u32>(expected_cell_velocity) > atomicLoad(&atomic_values[member].expected_max_velocity) {
        atomicMax(&atomic_values[member].expected_max_velocity, bitcast<u32>(expected_cell_velocity));
    }
    return NodeUpdate(new_velocity, basal_friction);
}

// bed-normal flow thickness of a node
fn get_h(x: u32, y: u32) -> f32 {
    let n_z = textureLoad(terrain_geometry_texture, vec2i(i32(x), i32(y)), 0).z;
    return node_mass(node_index_xy(x, y)) / (sim_settings.snow_density * sim_settings.cell_size * sim_settings.cell_size) * n_z;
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

// import forest.wgsl;
// BEGIN forest.wgsl
// Forest model of the DAMPM global model, after the NAKSIN / MoT-Voellmy
// forest description (NGI): standing stems exert a quadratic drag on the flow
// and break once the bending moment of the flow exceeds their strength, after
// which the standing forest decays and its drag vanishes.
// Pure library module: it is textually imported and relies on the importing
// module importing sim_settings.wgsl (sim_settings).
//
// State per node: the standing canopy cover c (0..1), initialised with the
// input cover and lowered by the destruction. All tree parameters derive from
// the cover and the settings:
//   stem density   n = c / (pi/4 d_c^2)            (crowns tile the cover)
//   stem diameter  D = forest_trunk_diameter
// Drag per unit flow mass (the MoT form 1/2 rho C_D n D h u^2 / (rho h)),
// with the flow height loading a stem capped at the tree height H:
//   a_F = 1/2 C_D n D min(h, H) / h u^2
// Breaking: bending moment at the stem base of the drag force on one stem,
// acting at half the loaded height, against the elastic section modulus:
//   M   = 1/2 rho C_D D h_eff u^2 * h_eff / 2
//   M_c = sigma_MOR pi D^3 / 32
// Decay (assumption, the source formula is not available): the decay
// coefficient c_f (m/s) is read as the speed at which the fracture runs
// through a stem, so a loaded stand fails on the time scale D / c_f:
//   dc/dt = -c c_f / D   while M >= M_c
// integrated exactly over a step, c <- c exp(-dt c_f / D).
// All forest physics lives here so the closures can be swapped as a unit.

const FOREST_PI: f32 = 3.14159265358979;

// stems per m^2 of a canopy cover fraction
fn forest_stem_density(cover: f32) -> f32 {
    let d_c = sim_settings.forest_crown_diameter;
    return max(cover, 0.0) / (0.25 * FOREST_PI * d_c * d_c);
}

// flow height (m) loading a stem
fn forest_loaded_height(h: f32) -> f32 {
    return min(max(h, 0.0), sim_settings.forest_tree_height);
}

// deceleration (m/s^2) of a flow of bed-normal height h and speed u by the
// stems of the standing cover
fn forest_drag_acceleration(standing_cover: f32, h: f32, speed: f32) -> f32 {
    if standing_cover <= 0.0 {
        return 0.0;
    }
    let n = forest_stem_density(standing_cover);
    let h_safe = max(h, 1e-3);
    let loaded_fraction = min(forest_loaded_height(h_safe) / h_safe, 1.0);
    return 0.5 * sim_settings.forest_drag_coefficient * n * sim_settings.forest_trunk_diameter
        * loaded_fraction * speed * speed;
}

// whether the flow breaks the stems: bending moment at the base above the
// moment of rupture
fn forest_breaks(h: f32, speed: f32) -> bool {
    let d = sim_settings.forest_trunk_diameter;
    let h_eff = forest_loaded_height(h);
    let moment = 0.25 * sim_settings.snow_density * sim_settings.forest_drag_coefficient * d
        * h_eff * h_eff * speed * speed;
    let moment_of_rupture = sim_settings.forest_modulus_of_rupture * FOREST_PI * d * d * d / 32.0;
    return moment >= moment_of_rupture;
}

// standing cover after a step of dt of breaking load
fn forest_decay(standing_cover: f32, dt: f32) -> f32 {
    let rate = sim_settings.forest_decay_coefficient / sim_settings.forest_trunk_diameter;
    return standing_cover * exp(-dt * rate);
}

// END forest.wgsl
// import entrainment.wgsl;
// BEGIN entrainment.wgsl
// Snow entrainment of the DAMPM global model.
// Pure library module: it is textually imported and relies on the importing
// module importing sim_settings.wgsl (sim_settings).
//
// Rate laws (sim_settings.entrainment_model, EntrainmentModel in settings.rs)
// for the entrained mass per bed area and time q (kg m^-2 s^-1), with the
// basal shear stress tau_b = rho h a_fric of the flow:
//   0 erosion energy (com1DFA / SamosAT; Sampl & Zwinger 2004, Fischer et
//     al. 2015): the basal frictional power erodes
//       q = tau_b |u| / e_b
//   1 excess shear stress (Naaim et al. 2003, Bouchut et al. 2008): the bed
//     fails where the flow's shear stress exceeds its strength tau_c,
//       q = k max(tau_b - tau_c, 0)
//   2 velocity-proportional (RAMMS; Christen et al. 2010): the snow cover is
//     taken up at a rate proportional to the flow speed,
//       q = kappa rho_e |u|
// The node's bed area dx^2 / n_z takes up dm = q dx^2 / n_z dt in a step, at
// most the remaining erodible snow rho_e h_e dx^2 / n_z. The entrained snow
// is at rest, so the node keeps its momentum: u <- u m / (m + dm). The work to
// break and deform the snow cover (com1DFA's e_s, e_d, 0 by default) is not
// modelled.
//
// State per node (EntrainmentState): x = remaining erodible depth h_e (m,
// bed-normal), y = dm / m of the current step, which the entrainment mass
// pass spreads onto the particles with their p2g weights. Since the node mass
// is m_i = sum_p w_ip m_p, the particles gain exactly sum_i dm_i.
// All entrainment physics lives here so the closures can be swapped as a unit.

const ENTRAINMENT_EROSION_ENERGY: u32 = 0u;
const ENTRAINMENT_EXCESS_SHEAR_STRESS: u32 = 1u;
const ENTRAINMENT_VELOCITY_PROPORTIONAL: u32 = 2u;

// entrained mass per bed area and time (kg m^-2 s^-1) of a flow with basal
// shear stress tau_b (Pa) and speed `speed`
fn entrainment_rate(tau_b: f32, speed: f32) -> f32 {
    switch sim_settings.entrainment_model {
        case ENTRAINMENT_EXCESS_SHEAR_STRESS: {
            return sim_settings.shear_erosion_coefficient * max(tau_b - sim_settings.critical_shear_stress, 0.0);
        }
        case ENTRAINMENT_VELOCITY_PROPORTIONAL: {
            return sim_settings.entrainment_velocity_coefficient * sim_settings.entrainment_density * speed;
        }
        default: {
            return tau_b * speed / sim_settings.erosion_energy;
        }
    }
}

// mass (kg) a node of flow mass `mass`, bed-normal thickness h and speed
// `speed` erodes in a step of dt from the remaining erodible depth h_e;
// a_fric is the basal friction deceleration (m/s^2) of the flow and n_z the
// z component of the bed normal. A node at rest erodes nothing.
fn entrainment_mass(mass: f32, h: f32, a_fric: f32, speed: f32, n_z: f32, h_e: f32, dt: f32) -> f32 {
    if h_e <= 0.0 || mass <= 0.0 || speed <= 0.0 {
        return 0.0;
    }
    let bed_area = sim_settings.cell_size * sim_settings.cell_size / max(n_z, 1e-3);
    let tau_b = sim_settings.snow_density * h * max(a_fric, 0.0);
    let rate = entrainment_rate(tau_b, speed);
    let available = sim_settings.entrainment_density * h_e * bed_area;
    return min(max(rate, 0.0) * bed_area * dt, available);
}

// erodible depth (m) left after a node of bed normal z component n_z takes up
// dm kg from the depth h_e
fn entrainment_deplete(h_e: f32, dm: f32, n_z: f32) -> f32 {
    let bed_area = sim_settings.cell_size * sim_settings.cell_size / max(n_z, 1e-3);
    return max(h_e - dm / (sim_settings.entrainment_density * bed_area), 0.0);
}

// END entrainment.wgsl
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
