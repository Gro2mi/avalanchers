// P2G over particles in tile-sorted order (see sort_particles.wgsl), for the
// models with a 2D velocity (p2g_2d_sorted) and the 3D model (p2g_3d_sorted).
// A workgroup whose particles touch at most SHARED_TILE x SHARED_TILE nodes
// accumulates the quantized contributions in workgroup memory and flushes
// each non-zero node sum of its node box with one global atomic (the slots
// outside the box stay zero); otherwise it falls back to
// direct global atomics. On the integer-atomic grid both paths give identical
// grids.
// The float-atomic variant keeps integer atomics in the shared tile, because
// naga allows atomic<f32> only in storage memory and an f32 compare-exchange
// tile was ~3x slower than the direct float P2G. Its fixed point units are
// those of the workgroup instead of the grid (workgroup_tile_units): sized from
// the workgroup's heaviest and fastest particle they resolve about an f32
// epsilon of it, so the tile rounds like the f32 sums it replaces. A deposit
// too light for them (MIN_TILE_MASS_UNITS) goes straight to the float grid.
@group(0) @binding(1) var<storage, read_write> sim_info: array<SimInfo>;
@group(0) @binding(2) var<storage> particles_position: array<vec2<f32>>;
@group(0) @binding(3) var<storage> particles_velocity: array<vec2<f32>>;
@group(0) @binding(4) var<storage> particles_mass: array<f32>;
@group(0) @binding(5) var<storage, read_write> grid_mass_atomic: array<atomic<u32>>; // no_atomic_float
@group(0) @binding(6) var<storage, read_write> grid_momentum_atomic: array<atomic<i32>>; // no_atomic_float
// atomic_float @group(0) @binding(5) var<storage, read_write> grid_mass_atomic: array<atomic<f32>>;
// atomic_float @group(0) @binding(6) var<storage, read_write> grid_momentum_atomic: array<atomic<f32>>;
@group(0) @binding(7) var<storage> particles_affine_matrix: array<mat2x2f>;
@group(0) @binding(8) var<storage> sorted_particle_index: array<u32>;
// z components of the 3D model; the 2D layout ends at binding 8
@group(0) @binding(9) var<storage> particles_velocity_z: array<f32>;
@group(0) @binding(10) var<storage, read_write> grid_momentum_z_atomic: array<atomic<i32>>; // no_atomic_float
// atomic_float @group(0) @binding(10) var<storage, read_write> grid_momentum_z_atomic: array<atomic<f32>>;
@group(0) @binding(11) var<storage> particles_affine_z: array<vec2f>;
// 3D model only: detached (flying) particles deposit nothing
@group(0) @binding(12) var<storage> particles_state: array<u32>;
// 3D model only: cells that hold a depositing particle in this step
@group(0) @binding(13) var<storage, read_write> grid_occupied: array<atomic<u32>>;

const P2G_SORTED_WG_SIZE: u32 = 256u;
// 31 keeps the four tiles of the 3D kernel inside the 16 KiB of workgroup
// memory WebGPU guarantees; 32 would exceed it by the box variables
const SHARED_TILE: u32 = 31u;
const SHARED_TILE_NODES: u32 = SHARED_TILE * SHARED_TILE;

// zero-initialized at the start of every workgroup
var<workgroup> tile_mass: array<atomic<u32>, SHARED_TILE_NODES>;
var<workgroup> tile_momentum_x: array<atomic<i32>, SHARED_TILE_NODES>;
var<workgroup> tile_momentum_y: array<atomic<i32>, SHARED_TILE_NODES>;
var<workgroup> tile_momentum_z: array<atomic<i32>, SHARED_TILE_NODES>;
var<workgroup> box_min: array<atomic<u32>, 2>;
var<workgroup> box_max: array<atomic<u32>, 2>;
var<workgroup> box: vec4<u32>;
// atomic_float // largest particle mass and bound of the momentum components in the workgroup,
// atomic_float // as f32 bits, which order like u32 for positive numbers
// atomic_float var<workgroup> range_max: array<atomic<u32>, 2>;
// atomic_float var<workgroup> shared_units: vec4f;
// atomic_float // this workgroup's copy of shared_units: tile units per kg (x) and per kg m/s (y),
// atomic_float // kg (z) and kg m/s (w) per tile unit
// atomic_float var<private> tile_units: vec4f;

// atomic_float // Largest share of a node in the deposits of a workgroup: all its particles with
// atomic_float // the largest stencil weight, 0.75^2.
// atomic_float const MAX_NODE_SHARE: f32 = 0.5625 * f32(P2G_SORTED_WG_SIZE);
// atomic_float // Lighter deposits (stencil corners, light particles beside heavy ones) skip the
// atomic_float // tile: rounded to a few units they would give a node that holds little else a
// atomic_float // wrong velocity.
// atomic_float const MIN_TILE_MASS_UNITS: f32 = 256.0;
// atomic_float // smaller units (kg, kg m/s) stand for an empty range and could overflow 1 / unit
// atomic_float const MIN_TILE_UNIT: f32 = 1e-30;

struct SortedParticle {
    valid: bool,
    p_idx: u32,
    grid_pos: vec2f,
    base_node: vec2u,
}

@compute @workgroup_size(P2G_SORTED_WG_SIZE, 1, 1)
fn p2g_2d_sorted(
    @builtin(local_invocation_id) lid: vec3u,
    @builtin(workgroup_id) wid: vec3u,
) {
    let particle = load_sorted_particle(lid.x, wid.x);
    let deposits = particle.valid; // no_atomic_float
    // atomic_float let deposits = particle.valid && record_range(particle.p_idx, 0.0);
    let node_box = shared_node_box(lid.x);
    if node_box.x > node_box.z {
        return; // no valid particle in this workgroup
    }
    if !box_fits_tile(node_box) {
        if deposits {
            transfer_p2g_with_affine(particle.p_idx, particles_affine_matrix[particle.p_idx]);
        }
        return;
    }
    if deposits {
        deposit_to_tile(particle, node_box);
    }
    workgroupBarrier();
    flush_tile(lid.x, node_box);
}

// The particles of the ensemble member wid.z onto the member's grid: a
// workgroup never mixes members.
@compute @workgroup_size(P2G_SORTED_WG_SIZE, 1, 1)
fn p2g_3d_sorted(
    @builtin(local_invocation_id) lid: vec3u,
    @builtin(workgroup_id) wid: vec3u,
) {
    member = wid.z;
    let particle = load_sorted_particle(lid.x, wid.x);
    // a flying particle only widens the node box
    // atomic_float let state = select(0u, particles_state[particle.p_idx], particle.valid);
    // atomic_float let deposits = particle.valid && (state & PARTICLE_FLYING) == 0u
    // atomic_float     && record_range(particle.p_idx, z_velocity_bound(particle.p_idx));
    let node_box = shared_node_box(lid.x);
    if node_box.x > node_box.z {
        return; // no valid particle in this workgroup
    }
    let state = select(0u, particles_state[particle.p_idx], particle.valid); // no_atomic_float
    let deposits = particle.valid && (state & PARTICLE_FLYING) == 0u; // no_atomic_float
    if deposits && (sim_settings.flags & SIM_FLAG_GRID_OCCUPIED) != 0u {
        atomicOr(&grid_occupied[node_index(position_to_cell(particles_position[particle.p_idx]))], 1u);
    }
    if !box_fits_tile(node_box) {
        if deposits {
            transfer_p2g_3d(particle.p_idx, particles_affine_matrix[particle.p_idx]);
        }
        return;
    }
    if deposits {
        deposit_3d_to_tile(particle, node_box);
    }
    workgroupBarrier();
    flush_tile_3d(lid.x, node_box);
}

// Must be called in uniform control flow, it contains a barrier.
fn load_sorted_particle(lane: u32, group: u32) -> SortedParticle {
    if lane == 0u {
        atomicStore(&box_min[0], 0xFFFFFFFFu);
        atomicStore(&box_min[1], 0xFFFFFFFFu);
    }
    workgroupBarrier();

    let slot = group * P2G_SORTED_WG_SIZE + lane;
    var particle = SortedParticle(false, 0u, vec2f(0.0), vec2u(0u));
    particle.valid = slot < sim_info[member].number_particles && !member_stopped();
    if particle.valid {
        // the member's segment of the sort, which holds global indices
        particle.p_idx = sorted_particle_index[particle_index(slot)];
        let cell = position_to_cell(particles_position[particle.p_idx]);
        particle.valid = cell.x >= 3u && cell.x < sim_settings.grid_shape.x - 3u
            && cell.y >= 3u && cell.y < sim_settings.grid_shape.y - 3u;
    }
    if particle.valid {
        // same stencil as transfer_p2g_with_affine
        particle.grid_pos = p2g_grid_position(particles_position[particle.p_idx]);
        particle.base_node = vec2u(floor(particle.grid_pos - vec2f(0.5)));
        atomicMin(&box_min[0], particle.base_node.x);
        atomicMin(&box_min[1], particle.base_node.y);
        atomicMax(&box_max[0], particle.base_node.x);
        atomicMax(&box_max[1], particle.base_node.y);
    }
    return particle;
}

// Node range of the workgroup, identical in all invocations; on the float grid
// it also sets the units of the tile.
fn shared_node_box(lane: u32) -> vec4u {
    workgroupBarrier();
    if lane == 0u {
        // atomic_float shared_units = workgroup_tile_units();
        box = vec4u(atomicLoad(&box_min[0]), atomicLoad(&box_min[1]),
                    atomicLoad(&box_max[0]), atomicLoad(&box_max[1]));
    }
    let node_box = workgroupUniformLoad(&box); // a barrier, so shared_units is complete too
    // atomic_float tile_units = shared_units;
    return node_box;
}

fn box_fits_tile(node_box: vec4u) -> bool {
    return node_box.z + 3u - node_box.x <= SHARED_TILE && node_box.w + 3u - node_box.y <= SHARED_TILE;
}

// Nodes the workgroup's stencils cover, per axis: the box of the base nodes
// plus the 3-node stencil. Only these tile slots can hold contributions.
fn box_extent(node_box: vec4u) -> vec2u {
    return node_box.zw + vec2u(3u) - node_box.xy;
}

// atomic_float // Adds the particle to the range of the workgroup, with a bound of its speed in z.
// atomic_float // False for a non-finite particle, which deposits nothing: it would leave every
// atomic_float // deposit of the workgroup without units. Compares bits, because the NVIDIA compiler
// atomic_float // drops NaN checks. Call before shared_node_box, which reads the range.
// atomic_float fn record_range(p_idx: u32, z_bound: f32) -> bool {
// atomic_float     let p_mass = particles_mass[p_idx];
// atomic_float     let affine_matrix = particles_affine_matrix[p_idx];
// atomic_float     // the stencil reaches 1.5 cells per axis
// atomic_float     let bound = abs(particles_velocity[p_idx]) + 1.5 * (abs(affine_matrix[0]) + abs(affine_matrix[1]));
// atomic_float     let mass_bits = bitcast<u32>(p_mass);
// atomic_float     let momentum_bits = bitcast<u32>(p_mass * max(max(bound.x, bound.y), z_bound));
// atomic_float     let sum_bits = bitcast<u32>(p_mass * (bound.x + bound.y + z_bound));
// atomic_float     // also false for negative numbers, whose sign is the top bit
// atomic_float     if max(max(mass_bits, momentum_bits), sum_bits) >= 0x7F800000u {
// atomic_float         return false;
// atomic_float     }
// atomic_float     atomicMax(&range_max[0], mass_bits);
// atomic_float     atomicMax(&range_max[1], momentum_bits);
// atomic_float     return true;
// atomic_float }

// atomic_float fn z_velocity_bound(p_idx: u32) -> f32 {
// atomic_float     let affine_z = abs(particles_affine_z[p_idx]);
// atomic_float     return abs(particles_velocity_z[p_idx]) + 1.5 * (affine_z.x + affine_z.y);
// atomic_float }

// atomic_float // Fixed point units of the workgroup's tile (tile_units): as fine as they can be with
// atomic_float // no node sum overflowing.
// atomic_float fn workgroup_tile_units() -> vec4f {
// atomic_float     let units = vec2f(
// atomic_float         bitcast<f32>(atomicLoad(&range_max[0])) * (MAX_NODE_SHARE / QUANTIZATION_U32_RANGE),
// atomic_float         bitcast<f32>(atomicLoad(&range_max[1])) * (MAX_NODE_SHARE / QUANTIZATION_I32_RANGE),
// atomic_float     );
// atomic_float     let per_unit = 1.0 / max(units, vec2f(MIN_TILE_UNIT));
// atomic_float     return vec4f(select(vec2f(0.0), per_unit, units > vec2f(MIN_TILE_UNIT)), units);
// atomic_float }

// atomic_float // Adds mass and xy momentum of one particle on one node to the tile, or to the grid
// atomic_float // when they are too light for the tile; returns whether the tile took them.
// atomic_float fn deposit_node(tile_idx: u32, node: vec2u, node_mass: f32, momentum: vec2f) -> bool {
// atomic_float     let mass_units = node_mass * tile_units.x;
// atomic_float     if mass_units < MIN_TILE_MASS_UNITS {
// atomic_float         let idx = node_index(node);
// atomic_float         if node_mass != 0.0 { atomicAdd(&grid_mass_atomic[idx], node_mass); }
// atomic_float         if momentum.x != 0.0 { atomicAdd(&grid_momentum_atomic[idx * 2u], momentum.x); }
// atomic_float         if momentum.y != 0.0 { atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], momentum.y); }
// atomic_float         return false;
// atomic_float     }
// atomic_float     atomicAdd(&tile_mass[tile_idx], u32(round(mass_units)));
// atomic_float     let momentum_units = vec2i(round(momentum * tile_units.y));
// atomic_float     if momentum_units.x != 0 { atomicAdd(&tile_momentum_x[tile_idx], momentum_units.x); }
// atomic_float     if momentum_units.y != 0 { atomicAdd(&tile_momentum_y[tile_idx], momentum_units.y); }
// atomic_float     return true;
// atomic_float }

fn deposit_to_tile(particle: SortedParticle, node_box: vec4u) {
    let p_mass = particles_mass[particle.p_idx];
    let p_velocity = particles_velocity[particle.p_idx];
    let affine_matrix = particles_affine_matrix[particle.p_idx];
    for (var i: u32 = 0; i < 3; i++) {
        for (var j: u32 = 0; j < 3; j++) {
            let node_coords = particle.base_node + vec2u(i, j);
            let distance = calculate_distance_to_node(particle.grid_pos, node_coords);
            let local = node_coords - node_box.xy;
            let tile_idx = local.y * SHARED_TILE + local.x;
            // the integers of the direct path (transfer_p2g_with_affine) // no_atomic_float
            let deposit = quantized_deposit(p_mass, p_velocity, affine_matrix, distance); // no_atomic_float
            if deposit.mass == 0u { continue; } // no_atomic_float
            atomicAdd(&tile_mass[tile_idx], deposit.mass); // no_atomic_float
            if deposit.momentum.x != 0 { atomicAdd(&tile_momentum_x[tile_idx], deposit.momentum.x); } // no_atomic_float
            if deposit.momentum.y != 0 { atomicAdd(&tile_momentum_y[tile_idx], deposit.momentum.y); } // no_atomic_float
            // atomic_float let node_mass = p_mass * calculate_weight(distance);
            // atomic_float deposit_node(tile_idx, node_coords, node_mass, node_mass * (p_velocity - affine_matrix * distance));
        }
    }
}

// The xy deposit of deposit_to_tile and the z momentum in one pass over the
// stencil, so the weights are evaluated once. Rounds exactly as
// transfer_p2g_3d, the fallback of workgroups whose box does not fit the
// tile: which particles fall back depends on the order the sort gives the
// particles of a bin, and that order changes from run to run.
fn deposit_3d_to_tile(particle: SortedParticle, node_box: vec4u) {
    let p_mass = particles_mass[particle.p_idx];
    let p_velocity = particles_velocity[particle.p_idx];
    let affine_matrix = particles_affine_matrix[particle.p_idx];
    let p_velocity_z = particles_velocity_z[particle.p_idx];
    let affine_z = particles_affine_z[particle.p_idx];
    for (var i: u32 = 0; i < 3; i++) {
        for (var j: u32 = 0; j < 3; j++) {
            let node_coords = particle.base_node + vec2u(i, j);
            let distance = calculate_distance_to_node(particle.grid_pos, node_coords);
            let weight = calculate_weight(distance);
            let local = node_coords - node_box.xy;
            let tile_idx = local.y * SHARED_TILE + local.x;
            let node_mass = p_mass * weight;
            let mass = quantize_mass(node_mass); // no_atomic_float
            if mass == 0u { continue; } // no momentum without mass, see quantize_mass // no_atomic_float
            let affine_velocity = p_velocity - affine_matrix * distance;
            let affine_velocity_z = p_velocity_z - dot(affine_z, distance);
            let momentum_x = quantize_momentum_component(node_mass * affine_velocity.x * momentum_factor()); // no_atomic_float
            let momentum_y = quantize_momentum_component(node_mass * affine_velocity.y * momentum_factor()); // no_atomic_float
            let momentum_z = quantize_momentum_component(node_mass * affine_velocity_z * momentum_factor()); // no_atomic_float
            atomicAdd(&tile_mass[tile_idx], mass); // no_atomic_float
            if momentum_x != 0 { atomicAdd(&tile_momentum_x[tile_idx], momentum_x); } // no_atomic_float
            if momentum_y != 0 { atomicAdd(&tile_momentum_y[tile_idx], momentum_y); } // no_atomic_float
            if momentum_z != 0 { atomicAdd(&tile_momentum_z[tile_idx], momentum_z); } // no_atomic_float
            // atomic_float let momentum_z = node_mass * affine_velocity_z;
            // atomic_float if deposit_node(tile_idx, node_coords, node_mass, node_mass * affine_velocity) {
            // atomic_float     let momentum_z_units = i32(round(momentum_z * tile_units.y));
            // atomic_float     if momentum_z_units != 0 { atomicAdd(&tile_momentum_z[tile_idx], momentum_z_units); }
            // atomic_float } else if momentum_z != 0.0 {
            // atomic_float     atomicAdd(&grid_momentum_z_atomic[node_index(node_coords)], momentum_z);
            // atomic_float }
        }
    }
}

// Flushes the slots of the node box only: the rest of the tile stays zero.
fn flush_tile(lane: u32, node_box: vec4u) {
    let extent = box_extent(node_box);
    for (var slot = lane; slot < extent.x * extent.y; slot += P2G_SORTED_WG_SIZE) {
        let local = vec2u(slot % extent.x, slot / extent.x);
        let node = node_box.xy + local;
        if node.x < sim_settings.grid_shape.x && node.y < sim_settings.grid_shape.y {
            flush_node(local.y * SHARED_TILE + local.x, node_index(node));
        }
    }
}

// flush_tile with the z momentum, in the same pass over the box
fn flush_tile_3d(lane: u32, node_box: vec4u) {
    let extent = box_extent(node_box);
    for (var slot = lane; slot < extent.x * extent.y; slot += P2G_SORTED_WG_SIZE) {
        let local = vec2u(slot % extent.x, slot / extent.x);
        let node = node_box.xy + local;
        if node.x < sim_settings.grid_shape.x && node.y < sim_settings.grid_shape.y {
            let tile_idx = local.y * SHARED_TILE + local.x;
            let idx = node_index(node);
            flush_node(tile_idx, idx);
            let momentum_z = atomicLoad(&tile_momentum_z[tile_idx]);
            if momentum_z != 0 { atomicAdd(&grid_momentum_z_atomic[idx], momentum_z); } // no_atomic_float
            // atomic_float if momentum_z != 0 { atomicAdd(&grid_momentum_z_atomic[idx], f32(momentum_z) * tile_units.w); }
        }
    }
}

// adds the mass and xy momentum of tile slot `tile_idx` to grid node `idx`
fn flush_node(tile_idx: u32, idx: u32) {
    let mass = atomicLoad(&tile_mass[tile_idx]);
    let momentum_x = atomicLoad(&tile_momentum_x[tile_idx]);
    let momentum_y = atomicLoad(&tile_momentum_y[tile_idx]);
    if mass != 0u { atomicAdd(&grid_mass_atomic[idx], mass); } // no_atomic_float
    if momentum_x != 0 { atomicAdd(&grid_momentum_atomic[idx * 2u], momentum_x); } // no_atomic_float
    if momentum_y != 0 { atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], momentum_y); } // no_atomic_float
    // atomic_float if mass != 0u { atomicAdd(&grid_mass_atomic[idx], f32(mass) * tile_units.z); }
    // atomic_float if momentum_x != 0 { atomicAdd(&grid_momentum_atomic[idx * 2u], f32(momentum_x) * tile_units.w); }
    // atomic_float if momentum_y != 0 { atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], f32(momentum_y) * tile_units.w); }
}

// import transfer_p2g_z.wgsl;
// BEGIN transfer_p2g_z.wgsl
// 3D APIC transfer: mass, xy momentum and the z momentum (with the z row of
// the affine matrix) in one pass over the stencil, so the 3D model computes
// the weights once. Pure library module: the importing module provides the
// particle buffers, grid_mass_atomic, grid_momentum_atomic and
// grid_momentum_z_atomic, and imports transfer_p2g.wgsl (quantize_*).
fn transfer_p2g_3d(p_idx: u32, affine_matrix: mat2x2f) {
    let grid_pos = p2g_grid_position(particles_position[p_idx]);
    let base_node = vec2u(floor(grid_pos - vec2f(0.5)));
    let p_mass = particles_mass[p_idx];
    let p_velocity = particles_velocity[p_idx];
    let p_velocity_z = particles_velocity_z[p_idx];
    let affine_z = particles_affine_z[p_idx];
    for (var i: u32 = 0; i < 3; i++) {
        for (var j: u32 = 0; j < 3; j++) {
            let node_coords = base_node + vec2u(i, j);
            let distance = calculate_distance_to_node(grid_pos, node_coords);
            let weight = calculate_weight(distance);
            let idx = node_index(node_coords);
            let affine_velocity = p_velocity - affine_matrix * distance;
            let affine_velocity_z = p_velocity_z - dot(affine_z, distance);
            let node_mass = p_mass * weight;
            // atomic_float atomicAdd(&grid_mass_atomic[idx], node_mass);
            // resting particles carry no momentum: skip their zero adds
            // atomic_float let momentum = node_mass * vec3f(affine_velocity, affine_velocity_z);
            // atomic_float if momentum.x != 0.0 { atomicAdd(&grid_momentum_atomic[idx * 2u], momentum.x); }
            // atomic_float if momentum.y != 0.0 { atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], momentum.y); }
            // atomic_float if momentum.z != 0.0 { atomicAdd(&grid_momentum_z_atomic[idx], momentum.z); }
            let quantized_mass = quantize_mass(node_mass); // no_atomic_float
            if quantized_mass == 0u { continue; } // no momentum without mass, see quantize_mass // no_atomic_float
            atomicAdd(&grid_mass_atomic[idx], quantized_mass); // no_atomic_float
            let quantized_x = quantize_momentum_component(node_mass * affine_velocity.x * momentum_factor()); // no_atomic_float
            let quantized_y = quantize_momentum_component(node_mass * affine_velocity.y * momentum_factor()); // no_atomic_float
            let quantized_z = quantize_momentum_component(node_mass * affine_velocity_z * momentum_factor()); // no_atomic_float
            if quantized_x != 0 { atomicAdd(&grid_momentum_atomic[idx * 2u], quantized_x); } // no_atomic_float
            if quantized_y != 0 { atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], quantized_y); } // no_atomic_float
            if quantized_z != 0 { atomicAdd(&grid_momentum_z_atomic[idx], quantized_z); } // no_atomic_float
        }
    }
}

// END transfer_p2g_z.wgsl
// import transfer_p2g.wgsl;
// BEGIN transfer_p2g.wgsl
fn quantize_momentum_component(value: f32) -> i32 {
    // Keep conversion inside i32 range before atomicAdd.
    let i32_max_f = 2147483647.0;
    let clamped = clamp(value, -i32_max_f, i32_max_f);
    return i32(round(clamped));
}

// Quantized mass contribution of the integer grid (mass_factor() in
// quantization.wgsl). A contribution whose mass rounds to zero must not deposit
// momentum either, or it would leave momentum without mass and an unbounded
// node velocity. With the range-based factors that needs a contribution faster
// than 2 * MAX_FLOW_VELOCITY, so the guard only protects against misuse.
fn quantize_mass(value: f32) -> u32 {
    return u32(round(value * mass_factor()));
}

// Position of a particle in node units of the P2G stencil, which is offset by
// half a cell as the nodes sit in the cell centers. Every P2G kernel computes
// it here, as a product with the reciprocal: a division by the cell size
// compiled to differently rounded code in different kernels, so the sorted
// and direct P2G deposited different integers.
fn p2g_grid_position(position: vec2f) -> vec2f {
    return position * (1.0 / sim_settings.cell_size) - vec2f(0.5);
}

// The quantized deposit of one particle on one node of the integer grid.
// The direct P2G and the shared tile of p2g_sorted.wgsl both deposit through
// it: which workgroups of the sorted P2G fall back to the direct path depends
// on the thread order of the sort, so both must give the same integers.
struct QuantizedDeposit {
    mass: u32,
    momentum: vec2<i32>,
}

fn quantized_deposit(p_mass: f32, p_velocity: vec2f, affine_matrix: mat2x2f, distance: vec2f) -> QuantizedDeposit {
    let weight = calculate_weight(distance);
    let mass = quantize_mass(p_mass * weight);
    // no momentum without mass, see quantize_mass
    if mass == 0u {
        return QuantizedDeposit(0u, vec2i(0));
    }
    let affine_velocity = p_velocity - affine_matrix * distance;
    return QuantizedDeposit(mass, vec2i(
        quantize_momentum_component(p_mass * affine_velocity.x * weight * momentum_factor()),
        quantize_momentum_component(p_mass * affine_velocity.y * weight * momentum_factor()),
    ));
}

fn transfer_p2g(p_idx: u32) {
    transfer_p2g_with_affine(p_idx, mat2x2f(vec2f(0.0), vec2f(0.0)));
}

fn transfer_p2g_with_affine(p_idx: u32, affine_matrix: mat2x2f) {
    let grid_pos = p2g_grid_position(particles_position[p_idx]);
    let base_node = vec2u(floor(grid_pos - vec2f(0.5)));
    
    let p_mass = particles_mass[p_idx];
    let p_velocity = particles_velocity[p_idx];
    // let affine_matrix = particles_affine_matrix[p_idx];

    for (var i: u32 = 0; i < 3; i++) {
        for (var j: u32 = 0; j < 3; j++) {
            let node_coords = base_node + vec2u(i, j);
            let distance = calculate_distance_to_node(grid_pos, node_coords);
            let weight = calculate_weight(distance);
            let idx = node_index(node_coords);
            let affine_velocity = p_velocity - affine_matrix * distance;

            
            
            // atomic_float atomicAdd(&grid_mass_atomic[idx], p_mass * weight);
            // resting particles carry no momentum: skip their zero adds
            // atomic_float let momentum = p_mass * weight * affine_velocity;
            // atomic_float if momentum.x != 0.0 { atomicAdd(&grid_momentum_atomic[idx * 2u], momentum.x); }
            // atomic_float if momentum.y != 0.0 { atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], momentum.y); }
            // for affine transfer
            // atomicAdd(&grid_momentum_atomic[idx * 2u], p_mass * affine_velocity.x * weight);
            // atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], p_mass * affine_velocity.y * weight);

            let deposit = quantized_deposit(p_mass, p_velocity, affine_matrix, distance); // no_atomic_float
            if deposit.mass == 0u { continue; } // no_atomic_float
            atomicAdd(&grid_mass_atomic[idx], deposit.mass); // no_atomic_float
            // resting particles carry no momentum; skipping zero adds saves most of their atomics
            if deposit.momentum.x != 0 { atomicAdd(&grid_momentum_atomic[idx * 2u], deposit.momentum.x); } // no_atomic_float
            if deposit.momentum.y != 0 { atomicAdd(&grid_momentum_atomic[idx * 2u + 1u], deposit.momentum.y); } // no_atomic_float
        }
    }
}
// END transfer_p2g.wgsl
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
