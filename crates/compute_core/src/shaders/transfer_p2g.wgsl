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