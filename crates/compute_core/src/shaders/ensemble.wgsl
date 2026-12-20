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
