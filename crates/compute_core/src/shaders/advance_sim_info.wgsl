// The end of a simulation step on the SimInfo: advances the time, sets the
// stop flags and computes the dt of the next step. Run by one invocation
// after g2p: update_sim_info.wgsl, or build_active_tiles_update
// (active_tiles.wgsl) at the start of the next step, for the ensemble member
// `member`. Pure library module: the importing shader declares sim_info,
// atomic_values and new_cells_rolling_window and imports constants.wgsl,
// sim_settings.wgsl, sim_info.wgsl, float_checks.wgsl, grid_index.wgsl and
// ensemble.wgsl.

// relative tolerance of the max_time stop, ~10 f32 ulps
const MAX_TIME_TOLERANCE: f32 = 1e-6;

fn advance_sim_info() {
    if (sim_info[member].flags & SIM_INFO_STOPPED) != 0u {
        return;
    }
    sim_info[member].grid_elapsed_time = sim_info[member].elapsed_time;
    sim_info[member].elapsed_time = sim_info[member].elapsed_time + sim_info[member].dt;
    // The last step is shortened to land on max_time (see the dt below); the
    // tolerance absorbs the f32 rounding of elapsed_time + (max_time - elapsed_time).
    if max_time_enabled() && sim_info[member].elapsed_time >= sim_settings.max_time * (1.0 - MAX_TIME_TOLERANCE) {
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_MAX_TIME;
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
        return;
    }
    if atomicLoad(&atomic_values[member].stopped_particles) == sim_info[member].number_particles {
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_ALL_PARTICLES_STOPPED;
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
        return;
    }
    // Grid flow models (terrain-following, curvilinear, 3D)
    let grid_flow_model = sim_settings.model_type <= 1u || sim_settings.model_type == 4u;
    // Stop once 99% of the particles rest or are stopped; the remaining few
    // moving particles do not change the outline materially.
    let resting = atomicLoad(&atomic_values[member].resting_particles);
    atomicStore(&atomic_values[member].resting_particles, 0u);
    let settled = atomicLoad(&atomic_values[member].stopped_particles) + resting;
    if grid_flow_model && f32(settled) >= 0.99 * f32(sim_info[member].number_particles) {
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_AT_REST;
        sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
        return;
    }
    // Optional: stop once the total momentum of this step falls
    // below momentum_stop_fraction of the largest total momentum so far.
    let momentum = f32(atomicLoad(&atomic_values[member].momentum_hi)) * 4294967296.0
        + f32(atomicLoad(&atomic_values[member].momentum_lo));
    atomicStore(&atomic_values[member].momentum_lo, 0u);
    atomicStore(&atomic_values[member].momentum_hi, 0u);
    if grid_flow_model && sim_settings.momentum_stop_fraction > 0.0 {
        let peak_momentum = max(bitcast<f32>(atomicLoad(&atomic_values[member].peak_momentum)), momentum);
        atomicStore(&atomic_values[member].peak_momentum, bitcast<u32>(peak_momentum));
        if peak_momentum > 0.0 && momentum < sim_settings.momentum_stop_fraction * peak_momentum {
            sim_info[member].flags = sim_info[member].flags | SIM_INFO_LOW_MOMENTUM;
            sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
            return;
        }
    }
    // New cells within the window, O(1) per step: the slot after the last one
    // holds the running sum of every slot except the current step's, which the
    // grid shaders fill during this step.
    if no_new_cells_enabled() {
        let window = sim_info[member].no_new_cells_window;
        let sum_new_cells = new_cells_rolling_window[new_cells_slot(window)]
            + new_cells_rolling_window[new_cells_slot(sim_info[member].timestep % window)];
        if sum_new_cells < 4u {
            sim_info[member].flags = sim_info[member].flags | SIM_INFO_NO_NEW_CELLS;
            sim_info[member].flags = sim_info[member].flags | SIM_INFO_STOPPED;
            return;
        }
        // the oldest step leaves the window; its slot counts the next step from 0
        let next_slot = (sim_info[member].timestep + 1u) % window;
        new_cells_rolling_window[new_cells_slot(window)] = sum_new_cells - new_cells_rolling_window[new_cells_slot(next_slot)];
        new_cells_rolling_window[new_cells_slot(next_slot)] = 0u;
    }

    let max_flow_thickness = bitcast<f32>(atomicLoad(&atomic_values[member].peak_flow_thickness));
    sim_info[member].timestep = sim_info[member].timestep + 1u;
    sim_info[member].max_velocity = bitcast<f32>(atomicLoad(&atomic_values[member].peak_velocity));
    // MPM case
    var expected_max_velocity = bitcast<f32>(atomicLoad(&atomic_values[member].expected_max_velocity));
    // Particle case: no grid shader tracks the CFL speed of the sliding block,
    // so its run maximum is kept here
    if sim_settings.model_type == 3u || expected_max_velocity < 1e-6 {
        expected_max_velocity = max(expected_max_velocity, sim_info[member].max_velocity + sqrt(g * max_flow_thickness));
        atomicStore(&atomic_values[member].expected_max_velocity, bitcast<u32>(expected_max_velocity));
    }
    let expected_dt = sim_settings.cfl * sim_settings.cell_size / expected_max_velocity;
    if !is_finite(expected_dt) {
        sim_info[member].dt = 0.05;
    } else {
        sim_info[member].dt = expected_dt;
    }
    // End exactly at max_time; within two steps of it, split the rest in
    // halves so the final step is not a tiny remainder.
    if max_time_enabled() {
        let remaining = sim_settings.max_time - sim_info[member].elapsed_time;
        if remaining <= sim_info[member].dt {
            sim_info[member].dt = remaining;
        } else if remaining < 2.0 * sim_info[member].dt {
            sim_info[member].dt = 0.5 * remaining;
        }
    }
    // The CFL speed follows the current flow instead of the run's all-time
    // maximum, so dt grows again once the flow slows down.
    if grid_flow_model {
        atomicStore(&atomic_values[member].expected_max_velocity, 0u);
    }
    sim_info[member].max_flow_thickness = max_flow_thickness;
}
