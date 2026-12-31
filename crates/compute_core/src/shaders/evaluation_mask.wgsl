// Simulated-avalanche mask shared by the evaluation shaders. A cell belongs to
// the simulated avalanche when its peak flow thickness reaches
// evaluation_params.min_peak_flow_thickness and its peak velocity reaches
// evaluation_params.min_peak_velocity. The peak fields themselves are never
// modified, so a stored run can be re-evaluated with other thresholds.
//
// The peak fields hold one grid per ensemble member (ensemble.wgsl);
// evaluation_params.member selects the evaluated one, 0 for a single run.
//
// The importing shader declares the evaluation_params uniform
// (EvaluationParams) and the grid_peak_flow_thickness / grid_peak_velocity
// storage buffers at its own binding slots, and imports sim_settings.wgsl.

struct EvaluationParams {
    min_peak_flow_thickness: f32,
    min_peak_velocity: f32,
    member: u32,
    _padding: u32,
}

// index of cell idx of the evaluated member in the peak fields
fn peak_index(idx: u32) -> u32 {
    return evaluation_params.member * sim_settings.grid_shape.x * sim_settings.grid_shape.y + idx;
}

fn is_simulated_cell(idx: u32) -> bool {
    let i = peak_index(idx);
    return grid_peak_flow_thickness[i] >= evaluation_params.min_peak_flow_thickness
        && grid_peak_velocity[i] >= evaluation_params.min_peak_velocity;
}
