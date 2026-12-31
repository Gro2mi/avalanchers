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
