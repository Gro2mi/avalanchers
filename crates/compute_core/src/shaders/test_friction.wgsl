// Verifies every basal friction model on a fixed test case:
// g_eff = 9.81 m/s^2, density = 200 kg/m^3, proposed speed = 10 m/s,
// flow depth h = 1 m. The friction parameters (coefficient, drag,
// grain diameter, mu(I) parameters) come from sim_settings, which the CPU
// test initializes with known values before dispatching.
// Dispatch exactly one workgroup: invocation i evaluates friction model i
// and writes the resulting deceleration to test_results[i]; the CPU test
// compares each value against the same formula evaluated on the CPU.

@group(0) @binding(1) var<storage, read_write> test_results: array<f32>;

@compute @workgroup_size(7, 1, 1)
fn test_friction(@builtin(local_invocation_index) li: u32) {
    test_results[li] = basal_friction_acceleration(9.81, 200.0, 10.0, 1.0, li, settings_friction_parameters());
}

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
    let settings = settings_friction_parameters();
    return FrictionParameters(
        select(map_value.x, settings.friction_coefficient, is_nan(map_value.x)),
        select(map_value.y, settings.drag_coefficient, is_nan(map_value.y)),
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

// length in steps of the no-new-cells rolling window: the fastest material
// moves at most cfl cells per step, so round(travel / cfl) steps cover the same
// front travel at any cfl; at least 10 steps. The rolling window buffer holds
// one slot per step plus the running sum at index no_new_cells_window().
fn no_new_cells_window() -> u32 {
    return max(10u, u32(round(max(sim_settings.no_new_cells_travel, 0.0) / sim_settings.cfl)));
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
