use bytemuck::{Pod, Zeroable}; // Ensure bytemuck has the "derive" feature enabled in Cargo.toml
use serde::de::Error as DeError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, Write};
use std::str::FromStr;
use std::{fmt, fs};

#[allow(unused_imports)]
use tracing::{debug, error, info, trace, warn};

use crate::dem::Dem;
use crate::{DEFAULT_RELEASE_THICKNESS, RELEASE_THICKNESS_THRESHOLD};

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SimFlags {
    pub mask: u32,
}

impl SimFlags {
    pub const CURVATURE: u32 = 1 << 0;
    pub const PARTICLE_INTERACTION: u32 = 1 << 1;
    pub const EARTH_PRESSURE_COEFFICIENT: u32 = 1 << 2;
    pub const ENTRAINMENT: u32 = 1 << 3;
    pub const CENTER_OF_MASS_BIGGEST_BLOB: u32 = 1 << 4;
    pub const WEAK_PRESSURE: u32 = 1 << 5;
    /// Set only for the particle seeding dispatch, from
    /// [`ParticlePlacement::is_uniform`]; not a simulation parameter.
    pub const UNIFORM_PARTICLE_PLACEMENT: u32 = 1 << 6;
    /// DAMPM global model, [`Detachment::FreeFall`]: a particle detaches where
    /// one free-flight step from the bed would end above the DEM.
    pub const DETACHMENT_FREE_FALL: u32 = 1 << 7;
    /// DAMPM global model, [`Detachment::Curvature`]: a particle detaches where
    /// the bed-normal load g n_z + n_z H(v, v) turns negative.
    pub const DETACHMENT_CURVATURE: u32 = 1 << 8;
    pub const DETACHMENT: u32 = Self::DETACHMENT_FREE_FALL | Self::DETACHMENT_CURVATURE;
    /// DAMPM global model: p2g marks the cells holding a depositing particle
    /// in the grid occupied buffer and only those record peak maps
    /// ([`Settings::enable_grid_occupied`]).
    pub const GRID_OCCUPIED: u32 = 1 << 9;
    /// DAMPM global model: a forest cover grid is loaded and its standing
    /// trees decelerate the flow (see `forest.wgsl`). Set by the simulation
    /// when it has a forest cover and [`Settings::enable_forest`] is not
    /// false; the forest buffers are only allocated with it.
    pub const FOREST: u32 = 1 << 10;
    /// DAMPM global model: a friction map holds the friction and drag
    /// coefficients per cell (NaN cells keep the settings). Set by the
    /// simulation when it has a friction map; the friction map texture is
    /// only allocated at full size with it.
    pub const FRICTION_MAP: u32 = 1 << 11;
    /// The particle shaders record the trajectory of a few tracked particles
    /// in the `TimestepData` buffer, one slot per step
    /// ([`Settings::enable_timestep_data`]). Without it the buffer holds a
    /// single slot that is never written.
    pub const TIMESTEP_DATA: u32 = 1 << 12;

    pub fn new(
        curvature: bool,
        particle_interaction: bool,
        earth_pressure_coefficient: bool,
        entrainment: bool,
        center_of_mass_biggest_blob: bool,
        weak_pressure: bool,
    ) -> Self {
        let mut mask = 0u32;
        if curvature {
            mask |= 1 << 0;
        }
        if particle_interaction {
            mask |= 1 << 1;
        }
        if earth_pressure_coefficient {
            mask |= 1 << 2;
        }
        if entrainment {
            mask |= 1 << 3;
        }
        if center_of_mass_biggest_blob {
            mask |= 1 << 4;
        }
        if weak_pressure {
            mask |= 1 << 5;
        }

        SimFlags { mask }
    }

    pub fn from_u32(value: u32) -> Self {
        SimFlags { mask: value }
    }

    pub fn is_curvature_enabled(&self) -> bool {
        (self.mask & (1 << 0)) != 0
    }
    pub fn is_particle_interaction_enabled(&self) -> bool {
        (self.mask & (1 << 1)) != 0
    }
    pub fn is_earth_pressure_coefficient_enabled(&self) -> bool {
        (self.mask & (1 << 2)) != 0
    }
    pub fn is_entrainment_enabled(&self) -> bool {
        (self.mask & (1 << 3)) != 0
    }
    pub fn is_center_of_mass_biggest_blob_enabled(&self) -> bool {
        (self.mask & (1 << 4)) != 0
    }
    pub fn is_weak_pressure_enabled(&self) -> bool {
        (self.mask & (1 << 5)) != 0
    }
    pub fn detachment(&self) -> Detachment {
        if (self.mask & Self::DETACHMENT_CURVATURE) != 0 {
            Detachment::Curvature
        } else if (self.mask & Self::DETACHMENT_FREE_FALL) != 0 {
            Detachment::FreeFall
        } else {
            Detachment::None
        }
    }
    pub fn is_detachment_enabled(&self) -> bool {
        self.detachment() != Detachment::None
    }
    pub fn is_grid_occupied_enabled(&self) -> bool {
        (self.mask & Self::GRID_OCCUPIED) != 0
    }
    pub fn is_forest_enabled(&self) -> bool {
        (self.mask & Self::FOREST) != 0
    }
    pub fn is_friction_map_enabled(&self) -> bool {
        (self.mask & Self::FRICTION_MAP) != 0
    }
    pub fn is_timestep_data_enabled(&self) -> bool {
        (self.mask & Self::TIMESTEP_DATA) != 0
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct SimSettings {
    // Integers
    pub max_steps: u32,
    pub sim_model: u32,
    pub friction_model: u32,
    pub released_particles_per_cell: u32,
    pub grid_shape_x: u32,
    pub grid_shape_y: u32,
    // Floats
    pub world_size_x: f32,
    pub world_size_y: f32,
    pub density: f32,
    /// Release thickness (m) replacing that of the release source, NaN if
    /// unset; read it with [`Self::release_thickness_override`].
    #[serde(deserialize_with = "deserialize_unset_as_nan")]
    pub release_thickness: f32,
    pub friction_coefficient: f32,
    pub drag_coefficient: f32,
    pub n0: f32,
    pub i0: f32,
    pub mu0: f32,
    pub mu2: f32,
    pub grain_diameter: f32,
    pub internal_friction_angle: f32,
    pub basal_friction_angle: f32,
    pub cfl: f32,
    pub cell_size: f32,
    pub min_slope_angle: f32,
    pub max_slope_angle: f32,
    pub release_min_elevation: f32,
    pub velocity_threshold: f32,
    pub roughness_threshold: f32,
    pub flags: u32,
    pub release_max_elevation: f32,
    pub peak_flow_thickness_threshold: f32,
    // MPMDAC constitutive model
    pub constitutive_model: u32,
    pub shear_modulus: f32,
    pub hardening_modulus: f32,
    // MPMDAC compressibility; bulk_modulus 0 = incompressible
    pub bulk_modulus: f32,
    pub compaction_pressure: f32,
    /// Grid flow models: stop once the total momentum falls below this fraction
    /// of its peak; 0 disables the criterion.
    pub momentum_stop_fraction: f32,
    /// The no-new-cells stop window spans round(travel / cfl) steps, at least
    /// 10: the steps the fastest material needs to travel this many cells;
    /// <= 0 disables the criterion.
    pub no_new_cells_travel: f32,
    /// Curvilinear, terrain-following and DAMPM global: Gaussian width (m)
    /// of the reference surface that defines gully wall inclinations for the
    /// confinement friction; below the cell size (e.g. 0) disables it, see
    /// [`Self::gully_walls_enabled`].
    pub reference_surface_length: f32,
    /// Snow water equivalent (kg/m²) of every release cell, set instead of
    /// `release_thickness`, NaN if unset; read it with
    /// [`Self::release_swe_override`].
    #[serde(
        default = "unset_release_swe",
        deserialize_with = "deserialize_unset_as_nan"
    )]
    pub release_swe: f32,
    /// 3D lift-off ([`Settings::detachment`]): terminal velocity (m/s) of the quadratic air drag on
    /// flying particles, a = -g |u| u / v_t^2; 0 disables the drag.
    #[serde(default = "default_flight_terminal_velocity")]
    pub flight_terminal_velocity: f32,
    // Forest model (NAKSIN / MoT-Voellmy type), see forest.wgsl. Read only
    // with SimFlags::FOREST.
    /// Drag coefficient C_D (-) of a tree stem.
    #[serde(default = "default_forest_drag_coefficient")]
    pub forest_drag_coefficient: f32,
    /// Stem (trunk) diameter D (m) of the representative tree.
    #[serde(default = "default_forest_trunk_diameter")]
    pub forest_trunk_diameter: f32,
    /// Crown diameter (m) of the representative tree; the stem density is the
    /// canopy cover divided by the crown area, n = c / (pi/4 d_c^2).
    #[serde(default = "default_forest_crown_diameter")]
    pub forest_crown_diameter: f32,
    /// Tree height (m): the flow height acting on a stem is capped by it.
    #[serde(default = "default_forest_tree_height")]
    pub forest_tree_height: f32,
    /// Modulus of rupture (Pa) of the stem wood; a stem breaks when the
    /// bending moment of the flow exceeds sigma pi D^3 / 32.
    #[serde(default = "default_forest_modulus_of_rupture")]
    pub forest_modulus_of_rupture: f32,
    /// Forest decay coefficient c_f (m/s): once the stems break the standing
    /// cover decays at the rate c_f / D.
    #[serde(default = "default_forest_decay_coefficient")]
    pub forest_decay_coefficient: f32,
    /// Cells with a canopy cover above this fraction never release.
    #[serde(default = "default_forest_release_max_cover")]
    pub forest_release_max_cover: f32,
    // Entrainment (com1DFA erosion-energy law), see entrainment.wgsl. Read
    // only by the DAMPM global model with SimFlags::ENTRAINMENT.
    /// Specific erosion energy e_b (J/kg): the basal frictional power
    /// tau_b |u| entrains tau_b |u| / e_b kg per m^2 and second.
    #[serde(default = "default_erosion_energy")]
    pub erosion_energy: f32,
    /// Density rho_e (kg/m^3) of the erodible snow cover.
    #[serde(default = "default_entrainment_density")]
    pub entrainment_density: f32,
    /// Erodible depth h_e (m, bed-normal) of every cell when no entrainment
    /// area raster is given.
    #[serde(default = "default_entrainment_thickness")]
    pub entrainment_thickness: f32,
    /// Rate law of the entrainment, see [`EntrainmentModel`].
    #[serde(default)]
    pub entrainment_model: u32,
    /// Excess shear stress law: bed shear strength tau_c (Pa) below which
    /// the snow cover is not eroded.
    #[serde(default = "default_critical_shear_stress")]
    pub critical_shear_stress: f32,
    /// Excess shear stress law: rate constant k (s/m) of
    /// q = k (tau_b - tau_c).
    #[serde(default = "default_shear_erosion_coefficient")]
    pub shear_erosion_coefficient: f32,
    /// Velocity-proportional law: dimensionless kappa of q = kappa rho_e |u|.
    #[serde(default = "default_entrainment_velocity_coefficient")]
    pub entrainment_velocity_coefficient: f32,
    // k-epsilon basal friction ([`FrictionModel::KEpsilon`]), see
    // friction.wgsl. Read only with that friction model.
    /// Turbulence constant c_mu (-) of the one-equation k-epsilon closure:
    /// the bed carries the fluctuation stress rho c_mu^(1/2) k (wall
    /// function) and k dissipates at c_mu^(3/4) k^(3/2) / l.
    #[serde(default = "default_k_epsilon_c_mu")]
    pub k_epsilon_c_mu: f32,
    /// Fraction alpha_c (0..1) of the Coulomb friction work that also
    /// produces fluctuation energy; 0 makes the equilibrium exactly Voellmy.
    #[serde(default)]
    pub k_epsilon_contact_production: f32,
    /// Simulated time (s) at which the run ends; the last time step is
    /// shortened to land on it. 0 disables the criterion.
    #[serde(default)]
    pub max_time: f32,
    /// Seed of the random particle positions in the release cells; the
    /// positions are a hash of the cell index and this seed, so runs with the
    /// same seed start from the same particles.
    #[serde(default = "default_particle_seed")]
    pub particle_seed: u32,
}

/// Hashes only the fields the selected simulation, friction and constitutive
/// model read, so a parameter added for one model, or changed while another
/// model is selected, leaves the hash unchanged. When a model starts reading a
/// field, add it here under that model.
impl Hash for SimSettings {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let hash_f32 = |value: f32, state: &mut H| value.to_bits().hash(state);
        let sim_model = SimModel::from_int(self.sim_model);
        let grid_flow_model = matches!(
            sim_model,
            Some(SimModel::TerrainFollowing | SimModel::Curvilinear | SimModel::GlobalCartesian)
        );

        // Shared by all models: run length, grid, release and evaluation
        self.max_steps.hash(state);
        self.sim_model.hash(state);
        self.friction_model.hash(state);
        self.released_particles_per_cell.hash(state);
        self.grid_shape_x.hash(state);
        self.grid_shape_y.hash(state);
        hash_f32(self.world_size_x, state);
        hash_f32(self.world_size_y, state);
        hash_f32(self.cell_size, state);
        hash_f32(self.density, state);
        hash_f32(self.release_thickness, state);
        hash_f32(self.release_swe, state);
        hash_f32(self.min_slope_angle, state);
        hash_f32(self.max_slope_angle, state);
        hash_f32(self.release_min_elevation, state);
        hash_f32(self.release_max_elevation, state);
        hash_f32(self.roughness_threshold, state);
        hash_f32(self.cfl, state);
        hash_f32(self.velocity_threshold, state);
        hash_f32(self.peak_flow_thickness_threshold, state);
        hash_f32(self.no_new_cells_travel, state);
        // only when set, so the hashes of runs without an end time stay as they were
        if self.max_time_enabled() {
            hash_f32(self.max_time, state);
        }
        // only when changed, so the hashes of runs with the default seed stay as they were
        if self.particle_seed != DEFAULT_PARTICLE_SEED {
            self.particle_seed.hash(state);
        }

        // Basal friction model
        match FrictionModel::from_int(self.friction_model) {
            Some(FrictionModel::Coulomb | FrictionModel::SamosAT) => {
                hash_f32(self.friction_coefficient, state);
            }
            Some(FrictionModel::Voellmy | FrictionModel::VoellmyMinShear) => {
                hash_f32(self.friction_coefficient, state);
                hash_f32(self.drag_coefficient, state);
            }
            Some(FrictionModel::KEpsilon) => {
                hash_f32(self.friction_coefficient, state);
                hash_f32(self.drag_coefficient, state);
                hash_f32(self.k_epsilon_c_mu, state);
                hash_f32(self.k_epsilon_contact_production, state);
            }
            Some(FrictionModel::MuI) | None => {}
        }
        // mu(I) rheology, as friction model or MPMDAC constitutive law
        if self.uses_mu_i() {
            hash_f32(self.i0, state);
            hash_f32(self.mu0, state);
            hash_f32(self.mu2, state);
            hash_f32(self.grain_diameter, state);
        }

        let mut flags_mask = SimFlags::CENTER_OF_MASS_BIGGEST_BLOB;
        match sim_model {
            Some(SimModel::MpmDaC) => {
                flags_mask |= SimFlags::CURVATURE;
                self.constitutive_model.hash(state);
                hash_f32(self.n0, state);
                hash_f32(self.shear_modulus, state);
                hash_f32(self.hardening_modulus, state);
                if self.constitutive_model == ConstitutiveModel::DruckerPrager.as_int() {
                    hash_f32(self.internal_friction_angle, state);
                }
                hash_f32(self.bulk_modulus, state);
                if self.bulk_modulus > 0.0 {
                    hash_f32(self.compaction_pressure, state);
                }
            }
            Some(_) => {
                // depth-averaged hydrostatic pressure with earth pressure
                // coefficients: all other models
                flags_mask |= SimFlags::CURVATURE
                    | SimFlags::PARTICLE_INTERACTION
                    | SimFlags::EARTH_PRESSURE_COEFFICIENT;
                if sim_model == Some(SimModel::Curvilinear) {
                    flags_mask |= SimFlags::WEAK_PRESSURE;
                }
                if sim_model == Some(SimModel::GlobalCartesian) {
                    flags_mask |=
                        SimFlags::DETACHMENT | SimFlags::GRID_OCCUPIED | SimFlags::FRICTION_MAP;
                }
                if SimFlags::from_u32(self.flags).is_earth_pressure_coefficient_enabled() {
                    hash_f32(self.internal_friction_angle, state);
                    hash_f32(self.basal_friction_angle, state);
                }
            }
            None => {}
        }
        if grid_flow_model {
            hash_f32(self.momentum_stop_fraction, state);
            hash_f32(self.reference_surface_length, state);
        }
        if sim_model == Some(SimModel::GlobalCartesian)
            && SimFlags::from_u32(self.flags).is_detachment_enabled()
        {
            hash_f32(self.flight_terminal_velocity, state);
        }
        // the forest cover suppresses release with every model
        flags_mask |= SimFlags::FOREST;
        if SimFlags::from_u32(self.flags).is_forest_enabled() {
            // the release shader reads the cover with every model
            hash_f32(self.forest_release_max_cover, state);
            if sim_model == Some(SimModel::GlobalCartesian) {
                hash_f32(self.forest_drag_coefficient, state);
                hash_f32(self.forest_trunk_diameter, state);
                hash_f32(self.forest_crown_diameter, state);
                hash_f32(self.forest_tree_height, state);
                hash_f32(self.forest_modulus_of_rupture, state);
                hash_f32(self.forest_decay_coefficient, state);
            }
        }

        if sim_model == Some(SimModel::GlobalCartesian) {
            flags_mask |= SimFlags::ENTRAINMENT;
            if SimFlags::from_u32(self.flags).is_entrainment_enabled() {
                self.entrainment_model.hash(state);
                hash_f32(self.entrainment_density, state);
                hash_f32(self.entrainment_thickness, state);
                match EntrainmentModel::from_int(self.entrainment_model) {
                    Some(EntrainmentModel::ErosionEnergy) => {
                        hash_f32(self.erosion_energy, state);
                    }
                    Some(EntrainmentModel::ExcessShearStress) => {
                        hash_f32(self.critical_shear_stress, state);
                        hash_f32(self.shear_erosion_coefficient, state);
                    }
                    Some(EntrainmentModel::VelocityProportional) => {
                        hash_f32(self.entrainment_velocity_coefficient, state);
                    }
                    None => {}
                }
            }
        }

        (self.flags & flags_mask).hash(state);
    }
}

/// An unset `release_thickness` or `release_swe` is NaN, which JSON holds as
/// null.
fn deserialize_unset_as_nan<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
    Ok(Option::<f32>::deserialize(deserializer)?.unwrap_or(f32::NAN))
}

/// Settings files written before `release_swe` existed do not hold it.
fn unset_release_swe() -> f32 {
    f32::NAN
}

/// Default terminal velocity (m/s) of flying particles (see
/// [`SimSettings::flight_terminal_velocity`]).
pub const DEFAULT_FLIGHT_TERMINAL_VELOCITY: f32 = 40.0;

/// A run stops once fewer than this many cells were newly reached within the
/// no-new-cells window; the `4u` in update_sim_info.wgsl must match.
pub const NO_NEW_CELLS_MIN_CELLS: u32 = 4;

/// Default seed of the random particle positions
/// ([`SimSettings::particle_seed`]), the value the seeding shader always used
/// before the seed became a setting.
pub const DEFAULT_PARTICLE_SEED: u32 = 42;

fn default_particle_seed() -> u32 {
    DEFAULT_PARTICLE_SEED
}

fn default_flight_terminal_velocity() -> f32 {
    DEFAULT_FLIGHT_TERMINAL_VELOCITY
}

// Forest defaults: C_D, modulus of rupture and decay coefficient as in the
// MoT-Voellmy forest model (NGI / NAKSIN); the tree geometry is that of a
// mature subalpine conifer stand.
pub const DEFAULT_FOREST_DRAG_COEFFICIENT: f32 = 1.0;
pub const DEFAULT_FOREST_TRUNK_DIAMETER: f32 = 0.3;
pub const DEFAULT_FOREST_CROWN_DIAMETER: f32 = 6.0;
pub const DEFAULT_FOREST_TREE_HEIGHT: f32 = 20.0;
pub const DEFAULT_FOREST_MODULUS_OF_RUPTURE: f32 = 50.0e6;
pub const DEFAULT_FOREST_DECAY_COEFFICIENT: f32 = 0.15;
pub const DEFAULT_FOREST_RELEASE_MAX_COVER: f32 = 0.5;

fn default_forest_drag_coefficient() -> f32 {
    DEFAULT_FOREST_DRAG_COEFFICIENT
}
fn default_forest_trunk_diameter() -> f32 {
    DEFAULT_FOREST_TRUNK_DIAMETER
}
fn default_forest_crown_diameter() -> f32 {
    DEFAULT_FOREST_CROWN_DIAMETER
}
fn default_forest_tree_height() -> f32 {
    DEFAULT_FOREST_TREE_HEIGHT
}
fn default_forest_modulus_of_rupture() -> f32 {
    DEFAULT_FOREST_MODULUS_OF_RUPTURE
}
fn default_forest_decay_coefficient() -> f32 {
    DEFAULT_FOREST_DECAY_COEFFICIENT
}
fn default_forest_release_max_cover() -> f32 {
    DEFAULT_FOREST_RELEASE_MAX_COVER
}

// Entrainment defaults of AvaFrame com1DFA.
pub const DEFAULT_EROSION_ENERGY: f32 = 5000.0;
pub const DEFAULT_ENTRAINMENT_DENSITY: f32 = 100.0;
pub const DEFAULT_ENTRAINMENT_THICKNESS: f32 = 0.3;

fn default_erosion_energy() -> f32 {
    DEFAULT_EROSION_ENERGY
}
fn default_entrainment_density() -> f32 {
    DEFAULT_ENTRAINMENT_DENSITY
}
fn default_entrainment_thickness() -> f32 {
    DEFAULT_ENTRAINMENT_THICKNESS
}

// Excess shear stress law: tau_c of the order of the shear strength of new
// snow; k puts the rate of a 1 m deep, 20 m/s Voellmy flow on a 35 degree
// slope (tau_b about 700 Pa) near that of the erosion-energy default.
pub const DEFAULT_CRITICAL_SHEAR_STRESS: f32 = 300.0;
pub const DEFAULT_SHEAR_EROSION_COEFFICIENT: f32 = 0.01;
// Velocity-proportional law (RAMMS): kappa <= 1 for basal erosion, 1-5 for
// ploughing (Christen et al. 2010b).
pub const DEFAULT_ENTRAINMENT_VELOCITY_COEFFICIENT: f32 = 0.5;

fn default_critical_shear_stress() -> f32 {
    DEFAULT_CRITICAL_SHEAR_STRESS
}
fn default_shear_erosion_coefficient() -> f32 {
    DEFAULT_SHEAR_EROSION_COEFFICIENT
}
fn default_entrainment_velocity_coefficient() -> f32 {
    DEFAULT_ENTRAINMENT_VELOCITY_COEFFICIENT
}

/// Standard k-epsilon constant c_mu (Launder & Spalding 1974); c_mu^(1/2) =
/// 0.3 is the wall-function ratio of shear stress to turbulent kinetic energy.
pub const DEFAULT_K_EPSILON_C_MU: f32 = 0.09;

fn default_k_epsilon_c_mu() -> f32 {
    DEFAULT_K_EPSILON_C_MU
}

fn is_release_thickness(thickness: f32) -> bool {
    thickness.is_finite() && thickness > RELEASE_THICKNESS_THRESHOLD
}

impl Default for SimSettings {
    fn default() -> Self {
        Self::new()
    }
}

/// Integer-atomic grid (GPUs without float atomics, or `integer_atomics`):
/// node masses and momenta are fixed point numbers in u32 / i32. Their ranges
/// start at a [`MAX_FLOW_THICKNESS`] deep column over a cell (the reference
/// node) moving at [`MAX_FLOW_VELOCITY`] and then adapt to the fullest node
/// (`SimInfo::mass_scale`, `SimInfo::momentum_scale`). Must match
/// quantization.wgsl.
pub const MAX_FLOW_THICKNESS: f32 = 50.0;
/// Largest flow speed (m/s) the integer momentum range holds, see
/// [`MAX_FLOW_THICKNESS`].
pub const MAX_FLOW_VELOCITY: f32 = 100.0;
/// Integer range used for masses (u32) and momenta (i32): below 2^32 and 2^31
/// so that a rounded maximum still converts without saturating.
const QUANTIZATION_U32_RANGE: f32 = 4.0e9;
const QUANTIZATION_I32_RANGE: f32 = 2.0e9;

impl SimSettings {
    /// Node mass (kg) of the integer-atomic grid's start range, see
    /// [`MAX_FLOW_THICKNESS`]; `reference_node_mass` in quantization.wgsl.
    /// The range in use is this times `SimInfo::mass_scale`.
    pub fn max_node_mass(&self) -> f32 {
        MAX_FLOW_THICKNESS * self.density * self.cell_size * self.cell_size
    }

    /// Whether the reference surface and the gully wall friction run: the
    /// smoothing width must reach the cell size. Same test as
    /// `gully_walls_enabled` in sim_settings.wgsl.
    pub fn gully_walls_enabled(&self) -> bool {
        self.reference_surface_length >= self.cell_size
    }

    /// Integer units per kg of the integer-atomic grid mass at the start
    /// range; [`crate::SimInfo::mass_factor`] gives the one in use.
    pub fn mass_factor(&self) -> f32 {
        QUANTIZATION_U32_RANGE / self.max_node_mass()
    }

    /// Integer units per kg m/s of the integer-atomic grid momentum at the
    /// start range; [`crate::SimInfo::momentum_factor`] gives the one in use.
    pub fn momentum_factor(&self) -> f32 {
        QUANTIZATION_I32_RANGE / (self.max_node_mass() * MAX_FLOW_VELOCITY)
    }

    /// Length in steps of the no-new-cells rolling window: the fastest
    /// material moves at most cfl cells per step, so round(travel / cfl) steps
    /// cover the same front travel at any cfl; at least 10 steps. The GPU
    /// reads it from [`crate::SimInfo::no_new_cells_window`] and never
    /// computes it itself.
    pub fn no_new_cells_window(&self) -> u32 {
        ((self.no_new_cells_travel.max(0.0) / self.cfl).round() as u32).max(10)
    }

    /// Whether the run ends at `max_time`; 0 disables the criterion. Must
    /// match `max_time_enabled` in sim_settings.wgsl.
    pub fn max_time_enabled(&self) -> bool {
        self.max_time > 0.0
    }

    /// Whether the no-new-cells stop criterion is on; `no_new_cells_travel`
    /// <= 0 disables it. Must match `no_new_cells_enabled` in sim_settings.wgsl.
    pub fn no_new_cells_enabled(&self) -> bool {
        self.no_new_cells_travel > 0.0
    }

    /// Initial contents of the no-new-cells rolling window buffer: one slot
    /// per step, then the running sum of every slot but the current step's
    /// (slot 0). Every slot starts at the stop threshold of 4 new cells, so the
    /// run cannot stop before one window has passed.
    pub fn no_new_cells_initial_window(&self) -> Vec<u32> {
        let window = self.no_new_cells_window();
        let mut slots = vec![NO_NEW_CELLS_MIN_CELLS; window as usize + 1];
        slots[window as usize] = NO_NEW_CELLS_MIN_CELLS.saturating_mul(window - 1);
        slots
    }

    /// Whether the k-epsilon basal friction is in use.
    pub fn uses_k_epsilon(&self) -> bool {
        self.friction_model == FrictionModel::KEpsilon.as_int()
    }

    /// Whether the mu(I) rheology is in use, either as the basal friction
    /// model or as the constitutive law of the MPMDAC model.
    pub fn uses_mu_i(&self) -> bool {
        self.friction_model == FrictionModel::MuI.as_int()
            || (self.sim_model == SimModel::MpmDaC.as_int()
                && self.constitutive_model == ConstitutiveModel::MuI.as_int())
    }

    /// Sanity checks of the parameters the shaders cannot guard against
    /// without producing NaN or meaningless friction. The mu(I) parameters
    /// are only checked when the mu(I) rheology is in use.
    pub fn validate(&self) -> Result<(), String> {
        match (
            self.release_swe_override(),
            self.release_thickness_override(),
        ) {
            (Some(_), _) if !self.release_thickness.is_nan() => {
                return Err(
                    "`release_thickness` and `release_swe` exclude each other, set only one"
                        .to_string(),
                );
            }
            (Some(swe), _) if !(swe.is_finite() && swe > 0.0) => {
                return Err(format!("`release_swe` must be positive, got {swe}"));
            }
            // thinner cells are not seeded, so nothing would release
            (Some(swe), Some(thickness)) if !is_release_thickness(thickness) => {
                return Err(format!(
                    "`release_swe` of {swe} kg/m² at a `density` of {} kg/m³ is a thickness of \
                     {thickness} m, which must be above {RELEASE_THICKNESS_THRESHOLD} m",
                    self.density
                ));
            }
            (None, Some(thickness)) if !is_release_thickness(thickness) => {
                return Err(format!(
                    "`release_thickness` must be above {RELEASE_THICKNESS_THRESHOLD} m, got {thickness}"
                ));
            }
            _ => {}
        }
        let forest_positive = [
            ("forest_drag_coefficient", self.forest_drag_coefficient),
            ("forest_trunk_diameter", self.forest_trunk_diameter),
            ("forest_crown_diameter", self.forest_crown_diameter),
            ("forest_tree_height", self.forest_tree_height),
            ("forest_modulus_of_rupture", self.forest_modulus_of_rupture),
        ];
        if let Some((name, value)) = forest_positive
            .iter()
            .find(|(_, value)| !(value.is_finite() && *value > 0.0))
        {
            return Err(format!("`{name}` must be positive, got {value}"));
        }
        if !(self.forest_decay_coefficient.is_finite() && self.forest_decay_coefficient >= 0.0) {
            return Err(format!(
                "`forest_decay_coefficient` must not be negative, got {}",
                self.forest_decay_coefficient
            ));
        }
        let entrainment_positive = [
            ("erosion_energy", self.erosion_energy),
            ("entrainment_density", self.entrainment_density),
            ("shear_erosion_coefficient", self.shear_erosion_coefficient),
            (
                "entrainment_velocity_coefficient",
                self.entrainment_velocity_coefficient,
            ),
        ];
        if let Some((name, value)) = entrainment_positive
            .iter()
            .find(|(_, value)| !(value.is_finite() && *value > 0.0))
        {
            return Err(format!("`{name}` must be positive, got {value}"));
        }
        if EntrainmentModel::from_int(self.entrainment_model).is_none() {
            return Err(format!(
                "unknown entrainment model {}",
                self.entrainment_model
            ));
        }
        if !(self.critical_shear_stress.is_finite() && self.critical_shear_stress >= 0.0) {
            return Err(format!(
                "`critical_shear_stress` must not be negative, got {}",
                self.critical_shear_stress
            ));
        }
        if !(self.entrainment_thickness.is_finite() && self.entrainment_thickness >= 0.0) {
            return Err(format!(
                "`entrainment_thickness` must not be negative, got {}",
                self.entrainment_thickness
            ));
        }
        if self.uses_mu_i() {
            let finite = [
                ("i0", self.i0),
                ("mu0", self.mu0),
                ("mu2", self.mu2),
                ("grain_diameter", self.grain_diameter),
            ];
            if let Some((name, value)) = finite.iter().find(|(_, value)| !value.is_finite()) {
                return Err(format!("mu(I): `{name}` must be finite, got {value}"));
            }
            if self.grain_diameter <= 0.0 {
                return Err(format!(
                    "mu(I): `grain_diameter` must be positive, got {}",
                    self.grain_diameter
                ));
            }
            if self.i0 <= 0.0 {
                return Err(format!("mu(I): `i0` must be positive, got {}", self.i0));
            }
            if self.mu0 < 0.0 {
                return Err(format!(
                    "mu(I): `mu0` must not be negative, got {}",
                    self.mu0
                ));
            }
            if self.mu2 < self.mu0 {
                return Err(format!(
                    "mu(I): `mu2` ({}) must not be smaller than `mu0` ({})",
                    self.mu2, self.mu0
                ));
            }
        }
        if self.uses_k_epsilon() {
            // the drag coefficient sets the mixing length l = h sqrt(g / xi)
            if !(self.drag_coefficient.is_finite() && self.drag_coefficient > 0.0) {
                return Err(format!(
                    "k-epsilon: `drag_coefficient` must be positive, got {}",
                    self.drag_coefficient
                ));
            }
            if !(self.k_epsilon_c_mu > 0.0 && self.k_epsilon_c_mu < 1.0) {
                return Err(format!(
                    "k-epsilon: `k_epsilon_c_mu` must be in (0, 1), got {}",
                    self.k_epsilon_c_mu
                ));
            }
            if !(0.0..=1.0).contains(&self.k_epsilon_contact_production) {
                return Err(format!(
                    "k-epsilon: `k_epsilon_contact_production` must be in [0, 1], got {}",
                    self.k_epsilon_contact_production
                ));
            }
        }
        if !(self.max_time.is_finite() && self.max_time >= 0.0) {
            return Err(format!(
                "`max_time` must be 0 (no end time) or a positive time in s, got {}",
                self.max_time
            ));
        }
        Ok(())
    }

    /// The `release_swe` setting, in kg/m².
    pub fn release_swe_override(&self) -> Option<f32> {
        (!self.release_swe.is_nan()).then_some(self.release_swe)
    }

    /// The `release_thickness` setting or the thickness `release_swe` gives
    /// at `density`; `None` keeps the thickness of the release source.
    pub fn release_thickness_override(&self) -> Option<f32> {
        (!self.release_thickness.is_nan())
            .then_some(self.release_thickness)
            .or(self.release_swe_override().map(|swe| swe / self.density))
    }

    /// Thickness of release areas that hold none of their own.
    pub fn release_thickness_or_default(&self) -> f32 {
        self.release_thickness_override()
            .unwrap_or(DEFAULT_RELEASE_THICKNESS)
    }

    pub fn calculate_hash(&self) -> u64 {
        let mut s = DefaultHasher::new();
        self.hash(&mut s);
        s.finish()
    }

    pub fn new() -> Self {
        Self {
            max_steps: 6000,
            sim_model: SimModel::TerrainFollowing.as_int(),
            friction_model: FrictionModel::Voellmy.as_int(),
            released_particles_per_cell: 8,
            grid_shape_x: 1,
            grid_shape_y: 1,
            world_size_x: 1.0,
            world_size_y: 1.0,
            density: 200.0,
            release_thickness: f32::NAN,

            friction_coefficient: 0.2,
            drag_coefficient: 2000.0,
            n0: 70.0,
            i0: 0.29,
            mu0: 0.38,
            mu2: 0.65,
            grain_diameter: 0.002,
            internal_friction_angle: 40.0,
            basal_friction_angle: 25.0,

            cfl: 0.8,
            cell_size: 1.0,
            velocity_threshold: 0.1,
            roughness_threshold: 0.01,
            // earth pressure coefficient off: Voellmy-type parameters are
            // calibrated with hydrostatic lateral pressure (K = 1)
            flags: SimFlags::new(true, true, false, false, false, false).mask,

            min_slope_angle: 28.0,
            max_slope_angle: 60.0,
            release_min_elevation: 1500.0,
            release_max_elevation: 8848.0,

            peak_flow_thickness_threshold: 0.1,

            constitutive_model: ConstitutiveModel::DruckerPrager.as_int(),
            shear_modulus: 5.0e4,
            hardening_modulus: 0.0,

            bulk_modulus: 2.0e4,
            compaction_pressure: 2.0e3,

            momentum_stop_fraction: 0.0,
            no_new_cells_travel: 65.0,
            reference_surface_length: 0.0,
            release_swe: f32::NAN,
            flight_terminal_velocity: DEFAULT_FLIGHT_TERMINAL_VELOCITY,
            forest_drag_coefficient: DEFAULT_FOREST_DRAG_COEFFICIENT,
            forest_trunk_diameter: DEFAULT_FOREST_TRUNK_DIAMETER,
            forest_crown_diameter: DEFAULT_FOREST_CROWN_DIAMETER,
            forest_tree_height: DEFAULT_FOREST_TREE_HEIGHT,
            forest_modulus_of_rupture: DEFAULT_FOREST_MODULUS_OF_RUPTURE,
            forest_decay_coefficient: DEFAULT_FOREST_DECAY_COEFFICIENT,
            forest_release_max_cover: DEFAULT_FOREST_RELEASE_MAX_COVER,
            erosion_energy: DEFAULT_EROSION_ENERGY,
            entrainment_density: DEFAULT_ENTRAINMENT_DENSITY,
            entrainment_thickness: DEFAULT_ENTRAINMENT_THICKNESS,
            entrainment_model: EntrainmentModel::ErosionEnergy.as_int(),
            critical_shear_stress: DEFAULT_CRITICAL_SHEAR_STRESS,
            shear_erosion_coefficient: DEFAULT_SHEAR_EROSION_COEFFICIENT,
            entrainment_velocity_coefficient: DEFAULT_ENTRAINMENT_VELOCITY_COEFFICIENT,
            k_epsilon_c_mu: DEFAULT_K_EPSILON_C_MU,
            k_epsilon_contact_production: 0.0,
            max_time: 0.0,
            particle_seed: DEFAULT_PARTICLE_SEED,
        }
    }

    pub fn set_dem(&mut self, dem: &Dem) {
        self.cell_size = dem.cell_size;
        self.grid_shape_x = dem.width as u32;
        self.grid_shape_y = dem.height as u32;
        self.world_size_x = dem.width as f32 * dem.cell_size;
        self.world_size_y = dem.height as f32 * dem.cell_size;
    }

    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }

    pub fn from_settings(patch: &Settings, dem: &Dem) -> Self {
        let mut settings = SimSettings::new();
        settings.apply_patch(patch);
        settings.set_dem(dem);
        settings
    }

    /// Overwrites the fields set in `patch`; unset fields keep their value.
    pub fn apply_patch(&mut self, patch: &Settings) {
        let settings = self;
        if let Some(val) = patch.max_steps {
            settings.max_steps = val;
        }
        if let Some(val) = patch.sim_model {
            settings.sim_model = val.as_int();
        }
        if let Some(val) = patch.friction_model {
            settings.friction_model = val.as_int();
        }
        if let Some(val) = patch.released_particles_per_cell {
            settings.released_particles_per_cell = val;
        }
        if let Some(val) = patch.density {
            settings.density = val;
        }
        // a patch cannot unset a field, so setting one of the two clears the
        // other; a patch with both fails validation
        if patch.release_thickness.is_some() || patch.release_swe.is_some() {
            settings.release_thickness = patch.release_thickness.unwrap_or(f32::NAN);
            settings.release_swe = patch.release_swe.unwrap_or(f32::NAN);
        }
        if let Some(val) = patch.friction_coefficient {
            settings.friction_coefficient = val;
        }
        if let Some(val) = patch.drag_coefficient {
            settings.drag_coefficient = val;
        }
        if let Some(val) = patch.n0 {
            settings.n0 = val;
        }
        if let Some(val) = patch.i0 {
            settings.i0 = val;
        }
        if let Some(val) = patch.mu0 {
            settings.mu0 = val;
        }
        if let Some(val) = patch.mu2 {
            settings.mu2 = val;
        }
        if let Some(val) = patch.grain_diameter {
            settings.grain_diameter = val;
        }
        if let Some(val) = patch.internal_friction_angle {
            settings.internal_friction_angle = val;
        }
        if let Some(val) = patch.basal_friction_angle {
            settings.basal_friction_angle = val;
        }
        if let Some(val) = patch.cfl {
            settings.cfl = val;
        }
        if let Some(val) = patch.min_slope_angle {
            settings.min_slope_angle = val;
        }
        if let Some(val) = patch.max_slope_angle {
            settings.max_slope_angle = val;
        }
        if let Some(val) = patch.release_min_elevation {
            settings.release_min_elevation = val;
        }
        if let Some(val) = patch.release_max_elevation {
            settings.release_max_elevation = val;
        }
        if let Some(val) = patch.velocity_threshold {
            settings.velocity_threshold = val;
        }
        if let Some(val) = patch.roughness_threshold {
            settings.roughness_threshold = val;
        }
        if let Some(val) = patch.peak_flow_thickness_threshold {
            settings.peak_flow_thickness_threshold = val;
        }
        if let Some(val) = patch.constitutive_model {
            settings.constitutive_model = val.as_int();
        }
        if let Some(val) = patch.shear_modulus {
            settings.shear_modulus = val;
        }
        if let Some(val) = patch.hardening_modulus {
            settings.hardening_modulus = val;
        }
        if let Some(val) = patch.bulk_modulus {
            settings.bulk_modulus = val;
        }
        if let Some(val) = patch.compaction_pressure {
            settings.compaction_pressure = val;
        }
        if let Some(val) = patch.momentum_stop_fraction {
            settings.momentum_stop_fraction = val;
        }
        if let Some(val) = patch.no_new_cells_travel {
            settings.no_new_cells_travel = val;
        }
        if let Some(val) = patch.reference_surface_length {
            settings.reference_surface_length = val;
        }
        if let Some(val) = patch.flight_terminal_velocity {
            settings.flight_terminal_velocity = val;
        }
        if let Some(val) = patch.forest_drag_coefficient {
            settings.forest_drag_coefficient = val;
        }
        if let Some(val) = patch.forest_trunk_diameter {
            settings.forest_trunk_diameter = val;
        }
        if let Some(val) = patch.forest_crown_diameter {
            settings.forest_crown_diameter = val;
        }
        if let Some(val) = patch.forest_tree_height {
            settings.forest_tree_height = val;
        }
        if let Some(val) = patch.forest_modulus_of_rupture {
            settings.forest_modulus_of_rupture = val;
        }
        if let Some(val) = patch.forest_decay_coefficient {
            settings.forest_decay_coefficient = val;
        }
        if let Some(val) = patch.forest_release_max_cover {
            settings.forest_release_max_cover = val;
        }
        if let Some(val) = patch.erosion_energy {
            settings.erosion_energy = val;
        }
        if let Some(val) = patch.entrainment_density {
            settings.entrainment_density = val;
        }
        if let Some(val) = patch.entrainment_thickness {
            settings.entrainment_thickness = val;
        }
        if let Some(val) = patch.entrainment_model {
            settings.entrainment_model = val.as_int();
        }
        if let Some(val) = patch.critical_shear_stress {
            settings.critical_shear_stress = val;
        }
        if let Some(val) = patch.shear_erosion_coefficient {
            settings.shear_erosion_coefficient = val;
        }
        if let Some(val) = patch.entrainment_velocity_coefficient {
            settings.entrainment_velocity_coefficient = val;
        }
        if let Some(val) = patch.k_epsilon_c_mu {
            settings.k_epsilon_c_mu = val;
        }
        if let Some(val) = patch.k_epsilon_contact_production {
            settings.k_epsilon_contact_production = val;
        }
        if let Some(val) = patch.max_time {
            settings.max_time = val;
        }
        if let Some(val) = patch.particle_seed {
            settings.particle_seed = val;
        }
        if let Some(val) = patch.enable_curvature {
            if val {
                settings.flags |= 1 << 0;
            } else {
                settings.flags &= !(1 << 0);
            }
        }
        if let Some(val) = patch.enable_particle_interaction {
            if val {
                settings.flags |= 1 << 1;
            } else {
                settings.flags &= !(1 << 1);
            }
        }
        if let Some(val) = patch.enable_earth_pressure_coefficient {
            if val {
                settings.flags |= 1 << 2;
            } else {
                settings.flags &= !(1 << 2);
            }
        }
        if let Some(val) = patch.enable_entrainment {
            if val {
                settings.flags |= 1 << 3;
            } else {
                settings.flags &= !(1 << 3);
            }
        }
        if let Some(val) = patch.center_of_mass_biggest_blob {
            if val {
                settings.flags |= 1 << 4;
            } else {
                settings.flags &= !(1 << 4);
            }
        }
        if let Some(val) = patch.enable_weak_pressure {
            if val {
                settings.flags |= 1 << 5;
            } else {
                settings.flags &= !(1 << 5);
            }
        }
        if let Some(val) = patch.detachment {
            settings.flags = (settings.flags & !SimFlags::DETACHMENT) | val.flags();
        }
        if let Some(val) = patch.enable_grid_occupied {
            if val {
                settings.flags |= SimFlags::GRID_OCCUPIED;
            } else {
                settings.flags &= !SimFlags::GRID_OCCUPIED;
            }
        }
        if let Some(val) = patch.enable_timestep_data {
            if val {
                settings.flags |= SimFlags::TIMESTEP_DATA;
            } else {
                settings.flags &= !SimFlags::TIMESTEP_DATA;
            }
        }
    }

    pub fn to_json(&self, path: &str) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mut file = std::fs::File::create(path)?;
        file.write_all(json.as_bytes())?;
        Ok(())
    }
}

/// Rate law of the snow entrainment (`entrainment.wgsl`); q is the entrained
/// mass per bed area and time, tau_b the basal shear stress of the flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EntrainmentModel {
    /// com1DFA / SamosAT: q = tau_b |u| / e_b (`erosion_energy`).
    #[default]
    ErosionEnergy,
    /// Naaim et al. 2003: q = k max(tau_b - tau_c, 0)
    /// (`shear_erosion_coefficient`, `critical_shear_stress`).
    ExcessShearStress,
    /// RAMMS: q = kappa rho_e |u| (`entrainment_velocity_coefficient`).
    VelocityProportional,
}

impl EntrainmentModel {
    pub fn from_int(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::ErosionEnergy),
            1 => Some(Self::ExcessShearStress),
            2 => Some(Self::VelocityProportional),
            _ => None,
        }
    }

    pub fn as_int(&self) -> u32 {
        match self {
            Self::ErosionEnergy => 0,
            Self::ExcessShearStress => 1,
            Self::VelocityProportional => 2,
        }
    }
}

impl FromStr for EntrainmentModel {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_lowercase().replace('_', "-").as_str() {
            "erosion-energy" | "erosionenergy" | "samos-at" | "com1dfa" => Ok(Self::ErosionEnergy),
            "excess-shear-stress" | "excessshearstress" | "shear-stress" => {
                Ok(Self::ExcessShearStress)
            }
            "velocity-proportional" | "velocityproportional" | "ramms" => {
                Ok(Self::VelocityProportional)
            }
            _ => Err(format!("unknown entrainment model: {value}")),
        }
    }
}

impl fmt::Display for EntrainmentModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ErosionEnergy => "erosion-energy",
            Self::ExcessShearStress => "excess-shear-stress",
            Self::VelocityProportional => "velocity-proportional",
        })
    }
}

impl Serialize for EntrainmentModel {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for EntrainmentModel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Value {
            Int(u32),
            String(String),
        }

        match Value::deserialize(deserializer)? {
            Value::Int(value) => Self::from_int(value)
                .ok_or_else(|| D::Error::custom(format!("invalid entrainment model: {value}"))),
            Value::String(value) => value.parse::<Self>().map_err(D::Error::custom),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrictionModel {
    Coulomb,
    Voellmy,
    VoellmyMinShear,
    SamosAT,
    /// rate-dependent mu(I) basal friction (model 5; model 4 is a stub)
    MuI,
    /// Coulomb friction plus the basal stress of the fluctuation energy k of
    /// a one-equation k-epsilon closure in equilibrium (model 6); with
    /// `k_epsilon_contact_production` 0 it equals Voellmy.
    KEpsilon,
}

impl FrictionModel {
    pub fn from_int(value: u32) -> Option<Self> {
        match value {
            0 => Some(FrictionModel::Coulomb),
            1 => Some(FrictionModel::Voellmy),
            2 => Some(FrictionModel::VoellmyMinShear),
            3 => Some(FrictionModel::SamosAT),
            5 => Some(FrictionModel::MuI),
            6 => Some(FrictionModel::KEpsilon),
            _ => None,
        }
    }

    pub fn as_int(&self) -> u32 {
        match self {
            FrictionModel::Coulomb => 0,
            FrictionModel::Voellmy => 1,
            FrictionModel::VoellmyMinShear => 2,
            FrictionModel::SamosAT => 3,
            FrictionModel::MuI => 5,
            FrictionModel::KEpsilon => 6,
        }
    }
}

impl FromStr for FrictionModel {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_lowercase().as_str() {
            "coulomb" => Ok(Self::Coulomb),
            "voellmy" => Ok(Self::Voellmy),
            "voellmyminshear" | "voellmy-min-shear" => Ok(Self::VoellmyMinShear),
            "samosat" | "samos-at" => Ok(Self::SamosAT),
            "mu-i" | "mui" | "mu(i)" => Ok(Self::MuI),
            "k-epsilon" | "kepsilon" | "k-eps" | "keps" => Ok(Self::KEpsilon),
            _ => Err(format!("unknown friction model: {value}")),
        }
    }
}

impl fmt::Display for FrictionModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Coulomb => "coulomb",
            Self::Voellmy => "voellmy",
            Self::VoellmyMinShear => "voellmy-min-shear",
            Self::SamosAT => "samos-at",
            Self::MuI => "mu-i",
            Self::KEpsilon => "k-epsilon",
        })
    }
}

impl Serialize for FrictionModel {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for FrictionModel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Value {
            Int(u32),
            String(String),
        }

        match Value::deserialize(deserializer)? {
            Value::Int(value) => Self::from_int(value)
                .ok_or_else(|| D::Error::custom(format!("invalid friction model: {value}"))),

            Value::String(value) => value.parse::<Self>().map_err(D::Error::custom),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstitutiveModel {
    /// pressure-dependent Drucker-Prager / Mohr-Coulomb yield
    DruckerPrager,
    /// rate-dependent mu(I) inertial rheology
    MuI,
}

impl ConstitutiveModel {
    pub fn from_int(value: u32) -> Option<Self> {
        match value {
            0 => Some(ConstitutiveModel::DruckerPrager),
            1 => Some(ConstitutiveModel::MuI),
            _ => None,
        }
    }

    pub fn as_int(&self) -> u32 {
        match self {
            ConstitutiveModel::DruckerPrager => 0,
            ConstitutiveModel::MuI => 1,
        }
    }
}

impl FromStr for ConstitutiveModel {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_lowercase().as_str() {
            "drucker-prager" | "drucker_prager" | "dp" | "mohr-coulomb" => Ok(Self::DruckerPrager),
            "mu-i" | "mui" | "mu(i)" | "mu-i-rheology" => Ok(Self::MuI),
            _ => Err(format!("unknown constitutive model: {value}")),
        }
    }
}

impl fmt::Display for ConstitutiveModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::DruckerPrager => "drucker-prager",
            Self::MuI => "mu-i",
        })
    }
}

impl Serialize for ConstitutiveModel {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ConstitutiveModel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Value {
            Int(u32),
            String(String),
        }

        match Value::deserialize(deserializer)? {
            Value::Int(value) => Self::from_int(value)
                .ok_or_else(|| D::Error::custom(format!("invalid constitutive model: {value}"))),

            Value::String(value) => value.parse::<Self>().map_err(D::Error::custom),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimModel {
    /// DAMPM terrain-following: velocities in the surface plane, no z component.
    TerrainFollowing,
    /// DAMPM curvilinear: horizontal velocities `(dx/dt, dy/dt)` with the full
    /// surface metric.
    Curvilinear,
    MpmDaC,
    /// Legacy per-particle sliding-block model (former model 0).
    SlidingBlock,
    /// DAMPM global: depth-averaged material point method that carries the full
    /// 3D Cartesian velocity tangent to the bed.
    GlobalCartesian,
}

impl SimModel {
    pub fn from_int(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::TerrainFollowing),
            1 => Some(Self::Curvilinear),
            2 => Some(Self::MpmDaC),
            3 => Some(Self::SlidingBlock),
            4 => Some(Self::GlobalCartesian),
            _ => None,
        }
    }

    pub fn as_int(&self) -> u32 {
        match self {
            Self::TerrainFollowing => 0,
            Self::Curvilinear => 1,
            Self::MpmDaC => 2,
            Self::SlidingBlock => 3,
            Self::GlobalCartesian => 4,
        }
    }
}

impl FromStr for SimModel {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_lowercase().as_str() {
            // "t", "c", "3d-depth-averaged" and "3d" keep older settings and stores readable.
            "dampm-terrain-following" | "terrain-following" | "terrain" | "t" => {
                Ok(Self::TerrainFollowing)
            }
            "dampm-curvilinear" | "curvilinear" | "curvi" | "c" => Ok(Self::Curvilinear),
            "mpmdac" | "mpm-dac" | "mpm_depth_averaged_curvilinear" => Ok(Self::MpmDaC),
            "sliding-block" | "block" | "b" => Ok(Self::SlidingBlock),
            "dampm-global-cartesian" | "dampm-global" | "global" | "3d-depth-averaged" | "3d" => {
                Ok(Self::GlobalCartesian)
            }
            _ => Err(format!("unknown simulation model: {value}")),
        }
    }
}

impl fmt::Display for SimModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TerrainFollowing => "dampm-terrain-following",
            Self::Curvilinear => "dampm-curvilinear",
            Self::MpmDaC => "mpmdac",
            Self::SlidingBlock => "sliding-block",
            Self::GlobalCartesian => "dampm-global-cartesian",
        })
    }
}

impl Serialize for SimModel {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for SimModel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Value {
            Int(u32),
            String(String),
        }

        match Value::deserialize(deserializer)? {
            Value::Int(value) => Self::from_int(value)
                .ok_or_else(|| D::Error::custom(format!("invalid simulation model: {value}"))),

            Value::String(value) => value.parse::<Self>().map_err(D::Error::custom),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrownLineMethod {
    FlowRouting,
    ParticleSimulation,
    GradientStep,
}

impl FromStr for CrownLineMethod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_lowercase().replace('_', "-").as_str() {
            "flow-routing" | "flow" | "d8" => Ok(Self::FlowRouting),
            "particle-simulation" | "particle" => Ok(Self::ParticleSimulation),
            "gradient-step" | "gradient" => Ok(Self::GradientStep),
            _ => Err(format!("unknown crown line method: {value}")),
        }
    }
}

impl fmt::Display for CrownLineMethod {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::FlowRouting => "flow-routing",
            Self::ParticleSimulation => "particle-simulation",
            Self::GradientStep => "gradient-step",
        })
    }
}

impl Serialize for CrownLineMethod {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for CrownLineMethod {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)?
            .parse::<Self>()
            .map_err(D::Error::custom)
    }
}

/// How the particles are placed in a release cell.
///
/// `random` draws each particle uniformly in the cell; `uniform-random` splits
/// the cell into one equal-area stratum per particle and draws each particle
/// in its own stratum, which removes most of the sampling noise of the grid
/// thickness. The relaxed variants afterwards push overlapping particles
/// apart towards the hexagonal packing spacing (soft sphere repulsion).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParticlePlacement {
    Random,
    Relaxed,
    UniformRandom,
    #[default]
    UniformRelaxed,
}

impl ParticlePlacement {
    /// Each particle is drawn in its own equal-area stratum of the cell.
    pub fn is_uniform(self) -> bool {
        matches!(self, Self::UniformRandom | Self::UniformRelaxed)
    }

    /// The seeded particles are relaxed before the simulation starts.
    pub fn is_relaxed(self) -> bool {
        matches!(self, Self::Relaxed | Self::UniformRelaxed)
    }
}

impl FromStr for ParticlePlacement {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_lowercase().replace(['_', ' '], "-").as_str() {
            "random" => Ok(Self::Random),
            "relaxed" | "relax" => Ok(Self::Relaxed),
            "uniform-random" => Ok(Self::UniformRandom),
            "uniform-relaxed" | "uniform-relax" => Ok(Self::UniformRelaxed),
            _ => Err(format!(
                "unknown particle placement: {value} (expected random, relaxed, \
                 uniform-random or uniform-relaxed)"
            )),
        }
    }
}

impl fmt::Display for ParticlePlacement {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::Random => "random",
            Self::Relaxed => "relaxed",
            Self::UniformRandom => "uniform-random",
            Self::UniformRelaxed => "uniform-relaxed",
        })
    }
}

impl Serialize for ParticlePlacement {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ParticlePlacement {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)?
            .parse::<Self>()
            .map_err(D::Error::custom)
    }
}

/// DAMPM global model: when a particle on the bed detaches and flies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Detachment {
    /// Particles always stay on the bed.
    #[default]
    None,
    /// Detach where one free-flight step from the bed would end above the
    /// DEM: the bed falls away faster than gravity pulls the particle down.
    FreeFall,
    /// Detach where the bed-normal load g n_z + n_z H(v, v) of the DEM
    /// Hessian H turns negative, the load the grid update clamps at zero.
    Curvature,
}

impl Detachment {
    /// The [`SimFlags`] bits of this mode.
    pub fn flags(self) -> u32 {
        match self {
            Self::None => 0,
            Self::FreeFall => SimFlags::DETACHMENT_FREE_FALL,
            Self::Curvature => SimFlags::DETACHMENT_CURVATURE,
        }
    }
}

impl FromStr for Detachment {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_lowercase().replace(['_', ' '], "-").as_str() {
            "none" | "off" => Ok(Self::None),
            "free-fall" | "freefall" => Ok(Self::FreeFall),
            "curvature" => Ok(Self::Curvature),
            _ => Err(format!(
                "unknown detachment mode: {value} (expected none, free-fall or curvature)"
            )),
        }
    }
}

impl fmt::Display for Detachment {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::FreeFall => "free-fall",
            Self::Curvature => "curvature",
        })
    }
}

impl Serialize for Detachment {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Detachment {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)?
            .parse::<Self>()
            .map_err(D::Error::custom)
    }
}

/// How the release estimation orders the potential release cells below the
/// crown line: by geodesic distance alone, or by a geodesic distance whose
/// steps through unfavourable release slopes count as longer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseFillMethod {
    Geodesic,
    SlopeWeighted,
}

impl FromStr for ReleaseFillMethod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_lowercase().replace('_', "-").as_str() {
            "geodesic" | "distance" => Ok(Self::Geodesic),
            "slope-weighted" | "slope" => Ok(Self::SlopeWeighted),
            _ => Err(format!("unknown release fill method: {value}")),
        }
    }
}

impl fmt::Display for ReleaseFillMethod {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::Geodesic => "geodesic",
            Self::SlopeWeighted => "slope-weighted",
        })
    }
}

impl Serialize for ReleaseFillMethod {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ReleaseFillMethod {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)?
            .parse::<Self>()
            .map_err(D::Error::custom)
    }
}

#[derive(Serialize, Deserialize, Debug, Default, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub outlines_path: Option<String>,
    pub outlines_padding: Option<f32>,
    /// Crops the domain padded around the outline (`outlines_padding`) to the
    /// smallest rectangle that holds the outline and every cell reachable
    /// from it through 8-connected cells at most this many metres above the
    /// outline's highest cell; cells without elevation block. The cut-off
    /// cells, mostly terrain above the release, cannot be reached by the flow
    /// and only cost time. Unset (default): the whole padded domain.
    pub outlines_crop_height: Option<f32>,
    /// Angle (degrees, 0 to < 90) of an energy line for the same crop: the
    /// allowed height above (`outlines_crop_height`) falls by `tan` of this
    /// angle per metre of horizontal path from the outline, so opposite
    /// slopes and distant terrain the flow cannot reach are cut as well. The
    /// path runs through 8-connected cells and is up to 8 % longer than a
    /// straight line, so the line falls up to 8 % faster than the angle says.
    /// Either setting enables the crop; an unset one counts as 0.
    pub outlines_crop_angle: Option<f32>,
    /// Smallest distance (m) the crop keeps around the outline's bounding
    /// box, so terrain above the release that the energy line cuts still
    /// leaves the release cells clear of the domain border, where particles
    /// are stopped. Only applies with the crop; unset: 5 cells (25 m on the
    /// 5 m outline grid).
    pub outlines_crop_margin: Option<f32>,
    pub dem_path: Option<String>,
    pub release_areas_path: Option<String>,
    pub output_path: Option<String>,
    pub max_steps: Option<u32>,
    pub sim_model: Option<SimModel>,
    pub batch_compute_steps: Option<u32>,
    /// Steps between particle sorts for the tile-sorted P2G of the grid flow models (default 25);
    /// 0 disables it and every particle adds to the grid with global atomics.
    pub particle_sort_interval: Option<u32>,
    pub friction_model: Option<FrictionModel>,
    pub released_particles_per_cell: Option<u32>,
    pub density: Option<f32>,
    /// Release thickness (m), measured normal to the slope, of every release
    /// cell. If unset, rasters, arrays, stores and shapefiles with thickness
    /// attributes keep their own thickness and all other release areas get
    /// [`DEFAULT_RELEASE_THICKNESS`]. Excludes `release_swe`.
    pub release_thickness: Option<f32>,
    /// Snow water equivalent (kg/m², the same as mm of water) of every release
    /// cell, set instead of `release_thickness`. It is the mass per horizontal
    /// area, so a cell holds `release_swe * cell_size²` whatever its slope, and
    /// `release_swe / density` must be above [`RELEASE_THICKNESS_THRESHOLD`].
    pub release_swe: Option<f32>,
    pub friction_coefficient: Option<f32>,
    pub drag_coefficient: Option<f32>,
    pub n0: Option<f32>,
    pub i0: Option<f32>,
    pub mu0: Option<f32>,
    pub mu2: Option<f32>,
    pub grain_diameter: Option<f32>,
    /// k-epsilon friction: turbulence constant c_mu (defaults to 0.09). It
    /// sets the fluctuation energy level and its relaxation time
    /// h / (c_mu^(1/2) |u|), not the equilibrium friction at
    /// `k_epsilon_contact_production` 0, which is Voellmy with
    /// `drag_coefficient` = g (h / l)^2.
    pub k_epsilon_c_mu: Option<f32>,
    /// k-epsilon friction: fraction 0..1 of the Coulomb friction work that
    /// also produces fluctuation energy (defaults to 0, which makes the
    /// equilibrium friction exactly Voellmy).
    pub k_epsilon_contact_production: Option<f32>,
    pub internal_friction_angle: Option<f32>,
    pub basal_friction_angle: Option<f32>,

    pub cfl: Option<f32>,
    /// Minimum slope angle (deg) of release terrain. Together with
    /// `max_slope_angle`, `release_min_elevation`, `release_max_elevation` and
    /// `roughness_threshold` it defines the potential release areas, from
    /// which the `release_area_fraction` estimation selects its release cells.
    pub min_slope_angle: Option<f32>,
    pub max_slope_angle: Option<f32>,
    pub release_min_elevation: Option<f32>,
    pub release_max_elevation: Option<f32>,
    /// Target release area as a fraction of the outline area (0.2 - 0.3 is a
    /// common range). When set, release areas are estimated by detecting the
    /// outline's crown line and selecting this share of the outline area from
    /// the potential release areas (the terrain-threshold classification),
    /// nearest to the crown line first.
    pub release_area_fraction: Option<f32>,
    /// How the crown line is detected for `release_area_fraction`: D8 flow
    /// routing on the CPU (default), a GPU particle simulation released
    /// everywhere outside the outline, or a gradient step (outline cells whose
    /// one-cell step uphill leaves the outline).
    pub crown_line_method: Option<CrownLineMethod>,
    /// Exit distance threshold of the `gradient-step` crown line method as a
    /// fraction of the cell size, in [0, 1) (defaults to 0.75). Outline cells
    /// whose one-cell step uphill lands outside the outline and farther than
    /// this from the nearest outline cell centre become crown line; lower
    /// values also pick up spreading flanks (0.5 or less counts every exit).
    pub crown_line_exit_distance: Option<f32>,
    /// Crown candidate components whose mean elevation lies below this share
    /// of the outline's elevation range are discarded as flank gullies, for
    /// all crown line methods (defaults to 0, which keeps every component).
    pub crown_elevation_band: Option<f32>,
    /// Minimum number of entering particles for an outline cell to become a
    /// crown candidate in the `particle-simulation` method (defaults to 2).
    pub min_particles_per_crown_cell: Option<u32>,
    /// How `release_area_fraction` orders the potential release cells below
    /// the crown line: `geodesic` distance (default), or `slope-weighted`,
    /// where steps through slopes outside the typical release range count
    /// as longer, so the fill reaches further into favourable terrain.
    pub release_fill_method: Option<ReleaseFillMethod>,
    /// Blend weight w of the `slope-weighted` fill: a step costs its length
    /// times 1 + w (1 - mu), with mu the release slope membership. 0 equals
    /// the geodesic fill (defaults to 3).
    pub release_slope_weight: Option<f32>,
    /// Slope angle (deg) of maximum release slope membership of the
    /// `slope-weighted` fill (defaults to 43, Veitinger et al. 2016).
    pub release_slope_peak: Option<f32>,
    /// Half width (deg) of the release slope membership of the
    /// `slope-weighted` fill: mu is 0.5 at peak +- width (defaults to 11).
    pub release_slope_width: Option<f32>,
    /// Gaussian width (m) of the DEM smoothing before the slope of the
    /// `slope-weighted` fill is computed, so the slope approaches the
    /// starting-zone scale the release statistics were measured at
    /// (defaults to 10; 0 uses the raw DEM cells).
    pub release_slope_smoothing_length: Option<f32>,
    pub velocity_threshold: Option<f32>,
    pub roughness_threshold: Option<f32>,
    pub peak_flow_thickness_threshold: Option<f32>,

    /// Constitutive law of the MPMDAC model: pressure-dependent
    /// Drucker-Prager (default) or the rate-dependent mu(I) rheology.
    pub constitutive_model: Option<ConstitutiveModel>,
    /// Deviatoric shear modulus (Pa) of the MPMDAC model's elastic
    /// predictor; large values approach the rigid-plastic limit.
    pub shear_modulus: Option<f32>,
    /// Linear isotropic hardening modulus (Pa per unit accumulated plastic
    /// strain) of the MPMDAC model; 0 disables hardening.
    pub hardening_modulus: Option<f32>,
    /// Volumetric bulk modulus (Pa) of the MPMDAC model. Non-zero makes the
    /// flow material compressible: pressure responds elastically to
    /// volumetric strain (0 = incompressible, the default is 2e4).
    pub bulk_modulus: Option<f32>,
    /// Compaction pressure (Pa) above which the MPMDAC material densifies
    /// plastically (irreversibly); the volumetric pressure is capped there.
    pub compaction_pressure: Option<f32>,
    /// Grid flow models: stop once the total grid momentum falls below this
    /// fraction of its peak, e.g. 0.01; 0 or unset disables the criterion.
    pub momentum_stop_fraction: Option<f32>,
    /// The simulation stops when fewer than 4 cells were newly reached within
    /// the steps the fastest material needs to travel this many cells,
    /// round(travel / cfl) and at least 10 (default 65 cells, 81 steps at CFL 0.8).
    /// 0 or a negative value disables the criterion.
    pub no_new_cells_travel: Option<f32>,
    /// Simulated time (s) at which the run ends, with the last time step
    /// shortened to land on it (stop flag `MAX_TIME`); 0 or unset runs
    /// until another criterion or `max_steps` ends it.
    pub max_time: Option<f32>,
    /// Curvilinear, terrain-following and DAMPM global: Gaussian width (m)
    /// of the smoothed reference surface.
    /// Bed inclined by beta against it counts as a gully wall whose normal
    /// load grows by 1 + K tan^2(beta) from the lateral pressure of the snow
    /// beside it. Needs at least the cell size; 0, unset or a smaller value
    /// disables it (a positive value below the cell size logs a warning).
    pub reference_surface_length: Option<f32>,

    pub enable_curvature: Option<bool>,
    pub enable_particle_interaction: Option<bool>,
    pub enable_earth_pressure_coefficient: Option<bool>,
    /// Curvilinear and 3D Cartesian (dampm-global-cartesian) models:
    /// hydrostatic pressure gradient from the MPM weak form,
    /// -sum_p m_p h_p / 2 grad N_i(x_p) per node, instead of the centred
    /// difference of the nodal thickness. Thin front nodes are then pushed by
    /// the full pressure of the particles behind them, and a lone particle
    /// exerts no net force on itself (sum_i grad N_i = 0), so it cannot push
    /// itself across the grid when its column is thick against the cell size
    /// (defaults to false).
    pub enable_weak_pressure: Option<bool>,
    /// DAMPM global model: when a particle detaches from the bed
    /// ([`Detachment`], defaults to none). A detached particle flies
    /// ballistically and lands with the tangential velocity minus a Coulomb
    /// impulse.
    pub detachment: Option<Detachment>,
    /// DAMPM global model: allocate the grid occupied buffer, in which p2g
    /// marks the cells holding a depositing particle, and record the peak
    /// maps only in those cells, so the B-spline spread of the flow edge does
    /// not mark untouched neighbour cells (defaults to false: every node with
    /// mass records peaks).
    pub enable_grid_occupied: Option<bool>,
    /// Record the trajectory of a few tracked particles per step (velocity,
    /// accelerations, position, normal, ...) for `timestep_data`; a
    /// development aid (defaults to false). It allocates `3 * max_steps`
    /// records of 96 bytes (288 MB at `max_steps = 1_000_000`) and does not
    /// change the results.
    pub enable_timestep_data: Option<bool>,
    /// 3D lift-off: terminal velocity (m/s) of the air drag on flying
    /// particles; 0 disables it (defaults to
    /// [`DEFAULT_FLIGHT_TERMINAL_VELOCITY`]).
    pub flight_terminal_velocity: Option<f32>,
    /// Canopy cover raster (.asc, .tif or .png with cover in percent in the
    /// alpha channel) on the DEM grid, as a fraction 0..1 or in percent.
    /// Enables the forest model of the DAMPM global model and suppresses
    /// release in dense forest with every model.
    pub forest_cover_path: Option<String>,
    /// Use a loaded forest cover (defaults to true; false runs without forest).
    pub enable_forest: Option<bool>,
    /// Forest: drag coefficient of a stem (defaults to 1).
    pub forest_drag_coefficient: Option<f32>,
    /// Forest: stem diameter in m (defaults to 0.3).
    pub forest_trunk_diameter: Option<f32>,
    /// Forest: crown diameter in m; stem density = cover / crown area
    /// (defaults to 6).
    pub forest_crown_diameter: Option<f32>,
    /// Forest: tree height in m, caps the flow height loading a stem
    /// (defaults to 20).
    pub forest_tree_height: Option<f32>,
    /// Forest: modulus of rupture of the stems in Pa (defaults to 50e6).
    pub forest_modulus_of_rupture: Option<f32>,
    /// Forest: decay coefficient in m/s of broken stands (defaults to 0.15).
    pub forest_decay_coefficient: Option<f32>,
    /// Forest: cells with more canopy cover than this never release
    /// (defaults to 0.5).
    pub forest_release_max_cover: Option<f32>,
    /// Entrain the snow cover with the com1DFA erosion-energy law (DAMPM
    /// global model only; defaults to false).
    pub enable_entrainment: Option<bool>,
    /// Entrainment: erodible depth raster (.asc, .tif or .png with the depth
    /// in cm in the alpha channel) on the DEM grid, bed-normal depth in m;
    /// 0 is not erodible. Without it every cell holds
    /// `entrainment_thickness`.
    pub entrainment_area_path: Option<String>,
    /// Entrainment: specific erosion energy e_b in J/kg (defaults to 5000).
    pub erosion_energy: Option<f32>,
    /// Entrainment: density of the erodible snow in kg/m^3 (defaults to 100).
    pub entrainment_density: Option<f32>,
    /// Entrainment: uniform erodible depth in m used without an entrainment
    /// area raster (defaults to 0.3).
    pub entrainment_thickness: Option<f32>,
    /// Entrainment rate law: `erosion-energy` (default),
    /// `excess-shear-stress` or `velocity-proportional`, see
    /// [`EntrainmentModel`].
    pub entrainment_model: Option<EntrainmentModel>,
    /// Excess shear stress law: bed shear strength tau_c in Pa (defaults
    /// to 300).
    pub critical_shear_stress: Option<f32>,
    /// Excess shear stress law: rate constant k in s/m (defaults to 0.01).
    pub shear_erosion_coefficient: Option<f32>,
    /// Velocity-proportional law: dimensionless kappa (defaults to 0.5).
    pub entrainment_velocity_coefficient: Option<f32>,
    pub enable_center_of_mass: Option<bool>,
    /// DAMPM global model: run the grid passes only on the 16x16 tiles that
    /// hold particles (defaults to true). Results are the same; disable it to
    /// compare.
    pub enable_active_tiles: Option<bool>,
    /// Time every pass of the simulation steps on the GPU with timestamp
    /// queries (defaults to false); each pass then runs in its own compute
    /// pass, which adds some overhead. Needs the `TIMESTAMP_QUERY` feature.
    pub profile_gpu_passes: Option<bool>,
    /// Accumulate the grid with integer (fixed point) atomics even on GPUs
    /// with float atomics, as WebGPU does (defaults to false). Masses and
    /// momenta are then quantized, see [`SimSettings::mass_factor`].
    pub integer_atomics: Option<bool>,
    /// How the particles are placed in the release cells: `random`,
    /// `relaxed`, `uniform-random` or `uniform-relaxed` (defaults to
    /// `uniform-relaxed`), see [`ParticlePlacement`].
    pub particle_placement: Option<ParticlePlacement>,
    /// Seed of the random particle positions in the release cells (defaults
    /// to [`DEFAULT_PARTICLE_SEED`]). Runs with the same seed start from the
    /// same particles; another seed places them differently, which shows the
    /// run-to-run noise of the particle placement.
    pub particle_seed: Option<u32>,
    /// Center the mass of the biggest connected mass blob instead of the
    /// whole grid (defaults to false).
    pub center_of_mass_biggest_blob: Option<bool>,
}

/// Replaces the list of all settings in serde's unknown field error with the
/// one spelled most like the unknown field. `None` for other errors and where
/// no setting is similar: at most a third of the characters may differ.
fn suggest_setting(message: &str) -> Option<String> {
    let (unknown, expected) = message
        .strip_prefix("unknown field `")?
        .split_once("`, expected one of `")?;
    let (settings, position) = expected.rsplit_once('`')?;
    let normalized = unknown.to_lowercase().replace(['-', ' '], "_");
    let max_distance = normalized.chars().count().max(3) / 3;
    let (_, setting) = settings
        .split("`, `")
        .map(|setting| (strsim::damerau_levenshtein(&normalized, setting), setting))
        .filter(|(distance, _)| *distance <= max_distance)
        .min_by_key(|(distance, _)| *distance)?;
    Some(format!(
        "unknown field `{unknown}`, did you mean `{setting}`?{position}"
    ))
}

impl Settings {
    pub fn loads(json_str: &str) -> io::Result<Self> {
        let settings: Settings = serde_json::from_str(json_str).map_err(|e| {
            let message = e.to_string();
            let message = suggest_setting(&message).unwrap_or(message);
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid settings: {message}"),
            )
        })?;
        Ok(settings)
    }

    pub fn dumps(&self) -> io::Result<String> {
        let json = serde_json::to_string_pretty(self).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Could not convert the settings to JSON: {e}"),
            )
        })?;
        Ok(json)
    }

    pub fn from_json(path: &str) -> io::Result<Self> {
        let data = fs::read_to_string(path)?;
        let settings = Self::loads(&data)?;
        Ok(settings)
    }

    pub fn get_sim_settings(&self) -> SimSettings {
        SimSettings::from_settings(self, &Dem::default())
    }
}

impl fmt::Display for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match serde_json::to_string_pretty(self) {
            Ok(json) => write!(f, "{json}"),
            Err(e) => write!(f, "Failed to serialize settings: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use tempfile::NamedTempFile;

    #[test]
    fn no_new_cells_window_covers_constant_front_travel() {
        let mut settings = SimSettings::new();
        assert_eq!(settings.no_new_cells_window(), 81);
        // 65 / 0.4 = 162.5 exactly in f32: half away from zero. The GPU reads
        // this length from SimInfo, as its round() takes half to even.
        settings.cfl = 0.4;
        assert_eq!(settings.no_new_cells_window(), 163);
        settings.cfl = 0.05;
        assert_eq!(settings.no_new_cells_window(), 1300);
        settings.no_new_cells_travel = 1.0;
        settings.cfl = 0.9;
        assert_eq!(settings.no_new_cells_window(), 10);
    }

    #[test]
    fn max_time_is_validated_and_hashed_only_when_set() {
        let settings = SimSettings::new();
        assert!(!settings.max_time_enabled());
        assert!(settings.validate().is_ok());
        let mut timed = settings;
        timed.max_time = 80.0;
        assert!(timed.max_time_enabled());
        assert!(timed.validate().is_ok());
        assert_ne!(timed.calculate_hash(), settings.calculate_hash());
        for broken in [-1.0, f32::NAN, f32::INFINITY] {
            let mut broken_settings = settings;
            broken_settings.max_time = broken;
            assert!(broken_settings.validate().is_err(), "{broken}");
        }
        let patched = Settings::loads(r#"{"max_time": 12.5}"#).unwrap();
        let mut applied = SimSettings::new();
        applied.apply_patch(&patched);
        assert_eq!(applied.max_time, 12.5);
        // serialized SimSettings written before max_time existed
        let mut json: serde_json::Value = serde_json::to_value(SimSettings::new()).unwrap();
        json.as_object_mut().unwrap().remove("max_time");
        let old: SimSettings = serde_json::from_value(json).unwrap();
        assert_eq!(old.max_time, 0.0);
    }

    #[test]
    fn particle_seed_is_patched_and_hashed_only_when_changed() {
        let settings = SimSettings::new();
        assert_eq!(settings.particle_seed, DEFAULT_PARTICLE_SEED);
        let patched = Settings::loads(r#"{"particle_seed": 3}"#).unwrap();
        let mut seeded = settings;
        seeded.apply_patch(&patched);
        assert_eq!(seeded.particle_seed, 3);
        assert_ne!(seeded.calculate_hash(), settings.calculate_hash());
        // serialized SimSettings written before particle_seed existed
        let mut json: serde_json::Value = serde_json::to_value(SimSettings::new()).unwrap();
        json.as_object_mut().unwrap().remove("particle_seed");
        let old: SimSettings = serde_json::from_value(json).unwrap();
        assert_eq!(old.particle_seed, DEFAULT_PARTICLE_SEED);
        assert_eq!(old.calculate_hash(), settings.calculate_hash());
    }

    #[test]
    fn no_new_cells_disabled_by_non_positive_travel() {
        let mut settings = SimSettings::new();
        assert!(settings.no_new_cells_enabled());
        for travel in [0.0, -5.0] {
            settings.no_new_cells_travel = travel;
            assert!(!settings.no_new_cells_enabled());
            // the window keeps its minimum length, so the buffer stays valid to bind
            assert_eq!(settings.no_new_cells_window(), 10);
        }
    }

    #[test]
    fn no_new_cells_initial_window_holds_running_sum() {
        let settings = SimSettings::new();
        let window = settings.no_new_cells_window() as usize;
        let slots = settings.no_new_cells_initial_window();
        assert_eq!(slots.len(), window + 1);
        assert!(slots[..window].iter().all(|&s| s == NO_NEW_CELLS_MIN_CELLS));
        // the running sum excludes the current step's slot 0
        assert_eq!(slots[window], slots[1..window].iter().sum::<u32>());
    }

    fn create_test_dem() -> Dem {
        Dem {
            cell_size: 1.0,
            width: 10,
            height: 20,
            ..Default::default()
        }
    }

    #[test_log::test]
    fn test_simsettings_new_defaults() {
        let settings = SimSettings::new();
        assert_eq!(settings.max_steps, 6000);
        assert_eq!(settings.sim_model, SimModel::TerrainFollowing.as_int());
        assert_eq!(settings.friction_model, FrictionModel::Voellmy.as_int());
        assert_eq!(settings.released_particles_per_cell, 8);
        assert_eq!(settings.grid_shape_x, 1);
        assert_eq!(settings.grid_shape_y, 1);
        assert_eq!(settings.world_size_x, 1.0);
        assert_eq!(settings.world_size_y, 1.0);
        assert_eq!(settings.density, 200.0);
        assert_eq!(settings.release_thickness_override(), None);
        assert_eq!(settings.friction_coefficient, 0.2);
        assert_eq!(settings.drag_coefficient, 2000.0);
        assert_eq!(settings.cfl, 0.8);
        assert_eq!(settings.cell_size, 1.0);
        assert_eq!(settings.min_slope_angle, 28.0);
        assert_eq!(settings.max_slope_angle, 60.0);
        assert_eq!(settings.release_min_elevation, 1500.0);
        assert_eq!(settings.release_max_elevation, 8848.0);
        assert_eq!(settings.velocity_threshold, 0.1);
        assert_eq!(settings.roughness_threshold, 0.01);
        assert_eq!(settings.peak_flow_thickness_threshold, 0.1);
    }

    #[test_log::test]
    fn test_simsettings_set_dem() {
        let dem = create_test_dem();

        let mut settings = SimSettings::new();
        settings.set_dem(&dem);
        assert_eq!(settings.cell_size, dem.cell_size);
        assert_eq!(settings.grid_shape_x, dem.width as u32);
        assert_eq!(settings.grid_shape_y, dem.height as u32);
        assert_eq!(settings.world_size_x, dem.cell_size * dem.width as f32);
        assert_eq!(settings.world_size_y, dem.cell_size * dem.height as f32);
    }

    #[test]
    fn gully_walls_need_a_reference_surface_of_one_cell() {
        let mut settings = SimSettings {
            cell_size: 5.0,
            ..SimSettings::new()
        };
        for (length, enabled) in [(0.0, false), (4.9, false), (5.0, true), (20.0, true)] {
            settings.reference_surface_length = length;
            assert_eq!(settings.gully_walls_enabled(), enabled, "length {length}");
        }
        settings.reference_surface_length = f32::NAN;
        assert!(!settings.gully_walls_enabled());
    }

    #[test]
    fn integer_grid_factors_fill_the_integer_range() {
        let mut settings = SimSettings {
            cell_size: 5.0,
            density: 200.0,
            ..SimSettings::new()
        };
        // MAX_FLOW_THICKNESS x 200 kg/m3 x 25 m2
        let column = MAX_FLOW_THICKNESS;
        assert!((settings.max_node_mass() - column * 200.0 * 25.0).abs() < 1.0);
        for cell_size in [1.0, 5.0, 25.0] {
            settings.cell_size = cell_size;
            let max_mass = settings.max_node_mass() * settings.mass_factor();
            let max_momentum =
                settings.max_node_mass() * MAX_FLOW_VELOCITY * settings.momentum_factor();
            assert!(max_mass <= u32::MAX as f32 && max_mass > 0.9 * u32::MAX as f32);
            assert!(max_momentum <= i32::MAX as f32 && max_momentum > 0.9 * i32::MAX as f32);
            // a 1 m release, 64 particles per cell: units per particle do not
            // depend on the cell size
            let particle_mass = settings.density * cell_size * cell_size / 64.0;
            assert!(
                (particle_mass * settings.mass_factor() - 4.0e9 / (64.0 * column)).abs() < 10.0
            );
        }
    }

    #[test_log::test]
    fn test_simsettings_as_bytes_length() {
        let settings = SimSettings::new();
        let bytes = settings.as_bytes();
        assert_eq!(bytes.len(), std::mem::size_of::<SimSettings>());
    }

    #[test_log::test]
    fn test_simsettings_from_json_patch() {
        let mut patch = Settings {
            outlines_path: Some("path/to/outlines".to_string()),
            outlines_padding: Some(10.0),
            outlines_crop_height: Some(20.0),
            outlines_crop_angle: Some(15.0),
            outlines_crop_margin: Some(30.0),
            max_steps: Some(42),
            sim_model: Some(SimModel::Curvilinear),
            friction_model: Some(FrictionModel::VoellmyMinShear),
            released_particles_per_cell: Some(3),
            density: Some(123.4),
            release_thickness: Some(5.6),
            release_swe: None,
            friction_coefficient: Some(0.2),
            drag_coefficient: Some(999.0),
            n0: Some(1.0),
            i0: Some(2.0),
            mu0: Some(0.1),
            mu2: Some(0.3),
            grain_diameter: Some(0.5),
            k_epsilon_c_mu: Some(0.07),
            k_epsilon_contact_production: Some(0.25),
            internal_friction_angle: Some(30.0),
            basal_friction_angle: Some(45.0),
            batch_compute_steps: Some(100),
            particle_sort_interval: None,
            momentum_stop_fraction: None,
            max_time: None,
            no_new_cells_travel: None,
            reference_surface_length: Some(12.5),
            flight_terminal_velocity: Some(35.0),
            forest_cover_path: None,
            enable_forest: None,
            forest_drag_coefficient: Some(1.5),
            forest_trunk_diameter: None,
            forest_crown_diameter: None,
            forest_tree_height: None,
            forest_modulus_of_rupture: None,
            forest_decay_coefficient: None,
            forest_release_max_cover: None,
            cfl: Some(0.9),
            min_slope_angle: Some(10.0),
            max_slope_angle: Some(20.0),
            release_min_elevation: Some(100.0),
            release_max_elevation: Some(200.0),
            release_area_fraction: Some(0.25),
            crown_line_method: Some(CrownLineMethod::GradientStep),
            crown_line_exit_distance: Some(0.7),
            crown_elevation_band: Some(0.3),
            min_particles_per_crown_cell: Some(3),
            release_fill_method: Some(ReleaseFillMethod::SlopeWeighted),
            release_slope_weight: Some(2.0),
            release_slope_peak: Some(40.0),
            release_slope_width: Some(10.0),
            release_slope_smoothing_length: Some(5.0),
            velocity_threshold: Some(0.001),
            roughness_threshold: Some(0.002),
            peak_flow_thickness_threshold: Some(1.5),
            constitutive_model: Some(ConstitutiveModel::MuI),
            shear_modulus: Some(1234.5),
            hardening_modulus: Some(678.9),
            bulk_modulus: Some(246.8),
            compaction_pressure: Some(135.7),
            dem_path: Some(String::from("dem.png")),
            release_areas_path: Some(String::from("release_area.png")),
            output_path: Some(String::from("output")),
            enable_curvature: Some(false),
            enable_particle_interaction: Some(false),
            particle_placement: Some(ParticlePlacement::UniformRandom),
            particle_seed: Some(7),
            enable_earth_pressure_coefficient: Some(false),
            enable_entrainment: Some(false),
            entrainment_area_path: None,
            erosion_energy: None,
            entrainment_density: None,
            entrainment_thickness: None,
            entrainment_model: None,
            critical_shear_stress: None,
            shear_erosion_coefficient: None,
            entrainment_velocity_coefficient: None,
            enable_weak_pressure: Some(false),
            detachment: Some(Detachment::None),
            enable_grid_occupied: Some(false),
            enable_timestep_data: None,
            enable_center_of_mass: Some(true),
            enable_active_tiles: None,
            profile_gpu_passes: None,
            integer_atomics: Some(true),
            center_of_mass_biggest_blob: Some(false),
        };
        let dem = create_test_dem();
        let mut sim_settings = SimSettings::from_settings(&patch, &dem);
        assert_eq!(sim_settings.max_steps, 42);
        assert_eq!(sim_settings.sim_model, 1);
        assert_eq!(sim_settings.friction_model, 2);
        assert_eq!(sim_settings.released_particles_per_cell, 3);
        assert_eq!(sim_settings.density, 123.4);
        assert_eq!(sim_settings.release_thickness_override(), Some(5.6));
        assert_eq!(sim_settings.friction_coefficient, 0.2);
        assert_eq!(sim_settings.drag_coefficient, 999.0);
        assert_eq!(sim_settings.cfl, 0.9);
        assert_eq!(sim_settings.min_slope_angle, 10.0);
        assert_eq!(sim_settings.max_slope_angle, 20.0);
        assert_eq!(sim_settings.release_min_elevation, 100.0);
        assert_eq!(sim_settings.release_max_elevation, 200.0);
        assert_eq!(sim_settings.velocity_threshold, 0.001);
        assert_eq!(sim_settings.roughness_threshold, 0.002);
        assert_eq!(sim_settings.peak_flow_thickness_threshold, 1.5);
        assert_eq!(sim_settings.constitutive_model, 1);
        assert_eq!(sim_settings.shear_modulus, 1234.5);
        assert_eq!(sim_settings.hardening_modulus, 678.9);
        assert_eq!(sim_settings.bulk_modulus, 246.8);
        assert_eq!(sim_settings.compaction_pressure, 135.7);
        assert_eq!(sim_settings.grid_shape_x, dem.width as u32);
        assert_eq!(sim_settings.grid_shape_y, dem.height as u32);
        assert_eq!(sim_settings.cell_size, dem.cell_size);
        assert_eq!(sim_settings.world_size_x, dem.cell_size * dem.width as f32);
        assert_eq!(sim_settings.world_size_y, dem.cell_size * dem.height as f32);
        assert_eq!(sim_settings.n0, 1.0);
        assert_eq!(sim_settings.i0, 2.0);
        assert_eq!(sim_settings.mu0, 0.1);
        assert_eq!(sim_settings.mu2, 0.3);
        assert_eq!(sim_settings.grain_diameter, 0.5);
        assert_eq!(sim_settings.k_epsilon_c_mu, 0.07);
        assert_eq!(sim_settings.k_epsilon_contact_production, 0.25);
        assert_eq!(sim_settings.internal_friction_angle, 30.0);
        assert_eq!(sim_settings.basal_friction_angle, 45.0);
        assert_eq!(sim_settings.particle_seed, 7);
        assert_eq!(
            sim_settings.flags,
            SimFlags::new(false, false, false, false, false, false).mask
        );

        // Test enabling flags one by one
        patch.enable_curvature = Some(true);
        sim_settings = SimSettings::from_settings(&patch, &dem);
        assert_eq!(
            sim_settings.flags,
            SimFlags::new(true, false, false, false, false, false).mask
        );

        patch.enable_particle_interaction = Some(true);
        sim_settings = SimSettings::from_settings(&patch, &dem);
        assert_eq!(
            sim_settings.flags,
            SimFlags::new(true, true, false, false, false, false).mask
        );

        patch.enable_earth_pressure_coefficient = Some(true);
        sim_settings = SimSettings::from_settings(&patch, &dem);
        assert_eq!(
            sim_settings.flags,
            SimFlags::new(true, true, true, false, false, false).mask
        );

        patch.enable_entrainment = Some(true);
        sim_settings = SimSettings::from_settings(&patch, &dem);
        assert_eq!(
            sim_settings.flags,
            SimFlags::new(true, true, true, true, false, false).mask
        );

        patch.center_of_mass_biggest_blob = Some(true);
        sim_settings = SimSettings::from_settings(&patch, &dem);
        assert_eq!(
            sim_settings.flags,
            SimFlags::new(true, true, true, true, true, false).mask
        );

        patch.enable_weak_pressure = Some(true);
        sim_settings = SimSettings::from_settings(&patch, &dem);
        assert_eq!(
            sim_settings.flags,
            SimFlags::new(true, true, true, true, true, true).mask
        );
        assert!(SimFlags::from_u32(sim_settings.flags).is_weak_pressure_enabled());
        assert!(!SimFlags::from_u32(sim_settings.flags).is_grid_occupied_enabled());

        patch.enable_grid_occupied = Some(true);
        sim_settings = SimSettings::from_settings(&patch, &dem);
        assert!(SimFlags::from_u32(sim_settings.flags).is_grid_occupied_enabled());

        assert!(!SimFlags::from_u32(sim_settings.flags).is_timestep_data_enabled());
        patch.enable_timestep_data = Some(true);
        sim_settings = SimSettings::from_settings(&patch, &dem);
        assert!(SimFlags::from_u32(sim_settings.flags).is_timestep_data_enabled());
    }

    #[test_log::test]
    fn test_settings_reject_the_former_slab_thickness_factor() {
        // an alias would turn a value rasters ignored into an override
        let error = Settings::loads(r#"{"slab_thickness_factor": 1.0}"#).unwrap_err();
        assert!(error.to_string().contains("slab_thickness_factor"));
    }

    #[test_log::test]
    fn test_unknown_setting_suggests_the_similar_one() {
        for (unknown, setting) in [
            ("integer_atomicss", "integer_atomics"),
            ("max_step", "max_steps"),
            ("Friction-Coefficent", "friction_coefficient"),
            ("clf", "cfl"),
        ] {
            let error = Settings::loads(&format!("{{\"{unknown}\": 1}}")).unwrap_err();
            let expected = format!(
                "Invalid settings: unknown field `{unknown}`, did you mean `{setting}`? at line 1"
            );
            assert!(error.to_string().starts_with(&expected), "{error}");
        }
    }

    #[test_log::test]
    fn test_unknown_setting_without_a_similar_one_lists_all() {
        let error = Settings::loads(r#"{"wind_speed": 1.0}"#).unwrap_err();
        let error = error.to_string();
        assert!(error.contains("unknown field `wind_speed`, expected one of `outlines_path`"));
        assert!(error.contains("`integer_atomics`"));
    }

    #[test_log::test]
    fn test_release_thickness_must_exceed_the_release_threshold() {
        let mut settings = SimSettings::new();
        assert!(settings.validate().is_ok(), "unset is valid");
        assert_eq!(
            settings.release_thickness_or_default(),
            DEFAULT_RELEASE_THICKNESS
        );

        for invalid in [-1.0, 0.0, RELEASE_THICKNESS_THRESHOLD, f32::INFINITY] {
            settings.release_thickness = invalid;
            assert!(settings.validate().is_err(), "accepted {invalid}");
        }

        settings.release_thickness = 0.5;
        assert!(settings.validate().is_ok());
        assert_eq!(settings.release_thickness_or_default(), 0.5);
    }

    #[test_log::test]
    fn test_release_swe_excludes_release_thickness() {
        let mut settings = SimSettings::new();
        settings.release_swe = 100.0;
        assert!(settings.validate().is_ok());

        settings.release_thickness = 0.5;
        let error = settings.validate().unwrap_err();
        assert!(error.contains("exclude each other"), "{error}");
    }

    #[test_log::test]
    fn test_release_swe_must_be_positive() {
        let mut settings = SimSettings::new();
        for invalid in [-1.0, 0.0, f32::INFINITY] {
            settings.release_swe = invalid;
            let error = settings.validate().unwrap_err();
            assert!(error.contains("must be positive"), "{error}");
        }
    }

    #[test_log::test]
    fn test_release_swe_must_give_a_seedable_thickness() {
        let mut settings = SimSettings::new();
        settings.density = 200.0;
        settings.release_swe = 1.0;
        let error = settings.validate().unwrap_err();
        assert!(error.contains("`density`"), "{error}");

        settings.release_swe = 3.0;
        assert!(settings.validate().is_ok());
    }

    #[test_log::test]
    fn test_release_swe_gives_the_thickness_at_the_density() {
        let mut settings = SimSettings::new();
        assert_eq!(settings.release_swe_override(), None);

        settings.density = 250.0;
        settings.release_swe = 100.0;
        assert_eq!(settings.release_swe_override(), Some(100.0));
        assert_eq!(settings.release_thickness_override(), Some(0.4));
        assert_eq!(settings.release_thickness_or_default(), 0.4);
    }

    #[test_log::test]
    fn test_patch_switches_between_release_thickness_and_swe() {
        let mut settings = SimSettings::new();
        settings.apply_patch(&Settings {
            release_thickness: Some(1.5),
            ..Default::default()
        });
        settings.apply_patch(&Settings {
            release_swe: Some(100.0),
            ..Default::default()
        });
        assert!(settings.release_thickness.is_nan());
        assert_eq!(settings.release_swe_override(), Some(100.0));

        settings.apply_patch(&Settings {
            release_thickness: Some(1.5),
            ..Default::default()
        });
        assert_eq!(settings.release_swe_override(), None);
        assert_eq!(settings.release_thickness_override(), Some(1.5));

        settings.apply_patch(&Settings {
            density: Some(300.0),
            ..Default::default()
        });
        assert_eq!(
            settings.release_thickness_override(),
            Some(1.5),
            "unrelated patch"
        );

        settings.apply_patch(&Settings {
            release_thickness: Some(1.5),
            release_swe: Some(100.0),
            ..Default::default()
        });
        assert!(settings.validate().is_err(), "a patch with both must fail");
    }

    #[test_log::test]
    fn test_settings_json_without_release_swe_reads_as_unset() {
        let mut json = serde_json::to_value(SimSettings::new()).unwrap();
        json.as_object_mut().unwrap().remove("release_swe");
        let settings: SimSettings = serde_json::from_value(json).unwrap();
        assert_eq!(settings.release_swe_override(), None);
    }

    #[test_log::test]
    fn test_simsettings_to_json_and_read_back() {
        let settings = SimSettings::new();
        let mut file = NamedTempFile::new().unwrap();
        let path = file.path().to_str().unwrap();
        settings.to_json(path).unwrap();

        let mut contents = String::new();
        file.read_to_string(&mut contents).unwrap();
        let deserialized: SimSettings = serde_json::from_str(&contents).unwrap();
        assert_eq!(settings.max_steps, deserialized.max_steps);
        assert_eq!(settings.sim_model, deserialized.sim_model);
        assert_eq!(settings.friction_model, deserialized.friction_model);
        assert_eq!(
            settings.released_particles_per_cell,
            deserialized.released_particles_per_cell
        );
        assert_eq!(settings.grid_shape_x, deserialized.grid_shape_x);
        assert_eq!(settings.grid_shape_y, deserialized.grid_shape_y);
        assert_eq!(settings.world_size_x, deserialized.world_size_x);
        assert_eq!(settings.world_size_y, deserialized.world_size_y);
        assert_eq!(settings.density, deserialized.density);
        assert_eq!(
            settings.release_thickness_override(),
            deserialized.release_thickness_override()
        );
        assert_eq!(
            settings.release_swe_override(),
            deserialized.release_swe_override()
        );
        assert_eq!(
            settings.friction_coefficient,
            deserialized.friction_coefficient
        );
        assert_eq!(settings.drag_coefficient, deserialized.drag_coefficient);
        assert_eq!(settings.cfl, deserialized.cfl);
        assert_eq!(settings.cell_size, deserialized.cell_size);
        assert_eq!(settings.min_slope_angle, deserialized.min_slope_angle);
        assert_eq!(settings.max_slope_angle, deserialized.max_slope_angle);
        assert_eq!(
            settings.release_min_elevation,
            deserialized.release_min_elevation
        );
        assert_eq!(
            settings.release_max_elevation,
            deserialized.release_max_elevation
        );
        assert_eq!(settings.velocity_threshold, deserialized.velocity_threshold);
        assert_eq!(
            settings.roughness_threshold,
            deserialized.roughness_threshold
        );
        assert_eq!(
            settings.peak_flow_thickness_threshold,
            deserialized.peak_flow_thickness_threshold
        );
        assert_eq!(settings.flags, deserialized.flags);
    }

    #[test_log::test]
    fn test_friction_model_from_int_and_as_int() {
        for (i, variant) in [
            FrictionModel::Coulomb,
            FrictionModel::Voellmy,
            FrictionModel::VoellmyMinShear,
            FrictionModel::SamosAT,
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(FrictionModel::from_int(i as u32), Some(*variant));
            assert_eq!(variant.as_int(), i as u32);
        }
        assert_eq!(FrictionModel::from_int(5), Some(FrictionModel::MuI));
        assert_eq!(FrictionModel::MuI.as_int(), 5);
        assert_eq!(FrictionModel::from_int(6), Some(FrictionModel::KEpsilon));
        assert_eq!(FrictionModel::KEpsilon.as_int(), 6);
        assert_eq!(FrictionModel::from_int(99), None);
    }

    #[test_log::test]
    fn test_settings_display() {
        let settings = Settings {
            dem_path: Some(String::from("foo.tif")),
            ..Default::default()
        };
        let display = format!("{}", settings);
        assert!(display.contains("foo.tif"));
        assert!(display.contains("dem_path"));
    }

    #[test]
    fn sim_model_int_roundtrip() {
        let models = [
            SimModel::TerrainFollowing,
            SimModel::Curvilinear,
            SimModel::MpmDaC,
            SimModel::SlidingBlock,
            SimModel::GlobalCartesian,
        ];

        for model in models {
            let value = model.as_int();
            let converted = SimModel::from_int(value);

            assert_eq!(converted, Some(model));
        }
    }

    #[test]
    fn sim_model_from_int() {
        assert_eq!(SimModel::from_int(0), Some(SimModel::TerrainFollowing));
        assert_eq!(SimModel::from_int(1), Some(SimModel::Curvilinear));
        assert_eq!(SimModel::from_int(2), Some(SimModel::MpmDaC));

        assert_eq!(SimModel::from_int(3), Some(SimModel::SlidingBlock));

        assert_eq!(SimModel::from_int(4), Some(SimModel::GlobalCartesian));
        assert_eq!(SimModel::from_int(5), None);
        assert_eq!(SimModel::from_int(u32::MAX), None);
    }

    #[test]
    fn sim_model_string_roundtrip() {
        let models = [
            (SimModel::TerrainFollowing, "dampm-terrain-following"),
            (SimModel::Curvilinear, "dampm-curvilinear"),
            (SimModel::MpmDaC, "mpmdac"),
            (SimModel::SlidingBlock, "sliding-block"),
            (SimModel::GlobalCartesian, "dampm-global-cartesian"),
        ];

        for (model, string) in models {
            assert_eq!(model.to_string(), string);
            assert_eq!(SimModel::from_str(string), Ok(model));
        }
    }

    #[test]
    fn sim_model_string_aliases() {
        for value in ["terrain-following", "terrain", "t", "TERRAIN"] {
            assert_eq!(SimModel::from_str(value), Ok(SimModel::TerrainFollowing));
        }
        for value in ["curvilinear", "curvi", "c", "CURVI"] {
            assert_eq!(SimModel::from_str(value), Ok(SimModel::Curvilinear));
        }
        for value in ["global", "GLOBAL", "3d-depth-averaged", "3d"] {
            assert_eq!(SimModel::from_str(value), Ok(SimModel::GlobalCartesian));
        }
        for value in ["mpmdac", "MPM-DAC", "mpm_depth_averaged_curvilinear"] {
            assert_eq!(SimModel::from_str(value), Ok(SimModel::MpmDaC));
        }
        for value in ["sliding-block", "block", "b", "BLOCK"] {
            assert_eq!(SimModel::from_str(value), Ok(SimModel::SlidingBlock));
        }
    }

    #[test]
    fn sim_model_invalid_string() {
        assert!(SimModel::from_str("invalid").is_err());
        assert!(SimModel::from_str("").is_err());
    }

    #[test]
    fn friction_model_int_roundtrip() {
        let models = [
            FrictionModel::Coulomb,
            FrictionModel::Voellmy,
            FrictionModel::VoellmyMinShear,
            FrictionModel::SamosAT,
            FrictionModel::MuI,
            FrictionModel::KEpsilon,
        ];

        for model in models {
            let value = model.as_int();
            let converted = FrictionModel::from_int(value);

            assert_eq!(converted, Some(model));
        }
    }

    #[test]
    fn friction_model_from_int() {
        assert_eq!(FrictionModel::from_int(0), Some(FrictionModel::Coulomb));
        assert_eq!(FrictionModel::from_int(1), Some(FrictionModel::Voellmy));
        assert_eq!(
            FrictionModel::from_int(2),
            Some(FrictionModel::VoellmyMinShear)
        );
        assert_eq!(FrictionModel::from_int(3), Some(FrictionModel::SamosAT));
        assert_eq!(FrictionModel::from_int(5), Some(FrictionModel::MuI));
        assert_eq!(FrictionModel::from_int(6), Some(FrictionModel::KEpsilon));

        assert_eq!(FrictionModel::from_int(4), None);
        assert_eq!(FrictionModel::from_int(7), None);
        assert_eq!(FrictionModel::from_int(u32::MAX), None);
    }

    #[test]
    fn friction_model_string_roundtrip() {
        let models = [
            (FrictionModel::Coulomb, "coulomb"),
            (FrictionModel::Voellmy, "voellmy"),
            (FrictionModel::VoellmyMinShear, "voellmy-min-shear"),
            (FrictionModel::SamosAT, "samos-at"),
            (FrictionModel::MuI, "mu-i"),
            (FrictionModel::KEpsilon, "k-epsilon"),
        ];

        for (model, string) in models {
            assert_eq!(model.to_string(), string);
            assert_eq!(FrictionModel::from_str(string), Ok(model));
        }
    }

    #[test]
    fn constitutive_model_roundtrip() {
        assert_eq!(
            ConstitutiveModel::from_int(0),
            Some(ConstitutiveModel::DruckerPrager)
        );
        assert_eq!(ConstitutiveModel::from_int(1), Some(ConstitutiveModel::MuI));
        assert_eq!(ConstitutiveModel::from_int(2), None);

        assert_eq!(
            ConstitutiveModel::DruckerPrager.to_string(),
            "drucker-prager"
        );
        assert_eq!(ConstitutiveModel::MuI.to_string(), "mu-i");
        assert_eq!(
            ConstitutiveModel::from_str("drucker-prager"),
            Ok(ConstitutiveModel::DruckerPrager)
        );
        assert_eq!(
            ConstitutiveModel::from_str("dp"),
            Ok(ConstitutiveModel::DruckerPrager)
        );
        assert_eq!(
            ConstitutiveModel::from_str("mohr-coulomb"),
            Ok(ConstitutiveModel::DruckerPrager)
        );
        assert_eq!(
            ConstitutiveModel::from_str("mui"),
            Ok(ConstitutiveModel::MuI)
        );
        assert!(ConstitutiveModel::from_str("invalid").is_err());
    }

    #[test]
    fn friction_model_string_aliases() {
        assert_eq!(
            FrictionModel::from_str("voellmyminshear"),
            Ok(FrictionModel::VoellmyMinShear)
        );

        assert_eq!(
            FrictionModel::from_str("samosat"),
            Ok(FrictionModel::SamosAT)
        );

        assert_eq!(
            FrictionModel::from_str("VOELLMY"),
            Ok(FrictionModel::Voellmy)
        );

        assert_eq!(FrictionModel::from_str("mu(I)"), Ok(FrictionModel::MuI));

        for value in ["K-Epsilon", "kepsilon", "k-eps", "KEPS"] {
            assert_eq!(FrictionModel::from_str(value), Ok(FrictionModel::KEpsilon));
        }
    }

    #[test]
    fn k_epsilon_parameters_validated_only_when_selected() {
        let invalid = SimSettings {
            k_epsilon_c_mu: 0.0,
            k_epsilon_contact_production: 2.0,
            ..SimSettings::new()
        };
        // Voellmy basal friction ignores them
        assert!(invalid.validate().is_ok());

        let k_epsilon = SimSettings {
            friction_model: FrictionModel::KEpsilon.as_int(),
            ..SimSettings::new()
        };
        assert!(k_epsilon.validate().is_ok(), "defaults must be valid");
        for broken in [
            SimSettings {
                k_epsilon_c_mu: 0.0,
                ..k_epsilon
            },
            SimSettings {
                k_epsilon_c_mu: 1.0,
                ..k_epsilon
            },
            SimSettings {
                k_epsilon_c_mu: f32::NAN,
                ..k_epsilon
            },
            SimSettings {
                k_epsilon_contact_production: -0.1,
                ..k_epsilon
            },
            SimSettings {
                k_epsilon_contact_production: 1.1,
                ..k_epsilon
            },
            SimSettings {
                k_epsilon_contact_production: f32::NAN,
                ..k_epsilon
            },
            SimSettings {
                drag_coefficient: 0.0,
                ..k_epsilon
            },
            SimSettings {
                drag_coefficient: f32::INFINITY,
                ..k_epsilon
            },
        ] {
            assert!(broken.validate().is_err(), "{broken:?}");
        }
    }

    #[test]
    fn k_epsilon_settings_load_from_json() {
        let settings = Settings::loads(
            r#"{"friction_model": "k-epsilon", "k_epsilon_c_mu": 0.08,
                "k_epsilon_contact_production": 0.5}"#,
        )
        .unwrap();
        assert_eq!(settings.friction_model, Some(FrictionModel::KEpsilon));
        let mut sim_settings = SimSettings::new();
        sim_settings.apply_patch(&settings);
        assert_eq!(sim_settings.friction_model, 6);
        assert_eq!(sim_settings.k_epsilon_c_mu, 0.08);
        assert_eq!(sim_settings.k_epsilon_contact_production, 0.5);
        // serialized SimSettings written before the k-epsilon fields existed
        let mut json: serde_json::Value = serde_json::to_value(SimSettings::new()).unwrap();
        let fields = json.as_object_mut().unwrap();
        fields.remove("k_epsilon_c_mu");
        fields.remove("k_epsilon_contact_production");
        let old: SimSettings = serde_json::from_value(json).unwrap();
        assert_eq!(old.k_epsilon_c_mu, DEFAULT_K_EPSILON_C_MU);
        assert_eq!(old.k_epsilon_contact_production, 0.0);
    }

    #[test]
    fn mu_i_parameters_validated_only_when_selected() {
        let invalid = SimSettings {
            grain_diameter: 0.0,
            i0: -1.0,
            mu0: 0.5,
            mu2: 0.2,
            ..SimSettings::new()
        };
        // Voellmy basal friction with the Drucker-Prager law ignores them
        assert!(invalid.validate().is_ok());
        // the constitutive mu(I) law only runs in the MPMDAC model
        let curvilinear_mu_i = SimSettings {
            sim_model: SimModel::Curvilinear.as_int(),
            constitutive_model: ConstitutiveModel::MuI.as_int(),
            ..invalid
        };
        assert!(curvilinear_mu_i.validate().is_ok());
        let mpmdac_mu_i = SimSettings {
            sim_model: SimModel::MpmDaC.as_int(),
            ..curvilinear_mu_i
        };
        assert!(mpmdac_mu_i.validate().is_err());

        let basal_mu_i = SimSettings {
            friction_model: FrictionModel::MuI.as_int(),
            ..SimSettings::new()
        };
        assert!(basal_mu_i.validate().is_ok(), "defaults must be valid");
        for broken in [
            SimSettings {
                grain_diameter: 0.0,
                ..basal_mu_i
            },
            SimSettings {
                i0: 0.0,
                ..basal_mu_i
            },
            SimSettings {
                mu0: -0.1,
                ..basal_mu_i
            },
            SimSettings {
                mu2: basal_mu_i.mu0 - 0.1,
                ..basal_mu_i
            },
            SimSettings {
                mu2: f32::NAN,
                ..basal_mu_i
            },
        ] {
            assert!(broken.validate().is_err(), "{broken:?}");
        }
    }

    #[test]
    fn friction_model_invalid_string() {
        assert!(FrictionModel::from_str("invalid").is_err());
        assert!(FrictionModel::from_str("").is_err());
    }

    #[test]
    fn crown_line_method_string_roundtrip() {
        let methods = [
            (CrownLineMethod::FlowRouting, "flow-routing"),
            (CrownLineMethod::ParticleSimulation, "particle-simulation"),
            (CrownLineMethod::GradientStep, "gradient-step"),
        ];

        for (method, string) in methods {
            assert_eq!(method.to_string(), string);
            assert_eq!(CrownLineMethod::from_str(string), Ok(method));
        }
    }

    #[test]
    fn crown_line_method_string_aliases() {
        assert_eq!(
            CrownLineMethod::from_str("flow_routing"),
            Ok(CrownLineMethod::FlowRouting)
        );
        assert_eq!(
            CrownLineMethod::from_str("D8"),
            Ok(CrownLineMethod::FlowRouting)
        );
        assert_eq!(
            CrownLineMethod::from_str("particle"),
            Ok(CrownLineMethod::ParticleSimulation)
        );
        assert_eq!(
            CrownLineMethod::from_str("Gradient_Step"),
            Ok(CrownLineMethod::GradientStep)
        );
        assert_eq!(
            CrownLineMethod::from_str("gradient"),
            Ok(CrownLineMethod::GradientStep)
        );
    }

    #[test]
    fn crown_line_method_invalid_string() {
        assert!(CrownLineMethod::from_str("invalid").is_err());
        assert!(CrownLineMethod::from_str("").is_err());
    }

    #[test]
    fn release_fill_method_string_roundtrip() {
        let methods = [
            (ReleaseFillMethod::Geodesic, "geodesic"),
            (ReleaseFillMethod::SlopeWeighted, "slope-weighted"),
        ];

        for (method, string) in methods {
            assert_eq!(method.to_string(), string);
            assert_eq!(ReleaseFillMethod::from_str(string), Ok(method));
        }
    }

    #[test]
    fn release_fill_method_string_aliases() {
        assert_eq!(
            ReleaseFillMethod::from_str("distance"),
            Ok(ReleaseFillMethod::Geodesic)
        );
        assert_eq!(
            ReleaseFillMethod::from_str("Slope_Weighted"),
            Ok(ReleaseFillMethod::SlopeWeighted)
        );
        assert_eq!(
            ReleaseFillMethod::from_str("slope"),
            Ok(ReleaseFillMethod::SlopeWeighted)
        );
    }

    #[test]
    fn release_fill_method_invalid_string() {
        assert!(ReleaseFillMethod::from_str("invalid").is_err());
        assert!(ReleaseFillMethod::from_str("").is_err());
    }

    #[test]
    fn detachment_strings_and_flags() {
        for mode in [
            Detachment::None,
            Detachment::FreeFall,
            Detachment::Curvature,
        ] {
            assert_eq!(mode.to_string().parse::<Detachment>(), Ok(mode));
            assert_eq!(
                SimFlags::from_u32(mode.flags() | SimFlags::CURVATURE).detachment(),
                mode
            );
        }
        assert_eq!("freefall".parse::<Detachment>(), Ok(Detachment::FreeFall));
        assert!("threshold".parse::<Detachment>().is_err());
        let patch: Settings = serde_json::from_str(r#"{"detachment": "curvature"}"#).unwrap();
        assert_eq!(patch.detachment, Some(Detachment::Curvature));
    }

    #[test]
    fn particle_placement_strings_and_modes() {
        let placements = [
            (ParticlePlacement::Random, "random", false, false),
            (ParticlePlacement::Relaxed, "relaxed", false, true),
            (
                ParticlePlacement::UniformRandom,
                "uniform-random",
                true,
                false,
            ),
            (
                ParticlePlacement::UniformRelaxed,
                "uniform-relaxed",
                true,
                true,
            ),
        ];
        for (placement, string, uniform, relaxed) in placements {
            assert_eq!(placement.to_string(), string);
            assert_eq!(ParticlePlacement::from_str(string), Ok(placement));
            assert_eq!(placement.is_uniform(), uniform);
            assert_eq!(placement.is_relaxed(), relaxed);
            let json = serde_json::to_string(&placement).unwrap();
            assert_eq!(json, format!("\"{string}\""));
            assert_eq!(
                serde_json::from_str::<ParticlePlacement>(&json).unwrap(),
                placement
            );
        }
        assert_eq!(
            ParticlePlacement::from_str("relax"),
            Ok(ParticlePlacement::Relaxed)
        );
        assert_eq!(
            ParticlePlacement::from_str("Uniform Relaxed"),
            Ok(ParticlePlacement::UniformRelaxed)
        );
        assert_eq!(
            ParticlePlacement::from_str("uniform_random"),
            Ok(ParticlePlacement::UniformRandom)
        );
        assert!(ParticlePlacement::from_str("hexagonal").is_err());
        assert_eq!(
            ParticlePlacement::default(),
            ParticlePlacement::UniformRelaxed
        );
    }

    #[test]
    fn test_sim_settings_hash_deterministic() {
        let settings1 = SimSettings::new();
        let settings2 = SimSettings::new();
        assert_eq!(settings1.calculate_hash(), settings2.calculate_hash());
    }

    #[test]
    fn test_sim_settings_hash_changes_on_field_update() {
        let settings1 = SimSettings::new();
        let mut settings2 = settings1;
        settings2.max_steps = 9999;
        assert_ne!(settings1.calculate_hash(), settings2.calculate_hash());

        let mut settings3 = settings1;
        settings3.friction_coefficient = 0.55;
        assert_ne!(settings1.calculate_hash(), settings3.calculate_hash());
    }

    #[test]
    fn test_sim_settings_hash_ignores_parameters_of_other_models() {
        // terrain following with Voellmy friction
        let settings = SimSettings::new();
        let hash = settings.calculate_hash();
        let unchanged = |change: fn(&mut SimSettings)| {
            let mut changed = settings;
            change(&mut changed);
            changed.calculate_hash() == hash
        };

        // mu(I) friction, MPMDAC and earth pressure (disabled) parameters
        assert!(unchanged(|s| s.i0 = 0.5));
        assert!(unchanged(|s| s.grain_diameter = 0.01));
        assert!(unchanged(|s| s.n0 = 1.0));
        assert!(unchanged(|s| s.shear_modulus = 1.0));
        assert!(unchanged(|s| s.bulk_modulus = 1.0));
        assert!(unchanged(|s| s.constitutive_model = 1));
        assert!(unchanged(|s| s.internal_friction_angle = 30.0));
        assert!(unchanged(|s| s.flags |= SimFlags::WEAK_PRESSURE));
        assert!(unchanged(|s| s.k_epsilon_c_mu = 0.05));
        assert!(unchanged(|s| s.k_epsilon_contact_production = 0.5));

        assert!(!unchanged(|s| s.drag_coefficient = 1000.0));
        assert!(!unchanged(|s| s.reference_surface_length = 20.0));
        assert!(!unchanged(
            |s| s.flags |= SimFlags::EARTH_PRESSURE_COEFFICIENT
        ));
        assert!(!unchanged(|s| {
            s.flags |= SimFlags::EARTH_PRESSURE_COEFFICIENT;
            s.internal_friction_angle = 30.0;
        }));
    }

    #[test]
    fn test_sim_settings_hash_follows_the_selected_models() {
        let mut mu_i = SimSettings::new();
        mu_i.friction_model = FrictionModel::MuI.as_int();
        let mut changed = mu_i;
        changed.drag_coefficient = 1000.0;
        assert_eq!(mu_i.calculate_hash(), changed.calculate_hash());
        changed.mu0 = 0.3;
        assert_ne!(mu_i.calculate_hash(), changed.calculate_hash());

        let mut k_epsilon = SimSettings::new();
        k_epsilon.friction_model = FrictionModel::KEpsilon.as_int();
        let mut changed = k_epsilon;
        changed.mu0 = 0.3;
        assert_eq!(k_epsilon.calculate_hash(), changed.calculate_hash());
        for change in [
            |s: &mut SimSettings| s.drag_coefficient = 1000.0,
            |s: &mut SimSettings| s.k_epsilon_c_mu = 0.05,
            |s: &mut SimSettings| s.k_epsilon_contact_production = 0.5,
        ] {
            let mut changed = k_epsilon;
            change(&mut changed);
            assert_ne!(k_epsilon.calculate_hash(), changed.calculate_hash());
        }

        let mut mpmdac = SimSettings::new();
        mpmdac.sim_model = SimModel::MpmDaC.as_int();
        let mut changed = mpmdac;
        changed.reference_surface_length = 20.0;
        changed.momentum_stop_fraction = 0.01;
        assert_eq!(mpmdac.calculate_hash(), changed.calculate_hash());
        changed.internal_friction_angle = 30.0;
        assert_ne!(mpmdac.calculate_hash(), changed.calculate_hash());
    }
}
