//! High-level, GPU-accelerated snow avalanche simulation.
//!
//! This crate drives the wgpu compute shaders in [`compute_core`] through a
//! single [`Simulation`] type that owns the full pipeline:
//!
//! 1. **Load** settings, a DEM and optionally a region of interest from a
//!    [`Settings`] file (`Simulation::create*`), or set the DEM, release
//!    areas and outline programmatically
//!    ([`Simulation::set_dem_with_bounds`], [`Simulation::set_release_areas`],
//!    [`Simulation::set_roi`]).
//! 2. **Prepare** the run: terrain analysis, release-area determination and
//!    particle seeding ([`Simulation::prepare`]).
//! 3. **Simulate**: step the particle or MPM model
//!    ([`Simulation::run_n_steps`], [`Simulation::run`]).
//! 4. **Consume**: read results back through the cached `fetch_*` methods,
//!    evaluate them against the outline with peak flow thickness / velocity
//!    thresholds ([`Simulation::evaluate`]) and persist everything
//!    to a Zarr store
//!    ([`Simulation::save`] on native, `export_zarr_entries` in the browser).
//!
//! Each stage records its completion in a [`SimulationState`]; methods bail
//! with an error when their prerequisites have not run yet. The same code
//! compiles for native targets and `wasm32`, but file output only exists on
//! native.
//!
//! A minimal native example:
//!
//! ```ignore
//! let mut sim = Simulation::new().await?;
//! sim.create_default_with_release_areas("data/dem.png", "data/release.png")
//!     .await?;
//! sim.run().await?;                       // terrain + release + particles + physics
//! let evaluation = sim.evaluate(0.1, 0.0).await?; // metrics against the outline
//! sim.save().await?;                      // write Zarr results
//! ```

use anyhow::{Result, bail};
use compute_core::{
    ComputeOrchestrator, GpuCache, ParticleState, RunCheckpoint, SimInfo, SimInfoFlags,
    TextureRgba, TimestepData,
    buffers::{AtomicValues, BufferName, CenterOfMassResult, MemberParameters, TextureName},
    dem::{Bounds, Dem, StableHasher},
    evaluation::MassMovementEvaluation,
    settings::{
        CrownLineMethod, ParticlePlacement, ReleaseFillMethod, Settings, SimFlags, SimModel,
        SimSettings,
    },
    utils::*,
};
use data_processor::store_schema::{Outline, RunRecord, store_path_stem};
#[cfg(target_arch = "wasm32")]
use data_processor::zarr_writer::ZarrEntry;
use std::hash::{DefaultHasher, Hash, Hasher};
use web_time::{Instant, SystemTime, UNIX_EPOCH};

/// Release-area and crown-line estimation from a DEM and avalanche outline.
pub mod release_estimation;

/// Log output setup: level, filter and destination.
pub mod logging;
pub use logging::{
    LogLevel, LogOutput, MessageListener, init_logging, init_logging_with_default, set_log_level,
    set_log_output, set_message_listener,
};

#[allow(unused_imports)]
use tracing::{debug, error, info, trace, warn};

/// Lifecycle of a [`Simulation`], ordered from creation to evaluation so that
/// `state >= X` means "stage `X` and every stage before it have completed".
///
/// [`Simulation`] methods check this ordering and return an error when their
/// prerequisites have not run yet.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub enum SimulationState {
    /// Freshly constructed; no settings or DEM loaded.
    Uninitialized,
    /// Data applied, but the DEM is empty.
    DemMissing,
    /// A DEM is loaded and ready for terrain analysis.
    DemLoaded,
    /// Slope, aspect, curvature and related terrain metrics computed on the GPU.
    TerrainAnalyzed,
    /// Release areas determined and the particle count fixed.
    ReleaseAreasComputed,
    /// Particles seeded on the GPU; the simulation can be stepped.
    ParticlesInitialized,
    /// At least one compute step has run; more steps can follow.
    Running,
    /// Physics finished: `max_steps` reached or the GPU signalled `SIM_STOPPED`.
    Finished,
    /// Evaluation metrics computed against the region of interest
    /// ([`Simulation::evaluate`]).
    Evaluated,
}

/// Inputs of the release stage besides the [`SimSettings`]; a change between
/// [`Simulation::store_initial_state`] and
/// [`Simulation::restore_initial_state`] re-runs the release areas and the
/// particle initialization.
#[derive(Debug, Clone, PartialEq)]
struct ReleaseConfig {
    release_areas_path: Option<String>,
    release_hash: u64,
    roi_hash: u64,
    release_area_fraction: Option<f32>,
    crown_line_method: CrownLineMethod,
    crown_line_exit_distance: Option<f32>,
    crown_elevation_band: Option<f32>,
    min_particles_per_crown_cell: Option<u32>,
    release_fill_method: ReleaseFillMethod,
    release_slope_weight: Option<f32>,
    release_slope_peak: Option<f32>,
    release_slope_width: Option<f32>,
    release_slope_smoothing_length: Option<f32>,
    particle_placement: ParticlePlacement,
}

/// State of a run between two steps, kept on the GPU; see
/// [`Simulation::save_checkpoint`]. Clones share the GPU memory.
#[derive(Clone)]
pub struct Checkpoint {
    run: RunCheckpoint,
    settings: SimSettings,
    sim_info: SimInfo,
    state: SimulationState,
}

impl Checkpoint {
    /// Timestep the checkpoint was saved at.
    pub fn timestep(&self) -> u32 {
        self.sim_info.timestep
    }

    /// GPU memory the checkpoint takes, in bytes.
    pub fn size(&self) -> u64 {
        self.run.size()
    }
}

/// Settings the stored initial particles were prepared with.
struct InitialState {
    settings: SimSettings,
    /// The grid was accumulated with float atomics (see
    /// `ComputeOrchestrator::set_integer_atomics`).
    float_atomics: bool,
    release: ReleaseConfig,
    /// Release thickness per cell as prepared, rescaled on the GPU together
    /// with the particle masses when the release thickness changes.
    release_areas: Vec<f32>,
    /// Factor the GPU release areas currently carry relative to
    /// `release_areas`.
    release_areas_scale: f32,
}

/// Earliest preparation stage a settings change invalidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PreparationStage {
    /// Only loop parameters changed: restore the stored particles.
    None,
    /// Density or release thickness changed: restore with rescaled masses.
    ParticleMass,
    /// The release cells may change: release areas and particle seeding.
    Release,
    /// The terrain analysis changes: full preparation.
    Terrain,
}

/// Data produced by [`Simulation::load_data`] and consumed by
/// [`Simulation::apply_data`]; splitting the two lets callers load data
/// concurrently with GPU initialization.
pub struct SimulationLoadResult {
    /// Simulation parameters resolved from the settings file and DEM.
    pub settings: SimSettings,
    /// Whether to track the center of mass during the run.
    pub enable_center_of_mass: bool,
    /// Whether the DAMPM global model runs its grid passes on the active
    /// tiles only.
    pub enable_active_tiles: bool,
    /// Whether every pass is timed on the GPU.
    pub profile_gpu_passes: bool,
    /// How the particles are placed in the release cells.
    pub particle_placement: ParticlePlacement,
    /// Accumulate the grid with integer atomics even on GPUs with float
    /// atomics.
    pub integer_atomics: bool,
    /// Loaded digital elevation model.
    pub dem: Dem,
    /// Region-of-interest (area that should be considered for release areas, e.g. avalanche outline) cell mask, `width * height` long.
    pub roi: Vec<bool>,
    /// Where the outline in `roi` came from: the stem of the outline file,
    /// or the `source` of an outline read back from a result store. `None`
    /// when `roi` is no outline, e.g. the all-true mask of a DEM-only run.
    pub outline_source: Option<String>,
    /// Path of the outline file, if one was configured.
    pub outlines_path: Option<String>,
    /// Path the DEM was loaded from; empty when unknown.
    pub dem_path: String,
    /// Path of a release-area texture, if one was configured.
    pub release_areas_path: Option<String>,
    /// Fraction of the outline area to fill with release mass via crown-line
    /// estimation, if configured.
    pub release_area_fraction: Option<f32>,
    /// Method used to estimate the crown line when `release_area_fraction`
    /// is set; `None` falls back to flow routing.
    pub crown_line_method: Option<CrownLineMethod>,
    /// Exit distance threshold (fraction of the cell size) of the
    /// gradient-step crown line method; `None` keeps the default.
    pub crown_line_exit_distance: Option<f32>,
    /// Elevation-band filter share of the crown components; `None` keeps the
    /// default.
    pub crown_elevation_band: Option<f32>,
    /// Entry count threshold of the particle-simulation crown line method;
    /// `None` keeps the default.
    pub min_particles_per_crown_cell: Option<u32>,
    /// How the release cells below the crown line are ordered; `None` falls
    /// back to the geodesic fill.
    pub release_fill_method: Option<ReleaseFillMethod>,
    /// Blend weight of the slope-weighted fill; `None` keeps the default.
    pub release_slope_weight: Option<f32>,
    /// Peak (deg) of the release slope membership; `None` keeps the default.
    pub release_slope_peak: Option<f32>,
    /// Half width (deg) of the release slope membership; `None` keeps the
    /// default.
    pub release_slope_width: Option<f32>,
    /// DEM smoothing width (m) for the release slope; `None` keeps the
    /// default.
    pub release_slope_smoothing_length: Option<f32>,
    /// Number of compute steps dispatched per GPU submission. The OS might reset the GPU or interrupt the submission, if computing a batch takes too long.
    pub batch_compute_steps: Option<u32>,
    pub particle_sort_interval: Option<u32>,
    /// Destination for results written by [`Simulation::save`].
    pub output_path: Option<String>,
    /// Canopy cover raster of the forest model, if one was configured.
    pub forest_cover_path: Option<String>,
    /// Whether a loaded forest cover is used (defaults to true).
    pub enable_forest: bool,
    /// Erodible snow depth raster of the entrainment model, if one was
    /// configured.
    pub entrainment_area_path: Option<String>,
}

/// A single avalanche simulation: owns the GPU orchestrator, the loaded DEM,
/// the pipeline [`SimulationState`] and a CPU-side cache of GPU readbacks.
///
/// Typical flow: construct with [`Simulation::new`], load data with one of the
/// `create*` methods (or set a DEM directly with
/// [`Simulation::set_dem_with_bounds`]), then [`Simulation::prepare`] and
/// [`Simulation::run`]/[`Simulation::run_n_steps`]. Results are read back
/// lazily by the `fetch_*` methods and memoized in [`Simulation::gpu_cache`]
/// until the next pipeline stage invalidates them.
pub struct Simulation {
    orchestrator: ComputeOrchestrator,
    /// Physics and numerics parameters in effect for this run.
    pub settings: SimSettings,
    /// Whether the center-of-mass trajectory is tracked on the GPU.
    pub enable_center_of_mass: bool,
    /// How the particles are placed in the release cells: random or
    /// stratified (uniform), optionally relaxed to the hexagonal packing
    /// spacing with a soft sphere repulsion before the simulation starts.
    /// Measurement sims (e.g. crown line detection) keep the plain random
    /// placement for comparable counts.
    pub particle_placement: ParticlePlacement,
    /// Path the DEM was loaded from; empty when set programmatically.
    pub dem_path: String,
    /// The digital elevation model the simulation runs on.
    pub dem: Dem,
    /// Region-of-interest (avalanche outline) cell mask, one entry per cell.
    pub roi: Vec<bool>,
    roi_uploaded: bool,
    /// Origin of the outline in `roi`, stored with the results; `None` when
    /// `roi` is no outline (see [`SimulationLoadResult::outline_source`]).
    outline_source: Option<String>,
    /// Path of the outline file the simulation was created from.
    outlines_path: Option<String>,
    /// Destination of [`Simulation::save`] (Zarr store path or prefix).
    pub output_path: String,
    release_areas_path: Option<String>,
    /// Whether the file at `release_areas_path` held the release thickness;
    /// set when it is loaded.
    release_thickness_in_file: bool,
    release_area_fraction: Option<f32>,
    crown_line_method: CrownLineMethod,
    crown_line_exit_distance: Option<f32>,
    crown_elevation_band: Option<f32>,
    min_particles_per_crown_cell: Option<u32>,
    release_fill_method: ReleaseFillMethod,
    release_slope_weight: Option<f32>,
    release_slope_peak: Option<f32>,
    release_slope_width: Option<f32>,
    release_slope_smoothing_length: Option<f32>,
    release_areas_array: Option<Vec<f32>>,
    /// Crown line detected by release area estimation; empty unless
    /// `release_area_fraction` was set.
    pub crown_line: Vec<bool>,
    /// Crown candidates before component filtering (size and elevation
    /// band); empty unless `release_area_fraction` was set.
    pub crown_candidates: Vec<bool>,
    /// Potential release areas inside the outline (slope, elevation and
    /// roughness thresholds, computed on the GPU) from which the crown-line
    /// estimation selects the release cells; empty unless
    /// `release_area_fraction` was set.
    pub potential_release_areas: Vec<bool>,
    sim_info: SimInfo,
    number_particles: u32,
    state: SimulationState,
    /// CPU-side memoization of GPU readbacks, invalidated automatically as
    /// the simulation advances.
    pub gpu_cache: GpuCache,
    /// Settings of the particles kept by [`Simulation::store_initial_state`].
    initial_state: Option<InitialState>,
    /// Canopy cover raster of the forest model; loaded on terrain analysis.
    forest_cover_path: Option<String>,
    /// Canopy cover fraction (0..1) per cell, from `forest_cover_path` or
    /// [`Self::set_forest_cover`].
    forest_cover: Option<Vec<f32>>,
    /// Whether a forest cover is used ([`Settings::enable_forest`]).
    enable_forest: bool,
    /// Friction and drag coefficient per cell, interleaved (mu, xi), NaN
    /// where the settings apply; see [`Self::set_friction_map`].
    friction_map: Option<Vec<f32>>,
    /// Erodible snow depth raster of the entrainment model; loaded on
    /// terrain analysis.
    entrainment_area_path: Option<String>,
    /// Erodible snow depth (m, bed-normal) per cell, from
    /// `entrainment_area_path` or [`Self::set_entrainment_area`]; without it
    /// every cell holds `SimSettings::entrainment_thickness`.
    entrainment_area: Option<Vec<f32>>,
    #[cfg(not(target_arch = "wasm32"))]
    output: Option<std::sync::Arc<data_processor::output::Output>>,
    /// The DEM as the result stores keep it, shared by the saves of the
    /// current DEM (see [`Self::dem_for_store`]); reset with the DEM.
    #[cfg(not(target_arch = "wasm32"))]
    store_dem: Option<std::sync::Arc<Dem>>,
    /// [`Dem::calculate_hash`] of the DEM, which names the site; hashed on
    /// first use instead of on every save, reset with the DEM.
    dem_hash: std::sync::OnceLock<u64>,
    /// Writes the runs of [`Self::save_labeled_in_background`]; started on
    /// first use. Dropping the simulation waits for its queued runs.
    #[cfg(not(target_arch = "wasm32"))]
    writer: Option<data_processor::background_writer::BackgroundWriter>,
    /// Whether saves lock their site, see [`Self::set_site_locks`].
    #[cfg(not(target_arch = "wasm32"))]
    site_locks: bool,
}

/// Where [`Simulation::save`] stored a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedRun {
    /// Path of the Zarr store.
    pub store: String,
    pub site: String,
    pub scenario: String,
    /// Index of the run along the scenario's `run` dimension.
    pub run_id: u64,
}

/// Where [`Simulation::save_ensemble_labeled`] stored the members of an
/// ensemble.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedRuns {
    /// Path of the Zarr store.
    pub store: String,
    pub site: String,
    pub scenario: String,
    /// Indices of the runs along the scenario's `run` dimension, in member
    /// order.
    pub run_ids: std::ops::Range<u64>,
}

/// Where [`Simulation::save_inputs`] stored the inputs of a simulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedInputs {
    /// Path of the Zarr store.
    pub store: String,
    pub site: String,
    pub scenario: String,
}

/// Writer threads of [`Simulation::save_labeled_in_background`].
#[cfg(not(target_arch = "wasm32"))]
pub const SAVE_THREADS: usize = 4;
/// Runs per writer thread that may wait to be written before
/// [`Simulation::save_labeled_in_background`] waits too.
#[cfg(not(target_arch = "wasm32"))]
pub const SAVE_QUEUE: usize = 2;

/// A run queued by [`Simulation::save_labeled_in_background`]. Its site and
/// scenario are known at once, its run id once it is written.
#[cfg(not(target_arch = "wasm32"))]
pub struct PendingSave {
    /// Path of the Zarr store.
    pub store: String,
    pub site: String,
    pub scenario: String,
    /// Number of runs the save writes: 1, or the members of an ensemble.
    pub runs: u64,
    write: data_processor::background_writer::PendingWrite,
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingSave {
    /// Whether the run is written or its save failed, without waiting.
    pub fn is_done(&mut self) -> bool {
        self.write.is_done()
    }

    /// Waits for the write and returns where the run was stored.
    pub fn wait(&mut self) -> Result<SavedRun> {
        let run_id = self
            .write
            .wait()
            .map_err(anyhow::Error::msg)?
            .ok_or_else(|| anyhow::anyhow!("The save wrote no run"))?;
        Ok(SavedRun {
            store: self.store.clone(),
            site: self.site.clone(),
            scenario: self.scenario.clone(),
            run_id,
        })
    }

    /// Waits for the write and returns where its runs were stored: all
    /// members of an ensemble save, or the one run.
    pub fn wait_runs(&mut self) -> Result<SavedRuns> {
        let saved = self.wait()?;
        Ok(SavedRuns {
            store: saved.store,
            site: saved.site,
            scenario: saved.scenario,
            run_ids: saved.run_id..saved.run_id + self.runs,
        })
    }
}

/// Inputs queued by [`Simulation::save_inputs_in_background`].
#[cfg(not(target_arch = "wasm32"))]
pub struct PendingInputs {
    /// Path of the Zarr store.
    pub store: String,
    pub site: String,
    pub scenario: String,
    write: data_processor::background_writer::PendingWrite,
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingInputs {
    /// Whether the inputs are written or their save failed, without waiting.
    pub fn is_done(&mut self) -> bool {
        self.write.is_done()
    }

    /// Waits for the write and returns where the inputs were stored.
    pub fn wait(&mut self) -> Result<SavedInputs> {
        self.write.wait().map_err(anyhow::Error::msg)?;
        Ok(SavedInputs {
            store: self.store.clone(),
            site: self.site.clone(),
            scenario: self.scenario.clone(),
        })
    }
}

/// Where [`Simulation::save_labeled`] writes a run, with the inputs it keeps.
#[cfg(not(target_arch = "wasm32"))]
struct SaveTarget {
    output: std::sync::Arc<data_processor::output::Output>,
    site: String,
    scenario: String,
    release_area: std::sync::Arc<[f32]>,
}

/// What a [`RunRecord`] keeps of a finished run besides the results read
/// from the GPU, so the record can be made off the simulation's thread.
struct RunMeta {
    settings: SimSettings,
    label: String,
    created_at: f64,
    origin_x: f32,
    origin_y: f32,
}

impl RunMeta {
    fn record(
        self,
        sim_info: SimInfo,
        release_volume_m3: f32,
        peak_flow_velocity: Vec<f32>,
        peak_flow_thickness: Vec<f32>,
        center_of_mass: &[CenterOfMassResult],
    ) -> RunRecord {
        let (center_of_mass_x, center_of_mass_y, time) =
            trajectory_positions(center_of_mass, self.origin_x, self.origin_y);
        RunRecord {
            peak_flow_velocity,
            peak_flow_thickness,
            center_of_mass_x,
            center_of_mass_y,
            time,
            release_volume_m3,
            travel_length_2d: sim_info.travel_length_2d,
            travel_length_3d: sim_info.travel_length_3d,
            travel_vertical_drop: sim_info.travel_vertical_drop,
            travel_angle: sim_info.travel_angle,
            final_timestep: sim_info.timestep,
            simulated_time: sim_info.elapsed_time,
            number_particles: sim_info.number_particles,
            stop_flags: sim_info.flags,
            created_at: self.created_at,
            label: self.label,
            settings: self.settings,
        }
    }
}

/// Total particle mass, summed in f64: entrainment changes the total by a
/// few percent, below the rounding of an f32 sum over many particles.
fn total_mass(particles_mass: &[f32]) -> f32 {
    particles_mass.iter().map(|&m| f64::from(m)).sum::<f64>() as f32
}

/// Values of a finished run that need no grid readback, see
/// [`Simulation::run_summary`].
#[derive(Clone, Copy, Debug)]
pub struct RunSummary {
    /// Volume of the particles at the end of the run, from their mass and
    /// the snow density (as stored with a saved run).
    pub release_volume_m3: f32,
    /// Horizontal length of the center-of-mass path in metres.
    pub travel_length_2d: f32,
    /// Three-dimensional length of the center-of-mass path in metres.
    pub travel_length_3d: f32,
    /// First minus last valid center-of-mass elevation in metres.
    pub travel_vertical_drop: f32,
    /// Angle of the center-of-mass path in degrees.
    pub travel_angle: f32,
}

/// Stem of a file path, e.g. `polygon_10720` for `data/polygon_10720.shp`.
fn file_stem(path: &str) -> String {
    std::path::Path::new(path)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or(path)
        .to_string()
}

/// Terrain of the release area, see [`Simulation::release_area_terrain`].
/// A value is NaN if no release cell contributes to it.
#[derive(Clone, Copy, Debug)]
pub struct ReleaseAreaTerrain {
    /// Mean slope angle in degrees.
    pub slope_angle: f32,
    /// Largest slope angle of a release cell in degrees.
    pub max_slope_angle: f32,
    /// Circular mean of the slope aspect in degrees, see
    /// [`Simulation::fetch_slope_aspect`]. NaN if the aspects cancel out.
    pub slope_aspect: f32,
    /// Mean DEM elevation in metres.
    pub elevation: f32,
}

/// Averages the terrain over the release cells and takes their largest slope
/// angle. The outermost cells are left out, because not every terrain kernel writes them, and flat cells (aspect
/// -1) have no aspect to contribute.
fn mean_release_terrain(
    release_areas: &[f32],
    slope_angle: &[f32],
    slope_aspect: &[f32],
    elevation: &[f32],
    width: usize,
    height: usize,
) -> ReleaseAreaTerrain {
    let (mut slope_sum, mut slope_count) = (0.0f64, 0u32);
    let mut max_slope = f32::NEG_INFINITY;
    let (mut elevation_sum, mut elevation_count) = (0.0f64, 0u32);
    let (mut east, mut north, mut aspect_count) = (0.0f64, 0.0f64, 0u32);
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let idx = y * width + x;
            let in_release = release_areas[idx] > compute_core::RELEASE_THICKNESS_THRESHOLD;
            if !in_release {
                continue;
            }
            if slope_angle[idx].is_finite() {
                slope_sum += slope_angle[idx] as f64;
                slope_count += 1;
                max_slope = max_slope.max(slope_angle[idx]);
            }
            if elevation[idx].is_finite() {
                elevation_sum += elevation[idx] as f64;
                elevation_count += 1;
            }
            if slope_aspect[idx].is_finite() && slope_aspect[idx] >= 0.0 {
                let aspect = (slope_aspect[idx] as f64).to_radians();
                east += aspect.sin();
                north += aspect.cos();
                aspect_count += 1;
            }
        }
    }
    let mean = |sum: f64, count: u32| {
        if count == 0 {
            f32::NAN
        } else {
            (sum / count as f64) as f32
        }
    };
    let slope_aspect = if east.hypot(north) <= 1e-6 * aspect_count as f64 {
        f32::NAN
    } else {
        east.atan2(north).to_degrees().rem_euclid(360.0) as f32
    };
    ReleaseAreaTerrain {
        slope_angle: mean(slope_sum, slope_count),
        max_slope_angle: if slope_count == 0 {
            f32::NAN
        } else {
            max_slope
        },
        slope_aspect,
        elevation: mean(elevation_sum, elevation_count),
    }
}

impl Simulation {
    /// Creates an empty simulation on the default GPU adapter.
    pub async fn new() -> Result<Self> {
        Self::new_with_gpu(None).await
    }
    /// Creates an empty simulation, optionally pinning it to a GPU adapter by
    /// name (see `compute_core::list_devices`); `None` uses the default
    /// adapter.
    pub async fn new_with_gpu(gpu: Option<String>) -> Result<Self> {
        timer_new();
        let orchestrator = ComputeOrchestrator::new_with_gpu(gpu).await?;
        Ok(Self {
            orchestrator,
            settings: SimSettings::default(),
            enable_center_of_mass: true,
            particle_placement: ParticlePlacement::default(),
            output_path: "avalanchers".to_string(),
            dem_path: String::new(),
            dem: Dem::default(),
            roi: Vec::new(),
            outline_source: None,
            outlines_path: None,
            roi_uploaded: false,
            number_particles: 0,
            state: SimulationState::Uninitialized,
            gpu_cache: GpuCache::default(),
            sim_info: SimInfo::default(),
            release_areas_path: None,
            release_thickness_in_file: false,
            release_area_fraction: None,
            crown_line_method: CrownLineMethod::FlowRouting,
            crown_line_exit_distance: None,
            crown_elevation_band: None,
            min_particles_per_crown_cell: None,
            release_fill_method: ReleaseFillMethod::Geodesic,
            release_slope_weight: None,
            release_slope_peak: None,
            release_slope_width: None,
            release_slope_smoothing_length: None,
            release_areas_array: None,
            crown_line: Vec::new(),
            crown_candidates: Vec::new(),
            potential_release_areas: Vec::new(),
            initial_state: None,
            forest_cover_path: None,
            forest_cover: None,
            enable_forest: true,
            friction_map: None,
            entrainment_area_path: None,
            entrainment_area: None,
            #[cfg(not(target_arch = "wasm32"))]
            output: None,
            #[cfg(not(target_arch = "wasm32"))]
            store_dem: None,
            dem_hash: std::sync::OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            writer: None,
            #[cfg(not(target_arch = "wasm32"))]
            site_locks: true,
        })
    }

    /// Creates an empty simulation and loads the data described by `settings`
    /// in parallel; equivalent to [`Self::new`] + [`Self::apply_data`].
    pub async fn new_with_settings(settings: Settings) -> Result<Self> {
        let (simulation, simulation_data) =
            futures::join!(Simulation::new(), Simulation::load_data(&settings),);

        let mut simulation = simulation?;
        let simulation_data = simulation_data?;

        simulation.apply_data(simulation_data)?;
        Ok(simulation)
    }

    /// Current position in the [`SimulationState`] lifecycle.
    pub fn get_state(&self) -> SimulationState {
        self.state
    }

    /// Resets simulation progress while preserving the loaded DEM and settings.
    pub fn reset(&mut self) {
        self.gpu_cache.reset_all();
        self.sim_info = SimInfo::default();
        self.crown_line = Vec::new();
        self.crown_candidates = Vec::new();
        self.potential_release_areas = Vec::new();
        self.initial_state = None;
        self.state = if self.dem.data1d.is_empty() {
            SimulationState::DemMissing
        } else {
            SimulationState::DemLoaded
        };
    }

    /// GPU device, queue and buffers backing the simulation. A renderer can bind these
    /// directly to visualise the simulation without copying data back to the CPU.
    pub fn orchestrator(&self) -> &ComputeOrchestrator {
        &self.orchestrator
    }

    /// Number of particles seeded from the release areas; fixed by
    /// [`Self::prepare`] (release cells × particles per cell).
    pub fn number_particles(&self) -> u32 {
        self.number_particles
    }

    /// Stable hash of the release-area array; part of [`Self::scenario_name`]
    /// so different release masks end up in different scenarios.
    pub fn release_hash(&self) -> u64 {
        hash_release_areas(self.release_areas_array.as_deref().unwrap_or_default())
    }

    /// Number of GPU→CPU readbacks issued so far; exposed so tests can verify
    /// that [`Self::gpu_cache`] actually avoids re-reads.
    pub fn get_gpu_cache_read_count(&self) -> usize {
        self.gpu_cache.read_count
    }

    /// Elevation below which particles are considered to have left the DEM
    /// (minimum DEM elevation minus a small margin).
    pub fn elevation_threshold(&self) -> f32 {
        self.sim_info.elevation_threshold
    }

    /// Resolves a [`Settings`] descriptor into [`SimulationLoadResult`]
    /// (settings, DEM, region of interest) without needing a simulation
    /// instance; pair the result with [`Self::apply_data`].
    pub async fn load_data(settings: &Settings) -> Result<SimulationLoadResult> {
        timer_checkpoint("Start create");
        #[cfg(not(target_arch = "wasm32"))]
        let (dem_path, release_areas_path) = data_processor::store_reader::resolve_paths(settings)?;
        #[cfg(target_arch = "wasm32")]
        let (dem_path, release_areas_path) = (
            settings.dem_path.clone(),
            settings.release_areas_path.clone(),
        );

        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let (settings_result, dem_result, mut outline) =
            data_processor::create_sim_settings_and_dem(settings).await?;
        settings_result.validate().map_err(anyhow::Error::msg)?;

        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut outline_source = settings.outlines_path.as_deref().map(file_stem);
        // A scenario read back from a result store brings its outline along,
        // so it is evaluated against the same outline again.
        #[cfg(not(target_arch = "wasm32"))]
        if outline_source.is_none()
            && let Some(path) = release_areas_path.as_deref()
            && data_processor::store_schema::split_store_path(path).is_some()
            && let Some((cells, source)) = data_processor::store_reader::read_outline(path)?
            && cells.len() == outline.len()
        {
            info!("Using the outline stored with {path}");
            outline = cells;
            outline_source = Some(source);
        }

        timer_checkpoint("Load settings");

        Ok(SimulationLoadResult {
            settings: settings_result,
            enable_center_of_mass: settings.enable_center_of_mass.unwrap_or(true),
            enable_active_tiles: settings.enable_active_tiles.unwrap_or(true),
            profile_gpu_passes: settings.profile_gpu_passes.unwrap_or(false),
            particle_placement: settings.particle_placement.unwrap_or_default(),
            integer_atomics: settings.integer_atomics.unwrap_or(false),
            dem: dem_result,
            roi: outline,
            outline_source,
            outlines_path: settings.outlines_path.clone(),
            batch_compute_steps: settings.batch_compute_steps,
            particle_sort_interval: settings.particle_sort_interval,
            dem_path: dem_path.unwrap_or_default(),
            release_areas_path,
            release_area_fraction: settings.release_area_fraction,
            crown_line_method: settings.crown_line_method,
            crown_line_exit_distance: settings.crown_line_exit_distance,
            crown_elevation_band: settings.crown_elevation_band,
            min_particles_per_crown_cell: settings.min_particles_per_crown_cell,
            release_fill_method: settings.release_fill_method,
            release_slope_weight: settings.release_slope_weight,
            release_slope_peak: settings.release_slope_peak,
            release_slope_width: settings.release_slope_width,
            release_slope_smoothing_length: settings.release_slope_smoothing_length,
            output_path: settings.output_path.clone(),
            forest_cover_path: settings.forest_cover_path.clone(),
            enable_forest: settings.enable_forest.unwrap_or(true),
            entrainment_area_path: settings.entrainment_area_path.clone(),
        })
    }

    /// Installs previously loaded data and resets all GPU state; the
    /// simulation ends in [`SimulationState::DemLoaded`], or
    /// [`SimulationState::DemMissing`] when the DEM is empty. Fails only when
    /// the shader pipelines of a changed atomic variant cannot be built.
    pub fn apply_data(&mut self, data: SimulationLoadResult) -> Result<()> {
        self.orchestrator
            .set_integer_atomics(data.integer_atomics)?;
        self.settings = data.settings;
        self.enable_center_of_mass = data.enable_center_of_mass;
        self.particle_placement = data.particle_placement;
        self.orchestrator
            .set_enable_center_of_mass(self.enable_center_of_mass);
        self.orchestrator.enable_active_tiles = data.enable_active_tiles;
        self.orchestrator
            .set_profile_passes(data.profile_gpu_passes)?;
        if let Some(batch_steps) = data.batch_compute_steps {
            self.orchestrator.batch_compute_steps = batch_steps;
        }
        if let Some(interval) = data.particle_sort_interval {
            self.orchestrator.particle_sort_interval = interval;
        }

        self.dem = data.dem;
        self.forget_store_dem();
        self.dem_path = data.dem_path;
        self.roi = data.roi;
        self.roi_uploaded = false;
        self.outline_source = data.outline_source;
        self.outlines_path = data.outlines_path;
        self.output_path = data
            .output_path
            .unwrap_or_else(|| "avalanchers.zarr".to_string());
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.output = None;
        }
        self.release_areas_path = data.release_areas_path;
        self.release_areas_array = None;
        self.number_particles = 0;
        self.release_area_fraction = data.release_area_fraction;
        self.crown_line_method = data
            .crown_line_method
            .unwrap_or(CrownLineMethod::FlowRouting);
        self.crown_line_exit_distance = data.crown_line_exit_distance;
        self.crown_elevation_band = data.crown_elevation_band;
        self.min_particles_per_crown_cell = data.min_particles_per_crown_cell;
        self.release_fill_method = data
            .release_fill_method
            .unwrap_or(ReleaseFillMethod::Geodesic);
        self.release_slope_weight = data.release_slope_weight;
        self.release_slope_peak = data.release_slope_peak;
        self.release_slope_width = data.release_slope_width;
        self.release_slope_smoothing_length = data.release_slope_smoothing_length;
        self.crown_line = Vec::new();
        self.crown_candidates = Vec::new();
        self.potential_release_areas = Vec::new();
        self.initial_state = None;
        self.forest_cover_path = data.forest_cover_path;
        self.forest_cover = None;
        self.enable_forest = data.enable_forest;
        self.sync_forest_flag();
        self.friction_map = None;
        self.sync_friction_map_flag();
        self.entrainment_area_path = data.entrainment_area_path;
        self.entrainment_area = None;

        self.gpu_cache.reset_all();

        if self.dem.data1d.is_empty() {
            self.state = SimulationState::DemMissing;
        } else {
            self.state = SimulationState::DemLoaded;

            info!("Loaded the {}", self.dem_description());
            debug!("Settings: {:?}", self.settings);
        }

        timer_checkpoint("Simulation updated/created");
        Ok(())
    }

    /// Loads and applies the data described by `settings`, replacing anything
    /// currently loaded ([`Self::load_data`] + [`Self::apply_data`]).
    pub async fn create(&mut self, settings: Settings) -> Result<()> {
        let data = Self::load_data(&settings).await?;
        self.apply_data(data)
    }

    /// Creates the simulation from a DEM path with default settings.
    pub async fn create_default(&mut self, dem_path: &str) -> Result<()> {
        let settings = Settings {
            dem_path: Some(dem_path.to_string()),
            ..Settings::default()
        };
        self.create(settings).await?;
        Ok(())
    }

    /// Creates the simulation from a DEM and a release-area texture, with
    /// default settings otherwise.
    pub async fn create_default_with_release_areas(
        &mut self,
        dem_path: &str,
        release_areas_path: &str,
    ) -> Result<()> {
        let settings = Settings {
            dem_path: Some(dem_path.to_string()),
            release_areas_path: Some(release_areas_path.to_string()),
            ..Settings::default()
        };
        self.create(settings).await?;
        Ok(())
    }

    /// Creates the simulation from a `.png` DEM, deriving the release texture
    /// path from it by the example naming convention
    /// (`avaFoo.png` → `avaFooreleaseTexture.png`).
    pub async fn create_example(&mut self, dem_path: &str) -> Result<()> {
        let release_areas_path = dem_path.to_string().replace(".png", "releaseTexture.png");
        let settings = Settings {
            dem_path: Some(dem_path.to_string()),
            release_areas_path: Some(release_areas_path.to_string()),
            ..Settings::default()
        };
        self.create(settings).await?;
        Ok(())
    }

    /// Sets the DEM from raw cell data with bounds starting at the origin and
    /// unit map factor; identical to [`Self::set_dem`].
    pub fn set_dem_default(
        &mut self,
        dem_data: &[f32],
        width: usize,
        height: usize,
        cell_size: f32,
    ) -> Result<()> {
        self.set_dem_with_bounds(
            dem_data,
            width,
            height,
            cell_size,
            0.0,
            width as f32 * cell_size,
            0.0,
            height as f32 * cell_size,
            1.0,
        )
    }

    /// Sets the DEM from `width * height` row-major elevations with square
    /// `cell_size` cells and bounds starting at the coordinate origin.
    pub fn set_dem(
        &mut self,
        dem_data: &[f32],
        width: usize,
        height: usize,
        cell_size: f32,
    ) -> Result<()> {
        self.set_dem_with_bounds(
            dem_data,
            width,
            height,
            cell_size,
            0.0,
            width as f32 * cell_size,
            0.0,
            height as f32 * cell_size,
            1.0,
        )
    }

    pub fn set_dem_with_origin(
        &mut self,
        dem_data: &[f32],
        width: usize,
        height: usize,
        cell_size: f32,
        origin_x: f32,
        origin_y: f32,
    ) -> Result<()> {
        self.set_dem_with_bounds(
            dem_data,
            width,
            height,
            cell_size,
            origin_x,
            origin_x + width as f32 * cell_size,
            origin_y,
            origin_y + height as f32 * cell_size,
            1.0,
        )
    }

    /// Sets the DEM from raw data with full georeferencing: row-major
    /// `width * height` elevations, square `cell_size`, world-space bounds
    /// and `map_factor` scaling. Also derives minimum elevation and coordinate
    /// axes, and syncs [`Self::settings`] to the new grid.
    ///
    /// Errors if the data length does not match the dimensions, or if cell
    /// size, map factor or bounds are non-finite or degenerate.
    #[allow(clippy::too_many_arguments)]
    pub fn set_dem_with_bounds(
        &mut self,
        dem_data: &[f32],
        width: usize,
        height: usize,
        cell_size: f32,
        bounds_xmin: f32,
        bounds_xmax: f32,
        bounds_ymin: f32,
        bounds_ymax: f32,
        map_factor: f32,
    ) -> Result<()> {
        let expected_len = width
            .checked_mul(height)
            .ok_or_else(|| anyhow::anyhow!("DEM dimensions overflow usize"))?;
        if width == 0 || height == 0 {
            bail!("DEM width and height must be greater than zero");
        }
        if dem_data.len() != expected_len {
            bail!(
                "DEM array length ({}) does not match dimensions ({}x{}={})",
                dem_data.len(),
                width,
                height,
                expected_len
            );
        }
        if !cell_size.is_finite() || cell_size <= 0.0 {
            bail!("cell_size must be finite and greater than zero");
        }
        if !map_factor.is_finite() || map_factor <= 0.0 {
            bail!("map_factor must be finite and greater than zero");
        }
        if !bounds_xmin.is_finite()
            || !bounds_xmax.is_finite()
            || !bounds_ymin.is_finite()
            || !bounds_ymax.is_finite()
        {
            bail!("DEM bounds must be finite");
        }
        if bounds_xmin >= bounds_xmax {
            bail!(
                "xmin ({}) must be less than xmax ({})",
                bounds_xmin,
                bounds_xmax
            );
        }
        if bounds_ymin >= bounds_ymax {
            bail!(
                "ymin ({}) must be less than ymax ({})",
                bounds_ymin,
                bounds_ymax
            );
        }

        self.dem = Dem {
            data: to_2d(dem_data, width, height),
            minimum_elevation: Dem::calculate_minimum_elevation(dem_data),
            data1d: dem_data.to_vec(),
            width,
            height,
            cell_size,
            map_factor,
            bounds: Bounds {
                xmin: bounds_xmin,
                xmax: bounds_xmax,
                ymin: bounds_ymin,
                ymax: bounds_ymax,
            },
            x: cell_centers(bounds_xmin, bounds_xmax, width),
            y: cell_centers(bounds_ymin, bounds_ymax, height),
            source: String::new(),
            projection: String::new(),
        };
        self.forget_store_dem();
        self.settings.set_dem(&self.dem);
        self.initial_state = None;
        self.number_particles = 0;
        // An outline of another grid no longer applies. Without an outline every
        // cell may release, as for a DEM loaded without one; an empty mask would
        // exclude every cell from the release areas.
        if self.roi.len() != expected_len {
            self.roi = vec![true; expected_len];
            self.outline_source = None;
        }
        self.roi_uploaded = false;
        // a forest cover of another grid no longer applies
        if self
            .forest_cover
            .as_ref()
            .is_some_and(|cover| cover.len() != expected_len)
        {
            self.forest_cover = None;
            self.sync_forest_flag();
        }
        // nor does a friction map of another grid
        if self
            .friction_map
            .as_ref()
            .is_some_and(|map| map.len() != 2 * expected_len)
        {
            self.friction_map = None;
            self.sync_friction_map_flag();
        }
        // nor does an erodible depth of another grid
        if self
            .entrainment_area
            .as_ref()
            .is_some_and(|depth| depth.len() != expected_len)
        {
            self.entrainment_area = None;
        }

        self.state = SimulationState::DemLoaded;
        info!("Loaded the {}", self.dem_description());
        debug!("Settings: {:?}", self.settings);
        Ok(())
    }

    /// Sets the per-cell release thickness directly, overriding any configured
    /// release-area path. The length must match the DEM, so the DEM has to be
    /// set first.
    pub fn set_release_areas(&mut self, release_areas: &[f32]) -> Result<()> {
        if release_areas.len() != self.dem.width * self.dem.height {
            bail!(
                "Release areas array length ({}) does not match DEM dimensions ({}x{}={}). You have to set the DEM first.",
                release_areas.len(),
                self.dem.width,
                self.dem.height,
                self.dem.width * self.dem.height
            );
        }
        self.release_areas_array = Some(release_areas.to_vec());
        self.release_areas_path = None;
        Ok(())
    }

    /// Sets the per-cell canopy cover of the forest model directly (fraction
    /// 0..1, or percent if any value exceeds 1), overriding any configured
    /// forest cover path. The length must match the DEM, so the DEM has to
    /// be set first. Takes effect with the next preparation.
    pub fn set_forest_cover(&mut self, cover: &[f32]) -> Result<()> {
        if cover.len() != self.dem.width * self.dem.height {
            bail!(
                "Forest cover array length ({}) does not match DEM dimensions ({}x{}={}). You have to set the DEM first.",
                cover.len(),
                self.dem.width,
                self.dem.height,
                self.dem.width * self.dem.height
            );
        }
        self.forest_cover = Some(data_processor::normalize_forest_cover(cover.to_vec()));
        self.forest_cover_path = None;
        self.sync_forest_flag();
        // the forest buffers are sized on terrain analysis
        self.initial_state = None;
        if self.state > SimulationState::DemLoaded {
            self.state = SimulationState::DemLoaded;
        }
        Ok(())
    }

    /// The canopy cover fraction per cell of the forest model, `None` until a
    /// forest cover is set or loaded (a file loads on terrain analysis).
    pub fn forest_cover(&self) -> Option<&[f32]> {
        self.forest_cover.as_deref()
    }

    /// Whether the prepared run of the DAMPM global model runs its grid
    /// passes on the active tiles only (`enable_active_tiles`).
    pub fn active_tiles_enabled(&self) -> bool {
        self.orchestrator.active_tiles_enabled()
    }

    /// GPU time per pass of the simulation steps with `profile_gpu_passes`:
    /// label, total milliseconds and number of timed dispatches, slowest
    /// first; empty without profiling.
    pub fn pass_times(&self) -> Vec<(String, f64, u64)> {
        self.orchestrator.pass_times()
    }

    /// Clears the per-pass GPU times.
    pub fn reset_pass_times(&mut self) {
        self.orchestrator.reset_pass_times();
    }

    /// Whether the run uses a forest cover ([`SimFlags::FOREST`]).
    pub fn forest_enabled(&self) -> bool {
        SimFlags::from_u32(self.settings.flags).is_forest_enabled()
    }

    /// Sets [`SimFlags::FOREST`] when a forest cover is (or will be) loaded
    /// and the forest is enabled.
    fn sync_forest_flag(&mut self) {
        let has_cover = self.forest_cover.is_some() || self.forest_cover_path.is_some();
        if self.enable_forest && has_cover {
            self.settings.flags |= SimFlags::FOREST;
        } else {
            self.settings.flags &= !SimFlags::FOREST;
        }
    }

    /// Loads the configured forest cover file if it is not loaded yet.
    async fn ensure_forest_cover(&mut self) -> Result<()> {
        if self.forest_cover.is_some() || !self.enable_forest {
            return Ok(());
        }
        let Some(path) = self.forest_cover_path.clone() else {
            return Ok(());
        };
        info!("Loading the forest cover from {path}");
        let cover = data_processor::load_forest_cover(&path)
            .await
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        if cover.len() != self.dem.width * self.dem.height {
            bail!(
                "Forest cover {path} has {} cells, the DEM {}x{}={}",
                cover.len(),
                self.dem.width,
                self.dem.height,
                self.dem.width * self.dem.height
            );
        }
        self.forest_cover = Some(cover);
        Ok(())
    }

    /// Writes the forest cover to the input and the standing cover buffers,
    /// undoing the forest destruction of a previous run.
    async fn upload_forest_cover(&mut self) -> Result<()> {
        if !self.forest_enabled() {
            return Ok(());
        }
        let Some(cover) = &self.forest_cover else {
            return Ok(());
        };
        self.orchestrator
            .write_buffer(BufferName::ForestCover, cover)
            .await?;
        self.orchestrator
            .write_buffer(BufferName::ForestStanding, cover)
            .await?;
        Ok(())
    }

    /// Sets the friction coefficient mu and the Voellmy drag coefficient xi
    /// (m/s²) per cell of the DAMPM global model, replacing the uniform
    /// `friction_coefficient` and `drag_coefficient` settings where a cell
    /// holds a value; NaN cells and a map that is not given keep the
    /// settings. Both `None` removes the map. The lengths must match the DEM,
    /// so the DEM has to be set first.
    ///
    /// Changing the values of a map keeps a stored initial state and takes
    /// effect with the next run; adding or removing a map prepares the
    /// simulation again.
    pub fn set_friction_map(
        &mut self,
        friction_coefficient: Option<&[f32]>,
        drag_coefficient: Option<&[f32]>,
    ) -> Result<()> {
        let cells = self.dem.width * self.dem.height;
        let map = if friction_coefficient.is_none() && drag_coefficient.is_none() {
            None
        } else {
            for (name, values) in [
                ("friction coefficient", friction_coefficient),
                ("drag coefficient", drag_coefficient),
            ] {
                if let Some(values) = values
                    && values.len() != cells
                {
                    bail!(
                        "The {name} map has {} cells, the DEM {}x{}={}. You have to set the DEM first.",
                        values.len(),
                        self.dem.width,
                        self.dem.height,
                        cells
                    );
                }
            }
            if let Some(bad) = friction_coefficient
                .into_iter()
                .flatten()
                .find(|mu| !mu.is_nan() && !(mu.is_finite() && **mu >= 0.0))
            {
                bail!("Friction coefficients must not be negative or infinite, got {bad}");
            }
            if let Some(bad) = drag_coefficient
                .into_iter()
                .flatten()
                .find(|xi| !xi.is_nan() && !(xi.is_finite() && **xi > 0.0))
            {
                bail!("Drag coefficients must be positive and finite, got {bad}");
            }
            let value = |values: Option<&[f32]>, i: usize| values.map_or(f32::NAN, |v| v[i]);
            Some(
                (0..cells)
                    .flat_map(|i| [value(friction_coefficient, i), value(drag_coefficient, i)])
                    .collect::<Vec<f32>>(),
            )
        };
        let presence_changed = map.is_some() != self.friction_map.is_some();
        self.friction_map = map;
        self.sync_friction_map_flag();
        if presence_changed {
            // the friction map texture is sized on terrain analysis
            self.initial_state = None;
            if self.state > SimulationState::DemLoaded {
                self.state = SimulationState::DemLoaded;
            }
        } else if self.state >= SimulationState::TerrainAnalyzed {
            self.upload_friction_map()?;
        }
        Ok(())
    }

    /// The friction map, interleaved (mu, xi) per cell with NaN where the
    /// settings apply; `None` without one.
    pub fn friction_map(&self) -> Option<&[f32]> {
        self.friction_map.as_deref()
    }

    /// Sets [`SimFlags::FRICTION_MAP`] when a friction map is set.
    fn sync_friction_map_flag(&mut self) {
        if self.friction_map.is_some() {
            self.settings.flags |= SimFlags::FRICTION_MAP;
        } else {
            self.settings.flags &= !SimFlags::FRICTION_MAP;
        }
    }

    /// Writes the friction map to its texture.
    fn upload_friction_map(&mut self) -> Result<()> {
        if let Some(map) = &self.friction_map {
            self.orchestrator
                .write_texture(TextureName::FrictionMap, map)?;
        }
        Ok(())
    }

    /// Sets the erodible snow depth (m, bed-normal) per cell of the
    /// entrainment model directly, overriding any configured entrainment
    /// area path. The length must match the DEM, so the DEM has to be set
    /// first. Takes effect with the next run.
    pub fn set_entrainment_area(&mut self, depth: &[f32]) -> Result<()> {
        if depth.len() != self.dem.width * self.dem.height {
            bail!(
                "Entrainment area array length ({}) does not match DEM dimensions ({}x{}={}). You have to set the DEM first.",
                depth.len(),
                self.dem.width,
                self.dem.height,
                self.dem.width * self.dem.height
            );
        }
        self.entrainment_area = Some(data_processor::sanitize_entrainment_depth(depth.to_vec()));
        self.entrainment_area_path = None;
        Ok(())
    }

    /// The erodible snow depth per cell of the entrainment model, `None`
    /// until one is set or loaded (a file loads on terrain analysis); runs
    /// without it use the uniform `entrainment_thickness`.
    pub fn entrainment_area(&self) -> Option<&[f32]> {
        self.entrainment_area.as_deref()
    }

    /// Whether the run entrains snow ([`SimFlags::ENTRAINMENT`], DAMPM
    /// global model only).
    pub fn entrainment_enabled(&self) -> bool {
        self.settings.sim_model == SimModel::GlobalCartesian.as_int()
            && SimFlags::from_u32(self.settings.flags).is_entrainment_enabled()
    }

    /// Loads the configured entrainment area file if it is not loaded yet.
    async fn ensure_entrainment_area(&mut self) -> Result<()> {
        if self.entrainment_area.is_some() {
            return Ok(());
        }
        let Some(path) = self.entrainment_area_path.clone() else {
            return Ok(());
        };
        info!("Loading the entrainment area from {path}");
        let depth = data_processor::load_entrainment_area(&path)
            .await
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        if depth.len() != self.dem.width * self.dem.height {
            bail!(
                "Entrainment area {path} has {} cells, the DEM {}x{}={}",
                depth.len(),
                self.dem.width,
                self.dem.height,
                self.dem.width * self.dem.height
            );
        }
        self.entrainment_area = Some(depth);
        Ok(())
    }

    /// Erodible depth per cell at the start of a run: the entrainment area,
    /// or `entrainment_thickness` everywhere without one.
    pub fn initial_entrainment_depth(&self) -> Vec<f32> {
        match &self.entrainment_area {
            Some(depth) => depth.clone(),
            None => vec![self.settings.entrainment_thickness; self.dem.width * self.dem.height],
        }
    }

    /// Writes the initial erodible depth to the entrainment state, undoing
    /// the erosion of a previous run.
    async fn upload_entrainment_state(&mut self) -> Result<()> {
        if !self.entrainment_enabled() {
            return Ok(());
        }
        self.ensure_entrainment_area().await?;
        let state: Vec<[f32; 2]> = self
            .initial_entrainment_depth()
            .into_iter()
            .map(|depth| [depth, 0.0])
            .collect();
        self.orchestrator
            .write_buffer(BufferName::EntrainmentState, &state)
            .await?;
        Ok(())
    }

    /// Remaining erodible snow depth (m) per cell: the initial depth lowered
    /// by the entrainment of the current run. Empty without entrainment.
    pub async fn fetch_entrainment_depth(&mut self) -> Result<Vec<f32>> {
        if self.state < SimulationState::TerrainAnalyzed {
            bail!("The terrain must be analyzed before reading the entrainment depth");
        }
        if !self.entrainment_enabled() {
            return Ok(Vec::new());
        }
        self.gpu_cache.read_count += 1;
        let state = self
            .orchestrator
            .read_buffer::<[f32; 2]>(BufferName::EntrainmentState)
            .await?;
        Ok(state.into_iter().map(|[depth, _]| depth).collect())
    }

    /// Entrained snow depth (m) per cell of the current run: initial minus
    /// remaining erodible depth. Empty without entrainment.
    pub async fn fetch_entrained_depth(&mut self) -> Result<Vec<f32>> {
        let remaining = self.fetch_entrainment_depth().await?;
        if remaining.is_empty() {
            return Ok(remaining);
        }
        Ok(self
            .initial_entrainment_depth()
            .into_iter()
            .zip(remaining)
            .map(|(initial, left)| (initial - left).max(0.0))
            .collect())
    }

    /// Standing canopy cover per cell: the forest cover lowered by the forest
    /// destruction of the current run. Empty without a forest.
    pub async fn fetch_forest_standing(&mut self) -> Result<Vec<f32>> {
        if self.state < SimulationState::TerrainAnalyzed {
            bail!("The terrain must be analyzed before reading the standing forest");
        }
        if !self.forest_enabled() {
            return Ok(Vec::new());
        }
        self.gpu_cache.read_count += 1;
        self.orchestrator
            .read_buffer(BufferName::ForestStanding)
            .await
    }

    /// Sets the region of interest (avalanche outline) as a cell mask. Must
    /// match the DEM dimensions; cells outside the mask never become release
    /// area or deposit.
    pub fn set_roi(&mut self, roi: &[bool]) -> Result<()> {
        let expected_len = self
            .dem
            .width
            .checked_mul(self.dem.height)
            .ok_or_else(|| anyhow::anyhow!("DEM dimensions overflow usize"))?;
        if roi.len() != expected_len {
            bail!(
                "ROI length ({}) does not match DEM dimensions ({}x{}={}). You have to set the DEM first.",
                roi.len(),
                self.dem.width,
                self.dem.height,
                expected_len
            );
        }
        self.roi = roi.to_vec();
        self.roi_uploaded = false;
        self.outline_source = Some("array".to_string());
        Ok(())
    }

    /// Uploads the current region-of-interest mask to the GPU. GPU evaluation
    /// requires this method to have completed after the most recent
    /// [`Self::set_roi`].
    pub async fn upload_roi(&mut self) -> Result<()> {
        if self.roi.is_empty() {
            bail!("Cannot upload an empty region of interest");
        }
        let roi_words = Self::pack_roi_mask(&self.roi);
        self.orchestrator
            .write_buffer(BufferName::RegionOfInterest, &roi_words)
            .await?;
        self.roi_uploaded = true;
        Ok(())
    }

    /// Runs the pre-simulation stages in order: terrain analysis, release-area
    /// determination (see `load_release_areas` for the source priority) and
    /// particle initialization. The newly seeded particles replace the ones
    /// [`Self::store_initial_state`] kept, which drops that state; store it
    /// again to keep restoring.
    pub async fn prepare(&mut self) -> Result<()> {
        self.analyze_terrain().await?;
        if !self.roi.is_empty() {
            self.upload_roi().await?;
        }
        let _ = self.load_release_areas().await?;
        self.initialize_particles().await?;
        Ok(())
    }

    /// Changes settings of a loaded simulation without reloading its data;
    /// unset fields keep their value. The change takes effect with the next
    /// [`Self::restore_initial_state`] or preparation. Input data (DEM,
    /// release area and outline files, output path) can only be changed with
    /// [`Self::create`].
    pub fn update_settings(&mut self, patch: &Settings) -> Result<()> {
        let data_keys = [
            ("dem_path", patch.dem_path.is_some()),
            ("release_areas_path", patch.release_areas_path.is_some()),
            ("outlines_path", patch.outlines_path.is_some()),
            ("outlines_padding", patch.outlines_padding.is_some()),
            ("outlines_crop_height", patch.outlines_crop_height.is_some()),
            ("outlines_crop_angle", patch.outlines_crop_angle.is_some()),
            ("outlines_crop_margin", patch.outlines_crop_margin.is_some()),
            ("output_path", patch.output_path.is_some()),
            ("forest_cover_path", patch.forest_cover_path.is_some()),
        ];
        if let Some((key, _)) = data_keys.iter().find(|(_, is_set)| *is_set) {
            bail!("`{key}` changes the input data; load it with create instead");
        }
        let mut settings = self.settings;
        settings.apply_patch(patch);
        settings.validate().map_err(anyhow::Error::msg)?;
        self.settings = settings;
        if let Some(enable) = patch.enable_forest {
            self.enable_forest = enable;
        }
        self.sync_forest_flag();
        self.sync_friction_map_flag();
        if let Some(steps) = patch.batch_compute_steps {
            self.orchestrator.batch_compute_steps = steps;
        }
        if let Some(interval) = patch.particle_sort_interval {
            self.orchestrator.particle_sort_interval = interval;
        }
        if let Some(enable) = patch.enable_center_of_mass {
            self.enable_center_of_mass = enable;
            self.orchestrator.set_enable_center_of_mass(enable);
        }
        if let Some(enable) = patch.enable_active_tiles {
            // takes effect when the next run prepares its passes
            self.orchestrator.enable_active_tiles = enable;
        }
        if let Some(enable) = patch.profile_gpu_passes {
            self.orchestrator.set_profile_passes(enable)?;
        }
        if let Some(placement) = patch.particle_placement {
            self.particle_placement = placement;
        }
        if let Some(integer_atomics) = patch.integer_atomics
            && self.orchestrator.set_integer_atomics(integer_atomics)?
            && self.state > SimulationState::DemLoaded
        {
            // the pipelines changed: everything on the GPU is prepared again
            // (restore_initial_state sees the changed variant)
            self.state = SimulationState::DemLoaded;
            self.gpu_cache.reset_simulation_result();
        }
        if let Some(fraction) = patch.release_area_fraction {
            self.release_area_fraction = Some(fraction);
        }
        if let Some(method) = patch.crown_line_method {
            self.crown_line_method = method;
        }
        if let Some(distance) = patch.crown_line_exit_distance {
            self.crown_line_exit_distance = Some(distance);
        }
        if let Some(band) = patch.crown_elevation_band {
            self.crown_elevation_band = Some(band);
        }
        if let Some(count) = patch.min_particles_per_crown_cell {
            self.min_particles_per_crown_cell = Some(count);
        }
        if let Some(method) = patch.release_fill_method {
            self.release_fill_method = method;
        }
        if let Some(weight) = patch.release_slope_weight {
            self.release_slope_weight = Some(weight);
        }
        if let Some(peak) = patch.release_slope_peak {
            self.release_slope_peak = Some(peak);
        }
        if let Some(width) = patch.release_slope_width {
            self.release_slope_width = Some(width);
        }
        if let Some(length) = patch.release_slope_smoothing_length {
            self.release_slope_smoothing_length = Some(length);
        }
        Ok(())
    }

    fn release_config(&self) -> ReleaseConfig {
        let mut roi_hasher = DefaultHasher::new();
        self.roi.hash(&mut roi_hasher);
        ReleaseConfig {
            release_areas_path: self.release_areas_path.clone(),
            release_hash: self.release_hash(),
            roi_hash: roi_hasher.finish(),
            release_area_fraction: self.release_area_fraction,
            crown_line_method: self.crown_line_method,
            crown_line_exit_distance: self.crown_line_exit_distance,
            crown_elevation_band: self.crown_elevation_band,
            min_particles_per_crown_cell: self.min_particles_per_crown_cell,
            release_fill_method: self.release_fill_method,
            release_slope_weight: self.release_slope_weight,
            release_slope_peak: self.release_slope_peak,
            release_slope_width: self.release_slope_width,
            release_slope_smoothing_length: self.release_slope_smoothing_length,
            particle_placement: self.particle_placement,
        }
    }

    /// Whether the release source holds a thickness per cell (a file or
    /// array) rather than only release cells (computed or estimated release
    /// areas, shapefiles without thickness attributes).
    fn release_source_has_thickness(&self) -> bool {
        match &self.release_areas_path {
            Some(_) => self.release_thickness_in_file,
            None => self.release_areas_array.is_some(),
        }
    }

    /// The thickness all release cells have under `settings`; `None` if the
    /// release source sets it per cell.
    fn uniform_release_thickness(&self, settings: &SimSettings) -> Option<f32> {
        settings
            .release_thickness_override()
            .or((!self.release_source_has_thickness())
                .then_some(compute_core::DEFAULT_RELEASE_THICKNESS))
    }

    fn preparation_stage(&self, initial: &InitialState) -> PreparationStage {
        let (old, new) = (&initial.settings, &self.settings);
        let (old_thickness, new_thickness) = (
            self.uniform_release_thickness(old),
            self.uniform_release_thickness(new),
        );
        if initial.float_atomics != self.orchestrator.has_float32_atomic()
            || old.sim_model != new.sim_model
            || old.grid_shape_x != new.grid_shape_x
            || old.grid_shape_y != new.grid_shape_y
            || old.cell_size != new.cell_size
            || old.world_size_x != new.world_size_x
            || old.world_size_y != new.world_size_y
            || old.reference_surface_length != new.reference_surface_length
            // the forest buffers are sized and filled on terrain analysis
            || (old.flags & SimFlags::FOREST) != (new.flags & SimFlags::FOREST)
            // and the friction map texture
            || (old.flags & SimFlags::FRICTION_MAP) != (new.flags & SimFlags::FRICTION_MAP)
        {
            return PreparationStage::Terrain;
        }
        if old.min_slope_angle != new.min_slope_angle
            || old.max_slope_angle != new.max_slope_angle
            || old.release_min_elevation != new.release_min_elevation
            || old.release_max_elevation != new.release_max_elevation
            || old.roughness_threshold != new.roughness_threshold
            || old.released_particles_per_cell != new.released_particles_per_cell
            || old.particle_seed != new.particle_seed
            || (self.forest_enabled()
                && old.forest_release_max_cover != new.forest_release_max_cover)
            || initial.release != self.release_config()
            // a thickness per cell cannot be rescaled to a uniform one
            || old_thickness.is_some() != new_thickness.is_some()
            // the slope factor of the masses differs per cell
            || old.release_swe_override().is_some() != new.release_swe_override().is_some()
        {
            return PreparationStage::Release;
        }
        if old.density != new.density || old_thickness != new_thickness {
            return PreparationStage::ParticleMass;
        }
        PreparationStage::None
    }

    /// Prepares the simulation if needed and keeps its initial particles on
    /// the GPU, so that [`Self::restore_initial_state`] can start further
    /// runs (e.g. a back calibration with changed friction parameters)
    /// without repeating terrain analysis, release areas and particle
    /// seeding. Only the particle positions and masses are kept; everything
    /// else a run changes is reset on restore.
    pub async fn store_initial_state(&mut self) -> Result<()> {
        if self.state < SimulationState::ParticlesInitialized {
            self.prepare().await?;
        }
        if self.state != SimulationState::ParticlesInitialized {
            bail!(
                "The initial state must be stored before the simulation runs; call prepare or restore_initial_state first"
            );
        }
        self.orchestrator
            .store_initial_particles(self.settings.sim_model, self.number_particles)
            .await?;
        let release_areas = self
            .orchestrator
            .read_buffer::<f32>(BufferName::ReleaseAreas)
            .await?;
        self.initial_state = Some(InitialState {
            settings: self.settings,
            float_atomics: self.orchestrator.has_float32_atomic(),
            release: self.release_config(),
            release_areas,
            release_areas_scale: 1.0,
        });
        Ok(())
    }

    /// Resets the simulation to the state kept by
    /// [`Self::store_initial_state`], ready for the next [`Self::run`].
    /// Settings changed since then (see [`Self::update_settings`]) take
    /// effect; only the preparation stages they affect run again:
    ///
    /// - model, grid, reference surface or `integer_atomics`: full
    ///   preparation,
    /// - release thresholds, particles per cell, particle seed, release configuration,
    ///   a `release_thickness` set on a release with its own thickness or
    ///   a switch between `release_thickness` and `release_swe`: release
    ///   areas and particle seeding,
    /// - density or a changed uniform release thickness: the particle masses
    ///   are rescaled,
    /// - anything else: the stored particles are restored as they are.
    pub async fn restore_initial_state(&mut self) -> Result<()> {
        let Some(initial) = &self.initial_state else {
            bail!("No initial state stored; call store_initial_state first");
        };
        let stage = self.preparation_stage(initial);
        match stage {
            PreparationStage::Terrain => {
                debug!("The new settings change the terrain analysis; preparing again");
                self.state = SimulationState::DemLoaded;
                self.store_initial_state().await?;
            }
            PreparationStage::Release => {
                debug!("The new settings change the release; seeding the particles again");
                self.state = SimulationState::TerrainAnalyzed;
                // the release shaders count with atomicAdd
                self.orchestrator
                    .write_buffer(BufferName::AtomicValues, &[AtomicValues::default()])
                    .await?;
                self.load_release_areas().await?;
                self.initialize_particles().await?;
                self.store_initial_state().await?;
            }
            PreparationStage::ParticleMass | PreparationStage::None => {}
        }

        let Some(stored_settings) = self.initial_state.as_ref().map(|initial| initial.settings)
        else {
            bail!("No initial state stored; call store_initial_state first");
        };
        // the ratios are taken against the stored settings, so repeated
        // restores do not drift
        let thickness_scale = match (
            self.uniform_release_thickness(&stored_settings),
            self.uniform_release_thickness(&self.settings),
        ) {
            (Some(stored), Some(current)) => current / stored,
            _ => 1.0,
        };
        let Some(initial) = &mut self.initial_state else {
            bail!("No initial state stored; call store_initial_state first");
        };
        let mass_scale = self.settings.density / initial.settings.density * thickness_scale;
        if thickness_scale != initial.release_areas_scale {
            let release_areas: Vec<f32> = initial
                .release_areas
                .iter()
                .map(|thickness| thickness * thickness_scale)
                .collect();
            self.orchestrator
                .write_buffer(BufferName::ReleaseAreas, &release_areas)
                .await?;
            initial.release_areas_scale = thickness_scale;
            // the buffer now holds them; nothing else changes it between runs
            self.gpu_cache.release_areas = Some(release_areas.into());
            self.gpu_cache.release_areas_hash = None;
        }
        self.orchestrator
            .restore_initial_particles(mass_scale, thickness_scale)
            .await?;
        // the destruction and erosion of the previous run are undone
        self.upload_forest_cover().await?;
        self.upload_friction_map()?;
        self.upload_entrainment_state().await?;

        // the release areas stay cached: only a new release thickness rewrites
        // them (above), so the saves of an ensemble read them back once
        self.gpu_cache.reset_simulation_result();
        self.sim_info = SimInfo::default();
        self.state = SimulationState::ParticlesInitialized;
        Ok(())
    }

    /// Whether [`Self::store_initial_state`] holds particles to restore.
    pub fn has_initial_state(&self) -> bool {
        self.initial_state.is_some()
    }

    /// Keeps the current state of a started run (see [`Self::run_n_steps`]) on
    /// the GPU, so that [`Self::restore_checkpoint`] can return to it without
    /// computing the steps before it again.
    pub fn save_checkpoint(&self) -> Result<Checkpoint> {
        if self.state < SimulationState::Running {
            bail!("A checkpoint needs a started run; call run_n_steps first");
        }
        Ok(Checkpoint {
            run: self.orchestrator.save_checkpoint()?,
            settings: self.settings,
            sim_info: self.sim_info,
            state: self.state,
        })
    }

    /// Returns to the state of `checkpoint`, from any later or earlier step of
    /// a started run on the same terrain and release areas. Fails when the
    /// settings changed since the checkpoint was saved.
    pub fn restore_checkpoint(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        if self.state < SimulationState::Running {
            bail!("A checkpoint can only be restored into a started run; call run_n_steps first");
        }
        if bytemuck::bytes_of(&self.settings) != bytemuck::bytes_of(&checkpoint.settings) {
            bail!("The settings changed since the checkpoint was saved");
        }
        self.orchestrator.restore_checkpoint(&checkpoint.run)?;
        self.gpu_cache.reset_simulation_result();
        self.sim_info = checkpoint.sim_info;
        self.state = checkpoint.state;
        Ok(())
    }

    /// Shortens the next step of a started run to at most `dt` seconds; the
    /// steps after it follow the CFL condition again. The stop criteria that
    /// count steps (`max_steps`, no new cells) count it as a full one.
    pub fn shorten_next_step(&mut self, dt: f32) -> Result<()> {
        if self.state < SimulationState::Running {
            bail!("Only a started run has a next step; call run_n_steps first");
        }
        if self.ensemble_size() > 1 {
            bail!("The members of an ensemble take steps of their own length");
        }
        if dt.is_nan() || dt <= 0.0 {
            bail!("The step must take longer than 0 s, not {dt} s");
        }
        if dt < self.sim_info.dt {
            let buffer = self
                .orchestrator
                .resources
                .get_buffer(&BufferName::SimInfo)
                .ok_or_else(|| anyhow::anyhow!("SimInfo buffer not found"))?;
            self.orchestrator.queue.write_buffer(
                buffer,
                std::mem::offset_of!(SimInfo, dt) as u64,
                bytemuck::bytes_of(&dt),
            );
            self.sim_info.dt = dt;
        }
        Ok(())
    }

    /// Advances the simulation by up to `steps` steps, automatically running
    /// [`Self::prepare`] and setting up the GPU pipeline for the configured
    /// [`SimModel`] on first call. Returns the updated [`SimInfo`].
    ///
    /// The request is clamped to the remaining budget up to `max_steps`;
    /// reaching it (or the GPU signalling `SIM_STOPPED`) moves the state to
    /// [`SimulationState::Finished`], after which calls become no-ops.
    pub async fn run_n_steps(&mut self, steps: u32) -> Result<SimInfo> {
        if self.state >= SimulationState::Finished {
            return Ok(self.sim_info);
        }

        if self.state < SimulationState::ParticlesInitialized {
            self.prepare().await?;
        }

        if self.state != SimulationState::Running {
            match self.settings.sim_model {
                model
                    if model == SimModel::TerrainFollowing.as_int()
                        || model == SimModel::GlobalCartesian.as_int()
                        || model == SimModel::SlidingBlock.as_int() =>
                {
                    self.orchestrator
                        .prepare_compute_particles(
                            &self.settings,
                            self.number_particles,
                            self.dem.minimum_elevation,
                        )
                        .await?;
                }
                model if model == SimModel::Curvilinear.as_int() => {
                    self.orchestrator
                        .prepare_mpm(
                            &self.settings,
                            self.number_particles,
                            self.dem.minimum_elevation,
                        )
                        .await?;
                }
                model if model == SimModel::MpmDaC.as_int() => {
                    self.orchestrator
                        .prepare_mpmdac(
                            &self.settings,
                            self.number_particles,
                            self.dem.minimum_elevation,
                        )
                        .await?;
                }
                _ => bail!("Unsupported simulation model: {}", self.settings.sim_model),
            }
            self.sim_info = self.fetch_sim_info().await?;
            self.state = SimulationState::Running;
        }

        // the members step together until they stop, so the steps taken
        // are the largest member timestep
        let steps_taken = if self.ensemble_size() > 1 {
            let members = self.orchestrator.get_ensemble_sim_info().await?;
            members.iter().map(|info| info.timestep).max().unwrap_or(0)
        } else {
            self.sim_info.timestep
        };
        let remaining_steps = self.settings.max_steps.saturating_sub(steps_taken);
        if remaining_steps == 0 {
            self.state = SimulationState::Finished;
            return Ok(self.sim_info);
        }
        let steps = steps.min(remaining_steps);
        if steps == 0 {
            return Ok(self.sim_info);
        }

        self.gpu_cache.reset_simulation_result();
        self.sim_info = match self.settings.sim_model {
            model if model == SimModel::TerrainFollowing.as_int() => {
                self.orchestrator.step_terrain_following(steps).await?
            }
            model if model == SimModel::GlobalCartesian.as_int() => {
                self.orchestrator.step_3d(steps).await?
            }
            model if model == SimModel::Curvilinear.as_int() => {
                self.orchestrator.step_curvilinear(steps).await?
            }
            model if model == SimModel::MpmDaC.as_int() => {
                self.orchestrator.step_mpmdac(steps).await?
            }
            model if model == SimModel::SlidingBlock.as_int() => {
                self.orchestrator.step_sliding_block(steps).await?
            }
            _ => bail!("Unsupported simulation model: {}", self.settings.sim_model),
        };

        let stopped = |info: &SimInfo| {
            info.timestep >= self.settings.max_steps
                || info.parsed_flags().contains(SimInfoFlags::SIM_STOPPED)
        };
        // an ensemble runs until its last member stops
        let finished = if self.ensemble_size() > 1 {
            let members = self.orchestrator.get_ensemble_sim_info().await?;
            steps_taken + steps >= self.settings.max_steps || members.iter().all(stopped)
        } else {
            stopped(&self.sim_info)
        };
        if finished {
            self.state = SimulationState::Finished;
        }

        Ok(self.sim_info)
    }

    /// The DEM for log messages: its path (if any) and size.
    fn dem_description(&self) -> String {
        let path = if self.dem_path.is_empty() {
            String::new()
        } else {
            format!("{} ", self.dem_path)
        };
        format!(
            "DEM {path}({} x {} cells of {} m)",
            self.dem.width, self.dem.height, self.dem.cell_size
        )
    }

    /// Runs the whole pipeline to completion in one call: terrain analysis,
    /// release areas, particle initialization and the full simulation, ending
    /// in [`SimulationState::Finished`].
    ///
    /// Fails when the release areas contain no cells (nothing to simulate).
    ///
    /// Preparation is skipped when the particles are already initialized, by
    /// [`Self::prepare`] or [`Self::restore_initial_state`].
    pub async fn run(&mut self) -> Result<()> {
        if self.state != SimulationState::ParticlesInitialized {
            self.analyze_terrain().await?;
            timer_checkpoint("Terrain analyzed");
            if !self.roi.is_empty() {
                self.upload_roi().await?;
            }
            let _ = self.load_release_areas().await?;
            timer_checkpoint("Release areas loaded");
            if self.number_particles == 0 {
                bail!("The release areas contain no cells, so there is nothing to simulate");
            }
            self.initialize_particles().await?;
            timer_checkpoint("Particles initialized");
        }
        self.compute_particles().await?;
        self.state = SimulationState::Finished;

        timer_checkpoint("Simulation finished");
        info!("{}", timer_get_summary().trim_end());
        let pass_times = self.pass_times();
        if !pass_times.is_empty() {
            let total: f64 = pass_times.iter().map(|(_, ms, _)| ms).sum();
            let mut table = String::from("GPU time per pass:");
            for (label, ms, count) in &pass_times {
                table.push_str(&format!(
                    "\n  {label:<26} {ms:>9.1} ms {:>5.1} % {:>8.4} ms per dispatch",
                    100.0 * ms / total,
                    ms / *count as f64
                ));
            }
            info!("{table}");
        }
        Ok(())
    }

    /// Packs the per-cell ROI mask into u32 words (least significant bit =
    /// first cell), the layout the evaluation shaders expect.
    fn pack_roi_mask(roi: &[bool]) -> Vec<u32> {
        roi.chunks(32)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u32, |word, (bit, &set)| word | ((set as u32) << bit))
            })
            .collect()
    }

    /// Evaluates the simulated avalanche against the region of interest on
    /// the GPU: overlap components, the chamfer distance (m) and the 3D
    /// beeline distance between the highest and lowest avalanche point. A
    /// cell counts as simulated when its peak flow thickness is at least
    /// `min_peak_flow_thickness` (m) and its peak velocity at least
    /// `min_peak_velocity` (m/s); release cells are left out of the overlap
    /// and the chamfer means. The thresholds are applied in the evaluation
    /// shaders and the peak fields stay unchanged, so they are saved as
    /// simulated and a run can be evaluated again with other thresholds.
    /// Requires [`SimulationState::Finished`] and an uploaded region of
    /// interest; moves the state to [`SimulationState::Evaluated`].
    pub async fn evaluate(
        &mut self,
        min_peak_flow_thickness: f32,
        min_peak_velocity: f32,
    ) -> Result<MassMovementEvaluation> {
        self.require_single_run("the evaluation")?;
        if self.state < SimulationState::Finished {
            bail!("Simulation must be finished before evaluation");
        }
        if !self.roi_uploaded {
            bail!("Region of interest must be uploaded before evaluation");
        }
        let evaluation = self
            .orchestrator
            .evaluate(&self.settings, min_peak_flow_thickness, min_peak_velocity)
            .await?;
        self.state = SimulationState::Evaluated;
        Ok(evaluation)
    }

    /// Native only: writes the results to the Zarr store at `path`, switching
    /// away from [`Self::output_path`] if it differs.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_with_path(&mut self, path: &str) -> Result<SavedRun> {
        self.save_with_path_labeled(path, "").await
    }

    /// Native only: [`Self::save_with_path`] with a run label (see
    /// [`Self::save_labeled`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_with_path_labeled(&mut self, path: &str, label: &str) -> Result<SavedRun> {
        self.use_output_path(path);
        self.save_labeled(label).await
    }

    /// Native only: whether saves lock their site (default true). Turn it off
    /// only when this process is the only one saving to its sites, e.g. a
    /// calibration shard that owns its avalanches; it saves opening and
    /// locking a file per save, see
    /// [`data_processor::output::Output::without_site_locks`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_site_locks(&mut self, enabled: bool) {
        if self.site_locks != enabled {
            self.site_locks = enabled;
            self.output = None;
        }
    }

    /// Native only: whether saves lock their site, see [`Self::set_site_locks`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn site_locks(&self) -> bool {
        self.site_locks
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn use_output_path(&mut self, path: &str) {
        if self.output_path != path {
            self.output = None;
            self.output_path = path.to_string();
        }
    }

    /// Name of the site this simulation writes to, derived from the DEM.
    pub fn site_name(&self) -> String {
        // A DEM fetched from tiles has no path and an attribution as source;
        // its outline file names the site instead, e.g. `polygon-10720`.
        let source = if !self.dem_path.is_empty() {
            self.dem_path.as_str()
        } else if let Some(outlines_path) = self.outlines_path.as_deref() {
            outlines_path
        } else {
            self.dem.source.as_str()
        };
        // The source of fetched tiles is a multi-line attribution, not a path.
        let stem = store_path_stem(source)
            .or_else(|| std::path::Path::new(source).file_stem()?.to_str())
            .filter(|s| !s.is_empty() && !s.contains('\n'))
            .unwrap_or("default-site")
            .replace("_", "-");
        let dem_hash = *self.dem_hash.get_or_init(|| self.dem.calculate_hash());
        format!("{stem}_{dem_hash:x}")
    }

    /// Name of the scenario, derived from the release areas it was run with.
    pub fn scenario_name(&self, release_areas: &[f32]) -> String {
        self.scenario_name_for_hash(hash_release_areas(release_areas))
    }

    /// [`Self::scenario_name`] of release areas with hash `release_hash`
    /// (see [`hash_release_areas`]).
    fn scenario_name_for_hash(&self, release_hash: u64) -> String {
        let base = match &self.release_areas_path {
            Some(path) => store_path_stem(path)
                .or_else(|| std::path::Path::new(path).file_stem()?.to_str())
                .unwrap_or(path)
                .to_string()
                .replace("_", "-"),
            None => format!(
                "calculated-elev{}-minslope{}-maxslope{}-rough{}",
                self.settings.release_min_elevation,
                self.settings.min_slope_angle,
                self.settings.max_slope_angle,
                self.settings.roughness_threshold,
            ),
        };
        format!("{}_{:x}", base, release_hash)
    }

    /// Gathers everything the result stores keep of the finished run.
    /// What a save writes of the finished run, or of ensemble member
    /// `member` (whose settings then hold its friction parameters).
    async fn collect_run(&mut self, member: Option<u32>, label: &str) -> Result<RunRecord> {
        if self.state < SimulationState::Finished {
            bail!("Run the simulation before saving results");
        }
        let (sim_info, release_volume_m3, peak_flow_velocity, peak_flow_thickness, records) =
            match member {
                None => {
                    self.require_single_run("the saved results")?;
                    (
                        self.sim_info,
                        self.get_total_volume().await?,
                        self.fetch_peak_velocity().await?.clone(),
                        self.fetch_peak_flow_thickness().await?.to_vec(),
                        self.fetch_center_of_mass().await?.clone(),
                    )
                }
                Some(member) => {
                    let summary = self.member_run_summary(member).await?;
                    // without the center of mass the records stay unwritten
                    let records = if self.orchestrator.enable_center_of_mass {
                        self.fetch_member_center_of_mass(member).await?
                    } else {
                        self.unwritten_center_of_mass()
                    };
                    (
                        self.fetch_member_sim_info(member).await?,
                        summary.release_volume_m3,
                        self.fetch_member_peak_velocity(member).await?,
                        self.fetch_member_peak_flow_thickness(member).await?,
                        records,
                    )
                }
            };
        let meta = self.run_meta(member, label)?;
        Ok(meta.record(
            sim_info,
            release_volume_m3,
            peak_flow_velocity,
            peak_flow_thickness,
            &records,
        ))
    }

    /// What the record of the finished run, or of ensemble member `member`,
    /// keeps besides its GPU results.
    fn run_meta(&self, member: Option<u32>, label: &str) -> Result<RunMeta> {
        Ok(RunMeta {
            settings: match member {
                None => self.settings,
                Some(member) => self.member_settings(member)?,
            },
            label: label.to_string(),
            created_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(f64::NAN, |elapsed| elapsed.as_secs_f64()),
            origin_x: self.dem.bounds.xmin,
            origin_y: self.dem.bounds.ymin,
        })
    }

    /// The center-of-mass records of a run that did not record them.
    fn unwritten_center_of_mass(&self) -> Vec<CenterOfMassResult> {
        vec![CenterOfMassResult::default(); self.settings.max_steps as usize + 1]
    }

    /// The finished run, or ensemble member `member`, for a background save.
    /// Results not yet in [`Self::gpu_cache`] are copied to staging buffers
    /// on the GPU queue, which returns at once; the writer thread waits for
    /// the copies and makes the record, while the next run already starts.
    /// The copies run before anything submitted later, so the next run
    /// cannot change them. A member stages only its own slices, its run info
    /// included (see [`Self::stage_members`]).
    #[cfg(not(target_arch = "wasm32"))]
    async fn stage_run(
        &mut self,
        member: Option<u32>,
        label: &str,
    ) -> Result<data_processor::background_writer::RunData> {
        if self.state < SimulationState::Finished {
            bail!("Run the simulation before saving results");
        }
        let gather: Box<dyn FnOnce() -> Result<Vec<RunRecord>> + Send> = match member {
            None => {
                self.require_single_run("the saved results")?;
                let cache = &self.gpu_cache;
                if cache.peak_velocity.is_some()
                    && cache.peak_flow_thickness.is_some()
                    && cache.center_of_mass.is_some()
                    && cache.particles_mass.is_some()
                {
                    return Ok(self.collect_run(None, label).await?.into());
                }
                let staged = self.orchestrator.stage_buffers(&[
                    BufferName::GridPeakVelocity,
                    BufferName::GridPeakFlowThickness,
                    BufferName::CenterOfMass,
                    BufferName::ParticlesMass,
                ])?;
                let meta = self.run_meta(None, label)?;
                let density = self.settings.density;
                let sim_info = self.sim_info;
                Box::new(move || {
                    staged.wait()?;
                    Ok(vec![meta.record(
                        sim_info,
                        total_mass(&staged.read::<f32>(3)?) / density,
                        staged.read::<f32>(0)?,
                        staged.read::<f32>(1)?,
                        &staged.read::<CenterOfMassResult>(2)?,
                    )])
                })
            }
            Some(member) => self.stage_members(member..member + 1, &[label.to_string()])?,
        };
        Ok(data_processor::background_writer::RunData::Deferred(
            Box::new(move || gather().map_err(|error| format!("{error:#}"))),
        ))
    }

    /// Copies the results of the ensemble members `members` to staging
    /// buffers on the GPU queue, one submission for all of them, and returns
    /// at once; the returned function waits for the copies and makes the
    /// members' records, labelled `labels` (one per member), on any thread.
    /// The copies run before anything submitted later, so the next run
    /// cannot change them.
    #[cfg(not(target_arch = "wasm32"))]
    fn stage_members(
        &self,
        members: std::ops::Range<u32>,
        labels: &[String],
    ) -> Result<Box<dyn FnOnce() -> Result<Vec<RunRecord>> + Send>> {
        if self.state < SimulationState::Finished {
            bail!("Run the simulation before saving results");
        }
        if members.is_empty() || members.end > self.ensemble_size() {
            bail!(
                "Ensemble members {members:?} do not exist; the ensemble has {} members",
                self.ensemble_size()
            );
        }
        if labels.len() != members.len() {
            bail!(
                "{} labels for {} ensemble members",
                labels.len(),
                members.len()
            );
        }
        let metas = members
            .clone()
            .zip(labels)
            .map(|(member, label)| self.run_meta(Some(member), label))
            .collect::<Result<Vec<_>>>()?;
        let cells = self.grid_cells();
        let particles = self.number_particles as usize;
        let records = self.settings.max_steps as usize + 1;
        let center_of_mass = self.orchestrator.enable_center_of_mass;
        let bytes = |count: usize, size: usize| (count * size) as u64;
        let mut slices = vec![
            (BufferName::SimInfo, bytes(1, size_of::<SimInfo>())),
            (BufferName::GridPeakVelocity, bytes(cells, size_of::<f32>())),
            (
                BufferName::GridPeakFlowThickness,
                bytes(cells, size_of::<f32>()),
            ),
            (
                BufferName::ParticlesMass,
                bytes(particles, size_of::<f32>()),
            ),
        ];
        if center_of_mass {
            slices.push((
                BufferName::CenterOfMass,
                bytes(records, size_of::<CenterOfMassResult>()),
            ));
        }
        let staged = self.orchestrator.stage_member_buffers(members, &slices)?;
        let unwritten = (!center_of_mass).then(|| self.unwritten_center_of_mass());
        let density = self.settings.density;
        Ok(Box::new(move || {
            staged.wait()?;
            let sim_info = staged.read::<SimInfo>(0)?;
            metas
                .into_iter()
                .enumerate()
                .map(|(k, meta)| {
                    let records = match &unwritten {
                        Some(records) => records.clone(),
                        None => staged.read_slice::<CenterOfMassResult>(4, k * records, records)?,
                    };
                    Ok(meta.record(
                        sim_info[k],
                        total_mass(&staged.read_slice::<f32>(3, k * particles, particles)?)
                            / density,
                        staged.read_slice::<f32>(1, k * cells, cells)?,
                        staged.read_slice::<f32>(2, k * cells, cells)?,
                        &records,
                    ))
                })
                .collect()
        }))
    }

    /// The settings of ensemble member `member`: the simulation's, with the
    /// member's friction parameters where it has them.
    pub fn member_settings(&self, member: u32) -> Result<SimSettings> {
        let mut settings = self.settings;
        if let Some(parameters) = self.ensemble().get(member as usize) {
            if !parameters.friction_coefficient.is_nan() {
                settings.friction_coefficient = parameters.friction_coefficient;
            }
            if !parameters.drag_coefficient.is_nan() {
                settings.drag_coefficient = parameters.drag_coefficient;
            }
        } else if member >= self.ensemble_size() {
            bail!(
                "Ensemble member {member} does not exist; the ensemble has {} members",
                self.ensemble_size()
            );
        }
        Ok(settings)
    }

    /// Builds an in-memory Zarr store of the current results.
    ///
    /// Used by the browser, which cannot write files itself; the caller is
    /// responsible for persisting the returned entries.
    #[cfg(target_arch = "wasm32")]
    pub async fn export_zarr_entries(&mut self) -> Result<Vec<ZarrEntry>> {
        let run = self.collect_run(None, "").await?;
        let release_areas = self.fetch_release_areas().await?.to_vec();
        Ok(data_processor::zarr_writer::build_result_store(
            &self.site_name(),
            &self.scenario_name(&release_areas),
            &self.dem,
            &release_areas,
            self.outline(),
            &run,
        ))
    }

    /// Native only: appends this run to the Zarr store at
    /// [`Self::output_path`], creating the site (derived from the DEM, see
    /// [`Self::site_name`]) and scenario (derived from the release areas, see
    /// [`Self::scenario_name`]) entries as needed.
    ///
    /// The outline is stored with the scenario when the simulation has one
    /// (see [`SimulationLoadResult::outline_source`]). Returns where the run
    /// was stored.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save(&mut self) -> Result<SavedRun> {
        self.save_labeled("").await
    }

    /// Native only: [`Self::save`] with a label that tells this run apart from
    /// the others of its scenario, e.g. `cma_best` or `predicted`. The store
    /// keeps the labels in the scenario attribute `run_labels`, and the
    /// `run_label` column of each run indexes into it.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_labeled(&mut self, label: &str) -> Result<SavedRun> {
        self.save_run(None, label).await
    }

    /// Native only: [`Self::save_labeled`] of ensemble member `member`, as
    /// a run of its scenario with the member's friction parameters.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_member_labeled(&mut self, member: u32, label: &str) -> Result<SavedRun> {
        self.save_run(Some(member), label).await
    }

    /// Native only: [`Self::save_member_labeled`] to the store at `path`,
    /// see [`Self::save_with_path`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_member_with_path_labeled(
        &mut self,
        member: u32,
        path: &str,
        label: &str,
    ) -> Result<SavedRun> {
        self.use_output_path(path);
        self.save_member_labeled(member, label).await
    }

    /// Native only: saves every member of the finished ensemble as a run of
    /// its scenario, with the member's friction parameters, as one save (see
    /// [`data_processor::output::Output::add_runs`]): the members get
    /// consecutive run ids in member order, and either all of them are
    /// stored or none. Much faster than a [`Self::save_member_labeled`] per
    /// member. `labels` holds one label per member (see
    /// [`Self::save_labeled`]); a single run is an ensemble of one.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_ensemble_labeled(&mut self, labels: &[String]) -> Result<SavedRuns> {
        let gather = self.stage_members(0..self.ensemble_size(), labels)?;
        let runs = gather()?;
        let target = self.save_target().await?;
        let first_run = target.output.add_runs(
            &target.site,
            &target.scenario,
            &self.dem,
            &target.release_area,
            self.outline(),
            &runs,
        )?;
        Ok(SavedRuns {
            store: self.output_path.clone(),
            site: target.site,
            scenario: target.scenario,
            run_ids: first_run..first_run + runs.len() as u64,
        })
    }

    /// Native only: [`Self::save_ensemble_labeled`] to the store at `path`,
    /// see [`Self::save_with_path`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_ensemble_with_path_labeled(
        &mut self,
        path: &str,
        labels: &[String],
    ) -> Result<SavedRuns> {
        self.use_output_path(path);
        self.save_ensemble_labeled(labels).await
    }

    /// Native only: [`Self::save_ensemble_labeled`] in the background, as
    /// [`Self::save_labeled_in_background`]: the results of all members are
    /// copied on the GPU queue in one submission before it returns, and the
    /// writer thread makes the records and writes them as one save.
    /// [`PendingSave::wait_runs`] tells where they were stored.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_ensemble_labeled_in_background(
        &mut self,
        labels: &[String],
    ) -> Result<PendingSave> {
        let gather = self.stage_members(0..self.ensemble_size(), labels)?;
        let run = data_processor::background_writer::RunData::Deferred(Box::new(move || {
            gather().map_err(|error| format!("{error:#}"))
        }));
        self.submit_runs(run, labels.len() as u64).await
    }

    /// Native only: [`Self::save_ensemble_labeled_in_background`] to the
    /// store at `path`, see [`Self::save_with_path`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_ensemble_with_path_labeled_in_background(
        &mut self,
        path: &str,
        labels: &[String],
    ) -> Result<PendingSave> {
        self.use_output_path(path);
        self.save_ensemble_labeled_in_background(labels).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn save_run(&mut self, member: Option<u32>, label: &str) -> Result<SavedRun> {
        let run = self.collect_run(member, label).await?;
        let target = self.save_target().await?;
        let run_id = target.output.add_run(
            &target.site,
            &target.scenario,
            &self.dem,
            &target.release_area,
            self.outline(),
            &run,
        )?;
        Ok(SavedRun {
            store: self.output_path.clone(),
            site: target.site,
            scenario: target.scenario,
            run_id,
        })
    }

    /// Native only: [`Self::save_labeled`] in the background. The results are
    /// copied on the GPU queue before it returns, so the simulation can run
    /// again at once; the writer thread waits for the copies and writes the
    /// store, and [`PendingSave::wait`] tells where the run was stored.
    ///
    /// Runs of one site are written in the order they were queued, runs of
    /// other sites side by side ([`SAVE_THREADS`] threads), which pays off on
    /// network filesystems where every file operation waits for the server.
    /// While [`SAVE_QUEUE`] runs per thread wait to be written, the next call
    /// waits too. [`Self::wait_for_saves`] waits for all queued runs, and so
    /// does dropping the simulation.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_labeled_in_background(&mut self, label: &str) -> Result<PendingSave> {
        self.save_run_in_background(None, label).await
    }

    /// Native only: [`Self::save_labeled_in_background`] of ensemble member
    /// `member` (see [`Self::save_member_labeled`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_member_labeled_in_background(
        &mut self,
        member: u32,
        label: &str,
    ) -> Result<PendingSave> {
        self.save_run_in_background(Some(member), label).await
    }

    /// Native only: [`Self::save_member_labeled_in_background`] to the store
    /// at `path`, see [`Self::save_with_path`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_member_with_path_labeled_in_background(
        &mut self,
        member: u32,
        path: &str,
        label: &str,
    ) -> Result<PendingSave> {
        self.use_output_path(path);
        self.save_member_labeled_in_background(member, label).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn save_run_in_background(
        &mut self,
        member: Option<u32>,
        label: &str,
    ) -> Result<PendingSave> {
        let run = self.stage_run(member, label).await?;
        self.submit_runs(run, 1).await
    }

    /// Queues `count` staged runs of the current scenario on the background
    /// writer.
    #[cfg(not(target_arch = "wasm32"))]
    async fn submit_runs(
        &mut self,
        run: data_processor::background_writer::RunData,
        count: u64,
    ) -> Result<PendingSave> {
        let target = self.save_target().await?;
        let run = data_processor::background_writer::RunToSave {
            output: target.output,
            site: target.site.clone(),
            scenario: target.scenario.clone(),
            dem: self.dem_for_store(),
            release_area: target.release_area,
            outline: self.outline_for_store(),
            run: Some(run),
        };
        let write = self.submit_write(run)?;
        Ok(PendingSave {
            store: self.output_path.clone(),
            site: target.site,
            scenario: target.scenario,
            runs: count,
            write,
        })
    }

    /// Native only: [`Self::save_inputs`] in the background. The release
    /// areas are read from the GPU before it returns; the site and scenario
    /// are written on the writer thread of the site, ahead of the runs of the
    /// site queued after them (see [`Self::save_labeled_in_background`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_inputs_in_background(&mut self) -> Result<PendingInputs> {
        let (release_area, release_hash) = self.release_areas_for_store().await?;
        let site = self.site_name();
        let scenario = self.scenario_name_for_hash(release_hash);
        let inputs = data_processor::background_writer::RunToSave {
            output: self.open_output()?,
            site: site.clone(),
            scenario: scenario.clone(),
            dem: self.dem_for_store(),
            release_area,
            outline: self.outline_for_store(),
            run: None,
        };
        let write = self.submit_write(inputs)?;
        Ok(PendingInputs {
            store: self.output_path.clone(),
            site,
            scenario,
            write,
        })
    }

    /// Native only: [`Self::save_inputs_in_background`] to the store at
    /// `path`, see [`Self::save_with_path`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_inputs_with_path_in_background(
        &mut self,
        path: &str,
    ) -> Result<PendingInputs> {
        self.use_output_path(path);
        self.save_inputs_in_background().await
    }

    /// Queues `write` on the background writer, started on first use.
    #[cfg(not(target_arch = "wasm32"))]
    fn submit_write(
        &mut self,
        write: data_processor::background_writer::RunToSave,
    ) -> Result<data_processor::background_writer::PendingWrite> {
        if self.writer.is_none() {
            self.writer = Some(data_processor::background_writer::BackgroundWriter::new(
                SAVE_THREADS,
                SAVE_QUEUE,
            )?);
        }
        Ok(self.writer.as_ref().expect("set above").submit(write))
    }

    /// The outline as a background save owns it.
    #[cfg(not(target_arch = "wasm32"))]
    fn outline_for_store(&self) -> Option<(Vec<bool>, String)> {
        self.outline()
            .map(|outline| (outline.cells.to_vec(), outline.source.to_string()))
    }

    /// Native only: [`Self::save_labeled_in_background`] to the store at
    /// `path`, see [`Self::save_with_path`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_with_path_labeled_in_background(
        &mut self,
        path: &str,
        label: &str,
    ) -> Result<PendingSave> {
        self.use_output_path(path);
        self.save_labeled_in_background(label).await
    }

    /// Native only: waits until every run queued by
    /// [`Self::save_labeled_in_background`] is written or its save failed.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_for_saves(&self) {
        if let Some(writer) = &self.writer {
            writer.wait();
        }
    }

    /// Opens the store and names the site and scenario a run is saved to.
    #[cfg(not(target_arch = "wasm32"))]
    async fn save_target(&mut self) -> Result<SaveTarget> {
        let (release_area, release_hash) = self.release_areas_for_store().await?;
        let site = self.site_name();
        let scenario = self.scenario_name_for_hash(release_hash);
        Ok(SaveTarget {
            output: self.open_output()?,
            site,
            scenario,
            release_area,
        })
    }

    /// The store at [`Self::output_path`], opened on first use.
    #[cfg(not(target_arch = "wasm32"))]
    fn open_output(&mut self) -> Result<std::sync::Arc<data_processor::output::Output>> {
        if self.output.is_none() {
            let mut output = data_processor::output::Output::new(&self.output_path)?;
            if !self.site_locks {
                output = output.without_site_locks();
            }
            self.output = Some(std::sync::Arc::new(output));
        }
        Ok(self.output.clone().expect("set above"))
    }

    /// Native only: writes the site and scenario that [`Self::save`] would
    /// write to (DEM, release area and outline) without a run, unless the
    /// store has them already. The runs saved later only add their own
    /// chunks, so saving the inputs ahead, e.g. before a calibration searches
    /// the run to keep, takes most files off those saves. Needs no run, only
    /// the release areas: after [`Self::prepare`] or
    /// [`Self::store_initial_state`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_inputs(&mut self) -> Result<SavedInputs> {
        let release_area = self.fetch_release_areas().await?.to_vec();
        let site = self.site_name();
        let scenario = self.scenario_name(&release_area);
        self.open_output()?.add_inputs(
            &site,
            &scenario,
            &self.dem,
            &release_area,
            self.outline(),
        )?;
        Ok(SavedInputs {
            store: self.output_path.clone(),
            site,
            scenario,
        })
    }

    /// Native only: [`Self::save_inputs`] to the store at `path`, see
    /// [`Self::save_with_path`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn save_inputs_with_path(&mut self, path: &str) -> Result<SavedInputs> {
        self.use_output_path(path);
        self.save_inputs().await
    }

    /// Drops the DEM copy of the result stores and the DEM hash, after the
    /// DEM changed.
    fn forget_store_dem(&mut self) {
        self.dem_hash = std::sync::OnceLock::new();
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.store_dem = None;
        }
    }

    /// The DEM as the store reads it, for a save that outlives this borrow:
    /// without the row-oriented copy `data`, which the store does not use.
    #[cfg(not(target_arch = "wasm32"))]
    fn dem_for_store(&mut self) -> std::sync::Arc<Dem> {
        if let Some(dem) = &self.store_dem {
            return dem.clone();
        }
        let dem = &self.dem;
        let dem = std::sync::Arc::new(Dem {
            width: dem.width,
            height: dem.height,
            bounds: dem.bounds.clone(),
            data1d: dem.data1d.clone(),
            data: Vec::new(),
            x: dem.x.clone(),
            y: dem.y.clone(),
            cell_size: dem.cell_size,
            map_factor: dem.map_factor,
            minimum_elevation: dem.minimum_elevation,
            source: dem.source.clone(),
            projection: dem.projection.clone(),
        });
        self.store_dem = Some(dem.clone());
        dem
    }

    /// The release areas the result stores keep and their hash, which names
    /// the scenario. Both are cached until the release areas change, so the
    /// saves of an ensemble neither read them back nor hash them again.
    #[cfg(not(target_arch = "wasm32"))]
    async fn release_areas_for_store(&mut self) -> Result<(std::sync::Arc<[f32]>, u64)> {
        self.fetch_release_areas().await?;
        let release_areas = self.gpu_cache.release_areas.clone().expect("fetched above");
        let hash = *self
            .gpu_cache
            .release_areas_hash
            .get_or_insert_with(|| hash_release_areas(&release_areas));
        Ok((release_areas, hash))
    }

    /// The outline stored with the results, if `roi` is one and still fits
    /// the DEM.
    fn outline(&self) -> Option<Outline<'_>> {
        let source = self.outline_source.as_deref()?;
        (self.roi.len() == self.dem.width * self.dem.height).then_some(Outline {
            cells: &self.roi,
            source,
        })
    }

    /// Name of the adapter the simulation runs on, with its type and backend.
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.orchestrator.adapter.get_info()
    }

    /// Release volume and center-of-mass trajectory of the finished run,
    /// without the grid or per-step trajectory readbacks of a save. Trajectory
    /// metrics come from the already-read final simulation info.
    pub async fn run_summary(&mut self) -> Result<RunSummary> {
        self.require_single_run("the run summary")?;
        if self.state < SimulationState::Finished {
            bail!("Run the simulation before summarizing it");
        }
        let release_volume_m3 = self.get_total_volume().await?;
        Ok(RunSummary {
            release_volume_m3,
            travel_length_2d: self.sim_info.travel_length_2d,
            travel_length_3d: self.sim_info.travel_length_3d,
            travel_vertical_drop: self.sim_info.travel_vertical_drop,
            travel_angle: self.sim_info.travel_angle,
        })
    }

    /// Makes the following runs an ensemble: one member per entry of
    /// `members`, each a run of the DAMPM global model with its friction
    /// coefficient mu and drag coefficient xi (NaN keeps the setting; a
    /// friction map cell overrides both). The members share the DEM, the
    /// terrain analysis and the seeded release and run in the same GPU
    /// dispatches, each with its own grid, particles, time step and stop
    /// criteria, so a member ends as a single run with its parameters would.
    /// An empty list returns to single runs.
    ///
    /// The results of an ensemble are read per member (`*_member` and
    /// `fetch_ensemble_*` methods); the single-run getters refuse them.
    /// Changing the members keeps a stored initial state: restore it with
    /// [`Self::restore_initial_state`] and run.
    pub fn set_ensemble(&mut self, members: Vec<MemberParameters>) -> Result<()> {
        if let Some(bad) = members.iter().find(|member| {
            let mu = member.friction_coefficient;
            !mu.is_nan() && !(mu.is_finite() && mu >= 0.0)
        }) {
            bail!(
                "Friction coefficients must not be negative or infinite, got {}",
                bad.friction_coefficient
            );
        }
        if let Some(bad) = members.iter().find(|member| {
            let xi = member.drag_coefficient;
            !xi.is_nan() && !(xi.is_finite() && xi > 0.0)
        }) {
            bail!(
                "Drag coefficients must be positive and finite, got {}",
                bad.drag_coefficient
            );
        }
        compute_core::check_ensemble_settings(&self.settings, members.len())?;
        self.orchestrator.set_ensemble(members)?;
        self.gpu_cache.reset_simulation_result();
        Ok(())
    }

    /// Members of the ensemble, 1 for a single run (see [`Self::set_ensemble`]).
    pub fn ensemble_size(&self) -> u32 {
        self.orchestrator.ensemble_size()
    }

    /// Friction parameters of the ensemble members; empty for a single run.
    pub fn ensemble(&self) -> &[MemberParameters] {
        self.orchestrator.ensemble()
    }

    /// Errors with a pointer to the member getters when the run was an
    /// ensemble, whose results `what` cannot hold.
    fn require_single_run(&self, what: &str) -> Result<()> {
        let members = self.ensemble_size();
        if members > 1 {
            bail!(
                "The run is an ensemble of {members} members: read {what} per member \
                 (member(k) in Python, the *_member methods in Rust)"
            );
        }
        Ok(())
    }

    /// Errors unless the finished run has an ensemble member `member`.
    fn require_member(&self, member: u32) -> Result<()> {
        if self.state < SimulationState::Finished {
            bail!("Run the simulation before reading its results");
        }
        if member >= self.ensemble_size() {
            bail!(
                "Ensemble member {member} does not exist; the ensemble has {} members",
                self.ensemble_size()
            );
        }
        Ok(())
    }

    fn grid_cells(&self) -> usize {
        self.dem.width * self.dem.height
    }

    /// Run info of every ensemble member, in member order (one entry for a
    /// single run).
    pub async fn fetch_ensemble_sim_info(&self) -> Result<Vec<SimInfo>> {
        self.orchestrator.get_ensemble_sim_info().await
    }

    /// Run info of ensemble member `member`.
    pub async fn fetch_member_sim_info(&self, member: u32) -> Result<SimInfo> {
        self.require_member(member)?;
        self.fetch_ensemble_sim_info()
            .await?
            .get(member as usize)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("SimInfo of ensemble member {member} not found"))
    }

    /// Per-cell peak flow thickness of ensemble member `member`, as
    /// [`Self::fetch_peak_flow_thickness`] of a single run.
    pub async fn fetch_member_peak_flow_thickness(&self, member: u32) -> Result<Vec<f32>> {
        self.require_member(member)?;
        self.orchestrator
            .read_member_buffer(BufferName::GridPeakFlowThickness, member, self.grid_cells())
            .await
    }

    /// Per-cell peak velocity of ensemble member `member`.
    pub async fn fetch_member_peak_velocity(&self, member: u32) -> Result<Vec<f32>> {
        self.require_member(member)?;
        self.orchestrator
            .read_member_buffer(BufferName::GridPeakVelocity, member, self.grid_cells())
            .await
    }

    /// Peak flow thickness of all members, member after member (each
    /// `height * width` cells).
    pub async fn fetch_ensemble_peak_flow_thickness(&self) -> Result<Vec<f32>> {
        self.fetch_ensemble_grid(BufferName::GridPeakFlowThickness)
            .await
    }

    /// Peak velocity of all members, member after member.
    pub async fn fetch_ensemble_peak_velocity(&self) -> Result<Vec<f32>> {
        self.fetch_ensemble_grid(BufferName::GridPeakVelocity).await
    }

    async fn fetch_ensemble_grid(&self, name: BufferName) -> Result<Vec<f32>> {
        if self.state < SimulationState::Finished {
            bail!("Run the simulation before reading its results");
        }
        let mut values: Vec<f32> = self.orchestrator.read_buffer(name).await?;
        values.truncate(self.ensemble_size() as usize * self.grid_cells());
        Ok(values)
    }

    /// Particle xy positions of ensemble member `member`.
    pub async fn fetch_member_particles_position(&self, member: u32) -> Result<Vec<[f32; 2]>> {
        self.require_member(member)?;
        self.orchestrator
            .read_member_buffer(
                BufferName::ParticlesPosition,
                member,
                self.number_particles as usize,
            )
            .await
    }

    /// Particle masses of ensemble member `member`.
    pub async fn fetch_member_particles_mass(&self, member: u32) -> Result<Vec<f32>> {
        self.require_member(member)?;
        self.orchestrator
            .read_member_buffer(
                BufferName::ParticlesMass,
                member,
                self.number_particles as usize,
            )
            .await
    }

    /// Particle states of ensemble member `member` (see [`ParticleState`]).
    pub async fn fetch_member_particles_state(&self, member: u32) -> Result<Vec<u32>> {
        self.require_member(member)?;
        self.orchestrator
            .read_member_buffer(
                BufferName::ParticlesState,
                member,
                self.number_particles as usize,
            )
            .await
    }

    /// Center-of-mass record per step of ensemble member `member`, as
    /// [`Self::fetch_center_of_mass`] of a single run; needs
    /// `enable_center_of_mass`.
    pub async fn fetch_member_center_of_mass(
        &self,
        member: u32,
    ) -> Result<Vec<CenterOfMassResult>> {
        self.require_member(member)?;
        if !self.orchestrator.enable_center_of_mass {
            bail!("The run recorded no center of mass; set enable_center_of_mass to record it");
        }
        self.orchestrator
            .read_member_buffer(
                BufferName::CenterOfMass,
                member,
                self.settings.max_steps as usize + 1,
            )
            .await
    }

    /// [`Self::evaluate`] of ensemble member `member`.
    pub async fn evaluate_member(
        &mut self,
        member: u32,
        min_peak_flow_thickness: f32,
        min_peak_velocity: f32,
    ) -> Result<MassMovementEvaluation> {
        self.require_member(member)?;
        if !self.roi_uploaded {
            bail!("Region of interest must be uploaded before evaluation");
        }
        self.orchestrator
            .evaluate_member(
                &self.settings,
                member,
                min_peak_flow_thickness,
                min_peak_velocity,
            )
            .await
    }

    /// [`Self::run_summary`] of ensemble member `member`: its particle
    /// volume and center-of-mass travel.
    pub async fn member_run_summary(&self, member: u32) -> Result<RunSummary> {
        let sim_info = self.fetch_member_sim_info(member).await?;
        let mass = self.fetch_member_particles_mass(member).await?;
        let mass_total: f64 = mass.iter().map(|&m| f64::from(m)).sum();
        Ok(RunSummary {
            release_volume_m3: mass_total as f32 / self.settings.density,
            travel_length_2d: sim_info.travel_length_2d,
            travel_length_3d: sim_info.travel_length_3d,
            travel_vertical_drop: sim_info.travel_vertical_drop,
            travel_angle: sim_info.travel_angle,
        })
    }

    /// Native only: writes the grid `layer` (`peak_velocity`,
    /// `peak_flow_thickness`, `release_areas`, or with entrainment
    /// `entrainment_depth` and `entrained_depth`) to `path` as an ESRI ASCII grid
    /// georeferenced by the DEM.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn write_asc(&mut self, layer: &str, path: &str) -> Result<()> {
        let data = match layer {
            "peak_velocity" => self.fetch_peak_velocity().await?.clone(),
            "peak_flow_thickness" => self.fetch_peak_flow_thickness().await?.to_vec(),
            "release_areas" => self.fetch_release_areas().await?.to_vec(),
            "entrainment_depth" | "entrained_depth" => {
                if !self.entrainment_enabled() {
                    bail!("Layer \"{layer}\" needs entrainment (DAMPM global model)");
                }
                if layer == "entrainment_depth" {
                    self.fetch_entrainment_depth().await?
                } else {
                    self.fetch_entrained_depth().await?
                }
            }
            _ => bail!(
                "Unknown layer \"{layer}\", expected peak_velocity, peak_flow_thickness, release_areas, entrainment_depth or entrained_depth"
            ),
        };
        data_processor::EsriGrid::from_dem_layer(&self.dem, &data)?
            .to_file(path)
            .map_err(anyhow::Error::msg)
    }

    /// Reads the run info (timestep, dt, stop flags, ...) from the GPU and
    /// stores it in `self.sim_info`.
    pub async fn fetch_sim_info(&mut self) -> Result<SimInfo> {
        self.sim_info = self
            .orchestrator
            .read_buffer::<SimInfo>(BufferName::SimInfo)
            .await?
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("SimInfo buffer was empty"))?;
        Ok(self.sim_info)
    }

    /// Reads the GPU atomic counters.
    pub async fn fetch_atomic_values(&mut self) -> Result<AtomicValues> {
        let atomic_values = self
            .orchestrator
            .read_buffer::<AtomicValues>(BufferName::AtomicValues)
            .await?
            .first()
            .cloned()
            .unwrap_or_default();
        Ok(atomic_values)
    }

    /// Runs the terrain analysis shaders (slope, aspect, curvature, terrain
    /// geometry) and invalidates the whole result cache.
    async fn analyze_terrain(&mut self) -> Result<()> {
        if self.state < SimulationState::DemLoaded {
            bail!("DEM and settings must be loaded before running normals shader");
        }
        self.gpu_cache.reset_all();
        self.ensure_forest_cover().await?;
        self.sync_forest_flag();
        self.sync_friction_map_flag();
        if self.friction_map.is_some()
            && self.settings.sim_model != SimModel::GlobalCartesian.as_int()
        {
            bail!(
                "A friction map needs the {} model, not {}",
                SimModel::GlobalCartesian,
                SimModel::from_int(self.settings.sim_model)
                    .map_or_else(|| self.settings.sim_model.to_string(), |m| m.to_string())
            );
        }
        self.orchestrator
            .run_analyze_terrain(&self.settings, &self.dem)
            .await?;
        self.upload_forest_cover().await?;
        self.upload_friction_map()?;
        self.ensure_entrainment_area().await?;
        self.upload_entrainment_state().await?;
        self.state = SimulationState::TerrainAnalyzed;
        Ok(())
    }

    /// Detects the crown line by running a GPU particle simulation on a copy
    /// of the DEM where the outline is masked out with NaN: particles are
    /// released everywhere outside the outline (minus a one-cell ring, whose
    /// spawn jitter could seed particles inside the mask), slide downslope
    /// with the plain particle model (no curvature, particle interaction,
    /// earth pressure or entrainment) and stop with `out_of_dem_data` set
    /// where the bilinear terrain sampling first blends in the masked cells -
    /// at the latest on the boundary itself. Each stopped particle is
    /// attributed to the outline cell its velocity points into; outline cells
    /// entered by at least `config.min_particles_per_crown_cell` particles
    /// become crown candidates, and candidate components are then filtered
    /// exactly like in the flow-routing method.
    ///
    /// Compared to D8 flow routing, the particles add inertia, so terrain that
    /// only reaches the outline with momentum (through a flat approach or a
    /// counter-slope shoulder) is still detected.
    async fn detect_crown_line_by_particle_simulation(
        &self,
        config: &release_estimation::ReleaseEstimationConfig,
        terrain_metrics: &release_estimation::TerrainMetrics<'_>,
    ) -> Result<release_estimation::CrownDetection> {
        /// Particles per release cell for the detection simulation. Four
        /// entries per crown cell on planar inflow keep the entry counts well
        /// above the threshold while keeping the total particle count
        /// manageable on large tiles.
        const DETECTION_PARTICLES_PER_CELL: u32 = 4;

        // Mask the outline out of the DEM and release everything except a
        // one-cell ring around the outline: a particle crossing into the
        // outline samples a NaN normal, is flagged out_of_dem_data and stops
        // on that cell. The ring stays unreleased because particles spawn
        // with +-0.5 cell jitter - ring cells would seed particles inside the
        // masked outline, where they would count as entries without ever
        // flowing in.
        let number_cells = self.dem.width.saturating_mul(self.dem.height);
        let mut masked_dem = self.dem.data1d.clone();
        let mut detection_release = vec![0.0f32; number_cells];
        for idx in 0..number_cells {
            if self.roi[idx] {
                masked_dem[idx] = f32::NAN;
                continue;
            }
            let adjacent_to_outline = release_estimation::any_neighbor_is(
                idx,
                self.dem.width,
                self.dem.height,
                &self.roi,
            );
            if !adjacent_to_outline {
                detection_release[idx] = 1.0;
            }
        }

        let mut settings = Settings::default();
        // independent sliding blocks without grid coupling trace the flow paths
        settings.sim_model = Some(SimModel::SlidingBlock);
        settings.max_steps = Some(self.settings.max_steps);
        settings.released_particles_per_cell = Some(DETECTION_PARTICLES_PER_CELL);
        settings.enable_curvature = Some(false);
        settings.enable_particle_interaction = Some(false);
        settings.enable_earth_pressure_coefficient = Some(false);
        settings.enable_entrainment = Some(false);

        let mut detection_sim = Simulation::new().await?;
        detection_sim.create(settings).await?;
        // keep the plain random particle placement so the entry counts stay
        // comparable with the tuned crown line thresholds
        detection_sim.particle_placement = ParticlePlacement::Random;
        detection_sim.set_dem(
            &masked_dem,
            self.dem.width,
            self.dem.height,
            self.dem.cell_size,
        )?;
        detection_sim.set_roi(&vec![true; masked_dem.len()])?;
        detection_sim.set_release_areas(&detection_release)?;
        detection_sim.run().await?;

        let sim_info = detection_sim.fetch_sim_info().await?;
        if sim_info.stop_reason().is_none() {
            warn!(
                "The crown line detection run reached max_steps before the flow stopped; the \
                 crown line may miss cells. Increase max_steps"
            );
        }

        let positions = detection_sim.fetch_particles_position().await?.clone();
        let velocities = detection_sim.fetch_particles_velocity().await?.clone();
        let states = detection_sim.fetch_particles_state().await?.clone();
        let mut counts = vec![0u32; number_cells];
        let mut entered = 0usize;
        for ((state, position), velocity) in
            states.iter().zip(positions.iter()).zip(velocities.iter())
        {
            if !state.out_of_dem_data {
                continue;
            }
            // the NaN normals reach past the unreleased ring, so particles
            // spawned next to it stop before they move; they would have
            // started downslope
            let mut direction = *velocity;
            if direction == [0.0, 0.0] {
                let cell_x = (position[0] / self.dem.cell_size).floor();
                let cell_y = (position[1] / self.dem.cell_size).floor();
                if cell_x >= 0.0
                    && cell_y >= 0.0
                    && (cell_x as usize) < self.dem.width
                    && (cell_y as usize) < self.dem.height
                {
                    let idx = cell_y as usize * self.dem.width + cell_x as usize;
                    direction = [
                        -terrain_metrics.gradient_x[idx],
                        -terrain_metrics.gradient_y[idx],
                    ];
                }
            }
            if let Some(idx) = release_estimation::entry_cell(
                *position,
                direction,
                &self.roi,
                self.dem.width,
                self.dem.height,
                self.dem.cell_size,
            ) {
                counts[idx] += 1;
                entered += 1;
            }
        }
        if entered == 0 {
            bail!("No particle of the crown line detection run reached the outline");
        }
        debug!(
            "Crown line detection: {entered} of {} particles entered the outline",
            positions.len()
        );

        release_estimation::crown_line_from_particle_counts_with_terrain_metrics(
            &counts,
            &self.dem,
            &self.roi,
            config,
            terrain_metrics,
        )
    }

    /// Determines the release areas and returns the number of release cells.
    ///
    /// Sources are tried in priority order: a release-area file
    /// (`release_areas_path`; shapefiles are rasterized onto the DEM), a
    /// directly set array
    /// ([`Self::set_release_areas`]), crown-line estimation from the outline
    /// (`release_area_fraction`, also fills [`Self::crown_line`]), and finally
    /// automatic computation from roughness and slope thresholds on the GPU.
    /// `release_thickness` or `release_swe / density` replaces the thickness
    /// of every release cell; if neither is set, sources without a thickness
    /// of their own get
    /// [`compute_core::DEFAULT_RELEASE_THICKNESS`].
    /// Fixes [`Self::number_particles`] and moves the state to
    /// [`SimulationState::ReleaseAreasComputed`].
    async fn load_release_areas(&mut self) -> Result<u32> {
        if self.state < SimulationState::TerrainAnalyzed {
            bail!("Terrain must be analyzed before loading release areas");
        }
        self.orchestrator
            .write_buffer(BufferName::SimSettings, self.settings.as_bytes())
            .await?;

        self.gpu_cache.clear_release_areas();
        self.gpu_cache.reset_simulation_result();
        let number_release_cells = match &self.release_areas_path {
            Some(path) => {
                info!("Loading the release areas from {path}");
                let release_areas = data_processor::load_release_areas(
                    path,
                    &self.dem,
                    self.settings.release_thickness_or_default(),
                )
                .await
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
                self.release_thickness_in_file = release_areas.thickness_from_file;
                let data = if release_areas.thickness_from_file {
                    self.override_release_thickness(&release_areas.thickness)
                } else {
                    release_areas.thickness
                };
                self.validate_release_areas_len(&data)?;
                self.orchestrator
                    .write_buffer(BufferName::ReleaseAreas, &data)
                    .await?;
                data.iter()
                    .filter(|&&x| x > compute_core::RELEASE_THICKNESS_THRESHOLD)
                    .count() as u32
            }
            None => match &self.release_areas_array {
                Some(data) => {
                    debug!("Using the release areas of the given array");
                    self.validate_release_areas_len(data)?;
                    let data = self.override_release_thickness(data);
                    self.orchestrator
                        .write_buffer(BufferName::ReleaseAreas, &data)
                        .await?;
                    data.iter()
                        .filter(|&&x| x > compute_core::RELEASE_THICKNESS_THRESHOLD)
                        .count() as u32
                }
                None => match self.release_area_fraction {
                    Some(fraction) => {
                        info!(
                            "Estimating the release areas from the crown line (fraction \
                             {fraction:.2}, method {}, fill {})",
                            self.crown_line_method, self.release_fill_method
                        );
                        let defaults = release_estimation::ReleaseEstimationConfig::default();
                        let config = release_estimation::ReleaseEstimationConfig {
                            fraction,
                            release_thickness: self.settings.release_thickness_or_default(),
                            crown_exit_distance: self
                                .crown_line_exit_distance
                                .unwrap_or(defaults.crown_exit_distance),
                            crown_elevation_band: self
                                .crown_elevation_band
                                .unwrap_or(defaults.crown_elevation_band),
                            min_particles_per_crown_cell: self
                                .min_particles_per_crown_cell
                                .unwrap_or(defaults.min_particles_per_crown_cell),
                            expected_crown_slope_range: (
                                self.settings.min_slope_angle,
                                self.settings.max_slope_angle,
                            ),
                            min_crown_slope_deg: self.settings.min_slope_angle,
                            fill_method: self.release_fill_method,
                            slope_weight: self
                                .release_slope_weight
                                .unwrap_or(defaults.slope_weight),
                            slope_peak_deg: self
                                .release_slope_peak
                                .unwrap_or(defaults.slope_peak_deg),
                            slope_width_deg: self
                                .release_slope_width
                                .unwrap_or(defaults.slope_width_deg),
                            slope_smoothing_length: self
                                .release_slope_smoothing_length
                                .unwrap_or(defaults.slope_smoothing_length),
                            ..defaults
                        };
                        // the threshold classification on the GPU marks every
                        // outline cell that could release; the crown line then
                        // picks the cells that actually did
                        self.orchestrator
                            .run_compute_roughness(&self.settings)
                            .await?;
                        let number_potential = self
                            .orchestrator
                            .run_compute_release_areas(&self.settings, &self.roi)
                            .await?;
                        let potential: Vec<bool> = self
                            .orchestrator
                            .read_buffer::<f32>(BufferName::ReleaseAreas)
                            .await?
                            .iter()
                            .map(|&thickness| thickness > compute_core::RELEASE_THICKNESS_THRESHOLD)
                            .collect();
                        let slope_angles = self.fetch_slope_angle().await?.to_vec();
                        let (gradient_x, gradient_y) = self.terrain_gradient().await?;
                        let terrain_metrics = release_estimation::TerrainMetrics {
                            slope_angles: &slope_angles,
                            gradient_x: &gradient_x,
                            gradient_y: &gradient_y,
                        };
                        debug!(
                            "Potential release areas: {number_potential} of {} outline cells",
                            self.roi.iter().filter(|&&inside| inside).count()
                        );
                        let detection = match self.crown_line_method {
                            CrownLineMethod::FlowRouting => {
                                release_estimation::detect_crown_line_with_terrain_metrics(
                                    &self.dem,
                                    &self.roi,
                                    &config,
                                    &terrain_metrics,
                                )?
                            }
                            CrownLineMethod::ParticleSimulation => {
                                // Box::pin breaks the future type recursion:
                                // run() -> load_release_areas() -> here -> run()
                                // (the nested simulation is a separate instance,
                                // so the indirection is purely a type-level fix)
                                Box::pin(self.detect_crown_line_by_particle_simulation(
                                    &config,
                                    &terrain_metrics,
                                ))
                                .await?
                            }
                            CrownLineMethod::GradientStep => {
                                release_estimation::detect_crown_line_by_gradient_step_with_terrain_metrics(
                                    &self.dem,
                                    &self.roi,
                                    &config,
                                    &terrain_metrics,
                                )?
                            }
                        };
                        let estimate = release_estimation::estimate_release_areas_with_crown_and_terrain_metrics(
                            &self.dem,
                            &self.roi,
                            Some(&potential),
                            &detection,
                            &config,
                            &terrain_metrics,
                        )?;
                        self.crown_line = estimate.crown_line;
                        self.crown_candidates = estimate.crown_candidates;
                        self.potential_release_areas = potential;
                        self.orchestrator
                            .write_buffer(BufferName::ReleaseAreas, &estimate.release_areas)
                            .await?;
                        estimate.number_release_cells as u32
                    }
                    None => {
                        info!("Estimating the release areas from the terrain");
                        self.orchestrator
                            .run_compute_roughness(&self.settings)
                            .await?;
                        self.orchestrator
                            .run_compute_release_areas(&self.settings, &self.roi)
                            .await?
                    }
                },
            },
        };
        let number_release_cells = self
            .drop_invalid_release_cells(number_release_cells)
            .await?;
        self.number_particles = checked_particle_count(
            number_release_cells,
            self.settings.released_particles_per_cell,
        )?;
        self.state = SimulationState::ReleaseAreasComputed;
        info!(
            "Release area: {} of {} cells ({:.1} %)",
            number_release_cells,
            self.dem.width * self.dem.height,
            (number_release_cells as f64 / (self.dem.width * self.dem.height) as f64 * 100.0)
        );
        Ok(number_release_cells)
    }

    /// Removes the release cells the particle seeding cannot turn into a
    /// finite mass and returns the number of release cells left.
    ///
    /// The seeding divides the thickness by the cosine of the slope, so a
    /// cell with a non-finite thickness, or one without elevation data or
    /// next to it (NaN slope), would give its particles a NaN mass. Such
    /// cells are set to 0 in the release areas buffer.
    async fn drop_invalid_release_cells(&mut self, number_release_cells: u32) -> Result<u32> {
        let release_areas: Vec<f32> = self
            .orchestrator
            .read_buffer(BufferName::ReleaseAreas)
            .await?;
        // read past the GPU cache, which callers expect to stay empty until
        // they fetch results themselves
        let slope_angle: Vec<f32> = match &self.gpu_cache.slope_angle {
            Some(slope_angle) => slope_angle.clone(),
            None => {
                self.orchestrator
                    .read_buffer(BufferName::SlopeAngle)
                    .await?
            }
        };
        let (cleaned, dropped) = without_invalid_release_cells(&release_areas, &slope_angle);
        if dropped == 0 {
            return Ok(number_release_cells);
        }
        warn!(
            "Removed {dropped} release cells without valid terrain (missing elevation data \
             or a non-finite thickness); they would release no finite mass"
        );
        self.orchestrator
            .write_buffer(BufferName::ReleaseAreas, &cleaned)
            .await?;
        Ok(cleaned
            .iter()
            .filter(|&&thickness| thickness > compute_core::RELEASE_THICKNESS_THRESHOLD)
            .count() as u32)
    }

    /// The release cells of a file or array with the thickness of the
    /// settings, if set.
    fn override_release_thickness(&self, release_areas: &[f32]) -> Vec<f32> {
        let Some(thickness) = self.settings.release_thickness_override() else {
            return release_areas.to_vec();
        };
        info!("release_thickness ({thickness} m) replaces the thickness of the release areas");
        release_areas
            .iter()
            .map(|&cell| {
                if cell > compute_core::RELEASE_THICKNESS_THRESHOLD {
                    thickness
                } else {
                    cell
                }
            })
            .collect()
    }

    fn validate_release_areas_len(&self, release_areas: &[f32]) -> Result<()> {
        let expected_len = self
            .dem
            .width
            .checked_mul(self.dem.height)
            .ok_or_else(|| anyhow::anyhow!("DEM dimensions overflow usize"))?;
        if release_areas.len() != expected_len {
            bail!(
                "Release areas array length ({}) does not match DEM dimensions ({}x{}={})",
                release_areas.len(),
                self.dem.width,
                self.dem.height,
                expected_len
            );
        }
        Ok(())
    }

    /// Seeds the particles inside the release areas on the GPU; requires the
    /// release areas to be computed and at least one release cell.
    async fn initialize_particles(&mut self) -> Result<()> {
        if self.state < SimulationState::ReleaseAreasComputed {
            bail!("Release areas must be computed before initializing particles");
        }
        if self.number_particles == 0 {
            bail!("The release areas contain no cells, so there are no particles to seed");
        }
        self.gpu_cache.reset_simulation_result();
        // the kept initial state was taken from the particles of the previous
        // seeding, which this one replaces
        self.initial_state = None;
        // set parameters that depend on the number of particles
        self.orchestrator
            .run_initialize_particles(
                &self.settings,
                self.number_particles,
                self.particle_placement,
            )
            .await?;
        self.state = SimulationState::ParticlesInitialized;
        Ok(())
    }

    /// Advances the particle simulation. Requires [`Simulation::prepare`] first, and unlike
    /// [`Simulation::run`] it leaves the existing GPU buffers in place so anything already
    /// bound to them stays valid.
    pub async fn compute_particles(&mut self) -> Result<()> {
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Particles must be initialized before running particle simulation");
        }
        self.gpu_cache.reset_simulation_result();
        self.orchestrator
            .run_sim(
                &self.settings,
                self.number_particles,
                self.dem.minimum_elevation,
            )
            .await?;
        self.sim_info = self.fetch_sim_info().await?;
        self.state = SimulationState::Finished;
        debug!(
            "GPU memory in use: {:.1} MB",
            self.orchestrator.resources.get_total_allocated_memory_mb()
        );
        Ok(())
    }

    async fn get_texture_data<T: bytemuck::Pod + Send + Sync>(
        &self,
        name: TextureName,
    ) -> Result<TextureRgba<T>> {
        Ok(TextureRgba::from(
            self.orchestrator.read_texture(name).await?,
        ))
    }

    /// Per-cell terrain roughness from terrain analysis.
    pub async fn fetch_roughness(&mut self) -> Result<&Vec<f32>> {
        if self.state < SimulationState::ReleaseAreasComputed {
            bail!("Release areas must be computed before reading roughness texture");
        }
        if self.gpu_cache.roughness.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.roughness =
                Some(self.orchestrator.read_buffer(BufferName::Roughness).await?);
        }
        Ok(self.gpu_cache.roughness.as_ref().unwrap())
    }

    /// Per-cell maximum flow thickness over the whole run; requires
    /// [`SimulationState::Finished`].
    pub async fn fetch_peak_flow_thickness(&mut self) -> Result<&[f32]> {
        self.require_single_run("the peak flow thickness")?;
        if self.state < SimulationState::Finished {
            bail!("Simulation must be finished before reading peak flow thickness buffer");
        }
        if self.gpu_cache.peak_flow_thickness.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.peak_flow_thickness = Some(
                self.orchestrator
                    .read_buffer(BufferName::GridPeakFlowThickness)
                    .await?,
            );
        }
        Ok(self.gpu_cache.peak_flow_thickness.as_deref().unwrap())
    }

    /// Per-cell slope angle in degrees from terrain analysis.
    pub async fn fetch_slope_angle(&mut self) -> Result<&[f32]> {
        if self.state < SimulationState::TerrainAnalyzed {
            bail!("Terrain metrics must be computed before reading slope texture");
        }
        if self.gpu_cache.slope_angle.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.slope_angle = Some(
                self.orchestrator
                    .read_buffer(BufferName::SlopeAngle)
                    .await?,
            );
        }
        Ok(self.gpu_cache.slope_angle.as_deref().unwrap())
    }

    /// Per-cell slope aspect from terrain analysis: the direction the slope
    /// faces (downhill) in degrees clockwise from north, -1 on flat cells.
    pub async fn fetch_slope_aspect(&mut self) -> Result<&[f32]> {
        if self.state < SimulationState::TerrainAnalyzed {
            bail!("Terrain metrics must be computed before reading slope aspect texture");
        }
        if self.gpu_cache.slope_aspect.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.slope_aspect = Some(
                self.orchestrator
                    .read_buffer(BufferName::SlopeAspect)
                    .await?,
            );
        }
        Ok(self.gpu_cache.slope_aspect.as_deref().unwrap())
    }

    /// Terrain geometry texture: surface normals (curvilinear metric terms
    /// `l_x`, `l_y`, Jacobian) in RGB and the projected gravity y component
    /// in A.
    async fn fetch_terrain_geometry_texture(&mut self) -> Result<&TextureRgba<f32>> {
        if self.state < SimulationState::TerrainAnalyzed {
            bail!("Terrain geometry must be computed before reading terrain geometry texture");
        }
        if self.gpu_cache.terrain_geometry.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.terrain_geometry =
                Some(self.get_texture_data(TextureName::TerrainGeometry).await?);
        }
        Ok(self.gpu_cache.terrain_geometry.as_ref().unwrap())
    }
    /// Curvature texture: `k_xx` in R, `k_yy` in G, `k_xy` in B and the
    /// projected gravity x component in A.
    pub async fn fetch_terrain_curvature(&mut self) -> Result<&TextureRgba<f32>> {
        if self.state < SimulationState::TerrainAnalyzed {
            bail!("Terrain curvature must be computed before reading terrain curvature texture");
        }
        if self.gpu_cache.curvature.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.curvature = Some(self.get_texture_data(TextureName::Curvature).await?);
        }
        Ok(self.gpu_cache.curvature.as_ref().unwrap())
    }

    /// Slope-projected gravity components `(g_x, g_y)` per cell for curvilinear models.
    pub async fn get_slope_gravity(&mut self) -> Result<(Vec<f32>, Vec<f32>)> {
        let g_x = self.fetch_terrain_curvature().await?.a.clone();
        let g_y = self.fetch_terrain_geometry_texture().await?.a.clone();
        Ok((g_x, g_y))
    }

    /// Terrain curvature components `(k_xx, k_yy, k_xy)` per cell.
    pub async fn get_curvature(&mut self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let k_x = self.fetch_terrain_curvature().await?.r.clone();
        let k_y = self.fetch_terrain_curvature().await?.g.clone();
        let k_xy = self.fetch_terrain_curvature().await?.b.clone();
        Ok((k_x, k_y, k_xy))
    }

    /// Elevation gradient `(dz/dx, dz/dy)` per meter, recovered from the
    /// terrain analysis textures.
    async fn terrain_gradient(&mut self) -> Result<(Vec<f32>, Vec<f32>)> {
        const GRAVITY: f32 = 9.81;
        if self.settings.sim_model == SimModel::Curvilinear.as_int() {
            // metric terms l = sqrt(1 + dz^2) lose the sign; the slope-parallel
            // gravity g = -GRAVITY * dz / l restores it
            let g_x = self.fetch_terrain_curvature().await?.a.clone();
            let geometry = self.fetch_terrain_geometry_texture().await?;
            let gradient_x = geometry
                .r
                .iter()
                .zip(&g_x)
                .map(|(l_x, g_x)| -g_x * l_x / GRAVITY)
                .collect();
            let gradient_y = geometry
                .g
                .iter()
                .zip(&geometry.a)
                .map(|(l_y, g_y)| -g_y * l_y / GRAVITY)
                .collect();
            return Ok((gradient_x, gradient_y));
        }
        // surface normal n = (-dz/dx, -dz/dy, 1) / |...|
        let geometry = self.fetch_terrain_geometry_texture().await?;
        let gradient_x = geometry
            .r
            .iter()
            .zip(&geometry.b)
            .map(|(n_x, n_z)| -n_x / n_z)
            .collect();
        let gradient_y = geometry
            .g
            .iter()
            .zip(&geometry.b)
            .map(|(n_y, n_z)| -n_y / n_z)
            .collect();
        Ok((gradient_x, gradient_y))
    }

    /// First channel of the terrain geometry texture: surface normal x
    /// component (curvilinear metric term `l_x`).
    pub async fn get_terrain_geometry_x(&mut self) -> Result<Vec<f32>> {
        Ok(self.fetch_terrain_geometry_texture().await?.r.clone())
    }

    /// Second channel of the terrain geometry texture: surface normal y
    /// component (curvilinear metric term `l_y`).
    pub async fn get_terrain_geometry_y(&mut self) -> Result<Vec<f32>> {
        Ok(self.fetch_terrain_geometry_texture().await?.g.clone())
    }

    /// Third channel of the terrain geometry texture: surface normal z
    /// component (curvilinear Jacobian).
    pub async fn get_terrain_geometry_z(&mut self) -> Result<Vec<f32>> {
        Ok(self.fetch_terrain_geometry_texture().await?.b.clone())
    }

    /// Per-cell release thickness in effect for this run (loaded from file,
    /// set directly, estimated or computed); requires
    /// [`SimulationState::ReleaseAreasComputed`].
    pub async fn fetch_release_areas(&mut self) -> Result<&[f32]> {
        if self.state < SimulationState::ReleaseAreasComputed {
            bail!("Release areas must be computed before reading release areas texture");
        }
        if self.gpu_cache.release_areas.is_none() {
            self.gpu_cache.read_count += 1;
            let release_areas: Vec<f32> = self
                .orchestrator
                .read_buffer(BufferName::ReleaseAreas)
                .await?;
            self.gpu_cache.release_areas = Some(release_areas.into());
            self.gpu_cache.release_areas_hash = None;
        }
        Ok(self.gpu_cache.release_areas.as_deref().unwrap())
    }

    /// Mean slope angle, maximum slope angle, mean aspect and mean elevation of
    /// the release cells in effect for this run; requires [`SimulationState::ReleaseAreasComputed`].
    pub async fn release_area_terrain(&mut self) -> Result<ReleaseAreaTerrain> {
        let release_areas = self.fetch_release_areas().await?.to_vec();
        let slope_angle = self.fetch_slope_angle().await?.to_vec();
        let slope_aspect = self.fetch_slope_aspect().await?.to_vec();
        Ok(mean_release_terrain(
            &release_areas,
            &slope_angle,
            &slope_aspect,
            &self.dem.data1d,
            self.dem.width,
            self.dem.height,
        ))
    }

    /// Per-cell maximum flow velocity over the whole run; requires
    /// [`SimulationState::Finished`].
    pub async fn fetch_peak_velocity(&mut self) -> Result<&Vec<f32>> {
        self.require_single_run("the peak velocity")?;
        if self.state < SimulationState::Finished {
            bail!("Simulation must be finished before reading peak velocity");
        }
        if self.gpu_cache.peak_velocity.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.peak_velocity = Some(
                self.orchestrator
                    .read_buffer(BufferName::GridPeakVelocity)
                    .await?,
            );
        }
        Ok(self.gpu_cache.peak_velocity.as_ref().unwrap())
    }

    /// Per-step trajectory record of a randomly tracked particle.
    /// velocity, position, dt, uv, travel distances and CFL numbers, one
    /// entry per completed step. Requires [`SimulationState::Finished`] and
    /// the `enable_timestep_data` setting.
    pub async fn fetch_timestep_data(&mut self) -> Result<&TimestepData> {
        if self.state < SimulationState::Finished {
            bail!("Simulation must run and be finished before reading timestep data");
        }
        if !SimFlags::from_u32(self.settings.flags).is_timestep_data_enabled() {
            bail!("The run recorded no timestep data; set enable_timestep_data to record it");
        }
        if self.gpu_cache.timestep_data.is_none() {
            self.gpu_cache.read_count += 1;
            let full_data = self
                .orchestrator
                .read_buffer(BufferName::TimestepData)
                .await?;

            let data_aos: Vec<_> = full_data.into_iter().step_by(3).collect();

            self.gpu_cache.timestep_data = Some(TimestepData::from_aos(
                &data_aos,
                self.settings.cell_size,
                self.sim_info.timestep as usize,
            ));
        }
        Ok(self.gpu_cache.timestep_data.as_ref().unwrap())
    }

    /// Particle xy positions, flattened as `[x0, y0, x1, y1, ...]`.
    pub async fn fetch_particles_position(&mut self) -> Result<&Vec<[f32; 2]>> {
        self.require_single_run("the particle positions")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading particles");
        }
        if self.gpu_cache.particles_position.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.particles_position = Some(
                self.orchestrator
                    .read_buffer(BufferName::ParticlesPosition)
                    .await?,
            );
        }
        Ok(self.gpu_cache.particles_position.as_ref().unwrap())
    }

    /// Particle horizontal velocities, stored as `[vx, vy]` pairs.
    pub async fn fetch_particles_velocity(&mut self) -> Result<&Vec<[f32; 2]>> {
        self.require_single_run("the particle velocities")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading particles");
        }
        if self.gpu_cache.particles_velocity.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.particles_velocity = Some(
                self.orchestrator
                    .read_buffer(BufferName::ParticlesVelocity)
                    .await?,
            );
        }
        Ok(self.gpu_cache.particles_velocity.as_ref().unwrap())
    }

    /// Particle vertical velocities. Curvilinear velocities are reconstructed
    /// tangent to the bed; MPMDAC still returns a synthetic zero component. The
    /// terrain-following model has no vertical velocity, asking for it is an error.
    pub async fn fetch_particles_velocity_z(&mut self) -> Result<&Vec<f32>> {
        self.require_single_run("the particle velocities")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading particles");
        }
        if self.settings.sim_model == SimModel::TerrainFollowing.as_int() {
            bail!(
                "The terrain-following model has no vertical velocity: particle velocities \
                 are 2D vectors in the surface plane, use the DAMPM global model for a z component"
            );
        }
        if self.gpu_cache.particles_velocity_z.is_none() {
            self.gpu_cache.read_count += 1;
            if self.settings.sim_model == SimModel::MpmDaC.as_int() {
                self.gpu_cache.particles_velocity_z =
                    Some(vec![0.0; self.number_particles as usize]);
            } else {
                self.gpu_cache.particles_velocity_z = Some(
                    self.orchestrator
                        .read_buffer(BufferName::ParticlesVelocityZ)
                        .await?,
                );
            }
        }
        Ok(self.gpu_cache.particles_velocity_z.as_ref().unwrap())
    }

    /// Per-particle mass.
    pub async fn fetch_particles_mass(&mut self) -> Result<&Vec<f32>> {
        self.require_single_run("the particle masses")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading particles");
        }
        if self.gpu_cache.particles_mass.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.particles_mass = Some(
                self.orchestrator
                    .read_buffer(BufferName::ParticlesMass)
                    .await?,
            );
        }
        Ok(self.gpu_cache.particles_mass.as_ref().unwrap())
    }

    /// Per-cell deposited mass in kg. The buffers reflect the
    /// p2g deposit of the most recently completed step, i.e. the mass field
    /// the grid physics pass consumed.
    pub async fn fetch_grid_mass(&mut self) -> Result<&Vec<f32>> {
        self.require_single_run("the grid mass")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading grid buffers");
        }
        if self.gpu_cache.grid_mass.is_none() {
            self.gpu_cache.read_count += 1;
            let mass = if self.orchestrator.has_float32_atomic() {
                self.orchestrator
                    .read_buffer::<f32>(BufferName::GridMass)
                    .await?
            } else {
                // the adaptive range the grid was quantized with
                let mass_factor = self
                    .orchestrator
                    .get_sim_info()
                    .await?
                    .mass_factor(&self.settings);
                self.orchestrator
                    .read_buffer::<u32>(BufferName::GridMass)
                    .await?
                    .iter()
                    .map(|mass| *mass as f32 / mass_factor)
                    .collect()
            };
            self.gpu_cache.grid_mass = Some(mass);
        }
        Ok(self.gpu_cache.grid_mass.as_ref().unwrap())
    }

    /// Per-cell deposited momentum in kg m/s on every GPU, as `u, v` pairs.
    pub async fn fetch_grid_momentum(&mut self) -> Result<&Vec<f32>> {
        self.require_single_run("the grid momentum")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading grid buffers");
        }
        if self.gpu_cache.grid_momentum.is_none() {
            self.gpu_cache.read_count += 1;
            let momentum = if self.orchestrator.has_float32_atomic() {
                self.orchestrator
                    .read_buffer::<f32>(BufferName::GridMomentum)
                    .await?
            } else {
                // the adaptive range the grid was quantized with
                let momentum_factor = self
                    .orchestrator
                    .get_sim_info()
                    .await?
                    .momentum_factor(&self.settings);
                self.orchestrator
                    .read_buffer::<i32>(BufferName::GridMomentum)
                    .await?
                    .iter()
                    .map(|momentum| *momentum as f32 / momentum_factor)
                    .collect()
            };
            self.gpu_cache.grid_momentum = Some(momentum);
        }
        Ok(self.gpu_cache.grid_momentum.as_ref().unwrap())
    }

    /// Per-cell deposited vertical momentum in kg m/s of the DAMPM global
    /// model; zero for every other model (reset_grid clears it each step).
    pub async fn fetch_grid_momentum_z(&mut self) -> Result<&Vec<f32>> {
        self.require_single_run("the grid momentum")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading grid buffers");
        }
        if self.gpu_cache.grid_momentum_z.is_none() {
            self.gpu_cache.read_count += 1;
            let momentum = if self.orchestrator.has_float32_atomic() {
                self.orchestrator
                    .read_buffer::<f32>(BufferName::GridMomentumZ)
                    .await?
            } else {
                // the adaptive range the grid was quantized with
                let momentum_factor = self
                    .orchestrator
                    .get_sim_info()
                    .await?
                    .momentum_factor(&self.settings);
                self.orchestrator
                    .read_buffer::<i32>(BufferName::GridMomentumZ)
                    .await?
                    .iter()
                    .map(|momentum| *momentum as f32 / momentum_factor)
                    .collect()
            };
            self.gpu_cache.grid_momentum_z = Some(momentum);
        }
        Ok(self.gpu_cache.grid_momentum_z.as_ref().unwrap())
    }

    /// Per-particle elevation values.
    pub async fn fetch_particles_elevation(&mut self) -> Result<&Vec<f32>> {
        self.require_single_run("the particle elevations")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading particles");
        }
        if self.gpu_cache.particles_elevation.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.particles_elevation = Some(
                self.orchestrator
                    .read_buffer(BufferName::ParticlesElevation)
                    .await?,
            );
        }
        Ok(self.gpu_cache.particles_elevation.as_ref().unwrap())
    }

    /// Decoded per-particle [`ParticleState`] (moving/stopped flags and the
    /// timestep at which each particle stopped).
    pub async fn fetch_particles_state(&mut self) -> Result<&Vec<ParticleState>> {
        self.require_single_run("the particle states")?;
        if self.state < SimulationState::ParticlesInitialized {
            bail!("Simulation must be initialized before reading particles");
        }
        if self.gpu_cache.particles_stopped.is_none() {
            self.gpu_cache.read_count += 1;
            let raw_states = self
                .orchestrator
                .read_buffer::<u32>(BufferName::ParticlesState)
                .await?;
            self.gpu_cache.particles_stopped =
                Some(raw_states.into_iter().map(ParticleState::from).collect());
        }
        Ok(self.gpu_cache.particles_stopped.as_ref().unwrap())
    }

    /// Convenience: fetches position, velocity, mass, elevation and state in
    /// one go.
    pub async fn fetch_particles_all(&mut self) -> Result<()> {
        self.fetch_particles_position().await?;
        self.fetch_particles_velocity().await?;
        self.fetch_particles_mass().await?;
        self.fetch_particles_elevation().await?;
        self.fetch_particles_state().await?;
        Ok(())
    }

    /// Raw center-of-mass record per step (`com_x`, `com_y`, elevation, total
    /// mass); requires simulation to be finished.
    pub async fn fetch_center_of_mass(&mut self) -> Result<&Vec<CenterOfMassResult>> {
        self.require_single_run("the center of mass")?;
        if self.state < SimulationState::Finished {
            bail!("Simulation must be finished before reading center of mass");
        }
        if self.gpu_cache.center_of_mass.is_none() {
            self.gpu_cache.read_count += 1;
            self.gpu_cache.center_of_mass = Some(
                self.orchestrator
                    .read_buffer(BufferName::CenterOfMass)
                    .await?,
            );
        }
        Ok(self.gpu_cache.center_of_mass.as_ref().unwrap())
    }

    /// `(x, y, elevation)` vectors derived from [`Self::fetch_center_of_mass`],
    /// with non-finite records filtered out.
    pub async fn get_center_of_mass(&mut self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let center_of_mass = self.fetch_center_of_mass().await?;
        let mut x: Vec<f32> = Vec::with_capacity(center_of_mass.len());
        let mut y: Vec<f32> = Vec::with_capacity(center_of_mass.len());
        let mut z: Vec<f32> = Vec::with_capacity(center_of_mass.len());
        for com in center_of_mass.iter() {
            let com_x = com.com_x;
            let com_y = com.com_y;
            let elevation = com.elevation;
            if com_x.is_finite() && com_y.is_finite() && elevation.is_finite() {
                x.push(com_x);
                y.push(com_y);
                z.push(elevation);
            }
        }
        Ok((x, y, z))
    }

    /// Sum of all particle masses.
    pub async fn get_total_mass(&mut self) -> Result<f32> {
        Ok(total_mass(self.fetch_particles_mass().await?))
    }

    /// Total released volume, obtained from [`Self::get_total_mass`] via the
    /// configured snow density.
    pub async fn get_total_volume(&mut self) -> Result<f32> {
        Ok(self.get_total_mass().await? / self.settings.density)
    }

    /// Raw debug from debug buffer.
    /// requires [`SimulationState::Finished`].
    pub async fn get_compute_particles_debug(&self) -> Result<Vec<f32>> {
        if self.state < SimulationState::Finished {
            bail!("Simulation must be finished before reading cell count grid");
        }
        self.orchestrator.read_buffer(BufferName::Debug).await
    }

    /// Pre-loads all results into [`Self::gpu_cache`] so that subsequent
    /// `fetch_*` calls are served from memory.
    pub async fn fetch_results(&mut self) -> Result<()> {
        let start = Instant::now();
        self.fetch_peak_flow_thickness().await?;
        self.fetch_peak_velocity().await?;
        self.fetch_particles_all().await?;
        if SimFlags::from_u32(self.settings.flags).is_timestep_data_enabled() {
            self.fetch_timestep_data().await?;
        }
        self.fetch_roughness().await?;
        self.fetch_slope_angle().await?;
        self.fetch_slope_aspect().await?;
        self.fetch_terrain_geometry_texture().await?;
        self.fetch_terrain_curvature().await?;
        self.fetch_release_areas().await?;
        let end = Instant::now();
        trace!(
            "Time taken to fetch all results from GPU: {:?}",
            end - start
        );
        Ok(())
    }

    /// Prints a `width * height` grid as ASCII art to stdout, box-averaged
    /// down to at most `max_w` × `max_h` characters. Values are clamped to
    /// `[0, 1]` and mapped onto a ` .:-=+*#%@` brightness ramp.
    pub fn print_grid(&self, grid: &[f32], max_w: usize, max_h: usize) -> Result<()> {
        if max_w == 0 || max_h == 0 {
            bail!("Maximum grid width and height must be greater than zero");
        }
        let expected_len = self
            .dem
            .width
            .checked_mul(self.dem.height)
            .ok_or_else(|| anyhow::anyhow!("DEM dimensions overflow usize"))?;
        if grid.len() != expected_len {
            bail!(
                "Grid length ({}) does not match DEM dimensions ({}x{}={})",
                grid.len(),
                self.dem.width,
                self.dem.height,
                expected_len
            );
        }
        // 1. Calculate dynamic strides to fit within max_w and max_h
        let stride_w = self.dem.width.div_ceil(max_w);
        let stride_h = self.dem.height.div_ceil(max_h);

        // We use the same stride for both dimensions to maintain aspect ratio
        let stride = stride_w.max(stride_h);

        let chars = " .:-=+*#%@";
        let n = chars.len() - 1;

        for y in (0..self.dem.height).step_by(stride) {
            for x in (0..self.dem.width).step_by(stride) {
                let mut sum = 0.0;
                let mut count = 0;

                // Average the local box
                for dy in 0..stride {
                    for dx in 0..stride {
                        let cur_y = y + dy;
                        let cur_x = x + dx;

                        if cur_y < self.dem.height && cur_x < self.dem.width {
                            sum += grid[cur_y * self.dem.width + cur_x];
                            count += 1;
                        }
                    }
                }

                let avg = if count > 0 { sum / count as f32 } else { 0.0 };
                let index = (avg.clamp(0.0, 1.0) * n as f32).round() as usize;
                print!("{}", chars.chars().nth(index).unwrap());
            }
            println!();
        }
        Ok(())
    }
}

/// Release cells times particles per cell, erroring on `u32` overflow.
fn checked_particle_count(release_cells: u32, particles_per_cell: u32) -> Result<u32> {
    release_cells
        .checked_mul(particles_per_cell)
        .ok_or_else(|| anyhow::anyhow!("Particle count exceeds u32 capacity"))
}

/// The release areas with every cell the seeding would turn into a NaN or
/// infinite mass set to 0, and the number of such cells. A cell is invalid
/// if its thickness is NaN or infinite (the seeding skips only cells at or
/// below [`compute_core::RELEASE_THICKNESS_THRESHOLD`], so it seeds NaN), or if it
/// would be seeded but its slope is not finite (no elevation data in or
/// next to the cell).
fn without_invalid_release_cells(release_areas: &[f32], slope_angle: &[f32]) -> (Vec<f32>, usize) {
    let mut dropped = 0;
    let cleaned = release_areas
        .iter()
        .zip(slope_angle)
        .map(|(&thickness, &slope)| {
            // NaN is seeded too: the seeding skips only cells at or below
            // the threshold
            let seeded =
                thickness.is_nan() || thickness > compute_core::RELEASE_THICKNESS_THRESHOLD;
            if seeded && !(thickness.is_finite() && slope.is_finite()) {
                dropped += 1;
                0.0
            } else {
                thickness
            }
        })
        .collect();
    (cleaned, dropped)
}

fn hash_release_areas(release_areas: &[f32]) -> u64 {
    let mut hasher = StableHasher::default();
    for value in release_areas {
        value.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

fn trajectory_positions(
    records: &[CenterOfMassResult],
    origin_x: f32,
    origin_y: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut x = Vec::with_capacity(records.len());
    let mut y = Vec::with_capacity(records.len());
    let mut time = Vec::with_capacity(records.len());
    for record in records {
        let valid = record.total_mass > 0.0
            && record.com_x.is_finite()
            && record.com_y.is_finite()
            && record.elevation.is_finite();
        x.push(if valid {
            origin_x + record.com_x
        } else {
            f32::NAN
        });
        y.push(if valid {
            origin_y + record.com_y
        } else {
            f32::NAN
        });
        time.push(record.time);
    }
    (x, y, time)
}

/// CPU parity oracle, extended with three-dimensional segment lengths.
#[cfg(test)]
fn trajectory_summary_cpu(
    center_of_mass: &[CenterOfMassResult],
    origin_x: f32,
    origin_y: f32,
) -> (Vec<f32>, Vec<f32>, f32, f32, f32, f32) {
    // Slots of steps that did not run are NaN and the shader reports (0, 0, 0)
    // for steps without mass, neither of which is a position.
    let is_record = |result: &&CenterOfMassResult| {
        result.total_mass > 0.0
            && result.com_x.is_finite()
            && result.com_y.is_finite()
            && result.elevation.is_finite()
    };
    let positions = |origin: f32, coordinate: fn(&CenterOfMassResult) -> f32| {
        center_of_mass
            .iter()
            .map(|result| {
                if is_record(&result) {
                    origin + coordinate(result)
                } else {
                    f32::NAN
                }
            })
            .collect::<Vec<_>>()
    };
    let center_of_mass_x = positions(origin_x, |result| result.com_x);
    let center_of_mass_y = positions(origin_y, |result| result.com_y);

    let records: Vec<_> = center_of_mass.iter().filter(is_record).collect();
    let (Some(first), Some(last)) = (records.first(), records.last()) else {
        return (
            center_of_mass_x,
            center_of_mass_y,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        );
    };
    let travel_length_2d = records
        .windows(2)
        .map(|results| {
            let dx = results[1].com_x - results[0].com_x;
            let dy = results[1].com_y - results[0].com_y;
            dx.hypot(dy)
        })
        .sum::<f32>();
    let travel_length_3d = records
        .windows(2)
        .map(|results| {
            let dx = results[1].com_x - results[0].com_x;
            let dy = results[1].com_y - results[0].com_y;
            let dz = results[1].elevation - results[0].elevation;
            dx.hypot(dy).hypot(dz)
        })
        .sum::<f32>();
    let vertical_drop = first.elevation - last.elevation;
    let travel_angle = if travel_length_2d > 0.0 {
        vertical_drop.atan2(travel_length_2d).to_degrees()
    } else {
        0.0
    };

    (
        center_of_mass_x,
        center_of_mass_y,
        travel_length_2d,
        travel_angle,
        travel_length_3d,
        vertical_drop,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use compute_core::buffers::AtomicValues;
    use compute_core::settings::{Detachment, EntrainmentModel};
    use pollster::block_on;
    use std::collections::HashSet;
    use std::hash::Hash;
    use std::hash::Hasher;

    const INCLINED_PLANE_PATH: &str = "../../data/avaframe/avaInclinedPlane.png";
    const RELEASE_TEXTURE_PATH: &str = "../../data/avaframe/avaInclinedPlanereleaseTexture.png";
    const GAR_PATH: &str = "../../data/avaframe/avaGar.png";
    const GAR_RELEASE_TEXTURE_PATH: &str = "../../data/avaframe/avaGarreleaseTexture.png";
    const ROI_PATH: &str = "../../data/outline/polygon_10721.shp";

    fn accumulate_test_trajectory(
        orchestrator: &mut ComputeOrchestrator,
        records: &[CenterOfMassResult],
    ) -> SimInfo {
        orchestrator.add_buffer_with_data(
            BufferName::CenterOfMass,
            records,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        orchestrator.add_buffer_with_data(
            BufferName::SimInfo,
            &[SimInfo::default()],
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        // the record stride of an ensemble member (center_of_mass_record)
        orchestrator.add_buffer_with_data(
            BufferName::SimSettings,
            &[SimSettings {
                max_steps: records.len() as u32,
                ..SimSettings::new()
            }],
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        // Exercise the same accumulator as the production center-of-mass
        // dispatch, with synthetic records instead of a terrain reduction.
        // Like production, every record gets its own dispatch: looping over
        // the records in one invocation reads back stale sim_info fields on
        // the Apple paravirtual Metal device of the macOS CI runners.
        let source = format!(
            "{}\n{}",
            compute_core::shaders::load_shader_source(
                compute_core::shaders::ShaderName::ComputeCenterOfMass,
                orchestrator.has_float32_atomic(),
            ),
            r#"
@compute @workgroup_size(1)
fn test_trajectory() {
    update_trajectory(sim_info[0].timestep);
    sim_info[0].timestep += 1u;
}
"#
        );
        let module = orchestrator
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Trajectory accumulator parity"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline =
            orchestrator
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Trajectory accumulator parity"),
                    layout: None,
                    module: &module,
                    entry_point: Some("test_trajectory"),
                    compilation_options: Default::default(),
                    cache: None,
                });
        let bind_group = orchestrator
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Trajectory accumulator parity"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: orchestrator
                            .resources
                            .get_buffer(&BufferName::SimSettings)
                            .unwrap()
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: orchestrator
                            .resources
                            .get_buffer(&BufferName::CenterOfMass)
                            .unwrap()
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: orchestrator
                            .resources
                            .get_buffer(&BufferName::SimInfo)
                            .unwrap()
                            .as_entire_binding(),
                    },
                ],
            });
        let mut encoder = orchestrator
            .device
            .create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            for _ in records {
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        orchestrator.queue.submit(Some(encoder.finish()));
        block_on(orchestrator.get_sim_info()).expect("Failed to read accumulated trajectory")
    }

    fn assert_trajectory_summary_matches_cpu(
        orchestrator: &mut ComputeOrchestrator,
        records: &[CenterOfMassResult],
        origin_x: f32,
        origin_y: f32,
    ) -> (Vec<f32>, Vec<f32>, f32, f32) {
        let expected = trajectory_summary_cpu(records, origin_x, origin_y);
        let actual = accumulate_test_trajectory(orchestrator, records);
        let (actual_x, actual_y, actual_time) = trajectory_positions(records, origin_x, origin_y);
        let assert_close = |actual: f32, expected: f32, tolerance: f32| {
            if expected.is_nan() {
                assert!(actual.is_nan(), "expected NaN, got {actual}");
            } else if expected.is_infinite() {
                assert_eq!(actual, expected);
            } else {
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "GPU {actual}, CPU {expected}, tolerance {tolerance}"
                );
            }
        };
        assert_eq!(actual_x.len(), records.len());
        assert_eq!(actual_y.len(), records.len());
        assert_eq!(actual_time.len(), records.len());
        for index in 0..records.len() {
            assert_close(actual_x[index], expected.0[index], 0.0);
            assert_close(actual_y[index], expected.1[index], 0.0);
            assert_close(actual_time[index], records[index].time, 0.0);
        }
        let length_tolerance = 1e-4 + expected.2.abs() * 1e-4;
        assert_close(actual.travel_length_2d, expected.2, length_tolerance);
        assert_close(
            actual.travel_length_3d,
            expected.4,
            1e-4 + expected.4.abs() * 1e-4,
        );
        assert_close(actual.travel_angle, expected.3, 1e-3);
        assert_close(actual.travel_vertical_drop, expected.5, 0.0);
        (
            actual_x,
            actual_y,
            actual.travel_length_2d,
            actual.travel_angle,
        )
    }

    #[test]
    fn test_init_logging_idempotent() {
        // Call it once
        init_logging();

        // Call it again - later calls do nothing
        init_logging();
    }

    #[test]
    fn test_trajectory_summary_uses_simulation_data() {
        let center_of_mass = vec![
            CenterOfMassResult {
                com_x: 0.0,
                com_y: 0.0,
                elevation: 10.0,
                total_mass: 1.0,
                ..Default::default()
            },
            CenterOfMassResult {
                com_x: 3.0,
                com_y: 4.0,
                elevation: 5.0,
                total_mass: 1.0,
                ..Default::default()
            },
        ];
        let mut orchestrator = block_on(ComputeOrchestrator::new()).unwrap();
        let (x, y, length, angle) =
            assert_trajectory_summary_matches_cpu(&mut orchestrator, &center_of_mass, 100.0, 300.0);

        assert_eq!(x, vec![100.0, 103.0]);
        assert_eq!(y, vec![300.0, 304.0]);
        assert!((length - 5.0).abs() < f32::EPSILON);
        assert!((angle - 45.0).abs() < 1e-3);
    }

    #[test]
    fn test_trajectory_summary_skips_slots_without_a_record() {
        let record = |com_x, com_y, elevation, total_mass| CenterOfMassResult {
            com_x,
            com_y,
            elevation,
            total_mass,
            ..Default::default()
        };
        let center_of_mass = vec![
            CenterOfMassResult::default(), // slot 0 is never written
            record(0.0, 0.0, 10.0, 1.0),
            record(3.0, 4.0, 5.0, 1.0),
            record(0.0, 0.0, 0.0, 0.0),    // all mass has left
            CenterOfMassResult::default(), // the run ended
        ];
        let mut orchestrator = block_on(ComputeOrchestrator::new()).unwrap();
        let (x, y, length, angle) =
            assert_trajectory_summary_matches_cpu(&mut orchestrator, &center_of_mass, 100.0, 300.0);

        assert!(x[0].is_nan() && y[0].is_nan());
        assert_eq!(x[1..3], [100.0, 103.0]);
        assert_eq!(y[1..3], [300.0, 304.0]);
        assert!(x[3].is_nan() && x[4].is_nan());
        assert!((length - 5.0).abs() < f32::EPSILON);
        assert!((angle - 45.0).abs() < 1e-3);
    }

    #[test]
    fn test_trajectory_summary_without_records_is_nan() {
        let center_of_mass = vec![CenterOfMassResult::default(); 3];
        let mut orchestrator = block_on(ComputeOrchestrator::new()).unwrap();
        let (x, _, length, angle) =
            assert_trajectory_summary_matches_cpu(&mut orchestrator, &center_of_mass, 100.0, 300.0);

        assert!(x.iter().all(|value| value.is_nan()));
        assert!(length.is_nan() && angle.is_nan());
    }

    #[test]
    fn test_trajectory_summary_gpu_parity() {
        let mut orchestrator = block_on(ComputeOrchestrator::new()).unwrap();
        let record = |com_x, com_y, elevation, total_mass| CenterOfMassResult {
            com_x,
            com_y,
            elevation,
            total_mass,
            time: 12.5,
            ..Default::default()
        };
        for records in [
            vec![record(0.0, 0.0, 10.0, 1.0)],
            vec![record(3.0, 4.0, 10.0, 1.0); 65],
            vec![
                record(0.0, 0.0, 10.0, 1.0),
                record(f32::NAN, 1.0, 1.0, 1.0),
                record(1.0, f32::INFINITY, 1.0, 1.0),
                record(1.0, 1.0, f32::NEG_INFINITY, 1.0),
                record(1.0, 1.0, 1.0, -1.0),
                record(1.0, 1.0, 1.0, f32::NAN),
                record(1.0, 1.0, 1.0, -0.0),
                record(3.0, 4.0, 15.0, f32::INFINITY),
            ],
            vec![record(0.0, 0.0, 0.0, 1.0), record(1e20, 1e20, -1e20, 1.0)],
            vec![record(0.0, 0.0, 10.0, 1.0), record(1e-20, 1e-20, 5.0, 1.0)],
        ] {
            assert_trajectory_summary_matches_cpu(&mut orchestrator, &records, 100.0, -300.0);
        }
        for count in [63, 64, 65, 127, 128, 129, 1025, 100_003] {
            let mut records: Vec<_> = (0..count)
                .map(|index| {
                    let t = index as f32 * 0.1;
                    record(t.cos() * 500.0, t.sin() * 300.0, 1000.0 - t, 1.0)
                })
                .collect();
            assert_trajectory_summary_matches_cpu(
                &mut orchestrator,
                &records,
                600_000.0,
                5_000_000.0,
            );
            // Invalid slots, including long gaps, must not break the path.
            for (index, record) in records.iter_mut().enumerate() {
                if index % 7 == 0 || (60..195).contains(&index) {
                    *record = CenterOfMassResult::default();
                }
            }
            assert_trajectory_summary_matches_cpu(&mut orchestrator, &records, -100.0, 300.0);
            records.fill(CenterOfMassResult::default());
            assert_trajectory_summary_matches_cpu(&mut orchestrator, &records, 0.0, 0.0);
        }
    }

    #[test]
    fn test_trajectory_summary_3d_length_includes_each_elevation_change() {
        let mut orchestrator = block_on(ComputeOrchestrator::new()).unwrap();
        let record = |com_x, com_y, elevation| CenterOfMassResult {
            com_x,
            com_y,
            elevation,
            total_mass: 1.0,
            ..Default::default()
        };
        let path = [
            record(0.0, 0.0, 10.0),
            record(3.0, 4.0, -2.0),
            record(3.0, 4.0, 10.0),
        ];
        let mut gapped_path = vec![CenterOfMassResult::default(); 194];
        gapped_path[1] = path[0];
        gapped_path[64] = path[1];
        gapped_path[193] = path[2];
        for records in [path.as_slice(), gapped_path.as_slice()] {
            assert_trajectory_summary_matches_cpu(&mut orchestrator, records, 0.0, 0.0);
            let info = block_on(orchestrator.get_sim_info()).unwrap();
            assert!((info.travel_length_2d - 5.0).abs() <= 1e-4);
            assert!(info.travel_angle.abs() <= 1e-3);
            assert!((info.travel_length_3d - 25.0).abs() <= 1e-4);
            assert_eq!(info.travel_vertical_drop, 0.0);
        }
        let vertical_path = [record(0.0, 0.0, 10.0), record(0.0, 0.0, -2.0)];
        assert_trajectory_summary_matches_cpu(&mut orchestrator, &vertical_path, 0.0, 0.0);
        let info = block_on(orchestrator.get_sim_info()).unwrap();
        assert_eq!(info.travel_length_2d, 0.0);
        assert_eq!(info.travel_angle, 0.0);
        assert!((info.travel_length_3d - 12.0).abs() <= 1e-4);
        assert_eq!(info.travel_vertical_drop, 12.0);
    }

    #[test]
    fn test_without_invalid_release_cells_drops_cells_without_finite_mass() {
        let release = [0.0, 1.0, 1.0, f32::NAN, f32::INFINITY, 1.0, 0.005, f32::NAN];
        let slope = [
            f32::NAN,
            30.0,
            f32::NAN,
            30.0,
            30.0,
            30.0,
            f32::NAN,
            f32::NAN,
        ];
        let (cleaned, dropped) = without_invalid_release_cells(&release, &slope);
        assert_eq!(cleaned, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.005, 0.0]);
        assert_eq!(dropped, 4);
    }

    /// A slope whose right half has no elevation data: whether the release
    /// areas are estimated from the terrain or given as an array covering the
    /// whole DEM, only cells with valid terrain are seeded and the released
    /// mass is finite.
    #[test]
    fn test_release_next_to_missing_elevation_data_has_finite_mass() {
        const N: usize = 32;
        // above the default minimum release elevation
        let mut dem: Vec<f32> = create_slope(N, N, 4.0, 35.0)
            .iter()
            .map(|elevation| elevation + 2000.0)
            .collect();
        for y in 0..N {
            for x in N / 2..N {
                dem[y * N + x] = f32::NAN;
            }
        }
        for given_release in [false, true] {
            let mut sim = block_on(Simulation::new()).unwrap();
            block_on(sim.create(Settings {
                sim_model: Some(SimModel::TerrainFollowing),
                max_steps: Some(5),
                ..Default::default()
            }))
            .unwrap();
            sim.set_dem(&dem, N, N, 4.0).unwrap();
            if given_release {
                sim.set_release_areas(&vec![1.0; N * N]).unwrap();
            }
            block_on(sim.run()).expect("Failed to run simulation");
            let release = block_on(sim.fetch_release_areas()).unwrap().to_vec();
            let slope = block_on(sim.fetch_slope_angle()).unwrap().to_vec();
            let seeded = release
                .iter()
                .filter(|&&thickness| thickness > compute_core::RELEASE_THICKNESS_THRESHOLD)
                .count();
            assert!(seeded > 0, "given release {given_release}: no release cell");
            for (idx, (&thickness, &slope)) in release.iter().zip(&slope).enumerate() {
                if thickness.is_nan() || thickness > compute_core::RELEASE_THICKNESS_THRESHOLD {
                    assert!(
                        thickness.is_finite() && slope.is_finite(),
                        "given release {given_release}: cell {idx} seeded with thickness \
                         {thickness} on slope {slope}"
                    );
                }
            }
            assert_eq!(
                sim.number_particles as usize,
                seeded * sim.settings.released_particles_per_cell as usize
            );
            let mass = block_on(sim.get_total_mass()).unwrap();
            assert!(
                mass.is_finite() && mass > 0.0,
                "given release {given_release}: released mass {mass}"
            );
        }
    }

    fn setup_trajectory_sim() -> Simulation {
        let mut sim = block_on(Simulation::new()).unwrap();
        block_on(sim.create(Settings {
            sim_model: Some(SimModel::TerrainFollowing),
            max_steps: Some(80),
            ..Default::default()
        }))
        .unwrap();
        sim.set_dem(&create_slope(32, 32, 4.0, 35.0), 32, 32, 4.0)
            .unwrap();
        let mut release = vec![0.0; 32 * 32];
        for y in 14..18 {
            for x in 14..18 {
                release[y * 32 + x] = 1.0;
            }
        }
        sim.set_release_areas(&release).unwrap();
        sim
    }

    #[test]
    fn test_trajectory_summary_finished_run_matches_cpu() {
        let mut sim = setup_trajectory_sim();
        block_on(sim.run()).expect("Failed to run simulation");
        assert!(sim.gpu_cache.center_of_mass.is_none());
        let allocations = sim.orchestrator.resources.buffer_sizes();
        let summary = block_on(sim.run_summary()).expect("Failed to summarize run");
        assert_eq!(sim.orchestrator.resources.buffer_sizes(), allocations);
        let run = block_on(sim.collect_run(None, "GPU parity")).expect("Failed to collect run");
        assert!(sim.gpu_cache.center_of_mass.is_some());
        let records = block_on(sim.fetch_center_of_mass()).unwrap().clone();
        let expected = trajectory_summary_cpu(&records, sim.dem.bounds.xmin, sim.dem.bounds.ymin);
        assert!(expected.2.is_finite() && expected.2 > 0.0);
        for (actual, expected) in run
            .center_of_mass_x
            .iter()
            .zip(&expected.0)
            .chain(run.center_of_mass_y.iter().zip(&expected.1))
        {
            assert!(actual == expected || (actual.is_nan() && expected.is_nan()));
        }
        assert_eq!(run.time.len(), records.len());
        for (actual, expected) in run
            .time
            .iter()
            .zip(records.iter().map(|record| record.time))
        {
            assert!(*actual == expected || (actual.is_nan() && expected.is_nan()));
        }
        assert!(
            (run.travel_length_2d - expected.2).abs() <= 1e-4 + expected.2.abs() * 1e-4,
            "GPU length {}, CPU length {}",
            run.travel_length_2d,
            expected.2
        );
        assert!(
            (run.travel_angle - expected.3).abs() <= 1e-3,
            "GPU angle {}, CPU angle {}",
            run.travel_angle,
            expected.3
        );
        assert!(
            (run.travel_length_3d - expected.4).abs() <= 1e-4 + expected.4.abs() * 1e-4,
            "GPU 3D length {}, CPU 3D length {}",
            run.travel_length_3d,
            expected.4
        );
        assert_eq!(summary.travel_length_2d, run.travel_length_2d);
        assert_eq!(summary.travel_length_3d, run.travel_length_3d);
        assert_eq!(summary.travel_vertical_drop, expected.5);
        assert_eq!(run.travel_vertical_drop, expected.5);
        assert_eq!(summary.travel_angle, run.travel_angle);
        for name in [BufferName::SimInfo, BufferName::CenterOfMass] {
            sim.orchestrator
                .resources
                .get_buffer(&name)
                .unwrap()
                .destroy();
        }
        let cached = block_on(sim.run_summary()).expect("Summary must not access the GPU");
        assert_eq!(cached.travel_length_2d, summary.travel_length_2d);
        assert_eq!(cached.travel_length_3d, summary.travel_length_3d);
        assert_eq!(cached.travel_vertical_drop, summary.travel_vertical_drop);
        assert_eq!(cached.travel_angle, summary.travel_angle);
    }

    #[test]
    fn test_trajectory_summary_batches_and_restores() {
        let mut sim = setup_trajectory_sim();
        block_on(sim.store_initial_state()).unwrap();
        let partial = block_on(sim.run_n_steps(3)).unwrap();
        let records = block_on(
            sim.orchestrator
                .read_buffer::<CenterOfMassResult>(BufferName::CenterOfMass),
        )
        .unwrap();
        let expected = trajectory_summary_cpu(&records, 0.0, 0.0);
        assert!((partial.travel_length_2d - expected.2).abs() <= 1e-4 + expected.2.abs() * 1e-4);
        assert!((partial.travel_length_3d - expected.4).abs() <= 1e-4 + expected.4.abs() * 1e-4);
        assert_eq!(partial.travel_vertical_drop, expected.5);
        assert!((partial.travel_angle - expected.3).abs() <= 1e-3);

        while sim.state < SimulationState::Finished {
            block_on(sim.run_n_steps(7)).unwrap();
        }
        let batched = block_on(sim.run_summary()).unwrap();
        block_on(sim.restore_initial_state()).unwrap();
        assert!(sim.sim_info.travel_length_2d.is_nan());
        assert!(sim.sim_info.travel_length_3d.is_nan());
        assert!(sim.sim_info.travel_vertical_drop.is_nan());
        assert!(sim.sim_info.travel_angle.is_nan());
        block_on(sim.run()).unwrap();
        let restored = block_on(sim.run_summary()).unwrap();
        for (actual, expected) in [
            (restored.travel_length_2d, batched.travel_length_2d),
            (restored.travel_length_3d, batched.travel_length_3d),
            (restored.travel_vertical_drop, batched.travel_vertical_drop),
        ] {
            assert!(
                (actual - expected).abs() <= 1e-4 + expected.abs() * 1e-4,
                "restored {actual}, batched {expected}"
            );
        }
        assert!((restored.travel_angle - batched.travel_angle).abs() <= 1e-3);

        sim.update_settings(&Settings {
            enable_center_of_mass: Some(false),
            ..Default::default()
        })
        .unwrap();
        block_on(sim.restore_initial_state()).unwrap();
        block_on(sim.run()).unwrap();
        let disabled = block_on(sim.run_summary()).unwrap();
        assert!(disabled.travel_length_2d.is_nan());
        assert!(disabled.travel_length_3d.is_nan());
        assert!(disabled.travel_vertical_drop.is_nan());
        assert!(disabled.travel_angle.is_nan());
    }

    #[test_log::test]
    fn test_set_dem_rejects_invalid_inputs() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");

        assert!(sim.set_dem(&[1.0, 2.0, 3.0], 2, 2, 1.0).is_err());
        assert!(sim.set_dem(&[], 0, 0, 1.0).is_err());
        assert!(sim.set_dem(&[1.0], 1, 1, 0.0).is_err());
        assert!(sim.set_dem(&[1.0], 1, 1, f32::NAN).is_err());
        assert!(
            sim.set_dem_with_bounds(&[1.0], 1, 1, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0)
                .is_err()
        );
        assert!(
            sim.set_dem_with_bounds(&[1.0], 1, 1, 1.0, f32::NEG_INFINITY, 1.0, 0.0, 1.0, 1.0,)
                .is_err()
        );
    }

    #[test]
    fn test_checked_particle_count_rejects_overflow() {
        assert_eq!(checked_particle_count(12, 8).unwrap(), 96);
        assert!(checked_particle_count(u32::MAX, 2).is_err());
    }

    #[test_log::test]
    fn test_release_area_validation_tracks_current_dem() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        sim.set_dem(&[0.0; 4], 2, 2, 1.0).unwrap();
        sim.set_release_areas(&[1.0; 4]).unwrap();
        sim.set_dem(&[0.0; 9], 3, 3, 1.0).unwrap();

        assert!(
            sim.validate_release_areas_len(sim.release_areas_array.as_ref().unwrap())
                .is_err()
        );
    }

    #[test_log::test]
    fn test_lifecycle_preconditions_return_errors() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");

        assert!(block_on(sim.evaluate(0.0, 0.0)).is_err());
        assert!(block_on(sim.compute_particles()).is_err());
        assert!(block_on(sim.fetch_peak_velocity()).is_err());
        assert!(block_on(sim.fetch_timestep_data()).is_err());
    }

    #[test_log::test]
    fn test_sim_create_without_path() {
        let settings = Settings::default();
        let mut sim: Simulation =
            block_on(Simulation::new()).expect("Failed to create Simulation without path");
        block_on(sim.create(settings)).expect("Failed to create simulation with default settings");
        assert_eq!(sim.state, SimulationState::DemMissing);
    }

    #[test_log::test]
    fn test_gpu_cache_read_count() {
        let number_cache_elements = 14;
        let number_sim_results_elements = 8;
        let mut sim: Simulation = setup_simple_sim(0.0, 1.0);
        sim.settings.flags |= SimFlags::TIMESTEP_DATA;
        block_on(sim.run()).expect("Failed to run simulation");
        let count_before = sim.get_gpu_cache_read_count();

        // First call: Should trigger a "read" and populate the Option
        block_on(sim.fetch_results()).expect("Failed to get data on first call");
        let first_ref =
            block_on(sim.fetch_particles_state()).expect("Failed to get particles on first call");
        let uncached_state = calculate_hash(&first_ref);
        assert_eq!(
            sim.get_gpu_cache_read_count(),
            count_before + number_cache_elements,
            "Expected read_count to increase by {} after first call, but it did not.",
            number_cache_elements
        );

        // Second call: Should return the cached value
        block_on(sim.fetch_results()).expect("Failed to get data on second call");
        let second_ref =
            block_on(sim.fetch_particles_state()).expect("Failed to get particles on second call");
        let cached_state = calculate_hash(&second_ref);
        assert_eq!(
            sim.get_gpu_cache_read_count(),
            count_before + number_cache_elements,
            "Expected read_count to NOT increase on second call, but it did."
        );

        // uncached and cached state should be the same
        assert_eq!(
            uncached_state, cached_state,
            "Cache failed: Second call returned different hash"
        );

        sim.gpu_cache.reset_simulation_result();
        assert!(
            sim.gpu_cache.particles_mass.is_none(),
            "Reset failed: GPU cache particles Option was not cleared"
        );

        // Cache the 5 results again after reset, should trigger reads again
        block_on(sim.fetch_results()).expect("Failed to get data on third call");
        assert_eq!(
            sim.get_gpu_cache_read_count(),
            count_before + number_cache_elements + number_sim_results_elements,
            "Expected read_count to increase by {} after third call, but it did not",
            number_cache_elements + number_sim_results_elements
        );

        sim.settings.released_particles_per_cell = 7;
        block_on(sim.run()).expect("Failed to run simulation after changing settings");

        block_on(sim.fetch_results()).expect("Failed to get data on second call");
        assert_eq!(
            sim.get_gpu_cache_read_count(),
            count_before + 2 * number_cache_elements + number_sim_results_elements,
            "Expected read_count to increase by {} after third call, but it did not",
            number_cache_elements + number_sim_results_elements
        );

        let third_ref =
            block_on(sim.fetch_particles_state()).expect("Failed to get particles on third call");
        let third_state = calculate_hash(&third_ref);
        // hash changed after sim with different settings, confirming cache was reset
        assert_ne!(
            cached_state, third_state,
            "Reset failed: Hash remained the same even after clearing cache"
        );
    }

    #[test_log::test]
    pub fn test_automatic_gpu_cache_reset() {
        let mut sim: Simulation = setup_simple_sim(0.0, 1.0);
        sim.settings.flags |= SimFlags::TIMESTEP_DATA;
        assert!(
            sim.gpu_cache.particles_mass.is_none()
                && sim.gpu_cache.particles_position.is_none()
                && sim.gpu_cache.particles_velocity.is_none()
                && sim.gpu_cache.particles_elevation.is_none()
                && sim.gpu_cache.particles_stopped.is_none()
                && sim.gpu_cache.roughness.is_none()
                && sim.gpu_cache.curvature.is_none()
                && sim.gpu_cache.terrain_geometry.is_none()
                && sim.gpu_cache.release_areas.is_none()
                && sim.gpu_cache.terrain_geometry.is_none()
                && sim.gpu_cache.slope_angle.is_none()
                && sim.gpu_cache.slope_aspect.is_none()
                && sim.gpu_cache.peak_velocity.is_none()
                && sim.gpu_cache.timestep_data.is_none(),
            "GPU cache should start empty"
        );
        block_on(sim.run()).expect("Failed to run simulation");

        assert!(
            sim.gpu_cache.particles_mass.is_none()
                && sim.gpu_cache.particles_position.is_none()
                && sim.gpu_cache.particles_velocity.is_none()
                && sim.gpu_cache.particles_elevation.is_none()
                && sim.gpu_cache.particles_stopped.is_none()
                && sim.gpu_cache.roughness.is_none()
                && sim.gpu_cache.curvature.is_none()
                && sim.gpu_cache.terrain_geometry.is_none()
                && sim.gpu_cache.release_areas.is_none()
                && sim.gpu_cache.terrain_geometry.is_none()
                && sim.gpu_cache.slope_angle.is_none()
                && sim.gpu_cache.slope_aspect.is_none()
                && sim.gpu_cache.peak_velocity.is_none()
                && sim.gpu_cache.timestep_data.is_none(),
            "GPU cache should stay empty after simulation run (no caching yet)"
        );
        block_on(sim.fetch_results()).expect("Failed to cache results");
        assert!(
            sim.gpu_cache.particles_mass.is_some()
                && sim.gpu_cache.particles_position.is_some()
                && sim.gpu_cache.particles_velocity.is_some()
                && sim.gpu_cache.particles_elevation.is_some()
                && sim.gpu_cache.particles_stopped.is_some()
                && sim.gpu_cache.roughness.is_some()
                && sim.gpu_cache.curvature.is_some()
                && sim.gpu_cache.terrain_geometry.is_some()
                && sim.gpu_cache.release_areas.is_some()
                && sim.gpu_cache.terrain_geometry.is_some()
                && sim.gpu_cache.slope_angle.is_some()
                && sim.gpu_cache.slope_aspect.is_some()
                && sim.gpu_cache.peak_velocity.is_some()
                && sim.gpu_cache.timestep_data.is_some(),
            "GPU cache should be fully populated after caching results"
        );

        block_on(sim.analyze_terrain()).expect("Failed to run normals shader");
        assert!(
            sim.gpu_cache.particles_mass.is_none()
                && sim.gpu_cache.particles_position.is_none()
                && sim.gpu_cache.particles_velocity.is_none()
                && sim.gpu_cache.particles_elevation.is_none()
                && sim.gpu_cache.particles_stopped.is_none()
                && sim.gpu_cache.roughness.is_none()
                && sim.gpu_cache.curvature.is_none()
                && sim.gpu_cache.terrain_geometry.is_none()
                && sim.gpu_cache.release_areas.is_none()
                && sim.gpu_cache.terrain_geometry.is_none()
                && sim.gpu_cache.slope_angle.is_none()
                && sim.gpu_cache.slope_aspect.is_none()
                && sim.gpu_cache.peak_velocity.is_none()
                && sim.gpu_cache.timestep_data.is_none(),
            "GPU cache should be empty after loading new DEM and running normals shader"
        );

        block_on(sim.run()).expect("Failed to run simulation");
        block_on(sim.fetch_results()).expect("Failed to cache results");
        block_on(sim.load_release_areas()).expect("Failed to run release shader");

        assert!(sim.gpu_cache.particles_mass.is_none());
        assert!(sim.gpu_cache.particles_position.is_none());
        assert!(sim.gpu_cache.particles_velocity.is_none());
        assert!(sim.gpu_cache.particles_elevation.is_none());
        assert!(sim.gpu_cache.particles_stopped.is_none());
        assert!(sim.gpu_cache.release_areas.is_none());
        assert!(sim.gpu_cache.curvature.is_some());
        assert!(sim.gpu_cache.terrain_geometry.is_some());
        assert!(sim.gpu_cache.roughness.is_some());
        assert!(sim.gpu_cache.terrain_geometry.is_some());
        assert!(sim.gpu_cache.slope_angle.is_some());
        assert!(sim.gpu_cache.slope_aspect.is_some());
        assert!(sim.gpu_cache.peak_velocity.is_none());
        assert!(sim.gpu_cache.timestep_data.is_none());

        block_on(sim.run()).expect("Failed to run simulation");
        block_on(sim.fetch_results()).expect("Failed to cache results");
        block_on(sim.initialize_particles()).expect("Failed to run initialize particles shader");

        assert!(sim.gpu_cache.particles_mass.is_none());
        assert!(sim.gpu_cache.particles_position.is_none());
        assert!(sim.gpu_cache.particles_velocity.is_none());
        assert!(sim.gpu_cache.particles_elevation.is_none());
        assert!(sim.gpu_cache.particles_stopped.is_none());
        assert!(sim.gpu_cache.release_areas.is_some());
        assert!(sim.gpu_cache.curvature.is_some());
        assert!(sim.gpu_cache.terrain_geometry.is_some());
        assert!(sim.gpu_cache.roughness.is_some());
        assert!(sim.gpu_cache.terrain_geometry.is_some());
        assert!(sim.gpu_cache.slope_angle.is_some());
        assert!(sim.gpu_cache.slope_aspect.is_some());
        assert!(sim.gpu_cache.peak_velocity.is_none());
        assert!(sim.gpu_cache.timestep_data.is_none());

        block_on(sim.run()).expect("Failed to run simulation");
        block_on(sim.fetch_results()).expect("Failed to cache results");
        block_on(sim.compute_particles()).expect("Failed to run compute particles shader");

        assert!(sim.gpu_cache.particles_mass.is_none());
        assert!(sim.gpu_cache.particles_position.is_none());
        assert!(sim.gpu_cache.particles_velocity.is_none());
        assert!(sim.gpu_cache.particles_elevation.is_none());
        assert!(sim.gpu_cache.particles_stopped.is_none());
        assert!(sim.gpu_cache.release_areas.is_some());
        assert!(sim.gpu_cache.curvature.is_some());
        assert!(sim.gpu_cache.terrain_geometry.is_some());
        assert!(sim.gpu_cache.roughness.is_some());
        assert!(sim.gpu_cache.terrain_geometry.is_some());
        assert!(sim.gpu_cache.slope_angle.is_some());
        assert!(sim.gpu_cache.slope_aspect.is_some());
        assert!(sim.gpu_cache.peak_velocity.is_none());
        assert!(sim.gpu_cache.timestep_data.is_none());
    }

    pub fn calculate_hash<T: Hash>(t: &T) -> u64 {
        let mut s = std::hash::DefaultHasher::new();
        t.hash(&mut s);
        s.finish()
    }

    #[test_log::test]
    fn test_set_dem_initialization() {
        // 1. Setup mock data
        // A 2x3 grid (width=2, height=3)
        let dem_data = vec![
            10.0, 11.0, // Row 0
            20.0, 21.0, // Row 1
            30.0, 31.0, // Row 2
        ];

        // Ensure you have a way to create a 'blank' Simulation
        // If Simulation::new() is too heavy (GPU init), use a mock or Default
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create(Settings::default()))
            .expect("Failed to create simulation with default settings");
        // 2. Execute
        let result = sim.set_dem_with_bounds(
            &dem_data, 2,    // width
            3,    // height
            3.0,  // cell_size
            0.0,  // xmin
            2.0,  // xmax
            10.0, // ymin
            13.0, // ymax
            4.0,  // map_factor
        );

        // 3. Assertions
        assert!(result.is_ok(), "set_dem should return Ok");
        assert_eq!(
            sim.state,
            SimulationState::DemLoaded,
            "State should be Ready after setting DEM"
        );

        // Verify metadata
        assert_eq!(sim.dem.width, 2);
        assert_eq!(sim.dem.height, 3);
        assert_eq!(sim.dem.cell_size, 3.0);

        // Verify 1D data integrity (cloned correctly)
        assert_eq!(sim.dem.data1d, dem_data);

        // Verify 2D data transformation
        // Checking row 1, col 0 (which should be the 3rd element in 1D: 20.0)
        assert_eq!(sim.dem.data[1][0], 20.0);

        // Verify minimum elevation logic
        assert_eq!(sim.dem.minimum_elevation, 10.0);

        // Verify Bounds struct assignment
        assert_eq!(sim.dem.bounds.xmin, 0.0);
        assert_eq!(sim.dem.bounds.ymax, 13.0);

        // Coordinates are the cell centers
        assert_eq!(sim.dem.x, vec![0.5, 1.5]);
        assert_eq!(sim.dem.y, vec![10.5, 11.5, 12.5]);
        assert_eq!(sim.dem.bounds.xmin, 0.0);
        assert_eq!(sim.dem.bounds.ymin, 10.0);
        assert_eq!(sim.dem.bounds.xmax, 2.0);
        assert_eq!(sim.dem.bounds.ymax, 13.0);
        assert_eq!(sim.dem.map_factor, 4.0);
        assert_eq!(sim.dem.minimum_elevation, 10.0);

        assert_eq!(sim.settings.cell_size, 3.0);
        assert_eq!(sim.settings.grid_shape_x, 2);
        assert_eq!(sim.settings.grid_shape_y, 3);

        assert_eq!(sim.settings.world_size_x, 3.0 * 2_f32);
        assert_eq!(sim.settings.world_size_y, 3.0 * 3_f32);
        assert_eq!(sim.settings.release_min_elevation, 1500.0);

        block_on(sim.analyze_terrain()).expect("Failed to compute normals after setting DEM");
    }

    #[test_log::test]
    fn test_set_dem_initialization_invalid() {
        // 1. Setup mock data
        // A 2x3 grid (width=2, height=3)
        let dem_data = vec![
            10.0, 11.0, // Row 0
            20.0, 21.0, // Row 1
            30.0, 31.0, // Row 2
        ];

        // Ensure you have a way to create a 'blank' Simulation
        // If Simulation::new() is too heavy (GPU init), use a mock or Default
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sim.set_dem_with_bounds(
                &dem_data, 2,    // width
                2,    // height
                3.0,  // cell_size
                0.0,  // xmin
                2.0,  // xmax
                10.0, // ymin
                13.0, // ymax
                1.0,  // map_factor
            )
            .unwrap();
        }));
        assert!(
            result.is_err(),
            "set_dem should panic with invalid input for shape"
        );
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sim.set_dem_with_bounds(
                &dem_data, 2,    // width
                3,    // height
                3.0,  // cell_size
                5.0,  // xmin
                2.0,  // xmax
                10.0, // ymin
                13.0, // ymax
                1.0,  // map_factor
            )
            .unwrap();
        }));
        assert!(
            result.is_err(),
            "set_dem should panic with invalid input for bounds"
        );
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sim.set_dem_with_bounds(
                &dem_data, 2,    // width
                3,    // height
                3.0,  // cell_size
                0.0,  // xmin
                2.0,  // xmax
                10.0, // ymin
                3.0,  // ymax
                1.0,  // map_factor
            )
            .unwrap();
        }));
        assert!(
            result.is_err(),
            "set_dem should panic with invalid input for bounds"
        );
    }

    #[test_log::test]
    fn test_compute_release_areas() {
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create_default(GAR_PATH)).expect("Failed to create simulation");
        block_on(sim.prepare()).expect("Failed to prepare simulation");
    }

    #[test_log::test]
    fn test_release_max_elevation_excludes_higher_cells() {
        let (width, height, cell_size) = (24, 24, 5.0);
        // 31 degrees, steep enough for the default release slope window
        let dem: Vec<f32> = (0..width * height)
            .map(|idx| 2000.0 + (idx / width) as f32 * 3.0)
            .collect();
        let max_elevation = 2030.0;

        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings {
            release_max_elevation: Some(max_elevation),
            ..Default::default()
        };
        block_on(sim.create(settings)).expect("Failed to create simulation");
        sim.set_dem(&dem, width, height, cell_size)
            .expect("Failed to set DEM");
        sim.set_roi(&vec![true; width * height])
            .expect("Failed to set ROI");
        block_on(sim.prepare()).expect("Failed to prepare simulation");

        let release = block_on(sim.fetch_release_areas()).expect("Failed to fetch release areas");
        let released = |above: bool| {
            (0..dem.len())
                .filter(|&idx| release[idx] > 0.0 && (dem[idx] > max_elevation) == above)
                .count()
        };
        assert!(released(false) > 0, "no release below the limit");
        assert_eq!(released(true), 0, "cells above the limit released");
    }

    #[test_log::test]
    fn test_roughness_is_model_independent_vector_ruggedness() {
        if std::env::var("GITHUB_ACTIONS").is_ok() {
            println!("Skipping slow test on CI");
            return;
        }
        let width = 24;
        let height = 24;
        let cell_size = 5.0;
        let plane: Vec<f32> = (0..width * height)
            .map(|idx| 2000.0 + (idx / width) as f32 * 3.0)
            .collect();
        // irregular bumps of up to 4 m (a checkerboard would cancel out in the
        // central differences)
        let bumpy: Vec<f32> = plane
            .iter()
            .enumerate()
            .map(|(idx, &z)| z + ((idx % width * 7 + idx / width * 13) % 5) as f32)
            .collect();
        let interior = |idx: usize| {
            let (x, y) = (idx % width, idx / width);
            x > 0 && y > 0 && x + 1 < width && y + 1 < height
        };

        for model in [
            SimModel::TerrainFollowing,
            SimModel::Curvilinear,
            SimModel::MpmDaC,
            SimModel::SlidingBlock,
        ] {
            for (name, dem) in [("plane", &plane), ("bumpy", &bumpy)] {
                let mut sim: Simulation =
                    block_on(Simulation::new()).expect("Failed to create Simulation");
                // thresholds wide open so every cell releases and prepare()
                // succeeds on the rough surface too
                let settings = Settings {
                    sim_model: Some(model),
                    min_slope_angle: Some(0.0),
                    max_slope_angle: Some(90.0),
                    roughness_threshold: Some(1.0),
                    ..Default::default()
                };
                block_on(sim.create(settings)).expect("Failed to create simulation");
                sim.set_dem(dem, width, height, cell_size)
                    .expect("Failed to set DEM");
                sim.set_roi(&vec![true; width * height])
                    .expect("Failed to set ROI");
                block_on(sim.prepare()).expect("Failed to prepare simulation");
                let roughness = block_on(sim.fetch_roughness())
                    .expect("Failed to fetch roughness")
                    .clone();
                for (idx, &r) in roughness.iter().enumerate() {
                    assert!(
                        (0.0..=1.0).contains(&r),
                        "{model:?} {name}: roughness {r} outside [0, 1] at {idx}"
                    );
                    if !interior(idx) {
                        continue;
                    }
                    if name == "plane" {
                        assert!(r < 1e-5, "{model:?} plane: roughness {r} at {idx}");
                    }
                }
                if name == "bumpy" {
                    let interior_values: Vec<f32> = (0..roughness.len())
                        .filter(|&idx| interior(idx))
                        .map(|idx| roughness[idx])
                        .collect();
                    let mean = interior_values.iter().sum::<f32>() / interior_values.len() as f32;
                    assert!(mean > 1e-3, "{model:?} bumpy: mean roughness {mean}");
                }
            }
        }
    }

    #[test_log::test]
    fn test_release_estimation_crown_line_end_to_end() {
        let width = 24;
        let height = 24;
        let cell_size = 5.0;
        // inclined plane draining towards decreasing y
        let dem_data: Vec<f32> = (0..width * height)
            .map(|idx| 2000.0 + (idx / width) as f32 * 5.0)
            .collect();
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create(Settings::default())).expect("Failed to create simulation");
        sim.set_dem(&dem_data, width, height, cell_size)
            .expect("Failed to set DEM");
        // outline rectangle, upstream edge at y = 19
        let roi: Vec<bool> = (0..width * height)
            .map(|idx| {
                let (x, y) = (idx % width, idx / width);
                (4..20).contains(&x) && (4..20).contains(&y)
            })
            .collect();
        sim.set_roi(&roi).expect("Failed to set ROI");
        sim.release_area_fraction = Some(0.25);

        block_on(sim.run()).expect("Failed to run simulation");
        assert_eq!(sim.state, SimulationState::Finished);

        // 256 outline cells -> 25% -> 64 release cells on the upstream rows
        assert_eq!(sim.number_particles(), 64 * 8);
        assert_eq!(sim.crown_line.iter().filter(|&&c| c).count(), 16);
        let release_areas =
            block_on(sim.fetch_release_areas()).expect("Failed to fetch release areas");
        assert_eq!(release_areas.iter().filter(|&&t| t > 0.0).count(), 64);
        for (idx, &inside) in roi.iter().enumerate() {
            if !inside {
                assert_eq!(release_areas[idx], 0.0, "release outside outline at {idx}");
            }
        }
    }

    #[test_log::test]
    fn test_release_estimation_gradient_crown_line_end_to_end() {
        let width = 24;
        let height = 24;
        let cell_size = 5.0;
        // inclined plane draining towards decreasing y
        let dem_data: Vec<f32> = (0..width * height)
            .map(|idx| 2000.0 + (idx / width) as f32 * 5.0)
            .collect();
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create(Settings::default())).expect("Failed to create simulation");
        sim.set_dem(&dem_data, width, height, cell_size)
            .expect("Failed to set DEM");
        // outline rectangle, upstream edge at y = 19
        let roi: Vec<bool> = (0..width * height)
            .map(|idx| {
                let (x, y) = (idx % width, idx / width);
                (4..20).contains(&x) && (4..20).contains(&y)
            })
            .collect();
        sim.set_roi(&roi).expect("Failed to set ROI");
        sim.release_area_fraction = Some(0.25);
        sim.crown_line_method = CrownLineMethod::GradientStep;

        block_on(sim.run()).expect("Failed to run simulation");
        assert_eq!(sim.state, SimulationState::Finished);

        for (idx, &is_crown) in sim.crown_line.iter().enumerate() {
            let (x, y) = (idx % width, idx / width);
            let expected = y == 19 && (4..20).contains(&x);
            assert_eq!(is_crown, expected, "at ({x},{y})");
        }
        // 256 outline cells -> 25% -> 64 release cells on the upstream rows
        assert_eq!(sim.number_particles(), 64 * 8);
        let release_areas =
            block_on(sim.fetch_release_areas()).expect("Failed to fetch release areas");
        assert_eq!(release_areas.iter().filter(|&&t| t > 0.0).count(), 64);
    }

    #[test_log::test]
    fn test_release_estimation_slope_weighted_fill_end_to_end() {
        let width = 24;
        let height = 24;
        let cell_size = 5.0;
        // inclined plane draining towards decreasing y
        let dem_data: Vec<f32> = (0..width * height)
            .map(|idx| 2000.0 + (idx / width) as f32 * 5.0)
            .collect();
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create(Settings::default())).expect("Failed to create simulation");
        sim.set_dem(&dem_data, width, height, cell_size)
            .expect("Failed to set DEM");
        let roi: Vec<bool> = (0..width * height)
            .map(|idx| {
                let (x, y) = (idx % width, idx / width);
                (4..20).contains(&x) && (4..20).contains(&y)
            })
            .collect();
        sim.set_roi(&roi).expect("Failed to set ROI");
        sim.release_area_fraction = Some(0.25);
        sim.release_fill_method = ReleaseFillMethod::SlopeWeighted;

        block_on(sim.run()).expect("Failed to run simulation");
        assert_eq!(sim.state, SimulationState::Finished);
        // the uniform 45° plane weights every step alike: 256 outline cells
        // -> 25% -> 64 release cells
        assert_eq!(sim.number_particles(), 64 * 8);
        let release_areas =
            block_on(sim.fetch_release_areas()).expect("Failed to fetch release areas");
        assert_eq!(release_areas.iter().filter(|&&t| t > 0.0).count(), 64);
    }

    #[test_log::test]
    fn test_release_estimation_particle_crown_line_end_to_end() {
        let width = 24;
        let height = 24;
        let cell_size = 5.0;
        // inclined plane draining towards decreasing y
        let dem_data: Vec<f32> = (0..width * height)
            .map(|idx| 2000.0 + (idx / width) as f32 * 5.0)
            .collect();
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create(Settings::default())).expect("Failed to create simulation");
        sim.set_dem(&dem_data, width, height, cell_size)
            .expect("Failed to set DEM");
        let roi: Vec<bool> = (0..width * height)
            .map(|idx| {
                let (x, y) = (idx % width, idx / width);
                (4..20).contains(&x) && (4..20).contains(&y)
            })
            .collect();
        sim.set_roi(&roi).expect("Failed to set ROI");
        sim.release_area_fraction = Some(0.25);
        sim.crown_line_method = CrownLineMethod::ParticleSimulation;

        block_on(sim.run()).expect("Failed to run simulation");
        assert_eq!(sim.state, SimulationState::Finished);

        // the crown line is the upstream row y = 19
        let mut crown_cells = 0;
        for (idx, &is_crown) in sim.crown_line.iter().enumerate() {
            if is_crown {
                let (x, y) = (idx % width, idx / width);
                assert_eq!(y, 19, "crown cell outside the upstream row at x={x}");
                crown_cells += 1;
            }
        }
        assert!(
            crown_cells >= 12,
            "only {crown_cells} crown cells detected, expected most of row 19"
        );

        // fill below the crown line is unchanged by the detection method
        assert_eq!(sim.number_particles(), 64 * 8);
        let release_areas =
            block_on(sim.fetch_release_areas()).expect("Failed to fetch release areas");
        assert_eq!(release_areas.iter().filter(|&&t| t > 0.0).count(), 64);
        for (idx, &inside) in roi.iter().enumerate() {
            if !inside {
                assert_eq!(release_areas[idx], 0.0, "release outside outline at {idx}");
            }
        }
    }

    fn create_slope(ncols: usize, nrows: usize, cellsize: f32, slope_degrees: f32) -> Vec<f32> {
        let slope_radians = slope_degrees.to_radians();
        let elevation_rise_per_cell = cellsize * slope_radians.tan();

        // Base starting elevation for the westernmost column edge
        let base_elevation = 100.0;

        // 2. Build the flat row-major data layout
        let mut data = Vec::with_capacity(ncols * nrows);

        for _row in 0..nrows {
            for col in 0..ncols {
                // Elevation increases linearly with the column step index
                let cell_elevation = base_elevation + (col as f32 * elevation_rise_per_cell);
                data.push(cell_elevation);
            }
        }
        data
    }

    /// The web frontend creates the simulation without a DEM, sets the DEM from
    /// data and lets the engine compute the release areas; switching to a DEM
    /// of another size must not keep the previous grid's outline.
    #[test_log::test]
    fn test_computed_release_areas_after_set_dem() {
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings {
            sim_model: Some(SimModel::SlidingBlock),
            release_min_elevation: Some(0.0),
            ..Default::default()
        };
        block_on(sim.create(settings)).expect("Failed to create simulation");
        for size in [16, 24] {
            sim.set_dem(&create_slope(size, size, 5.0, 35.0), size, size, 5.0)
                .expect("Failed to set DEM");
            assert_eq!(sim.roi.len(), size * size);
            block_on(sim.prepare()).expect("Failed to prepare simulation");
            assert!(
                sim.number_particles > 0,
                "no release cells on a {size}x{size} DEM"
            );
        }
    }

    fn setup_simple_sim(slope_angle: f32, cell_size: f32) -> Simulation {
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        // a 6x6 DEM is smaller than the grid models' 3-cell p2g boundary, so
        // the fixture runs independent sliding blocks; tests override the model
        // the step counts asserted by the fixture's users assume CFL 0.5
        let settings = Settings {
            sim_model: Some(SimModel::SlidingBlock),
            cfl: Some(0.5),
            ..Default::default()
        };
        block_on(sim.create(settings)).expect("Failed to create simulation");
        sim.set_dem(
            &create_slope(6, 6, cell_size, slope_angle), // dem_data
            6,                                           // width
            6,                                           // height
            cell_size,                                   // cell_size
        )
        .expect("Failed to set DEM");
        sim.set_release_areas(&[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        ])
        .expect("Failed to set release areas");
        sim
    }

    #[test_log::test]
    fn test_print_default_simulation_buffer_sizes() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create(Settings::default())).expect("Failed to create simulation");
        sim.set_dem(&[0.0; 36], 6, 6, 3.0)
            .expect("Failed to set DEM");
        sim.set_release_areas(&[
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        ])
        .expect("Failed to set release areas");
        block_on(sim.run()).expect("Failed to run default simulation");

        let mut buffers = sim.orchestrator().resources.buffer_sizes();
        buffers.sort_by(|left, right| left.0.cmp(&right.0));
        println!("Default simulation buffers:");
        for (name, size_bytes) in buffers {
            println!(
                "  {name}: {size_bytes} bytes ({:.2} KiB)",
                size_bytes as f64 / 1024.0
            );
        }
    }

    #[test_log::test]
    fn test_creates() {
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        assert_eq!(sim.state, SimulationState::Uninitialized);
        block_on(sim.create_default_with_release_areas(GAR_PATH, GAR_RELEASE_TEXTURE_PATH))
            .expect("Failed to create simulation with default settings and release areas");
        assert_eq!(sim.state, SimulationState::DemLoaded);
        let dem = sim.dem.data1d.clone();
        block_on(sim.create_example(GAR_PATH)).expect("Failed to create example");
        assert!(vecs_are_equal(&dem, &sim.dem.data1d));
    }

    #[test_log::test]
    fn test_evaluate_chamfer_with_roi() {
        // Regression test: the evaluation shaders read the region of interest
        // from the GPU buffer, which must be uploaded from the CPU-side mask
        // before evaluating. Without the upload every ROI read is zero and
        // the chamfer distance is infinite.
        let mut sim = setup_simple_sim(40.0, 3.0);
        block_on(sim.run()).expect("Failed to run simulation");
        let simulated_cells = [14usize, 15, 20, 21];
        let mut peak_flow_thickness = vec![0.0f32; sim.dem.width * sim.dem.height];
        let mut simulated_mask = vec![false; peak_flow_thickness.len()];
        for &cell in &simulated_cells {
            peak_flow_thickness[cell] = 1.0;
            simulated_mask[cell] = true;
        }
        block_on(
            sim.orchestrator
                .write_buffer(BufferName::GridPeakFlowThickness, &peak_flow_thickness),
        )
        .expect("Failed to seed simulated peak flow thickness");

        // ROI identical to the simulated mask: every nearest distance is 0
        sim.set_roi(&simulated_mask).expect("Failed to set roi");
        block_on(sim.upload_roi()).expect("Failed to upload roi");
        let evaluation = block_on(sim.evaluate(sim.settings.peak_flow_thickness_threshold, 0.0))
            .expect("GPU evaluation failed");
        assert!(
            (evaluation.chamfer - 0.0).abs() < 1e-9,
            "chamfer was {}",
            evaluation.chamfer
        );
        assert!(
            (evaluation.iou - 1.0).abs() < 1e-9,
            "iou was {}",
            evaluation.iou
        );

        // ROI narrowed to the two release cells only: the simulated cells
        // that ran downslope are no longer covered, so the chamfer distance
        // is positive but finite
        let mut release_only = vec![false; simulated_mask.len()];
        release_only[14] = true;
        release_only[15] = true;
        sim.set_roi(&release_only).expect("Failed to set roi");
        block_on(sim.upload_roi()).expect("Failed to upload roi");
        let shifted_evaluation =
            block_on(sim.evaluate(sim.settings.peak_flow_thickness_threshold, 0.0))
                .expect("GPU evaluation failed");
        assert!(
            shifted_evaluation.chamfer.is_finite() && shifted_evaluation.chamfer > 0.0,
            "chamfer was {}",
            shifted_evaluation.chamfer
        );
    }

    #[test_log::test]
    fn test_compute_simple() {
        let slope_angle: f32 = 40.0;
        let cell_size: f32 = 3.0;
        let mut sim: Simulation = setup_simple_sim(slope_angle, cell_size);
        block_on(sim.run()).expect("Failed to run simulation");
        assert_eq!(sim.state, SimulationState::Finished);
        let sim_info = block_on(sim.fetch_sim_info()).expect("Failed to fetch sim info");
        info!("Sim info: {:?}", sim_info);
        assert_eq!(sim.elevation_threshold(), 99.9);
        assert!(sim_info.timestep < 6);
        let atomics = block_on(sim.fetch_atomic_values()).expect("Failed to fetch sim info");
        info!("Atomic values: {:?}", atomics);
        assert_eq!(atomics.number_release_particles, 16);
        assert_eq!(atomics.stopped_particles, 16);
        let state = block_on(sim.fetch_particles_state()).expect("Failed to fetch particles");
        for p in state.iter() {
            info!("{:?}", p);
        }
        println!(
            "Particles stopped at step 0: {}",
            state.iter().filter(|state| state.timestep == 0).count()
        );
        assert_eq!(state.iter().filter(|state| state.timestep > 4).count(), 0);
        assert_eq!(state.iter().filter(|state| state.stopped).count(), 16);
        assert_eq!(state.iter().filter(|state| state.out_of_bounds).count(), 16);
        for p in state.iter() {
            info!("{:?}", p);
        }
        let cell_area = cell_size * cell_size;
        let mass_diff = cell_area * (2 * 200) as f32 / slope_angle.to_radians().cos()
            - block_on(sim.get_total_mass()).expect("Failed to get total mass");
        let volume_diff = cell_area * 2_f32 / slope_angle.to_radians().cos()
            - block_on(sim.get_total_volume()).expect("Failed to get total volume");
        println!("Volume difference: {}", volume_diff);
        println!("Mass difference: {}", mass_diff);
        assert!(mass_diff.abs() < 0.4);
        assert!(volume_diff.abs() < 1e-2);
        let max_velocity = block_on(sim.fetch_peak_velocity()).expect("Failed to get max velocity");
        info!(
            "Max velocity after simulation: {:.2} m/s",
            max_velocity.max_value().unwrap(),
        );
        assert!(max_velocity.max_value().unwrap() < 12.0);
    }

    #[test_log::test]
    fn test_compute() {
        if std::env::var("GITHUB_ACTIONS").is_ok() {
            println!("Skipping heavy GPU test on CI (macOS/Windows)");
            return;
        }
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings {
            enable_timestep_data: Some(true),
            dem_path: Some(INCLINED_PLANE_PATH.to_string()),
            release_areas_path: Some(
                INCLINED_PLANE_PATH
                    .to_string()
                    .replace(".png", "releaseTexture.png"),
            ),
            cfl: Some(0.5),
            max_steps: Some(6000),
            sim_model: Some(SimModel::SlidingBlock),
            // the velocity bounds below were tuned for these Voellmy parameters
            // (the defaults before c121632); the steady speed on the 34 deg plane
            // is sqrt(xi h (sin - mu cos)), ~38 m/s here and ~26 m/s with the
            // current defaults
            friction_coefficient: Some(0.155),
            drag_coefficient: Some(4000.0),
            ..Default::default()
        };
        block_on(sim.create(settings)).expect("Failed to create simulation");
        // block_on(sim.create_example(dem_path))
        block_on(sim.run()).expect("Failed to run simulation");
        let debug_buffer: Vec<f32> = block_on(sim.orchestrator.resources.read_buffer(
            &sim.orchestrator.device,
            &sim.orchestrator.queue,
            BufferName::Debug,
        ))
        .expect("Failed to read out_debug_normals_buffer");
        log_debug_buffer(&debug_buffer);
        let peak_velocity =
            block_on(sim.fetch_peak_velocity()).expect("Failed to get max velocity");
        info!("Peak velocity: {:?}", peak_velocity.max_value().unwrap());

        let width = 401usize;
        let x = 900usize;
        let count_above_1 = peak_velocity
            .chunks(width)
            .nth(x)
            .map(|row| row.iter().filter(|&&v| v > 1.0).count())
            .unwrap_or(0);
        info!(
            "Count of cells at x={} with peak velocity > 1: {}",
            x, count_above_1
        );

        let sim_info: SimInfo = *block_on(sim.orchestrator.resources.read_buffer(
            &sim.orchestrator.device,
            &sim.orchestrator.queue,
            BufferName::SimInfo,
        ))
        .expect("failed to read SimInfo buffer")
        .first()
        .expect("SimInfo buffer was empty");
        info!("Read sim info: {:?}", sim_info);
        // particles dont stop, they fall off the DEM
        let state = block_on(sim.fetch_particles_state()).expect("Failed to read particles buffer");
        info!(
            "Min step particle stopped: {}",
            state.iter().map(|state| state.timestep).min().unwrap()
        );
        info!(
            "Max step particle stopped: {}",
            state.iter().map(|state| state.timestep).max().unwrap()
        );
        // TODO fix this test
        assert_eq!(
            state.iter().filter(|state| state.timestep > 4900).count(),
            0
        );
        println!(
            "Particles stopped at step 0: {}",
            state.iter().filter(|state| state.timestep == 0).count()
        );
        assert!(state.iter().filter(|state| state.timestep == 0).count() < 20);
        // the timestep data follows the middle particle until it falls off the DEM
        let tracked = &state[state.len() / 2];
        assert!(tracked.out_of_bounds);
        let tracked_steps = tracked.timestep as usize;

        let max_velocity = block_on(sim.fetch_peak_velocity()).expect("Failed to get max velocity");

        info!(
            "Max velocity after simulation: {:.2} m/s",
            max_velocity.max_value().unwrap(),
        );
        assert!(max_velocity.max_value().unwrap() > 25.0);
        assert!(max_velocity.max_value().unwrap() < 60.0);

        let max_steps = sim.settings.max_steps as usize;
        let timestep_data =
            block_on(sim.fetch_timestep_data()).expect("Failed to read timestep data buffer");
        let timesteps = sim_info.timestep as usize;
        assert!(
            timestep_data.position.len() <= max_steps,
            "Expected timestep data length to be less than max_steps {}, but got {}",
            max_steps,
            timestep_data.position.len()
        );

        // velocity X should be above 30.0 after step 500
        assert!(timestep_data.velocity.len() >= tracked_steps);
        for (i, velocity) in timestep_data
            .velocity
            .iter()
            .enumerate()
            .take(tracked_steps)
            .skip(500)
        {
            let vel_x = velocity[0];
            assert!(
                vel_x > 30.0,
                "Velocity X dropped below 30.0 (value: {}) at step {}",
                vel_x,
                i
            );
        }

        // monotonically increasing position X
        for i in 1..timesteps {
            let pos_prev = timestep_data.position[i - 1][0];
            let pos_curr = timestep_data.position[i][0];
            if pos_curr != 0.0 && pos_curr.is_finite() {
                assert!(
                    pos_curr > pos_prev,
                    "Position X did not increase at step {}: {} -> {}",
                    i,
                    pos_prev,
                    pos_curr
                );
            }
        }

        let (com_x, com_y, com_elevation) =
            block_on(sim.get_center_of_mass()).expect("Failed to get center of mass");
        info!(
            "Center of mass: ({:?}, {:?}, {:?})",
            com_x, com_y, com_elevation
        );
    }

    #[test_log::test]
    fn test_compute_particles_finishes_direct_run() {
        let mut sim = setup_simple_sim(40.0, 3.0);
        block_on(sim.prepare()).expect("Failed to prepare simulation");

        block_on(sim.compute_particles()).expect("Failed to run simulation");

        assert_eq!(sim.state, SimulationState::Finished);
        block_on(sim.fetch_peak_velocity()).expect("Failed to fetch finished results");
    }

    #[test_log::test]
    fn test_run_without_particles_returns_error() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        sim.set_dem(&create_slope(6, 6, 3.0, 40.0), 6, 6, 3.0)
            .expect("Failed to set DEM");
        sim.set_release_areas(&[0.0; 36])
            .expect("Failed to set release areas");

        assert!(block_on(sim.run()).is_err());
        assert_ne!(sim.state, SimulationState::Finished);
    }

    fn log_debug_buffer(buffer: &[f32]) {
        info!("Debug buffer length: {}", buffer.len());
        for (i, value) in buffer.iter().enumerate() {
            if *value != 0.0 {
                info!("{}: {}", i, value);
            }
        }
    }

    #[test_log::test]
    // Expected GPU outputs as computed in f32; some differ from the std
    // constants in the last digit and are compared exactly.
    #[allow(clippy::approx_constant)]
    fn test_analyze_terrain_curvilinear() {
        if std::env::var("GITHUB_ACTIONS").is_ok()
            && (cfg!(target_os = "macos") || cfg!(target_os = "windows"))
        {
            println!("Skipping heavy GPU test on CI (macOS/Windows)");
            return;
        }
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        let dem: &[f32] = &[
            15.0, 9.0, 8.0, 9.0, 12.0, 6.0, 3.0, 2.0, 3.0, 6.0, 4.0, 1.0, 0.0, 1.0, 4.0, 6.0, 3.0,
            2.0, 3.0, 6.0, 12.0, 9.0, 8.0, 9.0, 12.0,
        ];
        let expected_slope_angle: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 65.90516, 63.43495, 65.90516, 0.0, 0.0, 45.0, 0.0, 45.0,
            0.0, 0.0, 65.90516, 63.43495, 65.90516, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_slope_aspect: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 26.565048, 0.0, 333.43494, 0.0, 0.0, 90.0, -1.0, 270.0,
            0.0, 0.0, 153.43495, 180.0, 206.56505, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_terrain_l_x: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.4142135, 1.0, 1.4142135, 0.0, 0.0, 1.4142135, 1.0,
            1.4142135, 0.0, 0.0, 1.4142135, 1.0, 1.4142135, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_terrain_l_y: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.2360678, 2.2360678, 2.2360678, 0.0, 0.0, 1.0, 1.0, 1.0,
            0.0, 0.0, 2.2360678, 2.2360678, 2.2360678, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_terrain_jacobian: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.4494896, 2.2360678, 2.4494896, 0.0, 0.0, 1.4142135,
            1.0, 1.4142135, 0.0, 0.0, 2.4494896, 2.2360678, 2.4494896, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ];
        let expected_k_xx: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.20412414, 0.22360678, 0.20412414, 0.0, 0.0, 0.35355335,
            0.5, 0.35355335, 0.0, 0.0, 0.20412414, 0.22360678, 0.20412414, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ];
        let expected_k_yy: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.40824828, 0.44721356, 0.40824828, 0.0, 0.0, 0.7071067,
            1.0, 0.7071067, 0.0, 0.0, 0.40824828, 0.44721356, 0.40824828, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ];
        let expected_k_xy: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.07654655, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_g_x: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.936717, -0.0, -6.936717, 0.0, 0.0, 6.936717, -0.0,
            -6.936717, 0.0, 0.0, 6.936717, -0.0, -6.936717, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_g_y: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.77433, 8.77433, 8.77433, 0.0, 0.0, -0.0, -0.0, -0.0,
            0.0, 0.0, -8.77433, -8.77433, -8.77433, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let release: &[f32] = &[1.0; 25];
        sim.set_dem(dem, 5, 5, 2.0).expect("Failed to set DEM");
        sim.set_release_areas(release)
            .expect("Failed to set release areas");
        sim.settings.sim_model = 1;
        block_on(sim.prepare()).expect("Failed to prepare simulation");
        let slope_angle = block_on(sim.fetch_slope_angle())
            .expect("Failed to fetch slope angle")
            .to_vec();
        let slope_aspect = block_on(sim.fetch_slope_aspect())
            .expect("Failed to fetch slope aspect")
            .to_vec();
        let l_x = block_on(sim.get_terrain_geometry_x()).expect("Failed to get terrain metric l_x");
        let l_y = block_on(sim.get_terrain_geometry_y()).expect("Failed to get terrain metric l_y");
        let jacobian =
            block_on(sim.get_terrain_geometry_z()).expect("Failed to get terrain metric j");
        let (k_xx, k_yy, k_xy) =
            block_on(sim.get_curvature()).expect("Failed to get terrain metric curvature");
        let (g_x, g_y) =
            block_on(sim.get_slope_gravity()).expect("Failed to get terrain metric gravity ");
        info!("slope_angle: {:?}", slope_angle);
        info!("slope_aspect: {:?}", slope_aspect);
        info!("l_x: {:?}", l_x);
        info!("l_y: {:?}", l_y);
        info!("jacobian: {:?}", jacobian);
        info!("g_x: {:?}", g_x);
        info!("g_y: {:?}", g_y);
        info!("k_xx: {:?}", k_xx);
        info!("k_yy: {:?}", k_yy);
        info!("k_xy: {:?}", k_xy);

        for idx in 0..25 {
            assert!((l_x[idx] - expected_terrain_l_x[idx]).abs() < 1e-6);
            assert!((l_y[idx] - expected_terrain_l_y[idx]).abs() < 1e-6);
            assert!((jacobian[idx] - expected_terrain_jacobian[idx]).abs() < 1e-6);

            assert!((k_xx[idx] - expected_k_xx[idx]).abs() < 1e-6);
            assert!((k_yy[idx] - expected_k_yy[idx]).abs() < 1e-6);
            assert!((k_xy[idx] - expected_k_xy[idx]).abs() < 1e-6);

            assert!((slope_angle[idx] - expected_slope_angle[idx]).abs() < 1e-1);
            assert!((slope_aspect[idx] - expected_slope_aspect[idx]).abs() < 1e-1);

            assert!((g_x[idx] - expected_g_x[idx]).abs() < 1e-6);
            assert!((g_y[idx] - expected_g_y[idx]).abs() < 1e-6);
        }
    }

    #[test_log::test]
    // Expected GPU outputs as computed in f32; some differ from the std
    // constants in the last digit and are compared exactly.
    #[allow(clippy::approx_constant)]
    fn test_analyze_terrain() {
        if std::env::var("GITHUB_ACTIONS").is_ok()
            && (cfg!(target_os = "macos") || cfg!(target_os = "windows"))
        {
            println!("Skipping heavy GPU test on CI (macOS/Windows)");
            return;
        }
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        let dem: &[f32] = &[
            15.0, 9.0, 8.0, 9.0, 12.0, 6.0, 3.0, 2.0, 3.0, 6.0, 4.0, 1.0, 0.0, 1.0, 4.0, 6.0, 3.0,
            2.0, 3.0, 6.0, 12.0, 9.0, 8.0, 9.0, 12.0,
        ];
        let expected_slope_angle: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 65.90516, 63.43495, 65.90516, 0.0, 0.0, 45.0, 0.0, 45.0,
            0.0, 0.0, 65.90516, 63.43495, 65.90516, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_slope_aspect: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 26.565048, 0.0, 333.43494, 0.0, 0.0, 90.0, -1.0, 270.0,
            0.0, 0.0, 153.43495, 180.0, 206.56505, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_normals_x: &[f32] = &[
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.40824828,
            -0.0,
            -0.40824828,
            0.0,
            0.0,
            0.7071067,
            -0.0,
            -0.7071067,
            0.0,
            0.0,
            0.40824828,
            -0.0,
            -0.40824828,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let expected_normals_y: &[f32] = &[
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.81649655,
            0.8944271,
            0.81649655,
            0.0,
            0.0,
            -0.0,
            -0.0,
            -0.0,
            0.0,
            0.0,
            -0.81649655,
            -0.8944271,
            -0.81649655,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let expected_normals_z: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.40824828, 0.44721356, 0.40824828, 0.0, 0.0, 0.7071067,
            1.0, 0.7071067, 0.0, 0.0, 0.40824828, 0.44721356, 0.40824828, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ];
        let expected_k_xx: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5,
            0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_k_yy: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let expected_k_xy: &[f32] = &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0,
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let release: &[f32] = &[1.0; 25];
        sim.set_dem(dem, 5, 5, 2.0).expect("Failed to set DEM");
        sim.set_release_areas(release)
            .expect("Failed to set release areas");
        sim.settings.sim_model = 0;
        block_on(sim.prepare()).expect("Failed to prepare simulation");
        let slope_angle = block_on(sim.fetch_slope_angle())
            .expect("Failed to fetch slope angle")
            .to_vec();
        let slope_aspect = block_on(sim.fetch_slope_aspect())
            .expect("Failed to fetch slope aspect")
            .to_vec();
        let normals_x =
            block_on(sim.get_terrain_geometry_x()).expect("Failed to get terrain metric l_x");
        let normals_y =
            block_on(sim.get_terrain_geometry_y()).expect("Failed to get terrain metric l_y");
        let normals_z =
            block_on(sim.get_terrain_geometry_z()).expect("Failed to get terrain metric j");
        let (k_xx, k_yy, k_xy) =
            block_on(sim.get_curvature()).expect("Failed to get terrain metric curvature");
        info!("slope_angle: {:?}", slope_angle);
        info!("slope_aspect: {:?}", slope_aspect);
        info!("normals_x: {:?}", normals_x);
        info!("normals_y: {:?}", normals_y);
        info!("normals_z: {:?}", normals_z);
        info!("k_xx: {:?}", k_xx);
        info!("k_yy: {:?}", k_yy);
        info!("k_xy: {:?}", k_xy);

        for idx in 0..25 {
            assert!((normals_x[idx] - expected_normals_x[idx]).abs() < 1e-6);
            assert!((normals_y[idx] - expected_normals_y[idx]).abs() < 1e-6);
            assert!((normals_z[idx] - expected_normals_z[idx]).abs() < 1e-6);

            assert!((k_xx[idx] - expected_k_xx[idx]).abs() < 1e-6);
            assert!((k_yy[idx] - expected_k_yy[idx]).abs() < 1e-6);
            assert!((k_xy[idx] - expected_k_xy[idx]).abs() < 1e-6);

            assert!((slope_angle[idx] - expected_slope_angle[idx]).abs() < 1e-1);
            assert!((slope_aspect[idx] - expected_slope_aspect[idx]).abs() < 1e-1);
        }
    }
    #[test_log::test]
    fn test_load_release_areas() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create_example(INCLINED_PLANE_PATH)).unwrap();
        block_on(sim.prepare()).expect("Failed to prepare simulation");
        let number_release_cells = block_on(sim.load_release_areas()).unwrap();
        let release_thickness = block_on(sim.fetch_release_areas()).unwrap();
        info!(
            "Read release_texture: len: {} max: {:?} {:?}",
            release_thickness.len(),
            release_thickness.max_value(),
            release_thickness[1020..1040].to_vec(),
        );
        assert_eq!(number_release_cells, 3245);
        assert_eq!(release_thickness.iter().filter(|&&x| x > 0.0).count(), 3245);
        assert!(
            release_thickness
                .iter()
                .all(|&x| x == 0.0 || (x - 1.0).abs() < 1e-6)
        );
        info!("Read number_release_cells: {:?}", number_release_cells);
    }
    /// Writes a shapefile covering the west half of `dem` and returns its path.
    fn write_release_shapefile(
        dir: &tempfile::TempDir,
        dem: &Dem,
        thickness: Option<f64>,
    ) -> String {
        use shapefile::dbase::{FieldValue, Record, TableWriterBuilder};
        use shapefile::{Point, Polygon, PolygonRing, Writer};

        let bounds = &dem.bounds;
        let (xmin, ymin) = (bounds.xmin as f64, bounds.ymin as f64);
        let (xmid, ymax) = (
            (bounds.xmin as f64 + bounds.xmax as f64) / 2.0,
            bounds.ymax as f64,
        );
        let path = dir.path().join("release.shp");
        let table =
            TableWriterBuilder::new().add_numeric_field("thickness".try_into().unwrap(), 10, 3);
        let mut writer = Writer::from_path(&path, table).unwrap();
        let mut record = Record::default();
        record.insert("thickness".to_string(), FieldValue::Numeric(thickness));
        let ring = vec![
            Point::new(xmin, ymin),
            Point::new(xmin, ymax),
            Point::new(xmid, ymax),
            Point::new(xmid, ymin),
            Point::new(xmin, ymin),
        ];
        writer
            .write_shape_and_record(
                &Polygon::with_rings(vec![PolygonRing::Outer(ring)]),
                &record,
            )
            .unwrap();
        path.to_str().unwrap().to_string()
    }

    #[test_log::test]
    fn test_shapefile_release_thickness_prefers_setting_then_attributes() {
        if std::env::var("GITHUB_ACTIONS").is_ok() {
            println!("Skipping slow test on CI");
            return;
        }
        let tmp_dir = tempfile::tempdir().unwrap();
        for (attribute, setting, expected, has_thickness) in [
            (Some(2.5), f32::NAN, 2.5, true),
            (
                None,
                f32::NAN,
                compute_core::DEFAULT_RELEASE_THICKNESS,
                false,
            ),
            (Some(2.5), 1.75, 1.75, true),
            (None, 1.75, 1.75, false),
        ] {
            let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
            block_on(sim.create_example(INCLINED_PLANE_PATH)).unwrap();
            sim.settings.release_thickness = setting;
            sim.release_areas_path = Some(write_release_shapefile(&tmp_dir, &sim.dem, attribute));

            block_on(sim.prepare()).expect("Failed to prepare simulation");

            let release_thickness = block_on(sim.fetch_release_areas()).unwrap();
            let released: Vec<f32> = release_thickness
                .iter()
                .copied()
                .filter(|&x| x > 0.0)
                .collect();
            assert!(!released.is_empty());
            assert!(released.iter().all(|&x| x == expected));
            assert_eq!(sim.release_source_has_thickness(), has_thickness);
        }
    }

    #[test_log::test]
    fn test_arrays_hold_their_own_release_thickness() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        assert!(!sim.release_source_has_thickness());
        sim.release_areas_array = Some(vec![1.0]);
        assert!(sim.release_source_has_thickness());
    }

    #[test_log::test]
    fn test_computed_release_thickness_defaults_and_can_be_set() {
        if std::env::var("GITHUB_ACTIONS").is_ok() {
            println!("Skipping slow test on CI");
            return;
        }
        for (setting, expected) in [
            (f32::NAN, compute_core::DEFAULT_RELEASE_THICKNESS),
            (1.75, 1.75),
        ] {
            let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
            block_on(sim.create_example(INCLINED_PLANE_PATH)).unwrap();
            sim.release_areas_path = None;
            sim.settings.release_thickness = setting;
            sim.settings.release_min_elevation = 0.0;
            block_on(sim.prepare()).expect("Failed to prepare simulation");

            let release_thickness = block_on(sim.fetch_release_areas()).unwrap();
            let released: Vec<f32> = release_thickness
                .iter()
                .copied()
                .filter(|&x| x > 0.0)
                .collect();
            assert!(!released.is_empty());
            assert!(released.iter().all(|&x| x == expected));
        }
    }

    #[test_log::test]
    fn test_release_thickness_replaces_the_thickness_of_release_cells() {
        let mut sim = setup_varying_release_sim();
        sim.settings.release_thickness = 1.5;
        block_on(sim.prepare()).expect("Failed to prepare simulation");

        let release_thickness = block_on(sim.fetch_release_areas()).unwrap();
        let released = release_thickness.iter().filter(|&&x| x == 1.5).count();
        let free = release_thickness.iter().filter(|&&x| x == 0.0).count();
        assert_eq!(released, 64);
        assert_eq!(free, 40 * 40 - 64);
    }

    #[test_log::test]
    fn test_load_release_areas_gar() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create_example(GAR_PATH)).unwrap();
        block_on(sim.prepare()).expect("Failed to prepare simulation");
        let number_release_cells = block_on(sim.load_release_areas()).unwrap();
        let release_thickness = block_on(
            sim.orchestrator
                .read_buffer::<f32>(BufferName::ReleaseAreas),
        )
        .expect("Failed to get release_areas");
        info!(
            "Read release_texture: len: {} max: {:?} {:?}",
            release_thickness.len(),
            release_thickness.max_value().unwrap(),
            release_thickness[1020..1040].to_vec(),
        );
        assert_eq!(number_release_cells, 1628);
        assert_eq!(release_thickness.iter().filter(|&&x| x > 0.0).count(), 1628);
        assert!(
            release_thickness
                .iter()
                .all(|&x| x == 0.0 || (x - 1.2).abs() < 1e-6)
        );
        info!("Read number_release_cells: {:?}", number_release_cells);
    }

    /// Particles of every placement must lie in release cells under the
    /// floor(position / cell_size) convention of the simulation kernels.
    /// The L-shaped release has concave and convex edges on all four
    /// sides, and one cell below RELEASE_THICKNESS_THRESHOLD that must
    /// neither be seeded nor counted when sizing the particle buffer.
    #[test_log::test]
    fn test_particles_stay_in_release_cells() {
        const WIDTH: usize = 12;
        const HEIGHT: usize = 10;
        const CELL_SIZE: f32 = 5.0;
        const PARTICLES_PER_CELL: u32 = 8;
        let is_release_cell = |x: usize, y: usize| {
            (2..=8).contains(&x) && (2..=6).contains(&y) && !(x >= 5 && y >= 5)
        };
        let dem: Vec<f32> = (0..WIDTH * HEIGHT)
            .map(|idx| 1000.0 - 3.0 * (idx / WIDTH) as f32 * CELL_SIZE)
            .collect();
        let mut release: Vec<f32> = (0..WIDTH * HEIGHT)
            .map(|idx| f32::from(is_release_cell(idx % WIDTH, idx / WIDTH)))
            .collect();
        release[8 * WIDTH + 10] = 0.5 * compute_core::RELEASE_THICKNESS_THRESHOLD;
        let release_cells = release
            .iter()
            .filter(|&&thickness| thickness == 1.0)
            .count();
        assert_eq!(release_cells, 27);

        for placement in [
            ParticlePlacement::Random,
            ParticlePlacement::Relaxed,
            ParticlePlacement::UniformRandom,
            ParticlePlacement::UniformRelaxed,
        ] {
            let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
            sim.set_dem(&dem, WIDTH, HEIGHT, CELL_SIZE)
                .expect("Failed to set DEM");
            sim.set_release_areas(&release)
                .expect("Failed to set release areas");
            sim.settings.released_particles_per_cell = PARTICLES_PER_CELL;
            sim.particle_placement = placement;
            block_on(sim.prepare()).expect("Failed to prepare simulation");
            assert_eq!(
                sim.number_particles as usize,
                release_cells * PARTICLES_PER_CELL as usize
            );

            let positions = block_on(sim.fetch_particles_position())
                .expect("Failed to fetch particle positions")
                .clone();
            assert_eq!(positions.len(), sim.number_particles as usize);
            let mut particles_per_cell = vec![0u32; WIDTH * HEIGHT];
            for &[x, y] in &positions {
                let cell_x = (x / CELL_SIZE).floor();
                let cell_y = (y / CELL_SIZE).floor();
                assert!(
                    cell_x >= 0.0
                        && cell_y >= 0.0
                        && is_release_cell(cell_x as usize, cell_y as usize),
                    "particle ({x}, {y}) outside the release cells ({placement})"
                );
                particles_per_cell[cell_y as usize * WIDTH + cell_x as usize] += 1;
            }
            if !placement.is_relaxed() {
                for (idx, &count) in particles_per_cell.iter().enumerate() {
                    let expected = if is_release_cell(idx % WIDTH, idx / WIDTH) {
                        PARTICLES_PER_CELL
                    } else {
                        0
                    };
                    assert_eq!(count, expected, "seeded particles in cell {idx}");
                }
            }
            if placement == ParticlePlacement::UniformRandom {
                // seeding order: particle n of a cell lies in stratum n; 8 per
                // cell are 3 rows of 2, 3 and 3 equal-area strata
                let count = PARTICLES_PER_CELL as usize;
                let rows = (count as f32).sqrt().round() as usize;
                let row_start = |row: usize| row * count / rows;
                for (index, &[x, y]) in positions.iter().enumerate() {
                    let local_x = x / CELL_SIZE - (x / CELL_SIZE).floor();
                    let local_y = y / CELL_SIZE - (y / CELL_SIZE).floor();
                    let row = (0..rows)
                        .find(|&row| local_y * (count as f32) < row_start(row + 1) as f32)
                        .expect("particle above the last stratum row");
                    let row_count = row_start(row + 1) - row_start(row);
                    let column = ((local_x * row_count as f32) as usize).min(row_count - 1);
                    assert_eq!(
                        row_start(row) + column,
                        index % count,
                        "particle {index} at ({x}, {y}) outside its stratum"
                    );
                }
            }
        }
    }

    #[test_log::test]
    fn test_initialize_particles() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create_example(INCLINED_PLANE_PATH)).expect("Failed to create example");
        sim.settings.released_particles_per_cell = 10;
        info!("Sim settings: {:?}", sim.settings);
        block_on(sim.analyze_terrain()).expect("Failed to analyze terrain");
        let data = block_on(data_processor::load_release_areas(
            RELEASE_TEXTURE_PATH,
            &sim.dem,
            sim.settings.release_thickness_or_default(),
        ))
        .expect("Failed to read release areas")
        .thickness;
        let number_release_cells: u32 =
            block_on(sim.load_release_areas()).expect("Failed to load_release_areas");
        block_on(sim.orchestrator.run_initialize_particles(
            &sim.settings,
            number_release_cells * sim.settings.released_particles_per_cell,
            ParticlePlacement::Relaxed,
        ))
        .expect("Failed to run initialize_particles shader");
        let atomic_values = block_on(
            sim.orchestrator
                .read_buffer::<AtomicValues>(BufferName::AtomicValues),
        )
        .expect("Failed to read atomic values buffer")[0];
        info!("Atomic values: {:?}", atomic_values);
        let number_release_particles = atomic_values.number_release_particles;
        info!("Number release particles: {}", number_release_particles);
        assert_eq!(number_release_particles, 3245 * 10);
        assert_eq!(data.iter().filter(|&&x| x > 0.0).count(), 3245);
        let positions = block_on(
            sim.orchestrator
                .read_buffer::<f32>(BufferName::ParticlesPosition),
        )
        .expect("Failed to read particles buffer");
        info!(
            "Min: {:?} Max: {:?} Hist: {:?}",
            positions.min_value().unwrap(),
            positions.max_value().unwrap(),
            positions.hist_float()
        );
        assert_eq!(number_release_particles as usize * 2, positions.len());
        for chunk in positions.as_chunks::<2>().0 {
            let [x, y] = chunk;
            assert!(*x > 100.0);
            assert!(*x < 400.0);
            assert!(*y < 1150.0);
            assert!(*y > 850.0);
        }

        let start_elevations = block_on(
            sim.orchestrator
                .read_buffer::<f32>(BufferName::ParticlesElevation),
        )
        .expect("Failed to read particles buffer");
        for elevation in start_elevations.iter() {
            assert!(*elevation > 3000.0);
            assert!(*elevation < 3350.0);
        }
        let mass = block_on(
            sim.orchestrator
                .read_buffer::<f32>(BufferName::ParticlesMass),
        )
        .expect("Failed to read particles buffer");
        info!("len mass: {}", mass.len());
        info!(
            "Mass values min: {:?}, max: {:?}",
            mass.min_value().unwrap(),
            mass.max_value().unwrap()
        );
        for m in mass.iter() {
            assert!((*m - 603.1099).abs() < 1e-1);
        }
        let unique_values = positions
            .iter()
            .map(|p| p.to_bits())
            .collect::<HashSet<_>>()
            .len();
        info!(
            "Unique values: {}, {}%",
            unique_values,
            unique_values as f32 / positions.len() as f32 * 100.0
        );
        assert!(
            unique_values as f32 / positions.len() as f32 > 0.98,
            "Duplicate position found in vector"
        );
    }

    #[test_log::test]
    fn test_run_n_steps_prepares_and_resumes() {
        let mut sim = setup_simple_sim(40.0, 3.0);

        let initial = block_on(sim.run_n_steps(0)).expect("Failed to prepare simulation");
        assert_eq!(initial.timestep, 0);
        assert_eq!(sim.state, SimulationState::Running);

        let advanced = block_on(sim.run_n_steps(1)).expect("Failed to advance simulation");
        assert_eq!(advanced.timestep, 1);
        assert_eq!(sim.state, SimulationState::Running);

        // the particles leave the 6x6 DEM during the fourth step
        let resumed = block_on(sim.run_n_steps(3)).expect("Failed to resume simulation");
        assert_eq!(resumed.timestep, 4);

        let finished = block_on(sim.run_n_steps(1)).expect("Failed to resume simulation");
        assert_eq!(finished.timestep, resumed.timestep);
        assert_eq!(sim.state, SimulationState::Finished);

        let atomics = block_on(sim.fetch_atomic_values()).expect("Failed to fetch atomic values");
        assert_eq!(atomics.stopped_particles, sim.number_particles);
    }

    #[test_log::test]
    fn test_run_n_steps_clamps_to_max_steps() {
        let mut sim = setup_simple_sim(40.0, 3.0);
        // the particles would need four steps to leave the DEM
        sim.settings.max_steps = 1;

        let result = block_on(sim.run_n_steps(u32::MAX)).expect("Failed to advance simulation");

        assert_eq!(result.timestep, 1);
        assert_eq!(sim.state, SimulationState::Finished);
    }

    #[test_log::test]
    fn test_curvilinear_velocity_z_is_tangent_to_bed() {
        let mut sim = setup_simple_sim(40.0, 3.0);
        sim.settings.sim_model = SimModel::Curvilinear.as_int();
        sim.set_dem(&create_slope(16, 16, 3.0, 40.0), 16, 16, 3.0)
            .expect("Failed to set interior test DEM");
        let mut release = vec![0.0; 16 * 16];
        for y in 6..10 {
            for x in 6..10 {
                release[y * 16 + x] = 1.0;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set interior release");
        block_on(sim.prepare()).expect("Failed to prepare MPM simulation");
        let number_particles = sim.number_particles as usize;

        let velocity_z = block_on(sim.fetch_particles_velocity_z())
            .expect("Failed to fetch MPM vertical velocity");

        assert_eq!(velocity_z.len(), number_particles);
        assert!(velocity_z.iter().all(|velocity| *velocity == 0.0));

        block_on(sim.run_n_steps(1)).expect("Failed to advance curvilinear simulation");
        let velocity_z = block_on(sim.fetch_particles_velocity_z())
            .expect("Failed to fetch vertical velocity")
            .clone();
        let velocity_xy =
            block_on(sim.fetch_particles_velocity()).expect("Failed to fetch horizontal velocity");
        assert!(velocity_z.iter().any(|velocity| velocity.abs() > 1e-3));
        for (horizontal, vertical) in velocity_xy.iter().zip(velocity_z) {
            assert!(vertical.is_finite());
            assert!(vertical.abs() <= horizontal[0].hypot(horizontal[1]) * 2.0);
        }
    }

    #[test_log::test]
    fn test_sorted_p2g_matches_direct_p2g() {
        // the tile-sorted P2G must reproduce the direct P2G up to the rounding
        // of single contributions, on the integer grid (forced with
        // integer_atomics, so this runs on float-atomic GPUs as well) and on
        // the float grid
        for model in [
            SimModel::Curvilinear,
            SimModel::TerrainFollowing,
            SimModel::GlobalCartesian,
        ] {
            for integer_atomics in [true, false] {
                check_sorted_p2g_matches_direct_p2g(model, integer_atomics);
            }
        }
    }

    fn check_sorted_p2g_matches_direct_p2g(model: SimModel, integer_atomics: bool) {
        let supported = block_on(Simulation::new())
            .expect("Failed to create Simulation")
            .orchestrator
            .float32_atomic_supported();
        if !integer_atomics && !supported {
            info!("{model}: no float atomics, only the integer grid is compared");
            return;
        }
        let run = |sort_interval: u32| {
            let mut sim = setup_simple_sim(30.0, 5.0);
            sim.update_settings(&Settings {
                integer_atomics: Some(integer_atomics),
                ..Default::default()
            })
            .expect("Failed to select the atomic variant");
            sim.settings.sim_model = model.as_int();
            sim.particle_placement = ParticlePlacement::Random;
            sim.orchestrator.particle_sort_interval = sort_interval;
            sim.set_dem(&create_slope(40, 40, 5.0, 30.0), 40, 40, 5.0)
                .expect("Failed to set DEM");
            let mut release = vec![0.0; 40 * 40];
            for y in 12..28 {
                for x in 22..34 {
                    release[y * 40 + x] = 1.0;
                }
            }
            sim.set_release_areas(&release)
                .expect("Failed to set release");
            block_on(sim.run_n_steps(40)).expect("Failed to run");
            assert_eq!(sim.orchestrator.has_float32_atomic(), !integer_atomics);
            assert_eq!(
                sim.orchestrator.particle_sort_enabled(),
                sort_interval > 0,
                "{model}: the grid sorts with an interval"
            );
            let positions = block_on(sim.fetch_particles_position())
                .expect("Failed to fetch positions")
                .clone();
            let grid_mass: Vec<u32> = block_on(sim.orchestrator.read_buffer(BufferName::GridMass))
                .expect("Failed to read grid mass");
            let grid_momentum: Vec<u32> =
                block_on(sim.orchestrator.read_buffer(BufferName::GridMomentum))
                    .expect("Failed to read grid momentum");
            (positions, grid_mass, grid_momentum)
        };
        let (direct_positions, direct_mass, direct_momentum) = run(0);
        assert!(direct_mass.iter().any(|mass| *mass > 0));
        let (sorted_positions, sorted_mass, sorted_momentum) = run(3);
        // A contribution holds up to ~1e6 units of the range-based factors,
        // which f32 resolves to ~0.1 unit: the separately compiled shaders
        // may contract the weights differently and flip a rounding by one
        // unit, which 40 steps grow to ~1e-5 of the node values.
        let assert_close = |direct: &[u32], sorted: &[u32], signed: bool, name: &str| {
            let value = |v: u32| match (integer_atomics, signed) {
                (false, _) => f32::from_bits(v) as f64,
                (true, true) => v as i32 as f64,
                (true, false) => v as f64,
            };
            let max = direct.iter().map(|&v| value(v).abs()).fold(0.0, f64::max);
            let worst = direct
                .iter()
                .zip(sorted)
                .map(|(&d, &s)| (value(d) - value(s)).abs())
                .fold(0.0, f64::max);
            info!(
                "{model}, integer atomics {integer_atomics}: sorted {name} differs by {:.2e} of \
                 the maximum",
                worst / max
            );
            assert!(
                worst <= 1e-4 * max,
                "{model}, integer atomics {integer_atomics}: sorted {name} differs by {worst} \
                 of {max}"
            );
        };
        assert_close(&direct_mass, &sorted_mass, false, "mass");
        assert_close(&direct_momentum, &sorted_momentum, true, "momentum");
        // the sort permutes the particles: compare the sorted coordinates
        let sorted_axis = |positions: &[[f32; 2]], axis: usize| {
            let mut values: Vec<f32> = positions.iter().map(|p| p[axis]).collect();
            values.sort_by(f32::total_cmp);
            values
        };
        let worst_position = (0..2)
            .flat_map(|axis| {
                sorted_axis(&direct_positions, axis)
                    .into_iter()
                    .zip(sorted_axis(&sorted_positions, axis))
                    .map(|(d, s)| (d - s).abs())
            })
            .fold(0.0f32, f32::max);
        assert!(
            worst_position <= 1e-2,
            "{model}: sorted positions differ by {worst_position} m"
        );
    }

    /// Wall time of a full run per grid model on one scenario. Run with
    /// `cargo test -p simulation --release model_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn model_timing() {
        // 3 km x 1 km bed flattening into a runout, with cross-slope undulation
        const COLS: usize = 600;
        const ROWS: usize = 200;
        const CELL: f32 = 5.0;
        let mut dem = vec![0.0; COLS * ROWS];
        for row in 0..ROWS {
            for col in 0..COLS {
                let x = col as f32 * CELL;
                let y = row as f32 * CELL;
                let length = COLS as f32 * CELL;
                dem[row * COLS + col] =
                    0.85 * x * x / (2.0 * length) + 4.0 * (y / 60.0).sin() * (x / 300.0).cos();
            }
        }
        let release_block = |rows: std::ops::Range<usize>, cols: std::ops::Range<usize>| {
            let mut release = vec![0.0; COLS * ROWS];
            for row in rows {
                for col in cols.clone() {
                    release[row * COLS + col] = 1.0;
                }
            }
            release
        };
        let releases = [
            release_block(80..120, 480..520),
            release_block(40..160, 450..550),
        ];

        for (release, model) in releases.iter().flat_map(|release| {
            [
                SimModel::Curvilinear,
                SimModel::TerrainFollowing,
                SimModel::GlobalCartesian,
            ]
            .map(|model| (release, model))
        }) {
            let mut best = f64::INFINITY;
            let mut steps = 0;
            let mut flags = SimInfoFlags::empty();
            let mut particles = 0;
            for _ in 0..3 {
                let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
                let settings = Settings {
                    sim_model: Some(model),
                    ..Default::default()
                };
                block_on(sim.create(settings)).expect("Failed to create simulation");
                sim.particle_placement = ParticlePlacement::Random;
                sim.set_dem(&dem, COLS, ROWS, CELL)
                    .expect("Failed to set DEM");
                sim.set_release_areas(release)
                    .expect("Failed to set release");
                block_on(sim.prepare()).expect("Failed to prepare");
                let start = Instant::now();
                block_on(sim.run()).expect("Failed to run");
                best = best.min(start.elapsed().as_secs_f64());
                let info = block_on(sim.fetch_sim_info()).expect("Failed to read sim info");
                steps = info.timestep;
                flags = info.parsed_flags();
                particles = info.number_particles;
            }
            println!(
                "{model}: {best:.2} s, {steps} steps, {:.3} ms/step, {particles} particles, {flags:?}",
                best * 1e3 / steps as f64
            );
        }
    }

    #[test]
    fn test_mean_release_terrain_uses_only_valid_release_cells() {
        const N: usize = 5;
        let mut release = [0.0f32; N * N];
        let mut slope = [50.0f32; N * N];
        let mut aspect = [180.0f32; N * N];
        let mut elevation = [9000.0f32; N * N];
        for (idx, cell_slope, cell_aspect, cell_elevation) in [
            (N + 1, 30.0, 350.0, 1000.0),
            (N + 2, 40.0, 10.0, 2000.0),
            // flat: no aspect, but slope and elevation still count
            (N + 3, 20.0, -1.0, 3000.0),
            // no data
            (2 * N + 1, f32::NAN, f32::NAN, f32::NAN),
        ] {
            release[idx] = 1.0;
            slope[idx] = cell_slope;
            aspect[idx] = cell_aspect;
            elevation[idx] = cell_elevation;
        }
        // the outermost cells and thin cells are not part of the mean
        release[0] = 1.0;
        release[2 * N + 2] = compute_core::RELEASE_THICKNESS_THRESHOLD;

        let mean = mean_release_terrain(&release, &slope, &aspect, &elevation, N, N);
        assert!((mean.slope_angle - 30.0).abs() < 1e-4);
        // the steeper cells outside the release and the NaN cell do not count
        assert_eq!(mean.max_slope_angle, 40.0);
        assert!((mean.elevation - 2000.0).abs() < 1e-2);
        // a circular mean: 350 and 10 degrees average to north, not south
        assert!(mean.slope_aspect.min(360.0 - mean.slope_aspect) < 1e-3);
    }

    #[test]
    fn test_mean_release_terrain_is_nan_without_a_mean() {
        const N: usize = 4;
        let zeros = [0.0f32; N * N];
        let empty = mean_release_terrain(&zeros, &zeros, &zeros, &zeros, N, N);
        assert!(empty.slope_angle.is_nan());
        assert!(empty.max_slope_angle.is_nan());
        assert!(empty.slope_aspect.is_nan());
        assert!(empty.elevation.is_nan());

        let mut release = [0.0f32; N * N];
        let mut aspect = [0.0f32; N * N];
        release[N + 1] = 1.0;
        release[N + 2] = 1.0;
        aspect[N + 2] = 180.0;
        let opposed = mean_release_terrain(&release, &zeros, &aspect, &zeros, N, N);
        assert!(opposed.slope_aspect.is_nan());
        assert_eq!(opposed.slope_angle, 0.0);
    }

    #[test_log::test]
    fn test_release_area_terrain_on_a_tilted_plane() {
        // the plane rises to the east and north, and the release sits off centre
        // in both directions, so a swapped layout gives another elevation
        const N: usize = 24;
        const CELL: f32 = 5.0;
        let (rise_x, rise_y) = (0.3f32, 0.4f32);
        let dem: Vec<f32> = (0..N * N)
            .map(|idx| {
                let (x, y) = ((idx % N) as f32, (idx / N) as f32);
                1000.0 + (rise_x * x + rise_y * y) * CELL
            })
            .collect();
        let mut release = vec![0.0; N * N];
        for y in 4..10 {
            for x in 12..20 {
                release[y * N + x] = 1.0;
            }
        }
        for model in [SimModel::Curvilinear, SimModel::SlidingBlock] {
            let mut sim = setup_simple_sim(0.0, CELL);
            sim.settings.sim_model = model.as_int();
            sim.set_dem(&dem, N, N, CELL).expect("Failed to set DEM");
            sim.set_release_areas(&release)
                .expect("Failed to set release");
            block_on(sim.prepare()).expect("Failed to prepare simulation");

            let terrain =
                block_on(sim.release_area_terrain()).expect("Failed to average the terrain");
            let expected_elevation = 1000.0 + (rise_x * 15.5 + rise_y * 6.5) * CELL;
            let expected_angle = rise_x.hypot(rise_y).atan().to_degrees();
            // the plane rises to the north-east, so it faces south-west
            let expected_aspect = 90.0 - (-rise_y).atan2(-rise_x).to_degrees();
            assert!((terrain.elevation - expected_elevation).abs() < 1e-2);
            assert!((terrain.slope_angle - expected_angle).abs() < 0.1);
            // a plane has one slope angle everywhere
            assert!((terrain.max_slope_angle - expected_angle).abs() < 0.1);
            assert!((terrain.slope_aspect - expected_aspect).abs() < 0.1);
        }
    }

    #[test_log::test]
    fn test_grid_fetchers_match_the_particle_totals() {
        // the fetched grid fields are in kg and kg m/s on every GPU
        // the front reaches the outermost nodes, whose zero metrics must not give NaN
        let mut sim = setup_simple_sim(30.0, 5.0);
        sim.settings.sim_model = SimModel::Curvilinear.as_int();
        sim.particle_placement = ParticlePlacement::Random;
        sim.set_dem(&create_slope(40, 40, 5.0, 30.0), 40, 40, 5.0)
            .expect("Failed to set DEM");
        let mut release = vec![0.0; 40 * 40];
        for y in 12..28 {
            for x in 16..28 {
                release[y * 40 + x] = 1.0;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        block_on(sim.run_n_steps(40)).expect("Failed to run");

        let masses = block_on(sim.fetch_particles_mass())
            .expect("Failed to fetch particle mass")
            .clone();
        let velocities = block_on(sim.fetch_particles_velocity())
            .expect("Failed to fetch particle velocity")
            .clone();
        let particle_mass: f64 = masses.iter().map(|mass| *mass as f64).sum();
        let particle_momentum =
            masses
                .iter()
                .zip(&velocities)
                .fold([0.0f64; 2], |sum, (mass, velocity)| {
                    [
                        sum[0] + (*mass * velocity[0]) as f64,
                        sum[1] + (*mass * velocity[1]) as f64,
                    ]
                });

        let grid_mass = block_on(sim.fetch_grid_mass()).expect("Failed to fetch grid mass");
        let grid_mass: f64 = grid_mass.iter().map(|mass| *mass as f64).sum();
        let grid_momentum =
            block_on(sim.fetch_grid_momentum()).expect("Failed to fetch grid momentum");
        let grid_momentum = grid_momentum
            .as_chunks::<2>()
            .0
            .iter()
            .fold([0.0f64; 2], |sum, node| {
                [sum[0] + node[0] as f64, sum[1] + node[1] as f64]
            });

        let momentum_error = (grid_momentum[0] - particle_momentum[0])
            .hypot(grid_momentum[1] - particle_momentum[1]);
        let momentum_scale = particle_momentum[0].hypot(particle_momentum[1]);
        info!(
            "grid vs particles: mass {grid_mass} / {particle_mass}, momentum {grid_momentum:?} / {particle_momentum:?}"
        );
        assert!((grid_mass - particle_mass).abs() < 1e-2 * particle_mass);
        assert!(momentum_scale > 0.0);
        assert!(momentum_error < 0.2 * momentum_scale);
    }

    #[test_log::test]
    fn test_curvilinear_weak_pressure_gradient() {
        // one step of a flat square release: the weak-form grad h of
        // p2g_weak_pressure follows the centred difference at the release edge
        // and nearly vanishes inside the uniform release
        const N: usize = 40;
        const CELL: f32 = 5.0;
        let run = |weak_pressure: bool| {
            let mut sim = setup_simple_sim(0.0, CELL);
            sim.settings.sim_model = SimModel::Curvilinear.as_int();
            if weak_pressure {
                sim.settings.flags |=
                    compute_core::settings::SimFlags::new(false, false, false, false, false, true)
                        .mask;
            }
            sim.set_dem(&create_slope(N, N, CELL, 0.0), N, N, CELL)
                .expect("Failed to set DEM");
            let mut release = vec![0.0; N * N];
            for y in 12..28 {
                for x in 12..28 {
                    release[y * N + x] = 1.0;
                }
            }
            sim.set_release_areas(&release)
                .expect("Failed to set release");
            block_on(sim.run_n_steps(1)).expect("Failed to run");
            // float atomics hold kg directly; otherwise dequantize with
            // SimInfo::mass_factor and PRESSURE_FACTOR = 1e3 (force_quantization.wgsl)
            let (mass, sums): (Vec<f32>, Vec<f32>) = if sim.orchestrator.has_float32_atomic() {
                (
                    block_on(sim.orchestrator.read_buffer(BufferName::GridMass))
                        .expect("Failed to read grid mass"),
                    block_on(sim.orchestrator.read_buffer(BufferName::GridForces))
                        .expect("Failed to read weak pressure sums"),
                )
            } else {
                let mass: Vec<u32> = block_on(sim.orchestrator.read_buffer(BufferName::GridMass))
                    .expect("Failed to read grid mass");
                let sums: Vec<i32> = block_on(sim.orchestrator.read_buffer(BufferName::GridForces))
                    .expect("Failed to read weak pressure sums");
                let mass_factor = block_on(sim.orchestrator.get_sim_info())
                    .expect("Failed to read sim info")
                    .mass_factor(&sim.settings);
                (
                    mass.iter().map(|mass| *mass as f32 / mass_factor).collect(),
                    sums.iter().map(|sum| *sum as f32 * 1e-3).collect(),
                )
            };
            (mass, sums, sim.settings.density)
        };

        let (_, centred_sums, _) = run(false);
        assert!(centred_sums.iter().all(|sum| *sum == 0.0));

        let (mass, sums, density) = run(true);
        let node_mass = |x: usize, y: usize| mass[y * N + x];
        let thickness = |x: usize, y: usize| node_mass(x, y) / (density * CELL * CELL);
        let mut interior = Vec::new();
        let mut edge = Vec::new();
        let mut edge_agrees = 0;
        for y in 4..N - 4 {
            for x in 4..N - 4 {
                if node_mass(x, y) < 1.0 {
                    continue;
                }
                let weak = [
                    sums[(y * N + x) * 2] / node_mass(x, y),
                    sums[(y * N + x) * 2 + 1] / node_mass(x, y),
                ];
                let centred = [
                    (thickness(x + 1, y) - thickness(x - 1, y)) / (2.0 * CELL),
                    (thickness(x, y + 1) - thickness(x, y - 1)) / (2.0 * CELL),
                ];
                if (16..24).contains(&x) && (16..24).contains(&y) {
                    interior.push(weak[0].hypot(weak[1]));
                } else if centred[0].hypot(centred[1]) > 0.05 {
                    edge.push(weak[0].hypot(weak[1]));
                    if weak[0] * centred[0] + weak[1] * centred[1] > 0.0 {
                        edge_agrees += 1;
                    }
                }
            }
        }
        let mean = |values: &[f32]| values.iter().sum::<f32>() / values.len() as f32;
        info!(
            "weak grad h: interior mean {:.4}, edge mean {:.4}, {}/{} edge nodes agree",
            mean(&interior),
            mean(&edge),
            edge_agrees,
            edge.len()
        );
        assert!(!interior.is_empty() && !edge.is_empty());
        assert!(edge_agrees as f32 >= 0.9 * edge.len() as f32);
        assert!(mean(&interior) < 0.25 * mean(&edge));
    }

    #[test_log::test]
    fn test_momentum_stop_fraction_stops_decaying_flow() {
        // a block spreading on flat ground gains and then loses momentum
        for model in [
            SimModel::Curvilinear,
            SimModel::TerrainFollowing,
            SimModel::GlobalCartesian,
        ] {
            check_momentum_stop_fraction(model);
        }
    }

    fn check_momentum_stop_fraction(model: SimModel) {
        let run = |fraction: f32| {
            let mut sim = setup_simple_sim(0.0, 5.0);
            sim.settings.sim_model = model.as_int();
            sim.settings.friction_coefficient = 0.05;
            sim.settings.momentum_stop_fraction = fraction;
            sim.settings.max_steps = 2000;
            sim.particle_placement = ParticlePlacement::Random;
            sim.set_dem(&create_slope(40, 40, 5.0, 0.0), 40, 40, 5.0)
                .expect("Failed to set DEM");
            let mut release = vec![0.0; 40 * 40];
            for y in 16..24 {
                for x in 16..24 {
                    release[y * 40 + x] = 1.0;
                }
            }
            sim.set_release_areas(&release)
                .expect("Failed to set release");
            let mut info = block_on(sim.run_n_steps(50)).expect("Failed to run");
            while !info.parsed_flags().contains(SimInfoFlags::SIM_STOPPED) && info.timestep < 2000 {
                info = block_on(sim.run_n_steps(50)).expect("Failed to run");
            }
            info
        };
        let off = run(0.0);
        let on = run(0.5);
        assert!(!off.parsed_flags().contains(SimInfoFlags::LOW_MOMENTUM));
        assert!(on.parsed_flags().contains(SimInfoFlags::LOW_MOMENTUM));
        assert!(on.timestep < off.timestep);
    }

    #[test_log::test]
    fn test_max_time_ends_the_run_on_time() {
        for model in [
            SimModel::Curvilinear,
            SimModel::TerrainFollowing,
            SimModel::GlobalCartesian,
            SimModel::SlidingBlock,
        ] {
            // a block spreading on flat ground with every other stop criterion off
            let mut sim = setup_simple_sim(0.0, 5.0);
            sim.settings.sim_model = model.as_int();
            sim.settings.friction_coefficient = 0.05;
            sim.settings.velocity_threshold = 0.0;
            sim.settings.no_new_cells_travel = 0.0;
            sim.settings.max_time = 3.3;
            sim.settings.max_steps = 100_000;
            sim.particle_placement = ParticlePlacement::Random;
            sim.set_dem(&create_slope(40, 40, 5.0, 0.0), 40, 40, 5.0)
                .expect("Failed to set DEM");
            let mut release = vec![0.0; 40 * 40];
            for y in 16..24 {
                for x in 16..24 {
                    release[y * 40 + x] = 1.0;
                }
            }
            sim.set_release_areas(&release)
                .expect("Failed to set release");
            block_on(sim.run()).expect("Failed to run");
            let info = sim.sim_info;
            let flags = info.parsed_flags();
            assert!(
                flags.contains(SimInfoFlags::MAX_TIME | SimInfoFlags::SIM_STOPPED),
                "{model}: {info:?}"
            );
            assert!((info.elapsed_time - 3.3).abs() < 1e-4, "{model}: {info:?}");
            assert_eq!(
                info.stop_reason(),
                Some("the simulated time reached max_time")
            );
        }
    }

    /// Peak flow thickness and velocity of two runs (the second restored onto
    /// the grid the first left) of a DAMPM global run on a `size` x `size` DEM
    /// of `slope_angle`, with the active tiles on or off, on the integer grid
    /// or with float atomics. The integer grid's sums do not depend on the
    /// order the dispatches add them in, so its variants match exactly; float
    /// atomics round in whatever order the threads run. `None` when float
    /// atomics are asked for and the GPU has none. Without the center of
    /// mass, the active tiles take the fused path (g2p marks the next step's
    /// tiles, build_active_tiles ends the previous step on the SimInfo).
    fn run_active_tiles_case(
        slope_angle: f32,
        size: usize,
        active_tiles: bool,
        integer_atomics: bool,
        center_of_mass: bool,
    ) -> Option<Vec<(Vec<f32>, Vec<f32>)>> {
        let mut sim = setup_simple_sim(slope_angle, 5.0);
        if !integer_atomics && !sim.orchestrator.float32_atomic_supported() {
            return None;
        }
        sim.settings.sim_model = SimModel::GlobalCartesian.as_int();
        sim.settings.friction_coefficient = 0.2;
        sim.settings.velocity_threshold = 0.0;
        sim.settings.no_new_cells_travel = 0.0;
        sim.settings.max_time = 6.0;
        sim.settings.max_steps = 100_000;
        sim.update_settings(&Settings {
            enable_active_tiles: Some(active_tiles),
            integer_atomics: Some(integer_atomics),
            enable_center_of_mass: Some(center_of_mass),
            ..Default::default()
        })
        .unwrap();
        sim.set_dem(&create_slope(size, size, 5.0, slope_angle), size, size, 5.0)
            .expect("Failed to set DEM");
        let mut release = vec![0.0; size * size];
        for y in size / 2 - 6..size / 2 + 6 {
            for x in 8..20 {
                release[y * size + x] = 3.0;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        block_on(sim.store_initial_state()).expect("Failed to store the initial state");
        let mut runs = Vec::new();
        for _ in 0..2 {
            block_on(sim.restore_initial_state()).expect("Failed to restore");
            block_on(sim.run()).expect("Failed to run");
            assert_eq!(sim.active_tiles_enabled(), active_tiles);
            assert_eq!(sim.orchestrator.has_float32_atomic(), !integer_atomics);
            let info = sim.sim_info;
            assert!(
                info.parsed_flags().contains(SimInfoFlags::MAX_TIME),
                "{info:?}"
            );
            let thickness = block_on(sim.fetch_peak_flow_thickness())
                .expect("Failed to read the peak flow thickness")
                .to_vec();
            let velocity = block_on(sim.fetch_peak_velocity())
                .expect("Failed to read the peak velocity")
                .to_vec();
            runs.push((thickness, velocity));
        }
        Some(runs)
    }

    /// What an ensemble member must share bit for bit with the single run
    /// of its parameters: the run info, the peak fields, the particle
    /// positions and the evaluation against the outline. The positions are
    /// sorted: the particle sort ranks the particles of a bin in the order
    /// their threads run, so the order differs from run to run (the grid
    /// sums do not depend on it).
    #[derive(Debug, PartialEq)]
    struct RunOutcome {
        sim_info: Vec<u32>,
        thickness: Vec<u32>,
        velocity: Vec<u32>,
        positions: Vec<[u32; 2]>,
        evaluation: String,
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn sorted_position_bits(positions: &[[f32; 2]]) -> Vec<[u32; 2]> {
        let mut bits: Vec<[u32; 2]> = positions.iter().map(|p| p.map(f32::to_bits)).collect();
        bits.sort_unstable();
        bits
    }

    fn sim_info_bits(info: &SimInfo) -> Vec<u32> {
        let mut bits = vec![info.timestep, info.number_particles, info.flags];
        bits.extend(
            [
                info.dt,
                info.elapsed_time,
                info.max_velocity,
                info.max_flow_thickness,
                info.grid_elapsed_time,
                info.travel_length_2d,
                info.travel_length_3d,
                info.travel_vertical_drop,
                info.travel_angle,
                info.mass_scale,
                info.momentum_scale,
            ]
            .map(f32::to_bits),
        );
        bits
    }

    fn single_run_outcome(sim: &mut Simulation) -> RunOutcome {
        let info = block_on(sim.fetch_sim_info()).unwrap();
        RunOutcome {
            sim_info: sim_info_bits(&info),
            thickness: bits(block_on(sim.fetch_peak_flow_thickness()).unwrap()),
            velocity: bits(block_on(sim.fetch_peak_velocity()).unwrap()),
            positions: sorted_position_bits(block_on(sim.fetch_particles_position()).unwrap()),
            evaluation: format!("{:?}", block_on(sim.evaluate(0.5, 0.0)).unwrap()),
        }
    }

    fn member_outcome(sim: &mut Simulation, member: u32) -> RunOutcome {
        let info = block_on(sim.fetch_member_sim_info(member)).unwrap();
        RunOutcome {
            sim_info: sim_info_bits(&info),
            thickness: bits(&block_on(sim.fetch_member_peak_flow_thickness(member)).unwrap()),
            velocity: bits(&block_on(sim.fetch_member_peak_velocity(member)).unwrap()),
            positions: sorted_position_bits(
                &block_on(sim.fetch_member_particles_position(member)).unwrap(),
            ),
            evaluation: format!(
                "{:?}",
                block_on(sim.evaluate_member(member, 0.5, 0.0)).unwrap()
            ),
        }
    }

    /// Runs three members with different mu and xi as single runs and as one
    /// ensemble on a 96 x 96 DEM of 30 degrees (DAMPM global model, integer
    /// grid), and asserts every member matches its single run bit for bit.
    /// The member with mu 0.7 holds the slab on the slope, so with the stop
    /// criteria it stops long before the others. Returns the member steps.
    fn run_ensemble_case(
        stop_criteria: bool,
        active_tiles: bool,
        particle_sort: bool,
        center_of_mass: bool,
    ) -> Vec<u32> {
        let size = 96;
        let mut sim = setup_simple_sim(30.0, 5.0);
        sim.settings.sim_model = SimModel::GlobalCartesian.as_int();
        sim.settings.friction_coefficient = 0.2;
        sim.settings.max_time = 6.0;
        sim.settings.max_steps = 100_000;
        if !stop_criteria {
            sim.settings.velocity_threshold = 0.0;
            sim.settings.no_new_cells_travel = 0.0;
        }
        sim.update_settings(&Settings {
            enable_active_tiles: Some(active_tiles),
            integer_atomics: Some(true),
            enable_center_of_mass: Some(center_of_mass),
            particle_sort_interval: (!particle_sort).then_some(0),
            ..Default::default()
        })
        .unwrap();
        sim.set_dem(&create_slope(size, size, 5.0, 30.0), size, size, 5.0)
            .expect("Failed to set DEM");
        let mut release = vec![0.0; size * size];
        let mut roi = vec![false; size * size];
        for y in size / 2 - 6..size / 2 + 6 {
            for x in 8..20 {
                release[y * size + x] = 3.0;
            }
            for x in 8..60 {
                roi[y * size + x] = true;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        sim.set_roi(&roi).expect("Failed to set the outline");
        block_on(sim.store_initial_state()).expect("Failed to store the initial state");

        let default_drag = sim.settings.drag_coefficient;
        let members = vec![
            MemberParameters {
                friction_coefficient: 0.2,
                drag_coefficient: f32::NAN,
            },
            MemberParameters {
                friction_coefficient: 0.3,
                drag_coefficient: 500.0,
            },
            MemberParameters {
                friction_coefficient: 0.7,
                drag_coefficient: f32::NAN,
            },
        ];
        let singles: Vec<RunOutcome> = members
            .iter()
            .map(|member| {
                sim.settings.friction_coefficient = member.friction_coefficient;
                sim.settings.drag_coefficient = if member.drag_coefficient.is_nan() {
                    default_drag
                } else {
                    member.drag_coefficient
                };
                block_on(sim.restore_initial_state()).expect("Failed to restore");
                block_on(sim.run()).expect("Failed to run");
                single_run_outcome(&mut sim)
            })
            .collect();

        // the ensemble, whose NaN drag falls back to the settings
        sim.settings.friction_coefficient = 0.5;
        sim.settings.drag_coefficient = default_drag;
        sim.set_ensemble(members.clone()).unwrap();
        assert_eq!(sim.ensemble_size(), 3);
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        block_on(sim.run()).expect("Failed to run the ensemble");
        let what = format!(
            "stop criteria {stop_criteria}, active tiles {active_tiles}, particle sort \
             {particle_sort}, center of mass {center_of_mass}"
        );
        for (member, single) in singles.iter().enumerate() {
            let outcome = member_outcome(&mut sim, member as u32);
            assert!(
                outcome.thickness.iter().filter(|&&h| h != 0).count() > 50,
                "{what}: member {member} reached too few cells"
            );
            assert_eq!(&outcome, single, "{what}: member {member}");
        }
        assert!(block_on(sim.fetch_peak_flow_thickness()).is_err());
        assert!(block_on(sim.evaluate(0.5, 0.0)).is_err());
        assert!(block_on(sim.fetch_member_sim_info(3)).is_err());
        let steps = block_on(sim.fetch_ensemble_sim_info())
            .unwrap()
            .iter()
            .map(|info| info.timestep)
            .collect();

        // back to a single run, which repeats the first member
        sim.settings.friction_coefficient = 0.2;
        sim.set_ensemble(Vec::new()).unwrap();
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        block_on(sim.run()).expect("Failed to run");
        assert_eq!(
            single_run_outcome(&mut sim),
            singles[0],
            "{what}: single run"
        );
        steps
    }

    #[test_log::test]
    fn test_ensemble_members_match_single_runs() {
        // active tiles with the center of mass, and their fused step end
        for center_of_mass in [true, false] {
            let steps = run_ensemble_case(true, true, true, center_of_mass);
            // the slab of mu 0.7 stays on the slope and stops early
            assert!(steps[2] < steps[0] / 2, "{steps:?}");
        }
        // the whole grid and the direct P2G, until max_time
        let steps = run_ensemble_case(false, false, false, true);
        assert_ne!(steps[0], steps[1], "the members keep their own time step");
    }

    /// Asserts `left` and `right` agree within `1e-3` of the larger field
    /// maximum (at least 1).
    fn assert_close_fields(left: &[f32], right: &[f32], what: &str) {
        assert_eq!(left.len(), right.len(), "{what}");
        let max = left
            .iter()
            .chain(right)
            .fold(0.0f32, |acc, v| acc.max(v.abs()));
        let tolerance = 1e-3 * max.max(1.0);
        for (i, (l, r)) in left.iter().zip(right).enumerate() {
            assert!(
                (l - r).abs() <= tolerance,
                "{what}, cell {i}: {l} != {r} (tolerance {tolerance})"
            );
        }
    }

    #[test_log::test]
    fn test_active_tiles_give_the_same_results_as_the_whole_grid() {
        // a block spreading on flat ground, and a slab sliding down a slope
        // across many tiles
        for (slope_angle, size) in [(0.0, 64), (30.0, 96)] {
            let whole = run_active_tiles_case(slope_angle, size, false, true, true).unwrap();
            let tiled = run_active_tiles_case(slope_angle, size, true, true, true).unwrap();
            let fused = run_active_tiles_case(slope_angle, size, true, true, false).unwrap();
            assert_eq!(tiled, fused, "slope {slope_angle}: fused step end");
            for (run, ((whole_h, whole_v), (tiled_h, tiled_v))) in
                whole.iter().zip(&tiled).enumerate()
            {
                let reached = whole_h.iter().filter(|&&h| h > 0.0).count();
                assert!(
                    reached > 200,
                    "slope {slope_angle}: only {reached} cells reached"
                );
                assert_eq!(
                    whole_h, tiled_h,
                    "slope {slope_angle}, run {run}: thickness"
                );
                assert_eq!(whole_v, tiled_v, "slope {slope_angle}, run {run}: velocity");
            }
            // the restored run repeats the first
            assert_eq!(tiled[0], tiled[1], "slope {slope_angle}: restored run");
        }
    }

    /// With float atomics the sums round in thread order, so the active tiles
    /// match the whole grid only within a tolerance. Skipped on GPUs without
    /// float atomics.
    #[test_log::test]
    fn test_active_tiles_stay_close_to_the_whole_grid_with_float_atomics() {
        for (slope_angle, size) in [(0.0, 64), (30.0, 96)] {
            let Some(whole) = run_active_tiles_case(slope_angle, size, false, false, true) else {
                info!("The GPU has no 32-bit float atomics; skipping");
                return;
            };
            let tiled = run_active_tiles_case(slope_angle, size, true, false, true).unwrap();
            for (run, ((whole_h, whole_v), (tiled_h, tiled_v))) in
                whole.iter().zip(&tiled).enumerate()
            {
                let reached = whole_h.iter().filter(|&&h| h > 0.0).count();
                assert!(
                    reached > 200,
                    "slope {slope_angle}: only {reached} cells reached"
                );
                let what = format!("slope {slope_angle}, run {run}");
                assert_close_fields(whole_h, tiled_h, &format!("{what}: thickness"));
                assert_close_fields(whole_v, tiled_v, &format!("{what}: velocity"));
            }
            // the restored run repeats the first
            let what = format!("slope {slope_angle}: restored run");
            assert_close_fields(&tiled[0].0, &tiled[1].0, &format!("{what} thickness"));
            assert_close_fields(&tiled[0].1, &tiled[1].1, &format!("{what} velocity"));
        }
    }

    /// A block spreading on flat ground for 2 s with the DAMPM global model and
    /// the given friction map (mu, xi per cell, `None` for none); returns the
    /// peak flow thickness.
    fn run_friction_map_case(
        friction_coefficient: f32,
        drag_coefficient: f32,
        map: Option<(Vec<f32>, Vec<f32>)>,
    ) -> Vec<f32> {
        let mut sim = setup_simple_sim(0.0, 5.0);
        sim.settings.sim_model = SimModel::GlobalCartesian.as_int();
        sim.settings.friction_model = compute_core::settings::FrictionModel::Voellmy.as_int();
        sim.settings.friction_coefficient = friction_coefficient;
        sim.settings.drag_coefficient = drag_coefficient;
        sim.settings.velocity_threshold = 0.0;
        sim.settings.no_new_cells_travel = 0.0;
        sim.settings.max_time = 2.0;
        sim.settings.max_steps = 100_000;
        sim.set_dem(&create_slope(40, 40, 5.0, 0.0), 40, 40, 5.0)
            .expect("Failed to set DEM");
        let mut release = vec![0.0; 40 * 40];
        for y in 16..24 {
            for x in 16..24 {
                release[y * 40 + x] = 3.0;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        if let Some((mu, xi)) = &map {
            sim.set_friction_map(Some(mu), Some(xi))
                .expect("Failed to set the friction map");
        }
        block_on(sim.run()).expect("Failed to run");
        assert!(sim.sim_info.parsed_flags().contains(SimInfoFlags::MAX_TIME));
        block_on(sim.fetch_peak_flow_thickness())
            .expect("Failed to read the peak flow thickness")
            .to_vec()
    }

    fn reached_cells(peak: &[f32]) -> usize {
        peak.iter().filter(|&&h| h > 0.01).count()
    }

    #[test_log::test]
    fn test_friction_map_replaces_the_friction_settings() {
        let cells = 40 * 40;
        let low = run_friction_map_case(0.05, 4000.0, None);
        let high = run_friction_map_case(0.6, 200.0, None);
        assert!(reached_cells(&low) > reached_cells(&high));
        // a uniform map of the low friction on high friction settings
        let mapped =
            run_friction_map_case(0.6, 200.0, Some((vec![0.05; cells], vec![4000.0; cells])));
        let difference = low
            .iter()
            .zip(&mapped)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(difference < 1e-3, "max difference {difference}");
        // NaN cells keep the settings
        let unset = run_friction_map_case(
            0.05,
            4000.0,
            Some((vec![f32::NAN; cells], vec![f32::NAN; cells])),
        );
        let difference = low
            .iter()
            .zip(&unset)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(difference < 1e-3, "max difference {difference}");
    }

    #[test_log::test]
    fn test_friction_map_is_validated() {
        let mut sim = setup_simple_sim(0.0, 5.0);
        let cells = sim.dem.width * sim.dem.height;
        assert!(sim.set_friction_map(Some(&[0.2; 3]), None).is_err());
        assert!(
            sim.set_friction_map(Some(&vec![-0.1; cells]), None)
                .is_err()
        );
        assert!(sim.set_friction_map(None, Some(&vec![0.0; cells])).is_err());
        sim.set_friction_map(Some(&vec![0.2; cells]), None)
            .expect("Failed to set the friction map");
        assert!(SimFlags::from_u32(sim.settings.flags).is_friction_map_enabled());
        let map = sim.friction_map().expect("No friction map");
        assert_eq!(map[0], 0.2);
        assert!(map[1].is_nan());
        // only the DAMPM global model reads it
        sim.settings.sim_model = SimModel::TerrainFollowing.as_int();
        assert!(block_on(sim.prepare()).is_err());
        sim.set_friction_map(None, None)
            .expect("Failed to remove the friction map");
        assert!(!SimFlags::from_u32(sim.settings.flags).is_friction_map_enabled());
    }

    /// Slab released on a 30 degree slope, with relaxed particles, for the
    /// initial-state tests.
    fn setup_restore_sim(sim_model: SimModel) -> Simulation {
        let mut sim = setup_simple_sim(30.0, 5.0);
        sim.settings.sim_model = sim_model.as_int();
        sim.settings.max_steps = 150;
        sim.set_dem(&create_slope(40, 40, 5.0, 30.0), 40, 40, 5.0)
            .expect("Failed to set DEM");
        let mut release = vec![0.0; 40 * 40];
        for y in 16..24 {
            for x in 16..24 {
                release[y * 40 + x] = 1.0;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        sim
    }

    /// [`setup_restore_sim`] with a thickness that differs between release cells.
    fn setup_varying_release_sim() -> Simulation {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        let mut release = sim.release_areas_array.clone().unwrap();
        for (index, thickness) in release.iter_mut().enumerate() {
            *thickness *= 1.0 + (index % 2) as f32;
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        sim
    }

    /// Step count, peak flow thickness and peak velocity of a full run.
    fn run_and_collect(sim: &mut Simulation) -> (u32, Vec<f32>, Vec<f32>) {
        block_on(sim.run()).expect("Failed to run");
        let timestep = sim.sim_info.timestep;
        let thickness = block_on(sim.fetch_peak_flow_thickness())
            .expect("Failed to fetch peak flow thickness")
            .to_vec();
        let velocity = block_on(sim.fetch_peak_velocity())
            .expect("Failed to fetch peak velocity")
            .clone();
        (timestep, thickness, velocity)
    }

    /// Integer grid sums are order-independent, so repeated runs from the
    /// same particles match exactly; float atomics may round differently.
    fn assert_same_run(sim: &Simulation, left: &[f32], right: &[f32]) {
        assert_eq!(left.len(), right.len());
        if sim.orchestrator.has_float32_atomic() {
            let max = left.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            for (l, r) in left.iter().zip(right) {
                assert!((l - r).abs() <= 1e-3 * max.max(1.0), "{l} != {r}");
            }
        } else {
            assert_eq!(left, right);
        }
    }

    /// A run continued from a checkpoint must repeat the original one bit for
    /// bit, in every buffer the steps write, no matter where the run was when
    /// it was restored.
    #[test_log::test]
    fn test_checkpoint_continues_the_run_bit_for_bit() {
        const STATE: [BufferName; 10] = [
            BufferName::SimInfo,
            BufferName::ParticlesPosition,
            BufferName::ParticlesVelocity,
            BufferName::ParticlesMass,
            BufferName::ParticlesElevation,
            BufferName::ParticlesState,
            BufferName::GridMass,
            BufferName::GridPeakVelocity,
            BufferName::GridPeakFlowThickness,
            BufferName::CenterOfMass,
        ];
        fn advance(sim: &mut Simulation, timestep: u32) -> Vec<Vec<u32>> {
            // uneven batches: the state must not depend on where they end
            while sim.sim_info.timestep < timestep && sim.state < SimulationState::Finished {
                let steps = (timestep - sim.sim_info.timestep).min(7);
                block_on(sim.run_n_steps(steps)).expect("Failed to step");
            }
            STATE
                .iter()
                .map(|name| {
                    block_on(sim.orchestrator.read_buffer::<u32>(name.clone()))
                        .expect("Failed to read the state")
                })
                .collect()
        }
        for model in [
            SimModel::GlobalCartesian,
            SimModel::TerrainFollowing,
            SimModel::Curvilinear,
            SimModel::MpmDaC,
            SimModel::SlidingBlock,
        ] {
            let mut sim = setup_restore_sim(model);
            // only the integer grid repeats exactly
            sim.orchestrator
                .set_integer_atomics(true)
                .expect("Failed to select the integer grid");
            assert!(sim.save_checkpoint().is_err(), "nothing has run yet");
            block_on(sim.store_initial_state()).expect("Failed to store initial state");
            let saved = advance(&mut sim, 33);
            let checkpoint = sim.save_checkpoint().expect("Failed to save");
            assert_eq!(checkpoint.timestep(), 33);
            let later = advance(&mut sim, 80);
            assert!(saved != later, "{model}: the run stands still");

            // back from a later step
            sim.restore_checkpoint(&checkpoint)
                .expect("Failed to restore");
            assert_eq!(sim.sim_info.timestep, 33);
            assert!(advance(&mut sim, 33) == saved, "{model}: restored state");
            assert!(advance(&mut sim, 80) == later, "{model}: continued run");

            // back from a shortened step
            sim.restore_checkpoint(&checkpoint)
                .expect("Failed to restore");
            let (start, dt) = (sim.sim_info.elapsed_time, sim.sim_info.dt);
            assert!(sim.shorten_next_step(0.0).is_err());
            sim.shorten_next_step(2.0 * dt).expect("Failed to shorten");
            assert_eq!(sim.sim_info.dt, dt, "{model}: a step never gets longer");
            sim.shorten_next_step(0.25 * dt).expect("Failed to shorten");
            block_on(sim.run_n_steps(1)).expect("Failed to step");
            let taken = sim.sim_info.elapsed_time - start;
            assert!(
                (taken - 0.25 * dt).abs() < 1e-3 * dt,
                "{model}: {taken} s instead of a quarter of {dt} s"
            );
            assert!(
                sim.sim_info.dt > 0.5 * dt,
                "{model}: only one step is short"
            );
            sim.restore_checkpoint(&checkpoint)
                .expect("Failed to restore");
            assert!(
                advance(&mut sim, 80) == later,
                "{model}: after a short step"
            );

            // back from a finished run
            advance(&mut sim, u32::MAX);
            assert_eq!(sim.state, SimulationState::Finished);
            sim.restore_checkpoint(&checkpoint)
                .expect("Failed to restore");
            assert_eq!(sim.state, SimulationState::Running);
            assert!(advance(&mut sim, 80) == later, "{model}: after the end");

            // forward from a rewound run
            block_on(sim.restore_initial_state()).expect("Failed to rewind");
            advance(&mut sim, 5);
            sim.restore_checkpoint(&checkpoint)
                .expect("Failed to restore");
            assert!(advance(&mut sim, 80) == later, "{model}: after rewinding");

            sim.settings.friction_coefficient += 0.1;
            assert!(
                sim.restore_checkpoint(&checkpoint).is_err(),
                "{model}: other settings"
            );
        }
    }

    #[test_log::test]
    fn test_restore_initial_state_repeats_the_run() {
        for model in [SimModel::Curvilinear, SimModel::SlidingBlock] {
            let mut sim = setup_restore_sim(model);
            block_on(sim.store_initial_state()).expect("Failed to store initial state");
            assert!(sim.has_initial_state());
            let (steps, thickness, velocity) = run_and_collect(&mut sim);
            assert!(thickness.iter().any(|h| *h > 0.0));

            block_on(sim.restore_initial_state()).expect("Failed to restore");
            assert_eq!(sim.get_state(), SimulationState::ParticlesInitialized);
            let (steps_again, thickness_again, velocity_again) = run_and_collect(&mut sim);
            assert_eq!(steps, steps_again, "{model}");
            assert_same_run(&sim, &thickness, &thickness_again);
            assert_same_run(&sim, &velocity, &velocity_again);
        }
    }

    /// The per-step records are kept between runs of the same `max_steps`
    /// and only the slots of the previous run are reset: a shorter run after
    /// a longer one leaves no records of the longer one behind.
    #[test_log::test]
    fn test_restore_resets_the_step_records_of_the_previous_run() {
        let mut sim = setup_restore_sim(SimModel::GlobalCartesian);
        block_on(sim.store_initial_state()).expect("Failed to store initial state");
        let (long_steps, _, _) = run_and_collect(&mut sim);

        sim.update_settings(&Settings {
            max_time: Some(0.5 * sim.sim_info.elapsed_time),
            ..Default::default()
        })
        .expect("Failed to shorten the run");
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let (short_steps, _, _) = run_and_collect(&mut sim);
        assert!(
            short_steps < long_steps,
            "{short_steps} steps after {long_steps}"
        );

        let records = block_on(sim.fetch_center_of_mass())
            .expect("Failed to fetch the center of mass")
            .clone();
        for (slot, record) in records.iter().enumerate() {
            let written = (1..=short_steps as usize).contains(&slot);
            assert_eq!(
                record.time.is_finite(),
                written,
                "slot {slot} of a run of {short_steps} steps (the previous one took {long_steps})"
            );
        }
    }

    /// Switching integer_atomics on a stored simulation prepares it again with
    /// the other grid variant on the next restore. Runs on the integer grid
    /// repeat exactly and stay close to the float run; switching back returns
    /// to float atomics where the GPU has them.
    #[test_log::test]
    fn test_integer_atomics_switch_prepares_again() {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        block_on(sim.store_initial_state()).expect("Failed to store initial state");
        let float_supported = sim.orchestrator.float32_atomic_supported();
        assert_eq!(sim.orchestrator.has_float32_atomic(), float_supported);
        let (_, thickness, _) = run_and_collect(&mut sim);
        let select = |sim: &mut Simulation, integer_atomics: bool| {
            sim.update_settings(&Settings {
                integer_atomics: Some(integer_atomics),
                ..Default::default()
            })
            .expect("Failed to select the atomic variant");
        };

        select(&mut sim, true);
        assert!(!sim.orchestrator.has_float32_atomic());
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        assert_eq!(sim.get_state(), SimulationState::ParticlesInitialized);
        let (_, integer_thickness, _) = run_and_collect(&mut sim);
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let (_, integer_again, _) = run_and_collect(&mut sim);
        assert_eq!(integer_thickness, integer_again);
        let total = |values: &[f32]| values.iter().map(|&v| v as f64).sum::<f64>();
        let (float_total, integer_total) = (total(&thickness), total(&integer_thickness));
        assert!(
            (float_total - integer_total).abs() <= 2e-2 * float_total,
            "integer grid {integer_total} far from float grid {float_total}"
        );

        select(&mut sim, false);
        assert_eq!(sim.orchestrator.has_float32_atomic(), float_supported);
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let (_, back, _) = run_and_collect(&mut sim);
        assert_same_run(&sim, &thickness, &back);
    }

    #[test_log::test]
    fn test_restore_initial_state_applies_loop_settings() {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        block_on(sim.store_initial_state()).expect("Failed to store initial state");
        let (_, thickness, _) = run_and_collect(&mut sim);

        let patch = Settings {
            friction_coefficient: Some(0.5),
            ..Default::default()
        };
        sim.update_settings(&patch)
            .expect("Failed to update settings");
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let (_, thickness_rough, _) = run_and_collect(&mut sim);
        assert_ne!(thickness, thickness_rough);

        // back to the stored friction: the first run again
        let patch = Settings {
            friction_coefficient: Some(0.2),
            ..Default::default()
        };
        sim.update_settings(&patch)
            .expect("Failed to update settings");
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let (_, thickness_again, _) = run_and_collect(&mut sim);
        assert_same_run(&sim, &thickness, &thickness_again);
    }

    /// The browser frontend keeps no initial state: it applies changed
    /// settings and calls `prepare()` again, which has to run with them.
    #[test_log::test]
    fn test_prepare_applies_updated_settings() {
        fn has_buffer(sim: &Simulation, name: BufferName) -> bool {
            sim.orchestrator.resources.get_buffer(&name).is_some()
        }
        let mut sim = setup_restore_sim(SimModel::SlidingBlock);
        run_and_collect(&mut sim);

        // the next preparation seeds with the changed settings: 64 cells of
        // 5 m and 1 m on a 30 degree slope
        sim.update_settings(&Settings {
            density: Some(400.0),
            ..Default::default()
        })
        .expect("Failed to update settings");
        block_on(sim.prepare()).expect("Failed to prepare");
        assert_eq!(sim.get_state(), SimulationState::ParticlesInitialized);
        assert_close(
            total_particle_mass(&mut sim),
            400.0 * 25.0 * 64.0 / 30f32.to_radians().cos(),
        );
        let (_, thickness, _) = run_and_collect(&mut sim);
        assert!(thickness.iter().any(|h| *h > 0.0));

        // the seeding follows the particle density again
        let number_particles = sim.number_particles();
        sim.update_settings(&Settings {
            released_particles_per_cell: Some(4),
            ..Default::default()
        })
        .expect("Failed to update settings");
        block_on(sim.prepare()).expect("Failed to prepare");
        assert_eq!(sim.number_particles(), number_particles / 2);
        run_and_collect(&mut sim);

        // another model seeds its own particle buffers: the sliding block has
        // no affine matrix, the curvilinear model does
        assert!(!has_buffer(&sim, BufferName::ParticlesAffineMatrix));
        sim.update_settings(&Settings {
            sim_model: Some(SimModel::Curvilinear),
            ..Default::default()
        })
        .expect("Failed to update settings");
        block_on(sim.prepare()).expect("Failed to prepare");
        assert!(has_buffer(&sim, BufferName::ParticlesAffineMatrix));
        let (_, thickness, _) = run_and_collect(&mut sim);
        assert!(thickness.iter().any(|h| *h > 0.0));
    }

    /// A full preparation seeds new particles, so the kept initial state no
    /// longer describes the simulation and is dropped with the particles it
    /// was taken from.
    #[test_log::test]
    fn test_prepare_drops_the_initial_state() {
        let mut sim = setup_restore_sim(SimModel::SlidingBlock);
        block_on(sim.store_initial_state()).expect("Failed to store initial state");
        run_and_collect(&mut sim);
        assert!(sim.has_initial_state());

        block_on(sim.prepare()).expect("Failed to prepare");
        assert!(!sim.has_initial_state());
        assert!(block_on(sim.restore_initial_state()).is_err());

        block_on(sim.store_initial_state()).expect("Failed to store initial state");
        assert!(sim.has_initial_state());
        run_and_collect(&mut sim);
    }

    #[test_log::test]
    fn test_restore_initial_state_rescales_mass_and_reseeds_release() {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        block_on(sim.store_initial_state()).expect("Failed to store initial state");
        let positions = block_on(sim.fetch_particles_position())
            .expect("Failed to fetch positions")
            .clone();
        let mass = block_on(sim.fetch_particles_mass())
            .expect("Failed to fetch mass")
            .clone();
        run_and_collect(&mut sim);

        // density only rescales the stored particles
        let patch = Settings {
            density: Some(400.0),
            ..Default::default()
        };
        sim.update_settings(&patch)
            .expect("Failed to update settings");
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let restored_positions = block_on(sim.fetch_particles_position())
            .expect("Failed to fetch positions")
            .clone();
        let restored_mass = block_on(sim.fetch_particles_mass())
            .expect("Failed to fetch mass")
            .clone();
        assert_eq!(positions, restored_positions);
        for (m, restored) in mass.iter().zip(&restored_mass) {
            assert!((m * 2.0 - restored).abs() <= 1e-6 * restored.abs());
        }

        // particles per cell change the seeding
        let number_particles = sim.number_particles();
        let patch = Settings {
            released_particles_per_cell: Some(4),
            ..Default::default()
        };
        sim.update_settings(&patch)
            .expect("Failed to update settings");
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        assert_eq!(sim.number_particles(), number_particles / 2);
        let (_, thickness, _) = run_and_collect(&mut sim);
        assert!(thickness.iter().any(|h| *h > 0.0));
    }

    #[test_log::test]
    fn test_restore_initial_state_applies_release_thickness() {
        let mut sim = setup_varying_release_sim();
        block_on(sim.store_initial_state()).expect("Failed to store initial state");

        // a thickness per cell becomes uniform, which needs new particle masses
        let patch = Settings {
            release_thickness: Some(2.0),
            ..Default::default()
        };
        sim.update_settings(&patch)
            .expect("Failed to update settings");
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let release_thickness = block_on(sim.fetch_release_areas()).unwrap();
        assert_eq!(release_thickness.iter().filter(|&&x| x == 2.0).count(), 64);
        let positions = block_on(sim.fetch_particles_position())
            .expect("Failed to fetch positions")
            .clone();
        let mass = block_on(sim.fetch_particles_mass())
            .expect("Failed to fetch mass")
            .clone();
        assert!(mass.iter().all(|m| (m - mass[0]).abs() <= 1e-4 * mass[0]));

        // a uniform thickness only rescales the stored particles
        let patch = Settings {
            release_thickness: Some(4.0),
            ..Default::default()
        };
        sim.update_settings(&patch)
            .expect("Failed to update settings");
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let release_thickness = block_on(sim.fetch_release_areas()).unwrap();
        assert_eq!(release_thickness.iter().filter(|&&x| x == 4.0).count(), 64);
        let restored_positions = block_on(sim.fetch_particles_position())
            .expect("Failed to fetch positions")
            .clone();
        let restored_mass = block_on(sim.fetch_particles_mass())
            .expect("Failed to fetch mass")
            .clone();
        assert_eq!(positions, restored_positions);
        for (m, restored) in mass.iter().zip(&restored_mass) {
            assert!((m * 2.0 - restored).abs() <= 1e-6 * restored.abs());
        }
    }

    /// Restoring keeps the cached release areas, so repeated saves of an
    /// ensemble do not read them back; a new thickness replaces the cache
    /// with the values on the GPU and gives a new scenario hash.
    #[test_log::test]
    fn test_restore_initial_state_keeps_the_release_area_cache() {
        let mut sim = setup_varying_release_sim();
        block_on(sim.store_initial_state()).expect("Failed to store initial state");
        let (first, first_hash) =
            block_on(sim.release_areas_for_store()).expect("Failed to fetch release areas");

        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let cached = sim.gpu_cache.release_areas.clone().expect("cache dropped");
        assert!(std::sync::Arc::ptr_eq(&first, &cached));
        assert_eq!(sim.gpu_cache.release_areas_hash, Some(first_hash));

        let patch = Settings {
            release_thickness: Some(2.0),
            ..Default::default()
        };
        sim.update_settings(&patch)
            .expect("Failed to update settings");
        block_on(sim.restore_initial_state()).expect("Failed to restore");
        let (rescaled, rescaled_hash) =
            block_on(sim.release_areas_for_store()).expect("Failed to fetch release areas");
        assert_ne!(rescaled_hash, first_hash);
        assert_eq!(rescaled_hash, hash_release_areas(&rescaled));

        sim.gpu_cache.clear_release_areas();
        let on_gpu = block_on(sim.fetch_release_areas()).unwrap().to_vec();
        assert_eq!(&*rescaled, on_gpu.as_slice());
    }

    fn total_particle_mass(sim: &mut Simulation) -> f32 {
        block_on(sim.fetch_particles_mass())
            .expect("Failed to fetch mass")
            .iter()
            .sum()
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 1e-3 * expected,
            "{actual} != {expected}"
        );
    }

    #[test_log::test]
    fn test_release_swe_sets_the_mass_per_horizontal_area() {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        sim.settings.release_swe = 150.0;
        block_on(sim.prepare()).expect("Failed to prepare");

        // 64 cells of 5 m on a 30 degree slope: no slope factor
        assert_close(total_particle_mass(&mut sim), 150.0 * 25.0 * 64.0);
        let thickness = 150.0 / sim.settings.density;
        let release_areas = block_on(sim.fetch_release_areas()).unwrap();
        assert_eq!(
            release_areas.iter().filter(|&&x| x == thickness).count(),
            64
        );
    }

    #[test_log::test]
    fn test_restore_initial_state_applies_release_swe() {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        sim.settings.density = 200.0;
        sim.settings.release_thickness = 1.0;
        block_on(sim.store_initial_state()).expect("Failed to store initial state");
        let thickness_mass = total_particle_mass(&mut sim);
        assert_close(
            thickness_mass,
            200.0 * 25.0 * 64.0 / 30f32.to_radians().cos(),
        );

        // the same thickness as before, but without the slope factor
        let mut apply = |patch: Settings| {
            sim.update_settings(&patch)
                .expect("Failed to update settings");
            block_on(sim.restore_initial_state()).expect("Failed to restore");
            total_particle_mass(&mut sim)
        };
        let swe_mass = apply(Settings {
            release_swe: Some(200.0),
            ..Default::default()
        });
        assert_close(swe_mass, 200.0 * 25.0 * 64.0);

        // SWE fixes the mass, so a denser snowpack is only thinner
        let denser_mass = apply(Settings {
            density: Some(400.0),
            ..Default::default()
        });
        assert_close(denser_mass, swe_mass);

        let doubled_mass = apply(Settings {
            release_swe: Some(400.0),
            ..Default::default()
        });
        assert_close(doubled_mass, 2.0 * swe_mass);

        let restored_mass = apply(Settings {
            density: Some(200.0),
            release_thickness: Some(1.0),
            ..Default::default()
        });
        assert_close(restored_mass, thickness_mass);
    }

    #[test_log::test]
    fn test_update_settings_rejects_both_release_thickness_and_swe() {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        let patch = Settings {
            release_thickness: Some(1.0),
            release_swe: Some(100.0),
            ..Default::default()
        };
        assert!(sim.update_settings(&patch).is_err());
        assert_eq!(sim.settings.release_swe_override(), None);
        assert_eq!(sim.settings.release_thickness_override(), None);
    }

    #[test_log::test]
    fn test_update_settings_rejects_release_thickness_below_threshold() {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        let patch = Settings {
            release_thickness: Some(0.0),
            ..Default::default()
        };
        assert!(sim.update_settings(&patch).is_err());
        assert_eq!(sim.settings.release_thickness_override(), None);
    }

    #[test_log::test]
    fn test_update_settings_rejects_input_data() {
        let mut sim = setup_restore_sim(SimModel::Curvilinear);
        let patch = Settings {
            dem_path: Some("other.tif".to_string()),
            ..Default::default()
        };
        assert!(sim.update_settings(&patch).is_err());
        assert!(block_on(sim.restore_initial_state()).is_err());
    }

    #[test_log::test]
    fn test_terrain_following_has_no_vertical_velocity() {
        let mut sim = setup_restore_sim(SimModel::TerrainFollowing);
        block_on(sim.prepare()).expect("Failed to prepare");
        block_on(sim.run_n_steps(2)).expect("Failed to run");
        let error = block_on(sim.fetch_particles_velocity_z())
            .expect_err("terrain-following has no vertical velocity");
        assert!(error.to_string().contains("no vertical velocity"));
        assert!(
            sim.orchestrator
                .resources
                .get_buffer(&BufferName::ParticlesVelocityZ)
                .is_none()
        );
    }

    #[test_log::test]
    fn test_nodes_outside_the_flow_keep_zero_velocity() {
        const N: usize = 40;
        for model in [SimModel::TerrainFollowing, SimModel::GlobalCartesian] {
            let mut sim = setup_restore_sim(model);
            block_on(sim.prepare()).expect("Failed to prepare");
            block_on(sim.run_n_steps(10)).expect("Failed to run");
            let mass: Vec<u32> = block_on(sim.orchestrator.read_buffer(BufferName::GridMass))
                .expect("Failed to read grid mass");
            let velocity: Vec<[f32; 2]> =
                block_on(sim.orchestrator.read_buffer(BufferName::GridVelocity))
                    .expect("Failed to read grid velocity");
            let mut flowing = 0;
            for y in 1..N - 1 {
                for x in 1..N - 1 {
                    let empty =
                        (y - 1..=y + 1).all(|ny| (x - 1..=x + 1).all(|nx| mass[ny * N + nx] == 0));
                    let moving = velocity[y * N + x] != [0.0, 0.0];
                    assert!(!(empty && moving), "{model}: node ({x}, {y}) has no flow");
                    flowing += usize::from(moving);
                }
            }
            assert!(flowing > 0, "{model}: the flow must move");
        }
    }

    #[test_log::test]
    fn test_3d_velocity_is_tangent_to_bed() {
        let slope_angle: f32 = 40.0;
        let mut sim = setup_simple_sim(slope_angle, 3.0);
        sim.settings.sim_model = SimModel::GlobalCartesian.as_int();
        sim.set_dem(&create_slope(16, 16, 3.0, slope_angle), 16, 16, 3.0)
            .expect("Failed to set interior test DEM");
        let mut release = vec![0.0; 16 * 16];
        for y in 6..10 {
            for x in 6..10 {
                release[y * 16 + x] = 1.0;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set interior release");
        block_on(sim.prepare()).expect("Failed to prepare 3D simulation");
        let start_x: Vec<f32> = block_on(sim.fetch_particles_position())
            .expect("Failed to read positions")
            .iter()
            .map(|p| p[0])
            .collect();

        block_on(sim.run_n_steps(5)).expect("Failed to advance 3D simulation");
        let velocity_z = block_on(sim.fetch_particles_velocity_z())
            .expect("Failed to fetch vertical velocity")
            .clone();
        let velocity_xy = block_on(sim.fetch_particles_velocity())
            .expect("Failed to fetch horizontal velocity")
            .clone();
        let positions = block_on(sim.fetch_particles_position())
            .expect("Failed to read positions")
            .clone();

        // the bed rises along +x, so a tangent velocity has v_z = tan(slope) v_x
        let tan_slope = slope_angle.to_radians().tan();
        for (horizontal, vertical) in velocity_xy.iter().zip(&velocity_z) {
            assert!(vertical.is_finite() && horizontal[0].is_finite());
            let speed = horizontal[0].hypot(horizontal[1]).hypot(*vertical);
            assert!(
                (vertical - tan_slope * horizontal[0]).abs() <= 1e-3 * speed + 1e-4,
                "velocity ({}, {}, {vertical}) leaves the bed",
                horizontal[0],
                horizontal[1]
            );
        }
        let mean_vx = velocity_xy.iter().map(|v| v[0]).sum::<f32>() / velocity_xy.len() as f32;
        assert!(
            mean_vx < 0.0,
            "mass must accelerate downslope, mean v_x {mean_vx}"
        );
        let mean_dx = positions
            .iter()
            .zip(&start_x)
            .map(|(p, x0)| p[0] - x0)
            .sum::<f32>()
            / positions.len() as f32;
        assert!(mean_dx < 0.0, "mass must move downslope, mean dx {mean_dx}");
    }

    #[test_log::test]
    fn test_curvilinear_apic_preserves_affine_velocity() {
        let mut sim = setup_simple_sim(0.0, 3.0);
        sim.settings.sim_model = SimModel::Curvilinear.as_int();
        sim.settings.flags = 0;
        sim.settings.velocity_threshold = 0.0;
        sim.settings.friction_model = 0;
        sim.settings.friction_coefficient = 0.0;
        sim.set_dem(&create_slope(24, 24, 3.0, 0.0), 24, 24, 3.0)
            .expect("Failed to set flat DEM");
        let mut release = vec![0.0; 24 * 24];
        for y in 6..18 {
            for x in 6..18 {
                release[y * 24 + x] = 1.0;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        block_on(sim.prepare()).expect("Failed to prepare APIC test");
        let positions = block_on(sim.fetch_particles_position())
            .expect("Failed to read positions")
            .clone();
        let velocities: Vec<[f32; 2]> = positions
            .iter()
            .map(|p| {
                [
                    0.5 + 0.02 * p[0] / 3.0 - 0.01 * p[1] / 3.0,
                    0.4 + 0.01 * p[0] / 3.0 + 0.03 * p[1] / 3.0,
                ]
            })
            .collect();
        let affine = vec![[0.02f32, 0.01, -0.01, 0.03]; positions.len()];
        block_on(
            sim.orchestrator
                .write_buffer(BufferName::ParticlesVelocity, &velocities),
        )
        .expect("Failed to seed affine velocities");
        block_on(
            sim.orchestrator
                .write_buffer(BufferName::ParticlesAffineMatrix, &affine),
        )
        .expect("Failed to seed affine matrices");
        block_on(sim.run_n_steps(1)).expect("Failed to advance APIC test");
        let actual = block_on(sim.fetch_particles_velocity()).expect("Failed to read velocities");
        for (p, (expected, actual)) in positions.iter().zip(velocities.iter().zip(actual)) {
            if p.iter()
                .all(|coordinate| *coordinate > 27.0 && *coordinate < 45.0)
            {
                for axis in 0..2 {
                    assert!(
                        (actual[axis] - expected[axis]).abs() < 3e-4,
                        "affine velocity: expected {}, got {}",
                        expected[axis],
                        actual[axis]
                    );
                }
            }
        }
        let matrices: Vec<[f32; 4]> = block_on(
            sim.orchestrator
                .read_buffer(BufferName::ParticlesAffineMatrix),
        )
        .expect("Failed to read affine matrices");
        for (p, matrix) in positions.iter().zip(matrices) {
            if p.iter()
                .all(|coordinate| *coordinate > 27.0 && *coordinate < 45.0)
            {
                for (actual, expected) in matrix.iter().zip(affine[0]) {
                    assert!((actual - expected).abs() < 5e-4);
                }
            }
        }
    }

    /// Light particles at the flow margin deposit tiny masses on their outer
    /// stencil nodes. On the float-atomic grid none of these deposits may be
    /// rounded away or treated as an empty node: a uniform flow without forces
    /// must keep its velocity everywhere, also at the margin, where G2P gathers
    /// from nodes that only this flow's lightest particles reached.
    #[test_log::test]
    fn test_light_flow_margin_keeps_its_velocity() {
        for model in [
            SimModel::Curvilinear,
            SimModel::TerrainFollowing,
            SimModel::GlobalCartesian,
        ] {
            let Some(loss) = light_flow_margin_loss(model, false, 1.0) else {
                info!("{model}: no float atomics, the integer grid quantizes light deposits");
                return;
            };
            assert!(
                loss <= 1e-3,
                "{model}: a particle's velocity changed by {loss} of its uniform speed"
            );
        }
    }

    /// The shared tile of the sorted P2G sizes its fixed point units by the
    /// heaviest particle of a workgroup. Particles a thousand times lighter at
    /// the margin beside them must still keep their velocity on the float grid.
    #[test_log::test]
    fn test_light_margin_beside_heavy_particles_keeps_its_velocity() {
        for model in [
            SimModel::Curvilinear,
            SimModel::TerrainFollowing,
            SimModel::GlobalCartesian,
        ] {
            let Some(loss) = light_flow_margin_loss(model, false, 1e-3) else {
                info!("{model}: no float atomics, the integer grid quantizes light deposits");
                return;
            };
            info!("{model}: light margin change {loss:.2e} of the speed");
            assert!(
                loss <= 1e-3,
                "{model}: a particle's velocity changed by {loss} of its uniform speed"
            );
        }
    }

    /// The integer-atomic grid quantizes masses and momenta with factors that
    /// adapt their ranges to the fullest node (quantization.wgsl): the light margin
    /// particles keep their velocity up to the rounding of their smallest
    /// momentum deposits. Runs on every GPU (integer_atomics).
    #[test_log::test]
    fn test_light_flow_margin_on_the_integer_grid() {
        for model in [
            SimModel::Curvilinear,
            SimModel::TerrainFollowing,
            SimModel::GlobalCartesian,
        ] {
            let loss = light_flow_margin_loss(model, true, 1.0).expect("integer grid always runs");
            info!("{model}: integer grid margin change {loss:.2e} of the speed");
            assert!(
                loss <= INTEGER_MARGIN_LOSS,
                "{model}: a particle's velocity changed by {loss} of its uniform speed"
            );
        }
    }

    /// Largest relative speed change of a light margin particle in five steps
    /// on the integer grid (measured 5e-6 with the adaptive ranges, 2 % with a
    /// fixed 50 m range): the outer stencil deposits of a 1.6 kg particle at
    /// 1.6 m/s are rounded to momentum units, which the margin nodes average
    /// over few particles.
    const INTEGER_MARGIN_LOSS: f32 = 1e-3;

    /// Worst relative velocity change of a forceless uniform flow (0.02 m, 64
    /// particles per cell, 1.6 kg particles) after five steps, on the integer
    /// or the float grid; `None` when float atomics are asked for but missing.
    /// The particles of the downstream release cells get `margin_mass` times
    /// their mass.
    fn light_flow_margin_loss(
        model: SimModel,
        integer_atomics: bool,
        margin_mass: f32,
    ) -> Option<f32> {
        const N: usize = 24;
        const CELL_SIZE: f32 = 5.0;
        const VELOCITY: [f32; 2] = [1.5, 0.5];
        let mut sim = setup_simple_sim(0.0, CELL_SIZE);
        sim.update_settings(&Settings {
            integer_atomics: Some(integer_atomics),
            ..Default::default()
        })
        .expect("Failed to select the atomic variant");
        if !integer_atomics && !sim.orchestrator.has_float32_atomic() {
            return None;
        }
        assert_eq!(sim.orchestrator.has_float32_atomic(), !integer_atomics);
        sim.settings.sim_model = model.as_int();
        sim.settings.flags = 0;
        sim.settings.velocity_threshold = 0.0;
        sim.settings.friction_model = 0;
        sim.settings.friction_coefficient = 0.0;
        sim.settings.released_particles_per_cell = 64;
        sim.set_dem(&create_slope(N, N, CELL_SIZE, 0.0), N, N, CELL_SIZE)
            .expect("Failed to set flat DEM");
        let mut release = vec![0.0; N * N];
        for y in 9..15 {
            for x in 9..15 {
                release[y * N + x] = 0.02;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        block_on(sim.prepare()).expect("Failed to prepare margin test");
        let count = sim.number_particles as usize;
        if margin_mass != 1.0 {
            let positions = block_on(sim.fetch_particles_position())
                .expect("Failed to read positions")
                .clone();
            let mut masses: Vec<f32> =
                block_on(sim.orchestrator.read_buffer(BufferName::ParticlesMass))
                    .expect("Failed to read masses");
            for (mass, position) in masses.iter_mut().zip(&positions) {
                if position[0] > 14.0 * CELL_SIZE {
                    *mass *= margin_mass;
                }
            }
            block_on(
                sim.orchestrator
                    .write_buffer(BufferName::ParticlesMass, &masses),
            )
            .expect("Failed to write the masses");
        }
        block_on(
            sim.orchestrator
                .write_buffer(BufferName::ParticlesVelocity, &vec![VELOCITY; count]),
        )
        .expect("Failed to seed velocities");
        block_on(
            sim.orchestrator
                .write_buffer(BufferName::ParticlesAffineMatrix, &vec![[0.0f32; 4]; count]),
        )
        .expect("Failed to seed affine matrices");
        if model == SimModel::GlobalCartesian {
            block_on(
                sim.orchestrator
                    .write_buffer(BufferName::ParticlesVelocityZ, &vec![0.0f32; count]),
            )
            .expect("Failed to seed vertical velocities");
            block_on(
                sim.orchestrator
                    .write_buffer(BufferName::ParticlesAffineZ, &vec![[0.0f32; 2]; count]),
            )
            .expect("Failed to seed vertical affine vectors");
        }
        block_on(sim.run_n_steps(5)).expect("Failed to advance margin test");
        assert!(sim.orchestrator.particle_sort_enabled());
        let speed = VELOCITY[0].hypot(VELOCITY[1]);
        let velocities =
            block_on(sim.fetch_particles_velocity()).expect("Failed to read velocities");
        let worst = velocities
            .iter()
            .map(|v| (v[0] - VELOCITY[0]).hypot(v[1] - VELOCITY[1]))
            .fold(0.0f32, f32::max);
        Some(worst / speed)
    }

    /// The integer-atomic grid ranges follow the fullest node
    /// (quantization.wgsl): a 0.5 m flow started on a range 16 times too
    /// coarse halves it, one started 4 times too fine doubles it, and both
    /// settle where the fullest node fills an eighth to a half of the range.
    /// The decoded grid mass stays the particle mass throughout.
    #[test_log::test]
    fn test_integer_grid_ranges_adapt_to_the_flow() {
        for start_scale in [1.0f32, 1.0 / 64.0] {
            let (sim_info, fill, mass_error) = adapted_integer_grid(start_scale);
            info!(
                "start scale {start_scale}: mass scale {} momentum scale {} fill {fill:.3} mass error {mass_error:.2e}",
                sim_info.mass_scale, sim_info.momentum_scale
            );
            // halved from 1 or doubled from 1/64 (0.5 m of a 50 m column)
            if start_scale == 1.0 {
                assert!(sim_info.mass_scale <= 1.0 / 8.0, "{}", sim_info.mass_scale);
            } else {
                assert!(sim_info.mass_scale >= 1.0 / 32.0, "{}", sim_info.mass_scale);
            }
            assert!(
                (0.125..0.5).contains(&fill),
                "start scale {start_scale}: the fullest node fills {fill} of the range"
            );
            assert!(sim_info.momentum_scale >= sim_info.mass_scale / 8.0);
            assert!(
                !sim_info
                    .parsed_flags()
                    .contains(SimInfoFlags::QUANTIZATION_OVERFLOW)
            );
            assert!(mass_error < 1e-3, "grid mass off by {mass_error}");
        }
    }

    /// SimInfo, fill of the fullest node and relative grid mass error after
    /// ten 3D steps of a 0.5 m flat release whose mass range starts at
    /// `start_scale` reference nodes.
    fn adapted_integer_grid(start_scale: f32) -> (SimInfo, f32, f32) {
        const N: usize = 24;
        const CELL_SIZE: f32 = 5.0;
        let mut sim = setup_simple_sim(0.0, CELL_SIZE);
        sim.update_settings(&Settings {
            integer_atomics: Some(true),
            ..Default::default()
        })
        .expect("Failed to select the integer grid");
        sim.settings.sim_model = SimModel::GlobalCartesian.as_int();
        sim.set_dem(&create_slope(N, N, CELL_SIZE, 0.0), N, N, CELL_SIZE)
            .expect("Failed to set flat DEM");
        let mut release = vec![0.0; N * N];
        for y in 8..16 {
            for x in 8..16 {
                release[y * N + x] = 0.5;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        block_on(sim.run_n_steps(0)).expect("Failed to prepare");
        let mut sim_info = block_on(sim.orchestrator.get_sim_info()).expect("Failed to read");
        // seeded to fill an eighth to a quarter: 0.5 m of a 50 m column x 16
        assert_eq!(sim_info.mass_scale, 1.0 / 16.0);
        sim_info.mass_scale = start_scale;
        sim_info.previous_mass_scale = start_scale;
        sim_info.momentum_scale = start_scale;
        block_on(
            sim.orchestrator
                .write_buffer(BufferName::SimInfo, &[sim_info]),
        )
        .expect("Failed to write sim info");
        let sim_info = block_on(sim.run_n_steps(10)).expect("Failed to run");
        let particle_mass: f32 = block_on(sim.fetch_particles_mass())
            .expect("Failed to read particle masses")
            .iter()
            .sum();
        let max_node_mass = sim_info.mass_scale * sim.settings.max_node_mass();
        let grid_mass = block_on(sim.fetch_grid_mass()).expect("Failed to read grid mass");
        let fullest = grid_mass.iter().copied().fold(0.0f32, f32::max);
        let fill = fullest / max_node_mass;
        let mass_error = (grid_mass.iter().sum::<f32>() - particle_mass).abs() / particle_mass;
        (sim_info, fill, mass_error)
    }

    /// Simulation on a 64x64 slope with a release block on its upper part.
    fn setup_slope_sim(settings: Settings) -> Simulation {
        let (size, cell_size) = (64, 5.0);
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create(settings)).expect("Failed to create simulation");
        sim.set_dem(
            &create_slope(size, size, cell_size, 35.0),
            size,
            size,
            cell_size,
        )
        .expect("Failed to set DEM");
        let release: Vec<f32> = (0..size * size)
            .map(|idx| {
                let (x, y) = (idx % size, idx / size);
                if (44..54).contains(&x) && (24..40).contains(&y) {
                    2.0
                } else {
                    0.0
                }
            })
            .collect();
        sim.set_release_areas(&release)
            .expect("Failed to set release areas");
        sim
    }

    fn entrainment_settings(thickness: f32) -> Settings {
        Settings {
            sim_model: Some(SimModel::GlobalCartesian),
            enable_entrainment: Some(true),
            entrainment_thickness: Some(thickness),
            ..Default::default()
        }
    }

    fn particle_mass_f64(sim: &mut Simulation) -> f64 {
        block_on(sim.fetch_particles_mass())
            .expect("Failed to read particle masses")
            .iter()
            .map(|&m| f64::from(m))
            .sum()
    }

    /// Runs 300 steps on the 35 degree slope and returns the mass the
    /// particles gained and the mass the snow cover lost (rho_e * entrained
    /// depth * bed area, summed over the cells), checking that no cell gives
    /// more snow than it holds.
    fn entrained_mass_balance(settings: Settings) -> (f64, f64, f64) {
        let mut sim = setup_slope_sim(settings);
        block_on(sim.run_n_steps(0)).expect("Failed to prepare");
        let initial_mass = particle_mass_f64(&mut sim);
        block_on(sim.run_n_steps(300)).expect("Failed to run");
        let final_mass = particle_mass_f64(&mut sim);

        let entrained = block_on(sim.fetch_entrained_depth()).expect("Failed to read depth");
        assert!(!entrained.is_empty());
        let bed_area = f64::from(5.0f32 * 5.0 / 35f32.to_radians().cos());
        let density = f64::from(sim.settings.entrainment_density);
        let snow_mass: f64 =
            entrained.iter().map(|&d| f64::from(d)).sum::<f64>() * density * bed_area;
        let thickness = sim.settings.entrainment_thickness;
        let remaining = block_on(sim.fetch_entrainment_depth()).expect("Failed to read depth");
        assert!(
            remaining
                .iter()
                .all(|&d| (0.0..=thickness + 1e-6).contains(&d))
        );
        (initial_mass, final_mass - initial_mass, snow_mass)
    }

    /// Every rate law: the particles gain exactly the snow the grid takes
    /// from the erodible cover.
    #[test]
    fn entrainment_conserves_mass() {
        for model in [
            EntrainmentModel::ErosionEnergy,
            EntrainmentModel::ExcessShearStress,
            EntrainmentModel::VelocityProportional,
        ] {
            let (initial_mass, gained, snow_mass) = entrained_mass_balance(Settings {
                entrainment_model: Some(model),
                ..entrainment_settings(0.3)
            });
            assert!(
                gained > 0.05 * initial_mass,
                "{model}: the flow entrained only {gained} kg of {initial_mass} kg"
            );
            let error = (gained - snow_mass).abs() / snow_mass;
            assert!(
                error < 1e-2,
                "{model}: particles gained {gained} kg, the snow cover lost {snow_mass} kg"
            );
        }
    }

    /// The excess shear stress law erodes nothing below the bed strength.
    #[test]
    fn excess_shear_stress_needs_stress_above_strength() {
        let (_, gained, snow_mass) = entrained_mass_balance(Settings {
            entrainment_model: Some(EntrainmentModel::ExcessShearStress),
            critical_shear_stress: Some(1.0e7),
            ..entrainment_settings(0.3)
        });
        assert_eq!(snow_mass, 0.0);
        assert_eq!(gained, 0.0);
    }

    /// Without erodible snow the run matches one without entrainment up to
    /// the summation order of the grid.
    #[test]
    fn entrainment_without_snow_changes_nothing() {
        let mut reference = setup_slope_sim(Settings {
            sim_model: Some(SimModel::GlobalCartesian),
            ..Default::default()
        });
        block_on(reference.run_n_steps(100)).expect("Failed to run");
        let mut sim = setup_slope_sim(entrainment_settings(0.0));
        block_on(sim.run_n_steps(0)).expect("Failed to prepare");
        let initial_mass = particle_mass_f64(&mut sim);
        block_on(sim.run_n_steps(100)).expect("Failed to run");
        assert_eq!(particle_mass_f64(&mut sim), initial_mass);
        // the float-atomic grid sums in varying order, so two identical runs
        // already differ in the last bits, and over 100 steps that noise grows
        // into the particle paths (seen up to ~4.4e-5 of the fullest node)
        let expected = block_on(reference.fetch_grid_mass())
            .expect("Failed to read")
            .to_vec();
        let actual = block_on(sim.fetch_grid_mass())
            .expect("Failed to read")
            .to_vec();
        let fullest = expected.iter().copied().fold(0.0f32, f32::max);
        let max_diff = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-3 * fullest,
            "grid mass differs by {max_diff} kg (fullest node {fullest} kg)"
        );
    }

    const CLIFF_WIDTH: usize = 48;
    const CLIFF_HEIGHT: usize = 16;
    const CLIFF_CELL_SIZE: f32 = 5.0;

    /// Bed elevation of the cliff DEM at x: flat run-out below x = 52.5 m, a
    /// 70 degree cliff up to 72.5 m, then a 35 degree slope rising along +x.
    /// The kinks sit on cell centres, so the bilinear DEM reproduces it.
    fn cliff_profile(x: f32) -> f32 {
        let (cliff_foot, cliff_top) = (52.5, 72.5);
        let cliff = (x.clamp(cliff_foot, cliff_top) - cliff_foot) * 70f32.to_radians().tan();
        let slope = (x.max(cliff_top) - cliff_top) * 35f32.to_radians().tan();
        100.0 + cliff + slope
    }

    /// DAMPM global flow down a 35 degree slope that breaks into a cliff.
    fn setup_cliff_sim(curvature: bool, detachment: Detachment) -> Simulation {
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(sim.create(Settings {
            sim_model: Some(SimModel::GlobalCartesian),
            enable_curvature: Some(curvature),
            detachment: Some(detachment),
            max_steps: Some(3000),
            ..Default::default()
        }))
        .expect("Failed to create simulation");
        let dem: Vec<f32> = (0..CLIFF_WIDTH * CLIFF_HEIGHT)
            .map(|idx| cliff_profile(((idx % CLIFF_WIDTH) as f32 + 0.5) * CLIFF_CELL_SIZE))
            .collect();
        sim.set_dem(&dem, CLIFF_WIDTH, CLIFF_HEIGHT, CLIFF_CELL_SIZE)
            .expect("Failed to set cliff DEM");
        let release: Vec<f32> = (0..CLIFF_WIDTH * CLIFF_HEIGHT)
            .map(|idx| {
                let (x, y) = (idx % CLIFF_WIDTH, idx / CLIFF_WIDTH);
                if (32..38).contains(&x) && (5..11).contains(&y) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        sim.set_release_areas(&release)
            .expect("Failed to set release areas");
        block_on(sim.prepare()).expect("Failed to prepare cliff simulation");
        sim
    }

    /// Runs the cliff flow to the end; returns the most particles in flight at
    /// once and the highest flight above the bed (m).
    fn run_cliff_sim(sim: &mut Simulation) -> (usize, f32) {
        let (mut most_flying, mut highest_flight) = (0, 0.0f32);
        while sim.state != SimulationState::Finished {
            block_on(sim.run_n_steps(5)).expect("Failed to advance cliff simulation");
            let states = block_on(sim.fetch_particles_state())
                .expect("Failed to read states")
                .clone();
            let positions = block_on(sim.fetch_particles_position())
                .expect("Failed to read positions")
                .clone();
            let elevations = block_on(sim.fetch_particles_elevation())
                .expect("Failed to read elevations")
                .clone();
            let mut flying = 0;
            for ((state, position), elevation) in states.iter().zip(&positions).zip(&elevations) {
                if state.flying {
                    flying += 1;
                    highest_flight = highest_flight.max(elevation - cliff_profile(position[0]));
                }
            }
            most_flying = most_flying.max(flying);
        }
        (most_flying, highest_flight)
    }

    #[test_log::test]
    fn test_3d_flow_detaches_at_a_cliff_and_lands() {
        for detachment in [Detachment::FreeFall, Detachment::Curvature] {
            assert_cliff_jump(detachment);
        }
    }

    fn assert_cliff_jump(detachment: Detachment) {
        let mut sim = setup_cliff_sim(true, detachment);
        let (most_flying, highest_flight) = run_cliff_sim(&mut sim);
        info!(
            "cliff ({detachment}): up to {most_flying} particles in flight, highest {highest_flight:.2} m above the bed"
        );
        assert!(most_flying > 0, "no particle detached at the cliff edge");
        assert!(
            highest_flight > 0.5,
            "flying particles must leave the bed, highest {highest_flight} m"
        );

        let states = block_on(sim.fetch_particles_state())
            .expect("Failed to read states")
            .clone();
        let positions = block_on(sim.fetch_particles_position())
            .expect("Failed to read positions")
            .clone();
        let still_flying = states.iter().filter(|state| state.flying).count();
        assert_eq!(still_flying, 0, "particles must have landed by the end");
        let below_cliff = positions.iter().filter(|p| p[0] < 52.5).count();
        assert!(
            below_cliff > positions.len() / 2,
            "the deposit must lie below the cliff, {below_cliff} of {}",
            positions.len()
        );
    }

    /// Lift-off is decided on the DEM, not on the curvature load of the grid
    /// update: the flow still jumps the cliff with the curvature term off.
    #[test_log::test]
    fn test_3d_flow_detaches_without_curvature() {
        let mut sim = setup_cliff_sim(false, Detachment::Curvature);
        let (most_flying, _) = run_cliff_sim(&mut sim);
        assert!(most_flying > 0, "no particle detached at the cliff edge");
        let mut sim = setup_cliff_sim(false, Detachment::FreeFall);
        let (most_flying, _) = run_cliff_sim(&mut sim);
        assert!(most_flying > 0, "no particle detached at the cliff edge");
    }

    /// On a plane a free-flight step always ends g dt^2 / 2 below the bed and
    /// the bed-normal load is g n_z > 0, so no particle may detach, however
    /// fast the flow.
    #[test_log::test]
    fn test_3d_flow_on_a_plane_never_flies() {
        for detachment in [Detachment::FreeFall, Detachment::Curvature] {
            assert_no_flight_on_a_plane(detachment);
        }
    }

    fn assert_no_flight_on_a_plane(detachment: Detachment) {
        let mut sim = setup_slope_sim(Settings {
            sim_model: Some(SimModel::GlobalCartesian),
            friction_model: Some(compute_core::settings::FrictionModel::Coulomb),
            friction_coefficient: Some(0.1),
            enable_curvature: Some(true),
            detachment: Some(detachment),
            max_steps: Some(400),
            ..Default::default()
        });
        block_on(sim.prepare()).expect("Failed to prepare slope simulation");
        while sim.state != SimulationState::Finished {
            block_on(sim.run_n_steps(10)).expect("Failed to advance slope simulation");
            let flying = block_on(sim.fetch_particles_state())
                .expect("Failed to read states")
                .iter()
                .filter(|state| state.flying)
                .count();
            assert_eq!(flying, 0, "particles detached from a plane ({detachment})");
        }
    }

    /// Lift-off is off by default: with the curvature load alone the flow
    /// stays on the bed.
    #[test_log::test]
    fn test_3d_flow_without_detachment_never_flies() {
        let mut sim = setup_cliff_sim(true, Detachment::None);
        let (most_flying, _) = run_cliff_sim(&mut sim);
        assert_eq!(
            most_flying, 0,
            "with detachment none no particle may detach"
        );
    }

    #[test_log::test]
    fn test_sliding_block_timestep_keeps_the_cfl_bound() {
        let cfl = 0.5;
        let mut sim = setup_slope_sim(Settings {
            sim_model: Some(SimModel::SlidingBlock),
            friction_coefficient: Some(0.1),
            cfl: Some(cfl),
            ..Default::default()
        });
        let cell_size = 5.0;
        let first = block_on(sim.run_n_steps(1)).expect("Failed to step");
        let mut last_dt = first.dt;
        for _ in 0..15 {
            let info = block_on(sim.run_n_steps(1)).expect("Failed to step");
            assert!(
                info.max_velocity * info.dt <= cfl * cell_size * 1.0001,
                "moved {} m in a step at speed {}",
                info.max_velocity * info.dt,
                info.max_velocity
            );
            last_dt = info.dt;
        }
        assert!(
            last_dt < first.dt,
            "dt {last_dt} did not follow the accelerating flow from {}",
            first.dt
        );
    }

    #[test_log::test]
    fn test_mpmdac_compaction_densifies_the_material() {
        let mut sim = setup_slope_sim(Settings {
            sim_model: Some(SimModel::MpmDaC),
            // any compression compacts
            compaction_pressure: Some(1.0),
            ..Default::default()
        });
        block_on(sim.run_n_steps(40)).expect("Failed to step");
        let strain = block_on(
            sim.orchestrator
                .read_buffer::<[f32; 2]>(BufferName::ParticlesVolumetricStrain),
        )
        .expect("Failed to read the volumetric strain");
        let compaction = || strain.iter().map(|state| state[1]);
        assert!(compaction().any(|value| value > 0.0), "nothing compacted");
        assert!(
            compaction().all(|value| value >= 0.0),
            "compaction strain must not be negative"
        );
    }

    #[test_log::test]
    fn test_mpmdac_velocity_z_is_synthetic_zero() {
        let mut sim = setup_simple_sim(40.0, 3.0);
        sim.settings.sim_model = SimModel::MpmDaC.as_int();
        block_on(sim.prepare()).expect("Failed to prepare MPMDAC simulation");
        let number_particles = sim.number_particles as usize;

        let velocity_z = block_on(sim.fetch_particles_velocity_z())
            .expect("Failed to fetch MPMDAC vertical velocity");

        assert_eq!(velocity_z.len(), number_particles);
        assert!(velocity_z.iter().all(|velocity| *velocity == 0.0));
    }

    // Diagnostic: steps the MPMDAC model one step at a time and dumps
    // the raw quantized grid buffer maxima to expose overflow or amplification.
    #[test_log::test]
    #[ignore]
    fn test_mpmdac_diagnostic_steps() {
        let mut sim = setup_simple_sim(40.0, 3.0);
        sim.settings.sim_model = SimModel::MpmDaC.as_int();
        sim.settings.max_steps = 15;
        block_on(sim.prepare()).expect("Failed to prepare MPMDAC simulation");

        for _ in 0..15 {
            let info = block_on(sim.run_n_steps(1)).expect("step failed");
            let positions = block_on(sim.fetch_particles_position())
                .expect("positions")
                .clone();
            let velocities = block_on(sim.fetch_particles_velocity())
                .expect("velocities")
                .clone();
            let orchestrator = sim.orchestrator();
            let mass: Vec<u32> =
                block_on(orchestrator.read_buffer(BufferName::GridMass)).expect("mass buffer");
            let momentum: Vec<i32> = block_on(orchestrator.read_buffer(BufferName::GridMomentum))
                .expect("momentum buffer");
            let forces: Vec<i32> =
                block_on(orchestrator.read_buffer(BufferName::GridForces)).expect("forces buffer");
            let grid_velocity: Vec<[f32; 2]> =
                block_on(orchestrator.read_buffer(BufferName::GridVelocity))
                    .expect("velocity buffer");
            let max_mass_kg = mass.iter().copied().max().unwrap_or(0) as f32 * 0.1;
            let max_momentum = momentum.iter().copied().map(|v| v.abs()).max().unwrap_or(0);
            let max_force = forces.iter().copied().map(|v| v.abs()).max().unwrap_or(0);
            let max_grid_speed = grid_velocity
                .iter()
                .map(|velocity| {
                    velocity
                        .iter()
                        .map(|component| component.abs())
                        .fold(0.0f32, f32::max)
                })
                .fold(0.0f32, f32::max);
            let max_particle_speed = velocities
                .iter()
                .map(|velocity| (velocity[0] * velocity[0] + velocity[1] * velocity[1]).sqrt())
                .fold(0.0f32, f32::max);
            let min_x = positions.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
            let max_x = positions.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
            let min_y = positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            let max_y = positions.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
            println!(
                "t={:>3} dt={:>7.3} sim_max_v={:>9.3} flags={:#010x} | mass_kg={:>10.1} mom_i32={:>8} force_i32={:>8} grid_v={:>8.3} particle_v={:>8.3} bbox_x=({:.1},{:.1}) bbox_y=({:.1},{:.1})",
                info.timestep,
                info.dt,
                info.max_velocity,
                info.flags,
                max_mass_kg,
                max_momentum,
                max_force,
                max_grid_speed,
                max_particle_speed,
                min_x,
                max_x,
                min_y,
                max_y,
            );
        }
    }

    // Diagnostic on the real avaWog case (reproduces the reported fireworks).
    #[test_log::test]
    #[ignore]
    fn test_mpmdac_diagnostic_avawog() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings::loads(
            r#"{
                "dem_path": "../../data/avaframe/avaWog.png",
                "release_areas_path": "../../data/avaframe/avaWogreleaseTexture.png",
                "sim_model": "mpmdac",
                "friction_model": "voellmy",
                "max_steps": 40,
                "released_particles_per_cell": 4,
                "friction_coefficient": 0.2,
                "drag_coefficient": 2000.0,
                "velocity_threshold": 0.1,
                "enable_center_of_mass": false
            }"#,
        )
        .expect("Failed to parse settings");
        block_on(sim.create(settings)).expect("Failed to load avaWog data");

        for _ in 0..40 {
            let info = block_on(sim.run_n_steps(1)).expect("step failed");
            let positions = block_on(sim.fetch_particles_position())
                .expect("positions")
                .clone();
            let velocities = block_on(sim.fetch_particles_velocity())
                .expect("velocities")
                .clone();
            let orchestrator = sim.orchestrator();
            let mass: Vec<u32> =
                block_on(orchestrator.read_buffer(BufferName::GridMass)).expect("mass buffer");
            let momentum: Vec<i32> = block_on(orchestrator.read_buffer(BufferName::GridMomentum))
                .expect("momentum buffer");
            let forces: Vec<i32> =
                block_on(orchestrator.read_buffer(BufferName::GridForces)).expect("forces buffer");
            let grid_velocity: Vec<[f32; 2]> =
                block_on(orchestrator.read_buffer(BufferName::GridVelocity))
                    .expect("velocity buffer");
            let max_mass_kg = mass.iter().copied().max().unwrap_or(0) as f32 * 0.1;
            let max_momentum = momentum.iter().copied().map(|v| v.abs()).max().unwrap_or(0);
            let max_force = forces.iter().copied().map(|v| v.abs()).max().unwrap_or(0);
            let max_grid_speed = grid_velocity
                .iter()
                .map(|velocity| {
                    velocity
                        .iter()
                        .map(|component| component.abs())
                        .fold(0.0f32, f32::max)
                })
                .fold(0.0f32, f32::max);
            let max_particle_speed = velocities
                .iter()
                .map(|velocity| (velocity[0] * velocity[0] + velocity[1] * velocity[1]).sqrt())
                .fold(0.0f32, f32::max);
            let min_x = positions.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
            let max_x = positions.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
            let min_y = positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            let max_y = positions.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
            // clumping metric: particles per DEM cell
            let cell_size = sim.settings.cell_size;
            let mut occupancy: std::collections::HashMap<(u32, u32), u32> =
                std::collections::HashMap::new();
            for position in &positions {
                let key = (
                    (position[0] / cell_size) as u32,
                    (position[1] / cell_size) as u32,
                );
                *occupancy.entry(key).or_insert(0) += 1;
            }
            let mut counts: Vec<u32> = occupancy.values().copied().collect();
            counts.sort_unstable();
            let max_occupancy = counts.last().copied().unwrap_or(0);
            let p99_occupancy = counts[counts.len().saturating_sub(1 + counts.len() / 100)]
                .max(counts.first().copied().unwrap_or(0));
            println!(
                "t={:>3} dt={:>7.3} sim_max_v={:>9.3} flags={:#010x} | mass_kg={:>10.1} mom_i32={:>8} force_i32={:>8} grid_v={:>8.3} particle_v={:>8.3} occ_max={:>4} occ_p99={:>4} bbox_x=({:.1},{:.1}) bbox_y=({:.1},{:.1})",
                info.timestep,
                info.dt,
                info.max_velocity,
                info.flags,
                max_mass_kg,
                max_momentum,
                max_force,
                max_grid_speed,
                max_particle_speed,
                max_occupancy,
                p99_occupancy,
                min_x,
                max_x,
                min_y,
                max_y,
            );
        }
    }

    // Ensure set_release_areas returns an error when the provided array length
    // does not match DEM dimensions.
    #[test_log::test]
    fn test_set_release_areas_length_mismatch() {
        let mut sim = block_on(Simulation::new()).expect("failed to create simulation");

        // set a DEM of size 4x3 => expected length 12
        let dem_data = vec![0.0f32; 4 * 3];
        sim.set_dem_default(&dem_data, 4, 3, 1.0)
            .expect("set_dem_default failed");

        // provide a release areas array of incorrect length (e.g., 5)
        let bad_release_areas = vec![1.0f32; 5];
        let res = sim.set_release_areas(&bad_release_areas);
        assert!(
            res.is_err(),
            "expected error for mismatched release areas length"
        );
        let err = res.unwrap_err();
        let msg = format!("{}", err);
        assert!(msg.contains("does not match DEM dimensions"));
    }

    #[test]
    fn test_fetch_peak_flow_before_finish_returns_error() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        // Do not run simulation; directly call fetch_peak_flow_thickness and expect assertion
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            block_on(sim.fetch_peak_flow_thickness()).unwrap();
        }));
        assert!(res.is_err());
    }

    #[test]
    fn test_fetch_timestep_data_before_finish_returns_error() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            block_on(sim.fetch_timestep_data()).unwrap();
        }));
        assert!(res.is_err());
    }

    #[test]
    fn test_scenario_name_formatting() {
        let dem_path = "path_with_underscores/dem_file_1.tif";
        let release_path = "release_with_underscores/rel_1.png";
        let settings = SimSettings::new();
        let hash_hex = format!("{:x}", settings.calculate_hash());

        let release_areas_str = Some(release_path.to_string())
            .as_ref()
            .map(|p| p.replace('_', ""))
            .unwrap_or_else(|| "calculated".to_string());
        let scenario_name = format!(
            "{}_{}_{:x}",
            dem_path.replace('_', ""),
            release_areas_str,
            settings.calculate_hash()
        );

        assert_eq!(
            scenario_name,
            format!("pathwithunderscores/demfile1.tif_releasewithunderscores/rel1.png_{hash_hex}")
        );

        let release_areas_none: Option<String> = None;
        let release_none_str = match &release_areas_none {
            Some(path) => path.replace('_', ""),
            None => format!(
                "calculated-elev{}-minslope{}-maxslope{}-rough{}-thickness{}",
                settings.release_min_elevation,
                settings.min_slope_angle,
                settings.max_slope_angle,
                settings.roughness_threshold,
                settings.release_thickness,
            ),
        };
        let scenario_name_none = format!(
            "{}_{}_{:x}",
            dem_path.replace('_', ""),
            release_none_str,
            settings.calculate_hash()
        );

        assert_eq!(
            scenario_name_none,
            format!(
                "pathwithunderscores/demfile1.tif_calculated-elev{}-minslope{}-maxslope{}-rough{}-thickness{}_{hash_hex}",
                settings.release_min_elevation,
                settings.min_slope_angle,
                settings.max_slope_angle,
                settings.roughness_threshold,
                settings.release_thickness,
            )
        );
    }

    #[test_log::test]
    fn test_create_sim_with_gpu() {
        let gpus = block_on(compute_core::list_devices()).expect("Failed to list GPUs");
        let _ = block_on(Simulation::new_with_gpu(gpus.first().cloned()))
            .expect("Failed to create Simulation with GPU");
    }

    #[test_log::test]
    fn test_print_grid() {
        let sim = setup_simple_sim(40.0, 4.0);
        let grid = vec![
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            0.0, 1.0, 2.0, 3.0,
        ];
        let width = 6;
        let height = 6;
        sim.print_grid(&grid, width, height)
            .expect("Failed to print grid");
        assert!(sim.print_grid(&grid, 0, height).is_err());
        assert!(
            sim.print_grid(&grid[..grid.len() - 1], width, height)
                .is_err()
        );
    }

    /// The trajectory record is off by default: its buffer keeps one slot,
    /// reading it fails with a hint, and `fetch_results` leaves it out.
    #[test_log::test]
    fn test_timestep_data_is_off_by_default() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        assert!(!SimFlags::from_u32(sim.settings.flags).is_timestep_data_enabled());
        block_on(sim.run()).expect("Failed to run simulation");
        let Err(error) = block_on(sim.fetch_timestep_data()) else {
            panic!("timestep data read without enable_timestep_data");
        };
        assert!(
            error.to_string().contains("enable_timestep_data"),
            "{error}"
        );
        block_on(sim.fetch_results()).expect("Failed to fetch the results");
        assert!(sim.gpu_cache.timestep_data.is_none());
        let buffer = sim
            .orchestrator
            .resources
            .get_buffer(&BufferName::TimestepData)
            .expect("the shaders bind the buffer");
        assert_eq!(
            buffer.size(),
            3 * size_of::<compute_core::TimestepDataAoS>() as u64
        );
    }

    #[test_log::test]
    fn test_get_gpu_data() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        sim.settings.flags |= SimFlags::TIMESTEP_DATA;
        block_on(sim.run()).expect("Failed to run simulation");
        block_on(sim.get_curvature()).expect("Failed to get normals_x");
        block_on(sim.get_terrain_geometry_x()).expect("Failed to get terrain_geometry_x");
        block_on(sim.get_terrain_geometry_y()).expect("Failed to get terrain_geometry_y");
        block_on(sim.get_terrain_geometry_z()).expect("Failed to get terrain_geometry_z");
        block_on(sim.get_slope_gravity()).expect("Failed to get slope");
        block_on(sim.fetch_slope_angle()).expect("Failed to get slope");
        block_on(sim.fetch_slope_aspect()).expect("Failed to get slope aspect");
        block_on(sim.fetch_particles_all()).expect("Failed to get particles");
        block_on(sim.fetch_peak_flow_thickness()).expect("Failed to get peak flow thickness");
        block_on(sim.fetch_peak_velocity()).expect("Failed to get peak velocity");
        block_on(sim.fetch_release_areas()).expect("Failed to get release areas");
        block_on(sim.fetch_roughness()).expect("Failed to get roughness");
        block_on(sim.fetch_timestep_data()).expect("Failed to get timestep data");
        block_on(sim.fetch_sim_info()).expect("Failed to get sim info");
    }

    #[test_log::test]
    fn test_sim_save() {
        let mut sim = setup_simple_sim(40.0, 4.0);

        let tmp_dir = tempfile::tempdir().unwrap();
        let file_path = tmp_dir.path().join("test_sim_save.zarr");
        block_on(sim.run()).expect("Failed to run simulation");
        assert_eq!(sim.get_state(), SimulationState::Finished);
        block_on(sim.save_with_path(&file_path.to_string_lossy()))
            .expect("Failed to save simulation");
    }

    /// A background save stores what a direct save stores, and the simulation
    /// can run again before it is written.
    #[test_log::test]
    fn test_background_saves_match_direct_saves() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = tmp_dir.path().join("runs.zarr").display().to_string();
        block_on(sim.store_initial_state()).unwrap();
        block_on(sim.run()).expect("Failed to run simulation");
        let direct = block_on(sim.save_with_path_labeled(&path, "direct")).unwrap();

        block_on(sim.restore_initial_state()).unwrap();
        block_on(sim.run()).expect("Failed to run simulation");
        let mut first = block_on(sim.save_with_path_labeled_in_background(&path, "first")).unwrap();
        assert_eq!(
            (&first.site, &first.scenario),
            (&direct.site, &direct.scenario)
        );
        block_on(sim.restore_initial_state()).unwrap();
        block_on(sim.run()).expect("Failed to run simulation");
        let mut second = block_on(sim.save_labeled_in_background("second")).unwrap();
        sim.wait_for_saves();

        assert!(first.is_done() && second.is_done());
        assert_eq!(first.wait().unwrap().run_id, 1);
        assert_eq!(second.wait().unwrap().run_id, 2);
        let metadata = std::fs::read(
            std::path::Path::new(&path)
                .join(&direct.site)
                .join(&direct.scenario)
                .join("zarr.json"),
        )
        .unwrap();
        let attributes =
            &serde_json::from_slice::<serde_json::Value>(&metadata).unwrap()["attributes"];
        assert_eq!(attributes["number_of_runs"], 3);
        assert_eq!(
            attributes["run_labels"],
            serde_json::json!(["direct", "first", "second"])
        );
    }

    /// The one record of a staged single run or member.
    fn single(mut records: Vec<RunRecord>) -> RunRecord {
        assert_eq!(records.len(), 1, "one record");
        records.pop().unwrap()
    }

    /// A background save copies the results on the GPU queue and makes the
    /// record on the writer thread: the same record a direct save makes, even
    /// when the next run has finished before the record is made.
    #[test_log::test]
    fn test_a_staged_run_keeps_its_results_while_the_next_runs() {
        use data_processor::background_writer::RunData;
        let mut sim = setup_simple_sim(40.0, 4.0);
        block_on(sim.store_initial_state()).unwrap();
        block_on(sim.run()).expect("Failed to run simulation");
        let expected = block_on(sim.collect_run(None, "run")).unwrap();

        let cache = &mut sim.gpu_cache;
        cache.peak_velocity = None;
        cache.peak_flow_thickness = None;
        cache.center_of_mass = None;
        cache.particles_mass = None;
        let Some(RunData::Deferred(gather)) = block_on(sim.stage_run(None, "run")).ok() else {
            panic!("the results are not cached, so the run is staged");
        };
        block_on(sim.restore_initial_state()).unwrap();
        sim.settings.max_steps = 3;
        block_on(sim.run()).expect("Failed to run simulation");
        let staged = single(std::thread::spawn(gather).join().unwrap().unwrap());

        assert!(staged.final_timestep > 3, "the record of the first run");
        assert_eq!(staged.peak_flow_velocity, expected.peak_flow_velocity);
        assert_eq!(staged.peak_flow_thickness, expected.peak_flow_thickness);
        // NaN where a step left no record
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&staged.center_of_mass_x),
            bits(&expected.center_of_mass_x)
        );
        assert_eq!(
            bits(&staged.center_of_mass_y),
            bits(&expected.center_of_mass_y)
        );
        assert_eq!(bits(&staged.time), bits(&expected.time));
        assert_eq!(staged.release_volume_m3, expected.release_volume_m3);
        assert_eq!(staged.final_timestep, expected.final_timestep);
        assert_eq!(
            staged.travel_length_2d.to_bits(),
            expected.travel_length_2d.to_bits()
        );
        assert_eq!(staged.label, "run");

        // with the results cached the record is made at once
        block_on(sim.fetch_peak_velocity()).unwrap();
        block_on(sim.fetch_peak_flow_thickness()).unwrap();
        block_on(sim.fetch_center_of_mass()).unwrap();
        block_on(sim.fetch_particles_mass()).unwrap();
        assert!(matches!(
            block_on(sim.stage_run(None, "again")),
            Ok(RunData::Ready(_))
        ));
    }

    /// A slab on a 30 degree slope, as in run_ensemble_case (ensembles need
    /// the DAMPM global model), run as an ensemble with the members'
    /// `(mu, xi)`.
    fn slope_ensemble(center_of_mass: bool, members: &[(f32, f32)]) -> Simulation {
        let size = 96;
        let mut sim = setup_simple_sim(30.0, 5.0);
        sim.settings.sim_model = SimModel::GlobalCartesian.as_int();
        sim.settings.max_time = 4.0;
        sim.settings.max_steps = 100_000;
        sim.update_settings(&Settings {
            enable_center_of_mass: Some(center_of_mass),
            ..Default::default()
        })
        .unwrap();
        sim.set_dem(&create_slope(size, size, 5.0, 30.0), size, size, 5.0)
            .expect("Failed to set DEM");
        let mut release = vec![0.0; size * size];
        for y in size / 2 - 6..size / 2 + 6 {
            for x in 8..20 {
                release[y * size + x] = 3.0;
            }
        }
        sim.set_release_areas(&release)
            .expect("Failed to set release");
        block_on(sim.store_initial_state()).unwrap();
        sim.set_ensemble(
            members
                .iter()
                .map(
                    |&(friction_coefficient, drag_coefficient)| MemberParameters {
                        friction_coefficient,
                        drag_coefficient,
                    },
                )
                .collect(),
        )
        .unwrap();
        block_on(sim.restore_initial_state()).unwrap();
        block_on(sim.run()).expect("Failed to run the ensemble");
        sim
    }

    /// An ensemble save stores every member as a run with consecutive ids,
    /// the same runs as a save per member; in the background too, while the
    /// next ensemble runs.
    #[test_log::test]
    fn test_an_ensemble_save_stores_what_member_saves_store() {
        let mut sim = slope_ensemble(true, &[(0.2, f32::NAN), (0.4, 500.0), (0.6, 2000.0)]);
        let labels: Vec<String> = ["a", "b", "a"].map(String::from).to_vec();
        let tmp_dir = tempfile::tempdir().unwrap();
        let ensemble_path = tmp_dir.path().join("ensemble.zarr").display().to_string();
        let members_path = tmp_dir.path().join("members.zarr").display().to_string();

        assert!(
            block_on(sim.save_ensemble_with_path_labeled(&ensemble_path, &labels[..2])).is_err(),
            "one label per member"
        );
        let saved = block_on(sim.save_ensemble_with_path_labeled(&ensemble_path, &labels))
            .expect("Failed to save the ensemble");
        assert_eq!(saved.run_ids, 0..3);
        for (member, label) in labels.iter().enumerate() {
            let saved =
                block_on(sim.save_member_with_path_labeled(member as u32, &members_path, label))
                    .unwrap();
            assert_eq!(saved.run_id, member as u64);
        }
        let mut pending =
            block_on(sim.save_ensemble_with_path_labeled_in_background(&ensemble_path, &labels))
                .unwrap();
        block_on(sim.restore_initial_state()).unwrap();
        block_on(sim.run()).expect("Failed to run the ensemble again");
        let saved_in_background = pending.wait_runs().unwrap();
        assert_eq!(saved_in_background.run_ids, 3..6);
        assert_eq!(saved_in_background.scenario, saved.scenario);

        // a run's chunks are files of their own, encoded the same way
        let scenario = |path: &str| {
            std::path::Path::new(path)
                .join(&saved.site)
                .join(&saved.scenario)
        };
        let chunk = |path: &str, array: &str, run: u64| {
            let suffix = if array == "peak_flow" { "0.0.0" } else { "0.0" };
            std::fs::read(scenario(path).join(array).join(format!("c.{run}.{suffix}")))
                .unwrap_or_else(|error| panic!("{array} of run {run} in {path}: {error}"))
        };
        for member in 0..3u64 {
            for array in ["peak_flow", "trajectory"] {
                let expected = chunk(&members_path, array, member);
                assert_eq!(
                    chunk(&ensemble_path, array, member),
                    expected,
                    "{array} {member}"
                );
                assert_eq!(
                    chunk(&ensemble_path, array, 3 + member),
                    expected,
                    "{array} {member}, saved in the background"
                );
            }
        }
        assert_ne!(
            chunk(&ensemble_path, "peak_flow", 0),
            chunk(&ensemble_path, "peak_flow", 2),
            "the members differ"
        );
        let metadata = std::fs::read(scenario(&ensemble_path).join("zarr.json")).unwrap();
        let attributes =
            &serde_json::from_slice::<serde_json::Value>(&metadata).unwrap()["attributes"];
        assert_eq!(attributes["number_of_runs"], 6);
        assert_eq!(attributes["run_labels"], serde_json::json!(["a", "b"]));
    }

    /// A background save of an ensemble member stages only the member's
    /// slices, its run info included: the same record a direct save of the
    /// member makes, with or without the center of mass, even when the next
    /// ensemble has finished before the record is made.
    #[test_log::test]
    fn test_a_staged_member_keeps_its_results_while_the_next_runs() {
        use data_processor::background_writer::RunData;
        for center_of_mass in [true, false] {
            let mut sim = slope_ensemble(center_of_mass, &[(0.2, f32::NAN), (0.5, 500.0)]);
            let expected: Vec<RunRecord> = (0..2)
                .map(|member| block_on(sim.collect_run(Some(member), "member")).unwrap())
                .collect();
            let gathers: Vec<_> = (0..2)
                .map(
                    |member| match block_on(sim.stage_run(Some(member), "member")) {
                        Ok(RunData::Deferred(gather)) => gather,
                        _ => panic!("a member is always staged"),
                    },
                )
                .collect();
            assert!(block_on(sim.stage_run(Some(2), "member")).is_err());

            block_on(sim.restore_initial_state()).unwrap();
            sim.settings.max_steps = 3;
            block_on(sim.run()).expect("Failed to run the ensemble");
            for (member, (gather, expected)) in gathers.into_iter().zip(&expected).enumerate() {
                let what = format!("member {member}, center of mass {center_of_mass}");
                let staged = single(std::thread::spawn(gather).join().unwrap().unwrap());
                assert!(
                    staged.final_timestep > 3,
                    "{what}: the record of the first run"
                );
                assert_eq!(staged.final_timestep, expected.final_timestep, "{what}");
                assert_eq!(
                    staged.peak_flow_velocity, expected.peak_flow_velocity,
                    "{what}"
                );
                assert_eq!(
                    staged.peak_flow_thickness, expected.peak_flow_thickness,
                    "{what}"
                );
                let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&staged.center_of_mass_x),
                    bits(&expected.center_of_mass_x),
                    "{what}"
                );
                assert_eq!(bits(&staged.time), bits(&expected.time), "{what}");
                assert_eq!(
                    staged.release_volume_m3, expected.release_volume_m3,
                    "{what}"
                );
                assert_eq!(staged.stop_flags, expected.stop_flags, "{what}");
                assert_eq!(
                    staged.settings.friction_coefficient, expected.settings.friction_coefficient,
                    "{what}"
                );
                assert_eq!(
                    staged.settings.drag_coefficient, expected.settings.drag_coefficient,
                    "{what}"
                );
            }
            assert!(
                expected[0].peak_flow_thickness.iter().any(|&h| h > 0.0),
                "member 0 reached no cell"
            );
            assert_ne!(
                expected[0].peak_flow_thickness, expected[1].peak_flow_thickness,
                "the members differ"
            );
            if center_of_mass {
                assert!(
                    expected[0].center_of_mass_x.iter().any(|x| x.is_finite()),
                    "member 0 recorded its center of mass"
                );
            }
        }
    }

    /// Inputs saved before the run hold the scenario its save appends to.
    #[test_log::test]
    fn test_inputs_saved_before_the_run_take_its_save() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = tmp_dir.path().join("runs.zarr").display().to_string();
        block_on(sim.store_initial_state()).unwrap();
        let inputs = block_on(sim.save_inputs_with_path(&path)).unwrap();
        let scenario_dir = std::path::Path::new(&path)
            .join(&inputs.site)
            .join(&inputs.scenario);
        assert!(scenario_dir.join("release_area").join("zarr.json").exists());
        assert!(!scenario_dir.join("peak_flow").join("c.0.0.0.0").exists());

        block_on(sim.run()).expect("Failed to run simulation");
        let saved = block_on(sim.save_with_path(&path)).unwrap();
        assert_eq!(
            (&saved.site, &saved.scenario),
            (&inputs.site, &inputs.scenario)
        );
        assert_eq!(saved.run_id, 0);
        assert!(scenario_dir.join("peak_flow").join("c.0.0.0.0").exists());
        let scenarios = std::fs::read_dir(std::path::Path::new(&path).join(&inputs.site))
            .unwrap()
            .filter(|entry| entry.as_ref().unwrap().path().join("release_area").exists())
            .count();
        assert_eq!(scenarios, 1);
    }

    #[test_log::test]
    fn test_inputs_saved_in_the_background_take_the_runs_queued_after_them() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = tmp_dir.path().join("runs.zarr").display().to_string();
        block_on(sim.store_initial_state()).unwrap();
        let mut inputs = block_on(sim.save_inputs_with_path_in_background(&path)).unwrap();
        block_on(sim.run()).expect("Failed to run simulation");
        let mut run = block_on(sim.save_labeled_in_background("best")).unwrap();
        let written = inputs.wait().unwrap();
        let saved = run.wait().unwrap();
        assert_eq!(
            (&written.site, &written.scenario, 0),
            (&saved.site, &saved.scenario, saved.run_id)
        );
    }

    #[test_log::test]
    fn test_saves_without_site_locks_create_no_lock_files() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = tmp_dir.path().join("runs.zarr").display().to_string();
        assert!(sim.site_locks());
        sim.set_site_locks(false);
        block_on(sim.run()).expect("Failed to run simulation");
        let saved = block_on(sim.save_with_path(&path)).unwrap();
        assert_eq!(saved.run_id, 0);
        assert!(!tmp_dir.path().join("runs.zarr.locks").exists());

        sim.set_site_locks(true);
        block_on(sim.save_with_path(&path)).unwrap();
        assert!(tmp_dir.path().join("runs.zarr.locks").exists());
    }

    /// A run started from a store continues the scenario it came from.
    #[test_log::test]
    fn test_runs_import_their_inputs_from_a_store() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = tmp_dir.path().join("runs.zarr").display().to_string();
        block_on(sim.run()).expect("Failed to run simulation");
        block_on(sim.save_with_path(&path)).expect("Failed to save simulation");
        let release = block_on(sim.fetch_release_areas()).unwrap().to_vec();
        let site = sim.site_name();
        let scenario = sim.scenario_name(&release);

        let settings = Settings {
            dem_path: Some(path.clone()),
            output_path: Some(path.clone()),
            sim_model: Some(SimModel::SlidingBlock),
            ..Default::default()
        };
        let mut imported = block_on(Simulation::new()).expect("Failed to create Simulation");
        block_on(imported.create(settings)).expect("Failed to create simulation");
        assert_eq!(imported.dem.width, sim.dem.width);
        assert_eq!(imported.dem.data1d, sim.dem.data1d);
        assert_eq!(imported.site_name(), site);

        block_on(imported.run()).expect("Failed to run imported simulation");
        assert_eq!(block_on(imported.fetch_release_areas()).unwrap(), release);
        assert_eq!(imported.scenario_name(&release), scenario);
        block_on(imported.save()).expect("Failed to save imported simulation");

        let metadata = std::fs::read(format!("{path}/{site}/{scenario}/zarr.json")).unwrap();
        let metadata: serde_json::Value = serde_json::from_slice(&metadata).unwrap();
        assert_eq!(metadata["attributes"]["number_of_runs"], 2);
    }

    #[test_log::test]
    fn test_write_asc() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        block_on(sim.run()).expect("Failed to run simulation");

        let tmp_dir = tempfile::tempdir().unwrap();
        let file_path = tmp_dir.path().join("peak_velocity.asc");
        let path = file_path.to_string_lossy();
        block_on(sim.write_asc("peak_velocity", &path)).expect("Failed to write grid");

        let bytes = std::fs::read(&file_path).unwrap();
        let reloaded = data_processor::load_dem_from_bytes(&bytes, "asc", &path).unwrap();
        let peak_velocity = block_on(sim.fetch_peak_velocity()).unwrap();
        assert_eq!(&reloaded.data1d, peak_velocity);

        assert!(block_on(sim.write_asc("no_such_layer", &path)).is_err());
    }

    #[test_log::test]
    fn test_scenario_name_identifies_the_release() {
        let sim = setup_simple_sim(40.0, 4.0);
        let name = sim.scenario_name(&[0.0, 1.0]);

        assert_eq!(name, sim.scenario_name(&[0.0, 1.0]));
        assert_ne!(name, sim.scenario_name(&[0.0, 2.0]));
    }

    #[test_log::test]
    fn test_release_hash() {
        let sim = setup_simple_sim(40.0, 4.0);
        assert_eq!(sim.release_hash(), 13523635338801950485);
    }

    #[test_log::test]
    fn test_internal_force() {
        if std::env::var("GITHUB_ACTIONS").is_ok() {
            println!("Skipping heavy GPU test on CI (macOS/Windows)");
            return;
        }
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings {
            dem_path: Some(INCLINED_PLANE_PATH.to_string()),
            release_areas_path: Some(
                INCLINED_PLANE_PATH
                    .to_string()
                    .replace(".png", "releaseTexture.png"),
            ),
            cfl: Some(0.5),
            max_steps: Some(6000),
            sim_model: Some(SimModel::TerrainFollowing),
            ..Default::default()
        };
        block_on(sim.create(settings)).expect("Failed to create simulation");
        // block_on(sim.create_example(dem_path))
        block_on(sim.run()).expect("Failed to run simulation");
        let debug_buffer: Vec<f32> = block_on(sim.orchestrator.resources.read_buffer(
            &sim.orchestrator.device,
            &sim.orchestrator.queue,
            BufferName::Debug,
        ))
        .expect("Failed to read out_debug_normals_buffer");
        log_debug_buffer(&debug_buffer);
        let peak_flow_thickness = block_on(sim.fetch_peak_flow_thickness())
            .expect("Failed to fetch peak flow thickness")
            .to_vec();

        let x_start = 100usize;
        let x = 900usize;
        let width = sim.dem.width;
        let height = sim.dem.height;
        assert!(x < width, "x={} is out of bounds for width={}", x, width);

        let cells_above_threshold_start = (0..height)
            .filter(|&y| peak_flow_thickness[y * width + x_start] > 0.1)
            .count();
        let cells_above_threshold = (0..height)
            .filter(|&y| peak_flow_thickness[y * width + x] > 0.1)
            .count();

        println!(
            "peak_flow_thickness cells > 0.1 at x={} across y: {}\npeak_flow_thickness cells > 0.1 at x={} across y: {}",
            x_start, cells_above_threshold_start, x, cells_above_threshold
        );
        assert!(
            cells_above_threshold_start < cells_above_threshold,
            "Expected less cells above threshold at x={} than at x={}",
            x_start,
            x
        );
    }

    #[tokio::test]
    async fn test_load_roi() {
        let mut sim: Simulation = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings {
            outlines_path: Some(ROI_PATH.to_string()),
            outlines_padding: Some(50.0),
            ..Default::default()
        };
        sim.create(settings)
            .await
            .expect("Failed to create simulation");
        // block_on(sim.create(settings)).expect("Failed to create simulation");
        assert!(!sim.roi.is_empty(), "ROI should be loaded");
        assert_eq!(
            sim.roi.len(),
            sim.dem.data1d.len(),
            "ROI length should match DEM data length"
        );
    }

    /// A tile DEM is named after its outline file, the outline is stored with
    /// the scenario and comes back when the scenario is loaded again.
    #[test_log::test]
    fn test_outline_is_saved_and_read_back() {
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings {
            outlines_path: Some(ROI_PATH.to_string()),
            outlines_padding: Some(50.0),
            max_steps: Some(20),
            ..Default::default()
        };
        block_on(sim.create(settings)).expect("Failed to create simulation");
        assert!(sim.site_name().starts_with("polygon-10721_"));
        block_on(sim.run()).expect("Failed to run simulation");
        let summary = block_on(sim.run_summary()).expect("Failed to summarize");
        assert!(summary.release_volume_m3 > 0.0);
        assert!(summary.travel_length_2d.is_finite() && summary.travel_angle.is_finite());

        let tmp_dir = tempfile::tempdir().unwrap();
        let path = tmp_dir.path().join("outline.zarr").display().to_string();
        let saved = block_on(sim.save_with_path(&path)).expect("Failed to save simulation");
        assert_eq!(saved.site, sim.site_name());
        assert_eq!(saved.run_id, 0);
        let scenario = format!("{path}/{}/{}", saved.site, saved.scenario);
        let (outline, source) = data_processor::store_reader::read_outline(&scenario)
            .unwrap()
            .expect("the outline is stored");
        assert_eq!(outline, sim.roi);
        assert_eq!(source, "polygon_10721");

        let mut reloaded = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings {
            dem_path: Some(scenario.clone()),
            max_steps: Some(20),
            ..Default::default()
        };
        block_on(reloaded.create(settings)).expect("Failed to load the scenario");
        assert_eq!(reloaded.roi, sim.roi);
        block_on(reloaded.run()).expect("Failed to run reloaded simulation");
        let saved_again =
            block_on(reloaded.save_with_path(&path)).expect("Failed to save reloaded run");
        assert_eq!(saved_again.run_id, 1, "same outline, same scenario");
    }

    /// The all-true mask of a DEM-only simulation is no outline.
    #[test_log::test]
    fn test_dem_only_runs_store_no_outline() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        block_on(sim.run()).expect("Failed to run simulation");
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = tmp_dir.path().join("dem_only.zarr").display().to_string();
        let saved = block_on(sim.save_with_path(&path)).expect("Failed to save simulation");
        let scenario = format!("{path}/{}/{}", saved.site, saved.scenario);
        assert_eq!(
            data_processor::store_reader::read_outline(&scenario).unwrap(),
            None
        );
    }

    #[test_log::test]
    fn test_run_summary_and_adapter_info() {
        let mut sim = setup_simple_sim(40.0, 4.0);
        assert!(block_on(sim.run_summary()).is_err(), "needs a finished run");
        block_on(sim.run()).expect("Failed to run simulation");
        let summary = block_on(sim.run_summary()).expect("Failed to summarize");
        assert!(summary.release_volume_m3 > 0.0);
        // NaN without center-of-mass records, as on this tiny grid.
        assert!(summary.travel_length_2d.is_nan() || summary.travel_length_2d >= 0.0);
        assert!(!sim.adapter_info().name.is_empty());
    }
}

#[cfg(test)]
mod avawog_diagnostics {
    use super::*;
    use pollster::block_on;

    /// Runs the avaWog avalanche with the curvilinear model and default
    /// Voellmy friction (mu = 0.2, xi = 2000) and verifies that the flow
    /// comes to rest on the track: most particles must stop, the maximum
    /// speed must decay, and neither NaN nor out-of-DEM flags may appear.
    #[test_log::test]
    fn test_curvilinear_diagnostic_avawog() {
        if std::env::var("GITHUB_ACTIONS").is_ok() {
            println!("Skipping heavy GPU test on CI (macOS/Windows)");
            return;
        }
        let mut sim = block_on(Simulation::new()).expect("Failed to create Simulation");
        let settings = Settings::loads(
            r#"{
                "dem_path": "../../data/avaframe/avaWog.png",
                "release_areas_path": "../../data/avaframe/avaWogreleaseTexture.png",
                "sim_model": "curvilinear",
                "friction_model": "voellmy",
                "max_steps": 3000,
                "released_particles_per_cell": 4,
                "friction_coefficient": 0.2,
                "drag_coefficient": 2000.0,
                "velocity_threshold": 0.1,
                "enable_center_of_mass": false
            }"#,
        )
        .expect("Failed to parse settings");
        block_on(sim.create(settings)).expect("Failed to load avaWog data");
        info!(
            "DIAG settings: friction_model={} density={} fc={} drag={} vt={}",
            sim.settings.friction_model,
            sim.settings.density,
            sim.settings.friction_coefficient,
            sim.settings.drag_coefficient,
            sim.settings.velocity_threshold
        );

        let total_particles = sim.number_particles as usize;
        let mut final_max_speed = 0.0f32;
        let mut final_stopped = 0usize;
        for step in 1..=3000u32 {
            let info = block_on(sim.run_n_steps(1)).expect("step failed");
            if step % 250 != 0 && step != 3000 {
                continue;
            }
            let flags = info.parsed_flags();
            assert!(
                !flags.contains(SimInfoFlags::IS_NAN),
                "NaN flag set at step {}",
                info.timestep
            );
            assert!(
                !flags.contains(SimInfoFlags::PARTICLE_OUT_OF_DEM_DATA),
                "out of DEM flag set at step {}",
                info.timestep
            );
            let states = block_on(sim.fetch_particles_state())
                .expect("states")
                .clone();
            let velocities = block_on(sim.fetch_particles_velocity())
                .expect("velocities")
                .clone();
            assert!(
                velocities
                    .iter()
                    .all(|v| v[0].is_finite() && v[1].is_finite()),
                "non-finite particle velocity at step {}",
                info.timestep
            );
            final_stopped = states
                .iter()
                .filter(|state| state.stopped || state.resting)
                .count();
            final_max_speed = velocities
                .iter()
                .map(|v| (v[0] * v[0] + v[1] * v[1]).sqrt())
                .fold(0.0f32, f32::max);
            info!(
                "DIAG step {} dt{:.4} stopped {}/{} max_speed {:.2}",
                info.timestep,
                info.dt,
                final_stopped,
                states.len(),
                final_max_speed
            );
        }

        // the flow must come to rest on the track instead of racing into the
        // runout zone at 30+ m/s
        assert!(
            final_stopped * 2 > total_particles,
            "only {final_stopped} of {total_particles} particles stopped"
        );
        assert!(
            final_max_speed < 20.0,
            "particles still move at {final_max_speed} m/s after 3000 steps"
        );
    }
}
