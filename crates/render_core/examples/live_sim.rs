//! Live avalanche simulation viewer.
//!
//! Each redraw advances the simulation by one step and then renders the simulation's own
//! storage buffers on the same wgpu queue. No particle or grid data is copied to the CPU.
//!
//! Usage: `cargo run -p render_core --example live_sim -- [settings.json] [exaggeration]`
//!
//! Controls: left drag orbits, right drag pans, scroll zooms, `Space` pauses and resumes
//! the simulation, `R` restarts it, `+` / `-` change its speed, `V` resets the view, `0`
//! hides the overlay, `1` peak flow thickness, `2` peak flow velocity, `3` grid mass, `4`
//! release areas, `5` slope angle, `6` slope aspect, `7` roughness, `8` grid momentum,
//! `9` forest damage (again: initial forest cover), `P` toggles particles, `J` the
//! particle elevation jitter, `O` the orthophoto basemap (SWISSIMAGE in Switzerland,
//! basemap.at in Austria; the DEM's coordinate system is detected from its coordinates
//! and can be overridden in the panel, tiles are cached in `ortho_cache/`). The egui
//! panel pauses and resumes the simulation, follows the timeline slider while it is
//! dragged, forward and back, scales the particle size (1 = a sphere of the particle
//! volume, applied at once), switches the testcase (the DEM pngs next to the configured
//! one), the simulation model and the other simulation settings; sliders fine-tune with
//! the arrow keys once focused (click the slider or its label, or `Tab` to it), and
//! double-clicking a slider's label resets the value to its default.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::Context;
use compute_core::settings::{
    DEFAULT_FLIGHT_TERMINAL_VELOCITY, Detachment, FrictionModel, ParticlePlacement, Settings,
    SimModel,
};
use compute_core::{ComputeOrchestrator, SimInfo, buffers::BufferName};
use data_processor::orthophoto::{self, DemCrs, OrthoSource, Orthophoto};
use render_core::{OrbitCamera, OverlayRamp, OverlayRange, ParticleBuffers, Renderer, TerrainData};
use simulation::{Checkpoint, Simulation, SimulationState};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Icon, Window, WindowId};

const ORBIT_SPEED: f32 = 0.005;
const ZOOM_SPEED: f32 = 0.1;
const STEPS_PER_FRAME: u32 = 1;
const DEFAULT_SIM_SPEED: f32 = 4.0;
/// Minimum time between rendered frames while the simulation runs. Stepping is
/// decoupled from presenting, so fast runs are not throttled to the display rate
/// and the GPU renders at most 40 fps instead of once per step. Timers wake up some
/// milliseconds late, which leaves a little over 30 fps.
const MIN_RENDER_INTERVAL: Duration = Duration::from_millis(25);
/// Step batches drained per wake when catching up between render slots.
const MAX_STEP_BATCHES_PER_WAKE: usize = 16;
/// Steps per GPU submission while jumping along the timeline; small enough to keep
/// frames coming on slow GPUs.
const SEEK_STEPS_PER_BATCH: u32 = 16;
/// Length of the timeline while the end of the run is unknown; doubled as the run
/// gets close to it.
const INITIAL_TIMELINE_STEPS: u32 = 2000;
/// Steps between the states kept for going back along the timeline, at first; doubled
/// whenever they fill [`KEYFRAME_MEMORY`].
const INITIAL_KEYFRAME_INTERVAL: u32 = 16;
/// GPU memory for the kept states in bytes.
const KEYFRAME_MEMORY: u64 = 512 << 20;
/// States kept even if they take more than [`KEYFRAME_MEMORY`].
const MIN_KEYFRAMES: usize = 4;
/// Width of the timeline slider in points.
const TIMELINE_WIDTH: f32 = 180.0;
/// Handle movements up to this many points neither start a jump nor lead back, so
/// that a click on the handle or a shaky hand does not rewind the run.
const TIMELINE_DEAD_ZONE: f32 = 8.0;
const DEFAULT_SETTINGS: &str = "settings.json";
/// Fallback directory the testcase dropdown scans when the configured DEM has no
/// usable parent directory.
const DEFAULT_TESTCASE_DIR: &str = "data/avaframe";
/// Release textures follow the frontend naming convention: `avaFoo` ->
/// `avaFooreleaseTexture.png`.
const RELEASE_TEXTURE_SUFFIX: &str = "releaseTexture";
/// Forest cover textures follow the same convention: `avaFoo` ->
/// `avaFooforestCover.png` (cover in percent in the alpha channel).
const FOREST_COVER_SUFFIX: &str = "forestCover";
const WINDOW_ICON: &[u8] = include_bytes!("../../../frontend/icons/android-chrome-512x512.png");
/// Longest side of a draped orthophoto in pixels (256 MB of RGBA at 8192²).
const ORTHO_MAX_DIM: u32 = 8192;
/// Orthophotos kept in memory, so toggling and switching testcases back does
/// not resample the tiles again.
const ORTHO_MEMORY_CACHE: usize = 2;
/// How often a running orthophoto download is checked for completion.
const ORTHO_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Mouse and keyboard controls listed by the panel's info icon.
const SHORTCUTS: [(&str, &str); 21] = [
    ("Left drag", "orbit"),
    ("Right drag", "pan"),
    ("Scroll", "zoom"),
    ("Space", "pause / resume"),
    ("R", "restart the simulation"),
    ("+ / -", "double / halve the speed"),
    ("V", "reset the view"),
    ("0", "hide the overlay"),
    ("1", "peak flow thickness"),
    ("2", "peak flow velocity"),
    ("3", "grid mass"),
    ("4", "release areas"),
    ("5", "slope angle"),
    ("6", "slope aspect"),
    ("7", "roughness"),
    ("8", "grid momentum"),
    ("9", "forest damage / initial forest cover"),
    ("P", "toggle particles"),
    ("J", "toggle particle elevation jitter"),
    ("O", "toggle the orthophoto basemap"),
    ("Esc", "quit"),
];

/// Grid buffers cloned from the simulation, both at startup and after a restart.
const GRID_BUFFERS: [BufferName; 10] = [
    BufferName::GridPeakVelocity,
    BufferName::GridPeakFlowThickness,
    BufferName::GridMass,
    BufferName::GridMomentum,
    BufferName::ReleaseAreas,
    BufferName::SlopeAngle,
    BufferName::SlopeAspect,
    BufferName::Roughness,
    BufferName::ForestCover,
    BufferName::ForestStanding,
];

fn window_icon() -> anyhow::Result<Icon> {
    let image = image::load_from_memory(WINDOW_ICON)?.into_rgba8();
    let (width, height) = image.dimensions();
    Ok(Icon::from_rgba(image.into_raw(), width, height)?)
}

/// Engine defaults for the fields the settings panel edits (`SimSettings::new`).
/// They fill unset fields on load and are the double-click reset targets of the
/// sliders.
const DEFAULT_DENSITY: f32 = 200.0;
const DEFAULT_RELEASE_THICKNESS: f32 = 1.0;
const DEFAULT_FRICTION_COEFFICIENT: f32 = 0.2;
const DEFAULT_DRAG_COEFFICIENT: f32 = 2000.0;
const DEFAULT_CFL: f32 = 0.8;
const DEFAULT_MIN_SLOPE_ANGLE: f32 = 28.0;
const DEFAULT_MAX_SLOPE_ANGLE: f32 = 60.0;
const DEFAULT_RELEASE_MIN_ELEVATION: f32 = 1500.0;
const DEFAULT_RELEASE_MAX_ELEVATION: f32 = 8848.0;
const DEFAULT_ROUGHNESS_THRESHOLD: f32 = 0.01;
const DEFAULT_INTERNAL_FRICTION_ANGLE: f32 = 40.0;
const DEFAULT_RELEASED_PARTICLES_PER_CELL: u32 = 8;
const DEFAULT_MAX_STEPS: u32 = 6000;
/// 0 disables the reference-surface split (gully confinement) of the grid models
const DEFAULT_REFERENCE_SURFACE_LENGTH: f32 = 0.0;
/// Rendered particle radius over the radius of a sphere holding the particle
/// volume (visual only).
const DEFAULT_PARTICLE_SIZE_SCALE: f32 = 1.4;

/// Fills in every field the settings panel edits with the engine defaults from
/// `SimSettings::new`. `from_settings` already falls back to those values for unset
/// fields, so this never changes simulation behaviour — it just keeps the panel
/// showing concrete values and makes the draft-vs-applied comparison exact.
fn apply_panel_defaults(settings: &mut Settings) {
    settings.density.get_or_insert(DEFAULT_DENSITY);
    settings
        .friction_coefficient
        .get_or_insert(DEFAULT_FRICTION_COEFFICIENT);
    settings
        .drag_coefficient
        .get_or_insert(DEFAULT_DRAG_COEFFICIENT);
    settings.cfl.get_or_insert(DEFAULT_CFL);
    settings
        .min_slope_angle
        .get_or_insert(DEFAULT_MIN_SLOPE_ANGLE);
    settings
        .max_slope_angle
        .get_or_insert(DEFAULT_MAX_SLOPE_ANGLE);
    settings
        .release_min_elevation
        .get_or_insert(DEFAULT_RELEASE_MIN_ELEVATION);
    settings
        .release_max_elevation
        .get_or_insert(DEFAULT_RELEASE_MAX_ELEVATION);
    settings
        .roughness_threshold
        .get_or_insert(DEFAULT_ROUGHNESS_THRESHOLD);
    settings
        .internal_friction_angle
        .get_or_insert(DEFAULT_INTERNAL_FRICTION_ANGLE);
    settings
        .released_particles_per_cell
        .get_or_insert(DEFAULT_RELEASED_PARTICLES_PER_CELL);
    settings.max_steps.get_or_insert(DEFAULT_MAX_STEPS);
    settings
        .reference_surface_length
        .get_or_insert(DEFAULT_REFERENCE_SURFACE_LENGTH);
    settings.sim_model.get_or_insert(SimModel::Curvilinear);
    settings
        .friction_model
        .get_or_insert(FrictionModel::Voellmy);
    settings.enable_curvature.get_or_insert(true);
    settings.detachment.get_or_insert_default();
    settings
        .flight_terminal_velocity
        .get_or_insert(DEFAULT_FLIGHT_TERMINAL_VELOCITY);
    settings.enable_particle_interaction.get_or_insert(true);
    settings.particle_placement.get_or_insert_default();
    settings
        .enable_earth_pressure_coefficient
        .get_or_insert(false);
}

/// Directory the testcase dropdown scans: the folder holding the configured DEM
/// (the `data/avaframe` examples in the default settings), so the example also
/// works from other working directories.
fn testcase_dir(settings: &Settings) -> String {
    settings
        .dem_path
        .as_deref()
        .and_then(|path| Path::new(path).parent())
        .map(|dir| dir.to_string_lossy().into_owned())
        .filter(|dir| Path::new(dir).is_dir())
        .unwrap_or_else(|| DEFAULT_TESTCASE_DIR.to_string())
}

/// All testcase names found in `dir`, following the avaframe convention: `avaFoo.png`
/// is a DEM, `avaFooreleaseTexture.png` is its release areas.
fn discover_testcases(dir: &str) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        tracing::warn!("Test case directory '{dir}' not found; the test case list stays empty");
        return Vec::new();
    };
    let mut cases = entries
        .flatten()
        .filter(|entry| entry.path().is_file())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter_map(|name| {
            let stem = name.strip_suffix(".png")?;
            (!stem.ends_with(RELEASE_TEXTURE_SUFFIX) && !stem.ends_with(FOREST_COVER_SUFFIX))
                .then(|| stem.to_string())
        })
        .collect::<Vec<_>>();
    cases.sort();
    cases.dedup();
    cases
}

/// DEM and release-area paths for a testcase. The release path is `None` when no
/// texture exists; the simulation then derives release areas from elevation and
/// slope thresholds (e.g. avaFlowPy, avaSimilaritySol).
fn testcase_paths(dir: &str, case: &str) -> (String, Option<String>) {
    let dem_path = Path::new(dir).join(format!("{case}.png"));
    let release_path = Path::new(dir).join(format!("{case}{RELEASE_TEXTURE_SUFFIX}.png"));
    (
        dem_path.to_string_lossy().into_owned(),
        release_path
            .is_file()
            .then(|| release_path.to_string_lossy().into_owned()),
    )
}

/// Forest cover texture of a testcase, `None` when it has none.
fn testcase_forest_path(dir: &str, case: &str) -> Option<String> {
    let path = Path::new(dir).join(format!("{case}{FOREST_COVER_SUFFIX}.png"));
    path.is_file().then(|| path.to_string_lossy().into_owned())
}

/// Testcase name shown in the dropdown for the configured DEM.
fn testcase_name(settings: &Settings) -> String {
    settings
        .dem_path
        .as_deref()
        .and_then(|path| Path::new(path).file_stem())
        .and_then(|stem| stem.to_str())
        .unwrap_or("custom")
        .to_string()
}

#[derive(Clone, Copy, PartialEq)]
enum Overlay {
    None,
    PeakFlowVelocity,
    PeakFlowThickness,
    GridMass,
    GridMomentum,
    ReleaseAreas,
    SlopeAngle,
    SlopeAspect,
    Roughness,
    ForestStanding,
    ForestCover,
}

impl Overlay {
    const ALL: [Overlay; 11] = [
        Overlay::None,
        Overlay::PeakFlowVelocity,
        Overlay::PeakFlowThickness,
        Overlay::GridMass,
        Overlay::GridMomentum,
        Overlay::ReleaseAreas,
        Overlay::SlopeAngle,
        Overlay::SlopeAspect,
        Overlay::Roughness,
        Overlay::ForestStanding,
        Overlay::ForestCover,
    ];

    fn buffer_name(self) -> Option<BufferName> {
        match self {
            Overlay::None => None,
            Overlay::PeakFlowVelocity => Some(BufferName::GridPeakVelocity),
            Overlay::PeakFlowThickness => Some(BufferName::GridPeakFlowThickness),
            Overlay::GridMass => Some(BufferName::GridMass),
            Overlay::GridMomentum => Some(BufferName::GridMomentum),
            Overlay::ReleaseAreas => Some(BufferName::ReleaseAreas),
            Overlay::SlopeAngle => Some(BufferName::SlopeAngle),
            Overlay::SlopeAspect => Some(BufferName::SlopeAspect),
            Overlay::Roughness => Some(BufferName::Roughness),
            Overlay::ForestStanding => Some(BufferName::ForestStanding),
            Overlay::ForestCover => Some(BufferName::ForestCover),
        }
    }

    /// Colour ramp bounds in the units of each field, plus the legend label.
    fn range(self) -> OverlayRange {
        let range = match self {
            Overlay::None => OverlayRange::default(),
            Overlay::PeakFlowVelocity => OverlayRange::new(0.0, 40.0)
                .with_threshold(0.1)
                .with_unit("m/s"),
            Overlay::PeakFlowThickness => OverlayRange::new(0.0, 10.0)
                .with_threshold(0.01)
                .with_unit("m"),
            Overlay::GridMass => OverlayRange::new(0.0, 5_000.0)
                .with_threshold(1.0)
                .with_unit("kg"),
            // Per-cell momentum magnitude, mass x velocity. Typical fast flow on a
            // ~5 m grid reaches ~1e5 kg·m/s per cell; the shader computes the
            // magnitude of the quantized (u, v) pair.
            Overlay::GridMomentum => OverlayRange::new(0.0, 200_000.0)
                .with_threshold(100.0)
                .with_unit("kg·m/s"),
            // Release thickness in metres; release textures typically hold 1.0 m.
            Overlay::ReleaseAreas => OverlayRange::new(0.0, 2.0)
                .with_threshold(0.01)
                .with_unit("m"),
            // Degrees; steeper than the default 60° release window saturates hot.
            Overlay::SlopeAngle => OverlayRange::new(0.0, 60.0).with_unit("deg"),
            // Degrees clockwise from north; flat cells hold -1 and stay bare.
            Overlay::SlopeAspect => OverlayRange::new(0.0, 360.0)
                .with_threshold(-0.5)
                .with_unit("deg"),
            // Dimensionless, 0 (smooth) to 1 (rough); border cells are forced to 1.
            Overlay::Roughness => OverlayRange::new(0.0, 1.0),
            // Canopy cover fraction; the standing cover drops where the flow
            // breaks the stems
            // Destroyed fraction of the forest cells, 0 (intact, green) to 1
            // (destroyed, brown); cells without forest stay bare
            Overlay::ForestStanding => OverlayRange::new(0.0, 1.0)
                .with_threshold(-0.5)
                .with_ramp(OverlayRamp::ForestDamage),
            Overlay::ForestCover => OverlayRange::new(0.0, 1.0)
                .with_threshold(0.01)
                .with_ramp(OverlayRamp::Forest),
        };
        range.with_label(self.label())
    }

    fn label(self) -> &'static str {
        match self {
            Overlay::None => "none",
            Overlay::PeakFlowVelocity => "peak flow velocity",
            Overlay::PeakFlowThickness => "peak flow thickness",
            Overlay::GridMass => "grid mass",
            Overlay::GridMomentum => "grid momentum",
            Overlay::ReleaseAreas => "release areas",
            Overlay::SlopeAngle => "slope angle",
            Overlay::SlopeAspect => "slope aspect",
            Overlay::Roughness => "roughness",
            Overlay::ForestStanding => "forest damage",
            Overlay::ForestCover => "forest cover",
        }
    }
}

/// Attaches `overlay`'s grid buffer to the renderer. The momentum overlay needs
/// the interleaved-i32 shader mode (`momentum_unit` kg m/s per step); every
/// other grid is a plain scalar field.
fn attach_overlay(
    renderer: &mut Renderer,
    device: &wgpu::Device,
    overlay: Overlay,
    buffer: Option<&wgpu::Buffer>,
    forest_cover: &wgpu::Buffer,
    momentum_unit: f32,
) {
    match overlay {
        Overlay::GridMomentum => {
            renderer.set_grid_momentum_overlay(device, buffer, overlay.range(), momentum_unit)
        }
        // the standing cover is shown against the initial cover
        Overlay::ForestStanding => renderer.set_grid_forest_damage_overlay(
            device,
            buffer,
            Some(forest_cover),
            overlay.range(),
        ),
        _ => renderer.set_grid_overlay(device, buffer, overlay.range()),
    }
}

/// Clones the particle buffers the renderer binds. MPM keeps no vertical velocity
/// buffer, so it gets a zero-filled stand-in and colouring falls back to horizontal
/// speed; every other particle buffer exists for both models.
fn clone_particle_buffers(
    orchestrator: &ComputeOrchestrator,
) -> anyhow::Result<([wgpu::Buffer; 4], Option<wgpu::Buffer>)> {
    let clone_buffer = |name: BufferName| -> anyhow::Result<wgpu::Buffer> {
        orchestrator
            .resources
            .get_buffer(&name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("simulation buffer '{name}' is missing"))
    };

    Ok((
        [
            clone_buffer(BufferName::ParticlesPosition)?,
            clone_buffer(BufferName::ParticlesVelocity)?,
            clone_buffer(BufferName::ParticlesState)?,
            clone_buffer(BufferName::ParticlesElevation)?,
        ],
        clone_buffer(BufferName::ParticlesVelocityZ).ok(),
    ))
}

/// A jump along the timeline that is still being computed.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Seek {
    target: u32,
    /// The run was rewound to get there: nothing is drawn until it arrives.
    hidden: bool,
}

/// The timeline handle while it is dragged.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Scrub {
    /// Timestep of the run when the handle was grabbed.
    start: u32,
    /// Length of the timeline, fixed during the drag: it would grow under the
    /// pointer while the run follows.
    end: u32,
    position: u32,
    /// The handle left the dead zone around `start`.
    moved: bool,
    /// The handle is being pulled back, so the run follows every step back. Set once
    /// it is more than the dead zone behind the run, cleared when it gets ahead.
    backward: bool,
}

impl Scrub {
    /// [`TIMELINE_DEAD_ZONE`] in timesteps.
    fn dead_zone(&self) -> u32 {
        (self.end as f32 * TIMELINE_DEAD_ZONE / TIMELINE_WIDTH).ceil() as u32
    }
}

/// The buffers show the run between two of its steps, see
/// [`SimulationView::show_between_steps`].
struct Between {
    /// State of the last step, from which the run continues.
    step: Checkpoint,
    /// Shown share of the next step, 0 to 1.
    phase: f32,
    info: SimInfo,
}

/// The simulation and cloned handles to its GPU state. wgpu resources are reference
/// counted, so the renderer observes the buffers `run_n_steps` keeps writing to.
struct SimulationView {
    simulation: Simulation,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: wgpu::Adapter,
    instance: wgpu::Instance,
    terrain: TerrainData,
    grids: Vec<(BufferName, wgpu::Buffer)>,
    particles: [wgpu::Buffer; 4],
    /// Absent for models without a vertical velocity.
    velocity_z: Option<wgpu::Buffer>,
    particle_count: u32,
    /// Radius of a sphere holding the mean particle volume, in metres; the
    /// rendered particle size at a size scale of 1.
    particle_volume_radius: f32,
    /// Info of the last step of the run; [`Self::shown_info`] is that of the buffers.
    info: SimInfo,
    between: Option<Between>,
    exaggeration: f32,
    failed: bool,
    /// Stepping is suspended by the panel's pause button; restarts clear it.
    paused: bool,
    seek: Option<Seek>,
    /// State when the timeline handle was last grabbed.
    checkpoint: Option<Checkpoint>,
    /// States every `keyframe_interval` steps from step 0 on, in order. The solver
    /// cannot step backwards, so going back continues from the closest one before.
    keyframes: Vec<Checkpoint>,
    /// `u32::MAX` once saving has failed.
    keyframe_interval: u32,
    keyframe_memory: u64,
    /// Furthest timestep computed with the current settings.
    furthest_step: u32,
    /// Last timestep of a run with the current settings, once one has finished.
    final_step: Option<u32>,
    final_info_reported: bool,
    step_timings: Vec<(u32, Duration)>,
    sim_speed: f32,
    next_step_at: Instant,
}

impl SimulationView {
    /// Factor from a raw `GridMass` value to metres of flow, and whether the
    /// mass is stored as f32 bits (float-atomic grid) instead of a quantized
    /// u32 (see `SimInfo::mass_factor`; the range adapts during the run).
    fn grid_mass_encoding(&self) -> (f32, bool) {
        let settings = &self.simulation.settings;
        let is_f32 = self.simulation.orchestrator().has_float32_atomic();
        let mass_factor = if is_f32 {
            1.0
        } else {
            self.shown_info().mass_factor(settings)
        };
        let thickness =
            1.0 / (mass_factor * settings.density * settings.cell_size * settings.cell_size);
        (thickness, is_f32)
    }

    /// kg m/s per step of the quantized `GridMomentum` of the integer-atomic
    /// grid, for the momentum overlay.
    fn momentum_unit(&self) -> f32 {
        1.0 / self.shown_info().momentum_factor(&self.simulation.settings)
    }

    /// The adaptive integer-atomic grid ranges of the shown state.
    fn quantization_scales(&self) -> (f32, f32) {
        let info = self.shown_info();
        (info.mass_scale, info.momentum_scale)
    }

    /// Info of the state the buffers hold, which can lie between two steps.
    fn shown_info(&self) -> &SimInfo {
        self.between
            .as_ref()
            .map_or(&self.info, |between| &between.info)
    }

    fn grid(&self, name: &BufferName) -> &wgpu::Buffer {
        &self
            .grids
            .iter()
            .find(|(n, _)| n == name)
            .expect("grid buffer was cloned at startup")
            .1
    }

    /// Advances one time-gated step batch. Returns `true` when simulation state
    /// changed and the frame needs redrawing.
    fn advance_frame(&mut self) -> bool {
        if self.paused {
            return false;
        }
        if !self.unfinished() {
            self.report_final_info();
            return false;
        }
        let now = Instant::now();
        if now < self.next_step_at {
            return false;
        }

        let scheduled_step_at = self.next_step_at;
        self.step(STEPS_PER_FRAME);
        if self.unfinished() {
            self.next_step_at = scheduled_step_at + self.step_interval();
        }
        true
    }

    /// Time the next step takes on the screen.
    fn step_interval(&self) -> Duration {
        Duration::from_secs_f32((self.info.dt / self.sim_speed).max(0.001))
    }

    /// Continues playback from the shown state, now.
    fn schedule_next_step(&mut self) {
        let phase = self.between.as_ref().map_or(0.0, |between| between.phase);
        self.next_step_at = Instant::now() + self.step_interval().mul_f32(1.0 - phase);
    }

    /// Whether playback is so slow that the steps alone would stutter.
    fn needs_frames_between_steps(&self) -> bool {
        !self.paused
            && self.seek.is_none()
            && self.unfinished()
            && self.step_interval() > MIN_RENDER_INTERVAL
    }

    /// Brings the buffers to the current time between the last and the next step.
    /// Returns `true` when they changed.
    fn advance_between_steps(&mut self) -> bool {
        let remaining = self.next_step_at.saturating_duration_since(Instant::now());
        if !self.needs_frames_between_steps() || remaining.is_zero() {
            return false;
        }
        let phase = 1.0 - remaining.div_duration_f32(self.step_interval());
        let shown = self.between.as_ref().map_or(0.0, |between| between.phase);
        if phase <= shown {
            return false;
        }
        if let Err(error) = self.show_between_steps(phase) {
            self.failed = true;
            tracing::error!("Could not show the time between two steps: {error}");
        }
        true
    }

    /// Computes the share `phase` of the next step, for display only: the run itself
    /// continues from its last step. Taking shorter steps in the run instead would
    /// make its result, the stop criteria and the timeline, which count steps, depend
    /// on the playback speed.
    fn show_between_steps(&mut self, phase: f32) -> anyhow::Result<()> {
        let step = match self.between.take() {
            Some(between) => {
                self.simulation.restore_checkpoint(&between.step)?;
                between.step
            }
            None => self.simulation.save_checkpoint()?,
        };
        self.simulation.shorten_next_step(self.info.dt * phase)?;
        let info = pollster::block_on(self.simulation.run_n_steps(1))?;
        self.between = Some(Between { step, phase, info });
        Ok(())
    }

    /// Runs one batch of steps right away.
    fn step(&mut self, steps: u32) {
        if let Some(between) = self.between.take()
            && let Err(error) = self.simulation.restore_checkpoint(&between.step)
        {
            self.failed = true;
            tracing::error!("Could not return to the last step: {error}");
            return;
        }
        let previous_timestep = self.info.timestep;
        let started = Instant::now();
        match pollster::block_on(self.simulation.run_n_steps(steps)) {
            Ok(info) => {
                self.info = info;
                self.furthest_step = self.furthest_step.max(info.timestep);
                self.record_step_timing(previous_timestep, started.elapsed());
                self.report_final_info();
                self.save_keyframe();
            }
            Err(error) => {
                self.failed = true;
                tracing::error!("Simulation step failed: {error}");
            }
        }
    }

    /// Keeps the current state on the GPU for [`Self::seek`].
    fn save_checkpoint(&mut self) {
        let timestep = self.info.timestep;
        if self.checkpoint.as_ref().map(Checkpoint::timestep) == Some(timestep) {
            return;
        }
        let checkpoint = match &self.between {
            Some(between) => Ok(between.step.clone()),
            None => self.simulation.save_checkpoint(),
        };
        match checkpoint {
            Ok(checkpoint) => self.checkpoint = Some(checkpoint),
            // only slower: jumps back start from a keyframe
            Err(error) => tracing::warn!("Could not save step {timestep}: {error}"),
        }
    }

    /// Adds the current state to the keyframes if it is due. Once they fill their
    /// memory, every second one is dropped, so that they always cover the whole run.
    fn save_keyframe(&mut self) {
        let timestep = self.info.timestep;
        let due = |view: &Self| {
            view.keyframe_interval != u32::MAX
                && view.keyframes.last().is_none_or(|last| {
                    timestep >= last.timestep().saturating_add(view.keyframe_interval)
                })
        };
        if !due(self) {
            return;
        }
        let capacity = self.keyframes.last().map_or(MIN_KEYFRAMES, |last| {
            ((self.keyframe_memory / last.size().max(1)) as usize).max(MIN_KEYFRAMES)
        });
        if self.keyframes.len() >= capacity {
            let mut index = 0;
            self.keyframes.retain(|_| {
                index += 1;
                index % 2 == 1
            });
            self.keyframe_interval *= 2;
            if !due(self) {
                return;
            }
        }
        match self.simulation.save_checkpoint() {
            Ok(keyframe) => self.keyframes.push(keyframe),
            Err(error) => {
                self.keyframe_interval = u32::MAX;
                tracing::warn!("Going back will be slow, could not save step {timestep}: {error}");
            }
        }
    }

    /// Fast-forwards to `target` in view, or stops where the run is if it is already
    /// there.
    fn seek_forward(&mut self, target: u32) {
        self.seek = (target > self.info.timestep && self.unfinished()).then_some(Seek {
            target,
            hidden: false,
        });
    }

    /// Starts a jump to `target`. The solver cannot step backwards, so an earlier
    /// target is recomputed from the closest state saved before it. Returns `true`
    /// when that replaced the GPU buffers.
    fn seek(&mut self, target: u32) -> anyhow::Result<bool> {
        let back = target < self.info.timestep;
        let mut replaced = false;
        if back {
            let saved = self
                .keyframes
                .iter()
                .chain(&self.checkpoint)
                .filter(|saved| saved.timestep() <= target)
                .max_by_key(|saved| saved.timestep());
            if let Some(saved) = saved {
                self.simulation.restore_checkpoint(saved)?;
                self.info = pollster::block_on(self.simulation.run_n_steps(0))?;
                self.reset_progress();
            } else {
                let paused = self.paused;
                self.rewind()?;
                self.paused = paused;
                replaced = true;
            }
            tracing::debug!(
                "Going back to step {target}, computing from step {}",
                self.info.timestep
            );
        }
        self.seek = (target > self.info.timestep && self.unfinished()).then_some(Seek {
            target,
            hidden: back,
        });
        self.schedule_next_step();
        Ok(replaced)
    }

    /// Computes towards the target of the running jump as fast as possible, for about
    /// one render interval so that the window stays responsive.
    fn advance_seek(&mut self) {
        let started = Instant::now();
        while let Some(seek) = self.seek {
            self.step(SEEK_STEPS_PER_BATCH.min(seek.target - self.info.timestep));
            if self.info.timestep >= seek.target || !self.unfinished() {
                self.seek = None;
            }
            if started.elapsed() >= MIN_RENDER_INTERVAL {
                break;
            }
        }
        // Normal playback continues from here instead of catching up.
        self.schedule_next_step();
    }

    /// Last timestep on the timeline: the end of the run once it is known, an
    /// estimate that grows with the run before that.
    fn timeline_end(&self) -> u32 {
        self.final_step.unwrap_or_else(|| {
            let mut end = INITIAL_TIMELINE_STEPS;
            while end < self.furthest_step + self.furthest_step / 10 {
                end *= 2;
            }
            end.min(self.simulation.settings.max_steps)
        })
    }

    /// Whether steps remain to be computed, paused or not.
    fn unfinished(&self) -> bool {
        // a state between two steps can already meet a stop criterion of the next one
        !self.failed
            && (self.between.is_some() || self.simulation.get_state() < SimulationState::Finished)
    }

    fn toggle_pause(&mut self) {
        if self.seek.is_some_and(|seek| !seek.hidden) {
            // Stops fast-forwarding right here.
            self.seek = None;
            self.paused = true;
        } else {
            self.paused = !self.paused;
        }
        // Continue from now instead of catching up on the time spent paused.
        self.schedule_next_step();
        tracing::info!(
            "Simulation {} at step {}",
            if self.paused { "paused" } else { "resumed" },
            self.info.timestep
        );
    }

    fn adjust_speed(&mut self, factor: f32) {
        self.sim_speed = (self.sim_speed * factor).clamp(0.25, 256.0);
        self.schedule_next_step();
        tracing::info!("Simulation speed: {:.2}x", self.sim_speed);
    }

    /// Re-clones the GPU buffers after the simulation was reset or rebuilt. Model
    /// switches change which buffers exist, so this must run after every rebuild.
    fn refresh_buffers(&mut self) -> anyhow::Result<()> {
        let orchestrator = self.simulation.orchestrator();
        let clone_grid = |name: BufferName| -> anyhow::Result<(BufferName, wgpu::Buffer)> {
            orchestrator
                .resources
                .get_buffer(&name)
                .cloned()
                .map(|buffer| (name.clone(), buffer))
                .ok_or_else(|| anyhow::anyhow!("simulation buffer '{name}' is missing"))
        };
        self.grids = GRID_BUFFERS
            .into_iter()
            .map(clone_grid)
            .collect::<anyhow::Result<Vec<_>>>()?;
        (self.particles, self.velocity_z) = clone_particle_buffers(orchestrator)?;
        self.particle_count = self.info.number_particles;
        self.particle_volume_radius =
            volume_sphere_radius(&mut self.simulation, self.particle_count);
        self.paused = false;
        self.reset_progress();
        Ok(())
    }

    /// Forgets how the steps before a restart or a jump back went.
    fn reset_progress(&mut self) {
        self.failed = false;
        self.seek = None;
        self.between = None;
        self.final_info_reported = false;
        self.step_timings.clear();
        self.schedule_next_step();
    }

    fn restart(&mut self) -> anyhow::Result<()> {
        self.rewind()?;
        tracing::info!("Simulation restarted");
        Ok(())
    }

    /// Back to step 0 with the particles seeded at the start, which skips the terrain
    /// analysis and the seeding.
    fn rewind(&mut self) -> anyhow::Result<()> {
        pollster::block_on(self.simulation.restore_initial_state())?;
        self.info = pollster::block_on(self.simulation.run_n_steps(0))?;
        self.refresh_buffers()
    }

    /// Reloads the simulation in place from `settings` (`Simulation::create`):
    /// DEM, release areas and baked settings are replaced and the terrain and
    /// GPU buffers re-cloned, while the wgpu device/instance — and with them the
    /// window surface — are kept. Creating a second simulation here would panic
    /// once the old instance the surface belongs to is dropped. Returns `true`
    /// when the DEM dimensions changed.
    fn apply_settings(&mut self, settings: &Settings) -> anyhow::Result<bool> {
        let previous_dem = (
            self.simulation.dem.width,
            self.simulation.dem.height,
            self.simulation.dem.cell_size,
        );
        self.checkpoint = None;
        self.keyframes.clear();
        self.keyframe_interval = INITIAL_KEYFRAME_INTERVAL;
        pollster::block_on(self.simulation.create(settings.clone()))?;
        self.terrain = TerrainData::new(
            self.simulation.dem.width as u32,
            self.simulation.dem.height as u32,
            self.simulation.dem.cell_size,
            self.simulation.dem.data1d.clone(),
        )?
        .with_vertical_exaggeration(self.exaggeration);
        self.furthest_step = 0;
        self.final_step = None;
        pollster::block_on(self.simulation.store_initial_state())?;
        self.info = pollster::block_on(self.simulation.run_n_steps(0))?;
        self.refresh_buffers()?;
        self.save_keyframe();

        let terrain_switched = previous_dem
            != (
                self.simulation.dem.width,
                self.simulation.dem.height,
                self.simulation.dem.cell_size,
            );
        if terrain_switched {
            tracing::debug!(
                "Terrain mesh of {} x {} cells of {} m",
                self.simulation.dem.width,
                self.simulation.dem.height,
                self.simulation.dem.cell_size
            );
        }
        Ok(terrain_switched)
    }

    fn run_to_completion(&mut self) -> anyhow::Result<()> {
        while self.simulation.get_state() < SimulationState::Finished {
            let previous_timestep = self.info.timestep;
            let started = Instant::now();
            self.info = pollster::block_on(self.simulation.run_n_steps(256))?;
            self.record_step_timing(previous_timestep, started.elapsed());
        }
        self.report_final_info();
        Ok(())
    }

    fn record_step_timing(&mut self, previous_timestep: u32, duration: Duration) {
        let steps = self.info.timestep.saturating_sub(previous_timestep);
        if steps == 0 {
            return;
        }
        tracing::trace!(
            "Simulation step {} (+{steps}) took {:.3} ms",
            self.info.timestep,
            duration.as_secs_f64() * 1000.0
        );
        self.step_timings.push((steps, duration));
    }

    fn report_final_info(&mut self) {
        if !self.final_info_reported && self.simulation.get_state() >= SimulationState::Finished {
            tracing::info!(
                "Simulation finished after {} steps ({:.1} s of flow)",
                self.info.timestep,
                self.info.elapsed_time
            );
            tracing::debug!("Simulation info: {:?}", self.info);
            self.report_timing_summary();
            self.final_step = Some(self.info.timestep);
            self.final_info_reported = true;
        }
    }

    fn report_timing_summary(&self) {
        if self.step_timings.is_empty() {
            tracing::info!("Timing: no steps completed");
            return;
        }

        let total_steps: u32 = self.step_timings.iter().map(|(steps, _)| steps).sum();
        let total_duration: Duration = self
            .step_timings
            .iter()
            .map(|(_, duration)| *duration)
            .sum();
        let min_duration = self
            .step_timings
            .iter()
            .map(|(_, duration)| *duration)
            .min()
            .unwrap();
        let max_duration = self
            .step_timings
            .iter()
            .map(|(_, duration)| *duration)
            .max()
            .unwrap();
        let total_seconds = total_duration.as_secs_f64();
        let average_ms_per_step = total_seconds * 1000.0 / f64::from(total_steps);
        let steps_per_second = f64::from(total_steps) / total_seconds.max(f64::EPSILON);

        tracing::info!(
            "Timing: {} steps in {} batches, {:.3} s in total, {:.3} ms per step, batches of \
             {:.3}-{:.3} ms, {:.2} steps/s",
            total_steps,
            self.step_timings.len(),
            total_seconds,
            average_ms_per_step,
            min_duration.as_secs_f64() * 1000.0,
            max_duration.as_secs_f64() * 1000.0,
            steps_per_second,
        );
    }
}

/// Radius of the sphere whose volume equals the mean particle volume (particle
/// mass over snow density), the default rendered particle size. Reads the
/// particle masses back once per (re)initialisation; falls back to 0.9 cells
/// when they cannot be read.
fn volume_sphere_radius(simulation: &mut Simulation, particle_count: u32) -> f32 {
    let fallback = simulation.settings.cell_size * 0.9;
    if particle_count == 0 {
        return fallback;
    }
    match pollster::block_on(simulation.get_total_volume()) {
        Ok(volume) if volume.is_finite() && volume > 0.0 => {
            let mean_volume = volume / particle_count as f32;
            let radius = (3.0 * mean_volume / (4.0 * std::f32::consts::PI)).cbrt();
            tracing::debug!("Particle volume {mean_volume:.3} m3, sphere radius {radius:.3} m");
            radius
        }
        Ok(volume) => {
            tracing::warn!("Total particle volume is {volume}; using a fixed particle size");
            fallback
        }
        Err(error) => {
            tracing::warn!(
                "Could not read the particle masses ({error}); using a fixed particle size"
            );
            fallback
        }
    }
}

fn start_simulation(settings: Settings, exaggeration: f32) -> anyhow::Result<SimulationView> {
    let mut sim: Simulation = pollster::block_on(Simulation::new_with_settings(settings))?;
    tracing::debug!(
        "Terrain mesh of {} x {} cells of {} m",
        sim.dem.width,
        sim.dem.height,
        sim.dem.cell_size
    );

    let terrain = TerrainData::new(
        sim.dem.width as u32,
        sim.dem.height as u32,
        sim.dem.cell_size,
        sim.dem.data1d.clone(),
    )?
    .with_vertical_exaggeration(exaggeration);

    // Kept for rewinding.
    pollster::block_on(sim.store_initial_state())?;
    // Lazily prepares the incremental pipelines without advancing time.
    let info = pollster::block_on(sim.run_n_steps(0))?;
    let particle_volume_radius = volume_sphere_radius(&mut sim, info.number_particles);
    let orchestrator = sim.orchestrator();
    let clone_buffer = |name: BufferName| -> anyhow::Result<wgpu::Buffer> {
        orchestrator
            .resources
            .get_buffer(&name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("simulation buffer '{name}' is missing"))
    };

    let grids = GRID_BUFFERS
        .into_iter()
        .map(|name| Ok((name.clone(), clone_buffer(name)?)))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let (particles, velocity_z) = clone_particle_buffers(orchestrator)?;

    let device = orchestrator.device.clone();
    let queue = orchestrator.queue.clone();
    let adapter = orchestrator.adapter.clone();
    let instance = orchestrator.instance.clone();

    let mut view = SimulationView {
        simulation: sim,
        device,
        queue,
        adapter,
        instance,
        terrain,
        grids,
        particles,
        velocity_z,
        particle_count: info.number_particles,
        particle_volume_radius,
        info,
        between: None,
        exaggeration,
        failed: false,
        paused: false,
        seek: None,
        checkpoint: None,
        keyframes: Vec::new(),
        keyframe_interval: INITIAL_KEYFRAME_INTERVAL,
        keyframe_memory: KEYFRAME_MEMORY,
        furthest_step: 0,
        final_step: None,
        final_info_reported: false,
        step_timings: Vec::new(),
        sim_speed: DEFAULT_SIM_SPEED,
        next_step_at: Instant::now(),
    };
    view.save_keyframe();
    view.schedule_next_step();
    Ok(view)
}

fn write_snapshot(sim: &SimulationView, overlay: Overlay, path: &str) -> anyhow::Result<()> {
    const WIDTH: u32 = 1024;
    const HEIGHT: u32 = 640;

    let mut renderer = Renderer::new(
        &sim.device,
        &sim.queue,
        wgpu::TextureFormat::Rgba8Unorm,
        WIDTH,
        HEIGHT,
        &sim.terrain,
    );
    attach_overlay(
        &mut renderer,
        &sim.device,
        overlay,
        overlay.buffer_name().map(|name| sim.grid(&name)),
        sim.grid(&BufferName::ForestCover),
        sim.momentum_unit(),
    );
    renderer.set_particles(
        &sim.device,
        (std::env::var("LIVE_SIM_NO_PARTICLES").is_err()).then_some(ParticleBuffers {
            position: &sim.particles[0],
            velocity: &sim.particles[1],
            velocity_z: sim.velocity_z.as_ref(),
            stopped: &sim.particles[2],
            elevation: &sim.particles[3],
            grid_mass: None,
        }),
    );
    renderer.particles_mut().set_count(sim.particle_count);
    renderer.particles_mut().set_max_velocity(30.0);
    renderer
        .particles_mut()
        .set_radius(sim.particle_volume_radius * DEFAULT_PARTICLE_SIZE_SCALE);

    let pixels = render_core::capture::render_to_rgba8(
        &sim.device,
        &sim.queue,
        &mut renderer,
        WIDTH,
        HEIGHT,
    )?;
    image::save_buffer(path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
    tracing::info!("Saved {path} with the overlay '{}'", overlay.label());
    Ok(())
}

/// Info icon that opens and closes a window listing the [`SHORTCUTS`], placed at
/// the left edge of the screen, clear of the simulation and the panel.
fn shortcut_info(ui: &mut egui::Ui, open: &mut bool) {
    let corner = ui.ctx().viewport_rect().left_top() + egui::vec2(16.0, 16.0);
    ui.toggle_value(open, "ℹ").on_hover_text("shortcuts");
    egui::Window::new("Shortcuts")
        .id(egui::Id::new("shortcuts_window"))
        .open(open)
        .default_pos(corner)
        .resizable(false)
        .collapsible(false)
        .show(ui.ctx(), |ui| {
            egui::Grid::new("shortcuts").show(ui, |ui| {
                for (keys, action) in SHORTCUTS {
                    ui.strong(keys);
                    ui.label(action);
                    ui.end_row();
                }
            });
        });
}

/// Slider over the timesteps of the run. `scrub` holds the handle while it is
/// dragged, for the run to follow; returns the timestep to jump to once it is released,
/// or `None` when the run is already there.
fn timeline_slider(
    ui: &mut egui::Ui,
    timestep: u32,
    end: u32,
    scrub: &mut Option<Scrub>,
) -> Option<u32> {
    ui.horizontal(|ui| {
        ui.spacing_mut().slider_width = TIMELINE_WIDTH;
        let mut state = scrub.unwrap_or(Scrub {
            start: timestep,
            end,
            position: timestep,
            moved: false,
            backward: false,
        });
        let slider = ui
            .add(
                // every step can be reached: no snapping to round numbers, and the
                // arrow keys move by one step
                egui::Slider::new(&mut state.position, 0..=state.end)
                    .show_value(false)
                    .smart_aim(false)
                    .step_by(1.0),
            )
            .on_hover_text(
                "Drag to show the run at any step. Forward it is computed as fast as \
                 possible, back it is recomputed from the last state saved before the step",
            );
        ui.label(format!("{} / {}", state.position, state.end));
        if slider.drag_started() {
            slider.request_focus();
        }
        let dead_zone = state.dead_zone();
        state.moved |= state.position.abs_diff(state.start) > dead_zone;
        if state.position > timestep {
            state.backward = false;
        } else if timestep - state.position > dead_zone {
            state.backward = true;
        }
        *scrub = slider.dragged().then_some(state);

        let jump = if slider.drag_stopped() {
            state.moved
                && (state.position > timestep || (state.backward && state.position < timestep))
        } else {
            // changed without a drag: arrow keys, which are exact
            slider.changed() && !slider.dragged()
        };
        jump.then_some(state.position)
    })
    .inner
}

/// Slider with an interactive label. Clicking the label focuses the slider so
/// the arrow keys fine-tune it; double-clicking the label resets the value to
/// `default`. Dragging the slider focuses it too.
fn f32_slider(
    ui: &mut egui::Ui,
    label: &str,
    default: f32,
    field: &mut Option<f32>,
    range: std::ops::RangeInclusive<f32>,
    step: f32,
) -> (egui::Response, egui::Response) {
    let mut value = field.unwrap_or(default);
    let (mut slider, label) = ui
        .horizontal(|ui| {
            let slider = ui.add(egui::Slider::new(&mut value, range).step_by(step as f64));
            let label = ui.add(egui::Label::new(label).sense(egui::Sense::click()));
            let slider = slider.labelled_by(label.id);
            (slider, label)
        })
        .inner;
    apply_slider_label_interactions(&mut slider, &label, &mut value, default);
    *field = Some(value);
    (slider, label)
}

fn u32_slider(
    ui: &mut egui::Ui,
    label: &str,
    default: u32,
    field: &mut Option<u32>,
    range: std::ops::RangeInclusive<u32>,
) -> (egui::Response, egui::Response) {
    let mut value = field.unwrap_or(default);
    let (mut slider, label) = ui
        .horizontal(|ui| {
            let slider = ui.add(egui::Slider::new(&mut value, range));
            let label = ui.add(egui::Label::new(label).sense(egui::Sense::click()));
            let slider = slider.labelled_by(label.id);
            (slider, label)
        })
        .inner;
    apply_slider_label_interactions(&mut slider, &label, &mut value, default);
    *field = Some(value);
    (slider, label)
}

/// egui routes the arrow keys only to the focused widget, and a plain click does
/// not focus a slider — request focus when it is dragged or its label is clicked.
/// A double click on the label restores the default value.
fn apply_slider_label_interactions<T>(
    slider: &mut egui::Response,
    label: &egui::Response,
    value: &mut T,
    default: T,
) {
    if label.double_clicked() {
        *value = default;
        slider.request_focus();
        slider.mark_changed();
    } else if label.clicked() || slider.drag_started() {
        slider.request_focus();
    }
}

fn bool_checkbox(ui: &mut egui::Ui, label: &str, field: &mut Option<bool>) {
    let mut value = field.unwrap_or(false);
    ui.checkbox(&mut value, label);
    *field = Some(value);
}

/// How the bare terrain is coloured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Basemap {
    Elevation,
    Orthophoto,
}

impl Basemap {
    fn label(self) -> &'static str {
        match self {
            Basemap::Elevation => "elevation colours",
            Basemap::Orthophoto => "orthophoto",
        }
    }
}

/// One orthophoto of one DEM.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct OrthoKey {
    dem: String,
    bounds: [u32; 4],
    crs: DemCrs,
    source: OrthoSource,
}

type OrthoResult = Result<Arc<Orthophoto>, String>;

/// The orthophoto basemap: the panel's choices, the images in memory and the
/// download running in the background.
struct OrthoState {
    basemap: Basemap,
    /// `None` uses the CRS detected from the DEM coordinates.
    crs_override: Option<DemCrs>,
    /// `None` uses the service of the DEM's country.
    source_override: Option<OrthoSource>,
    /// DEM the overrides were chosen for; a different DEM resets them.
    dem: String,
    cache: HashMap<OrthoKey, Arc<Orthophoto>>,
    job: Option<(OrthoKey, mpsc::Receiver<OrthoResult>)>,
    /// Shown in the panel: progress, size or the last error.
    status: String,
    /// Attribution of the orthophoto on screen.
    shown: Option<OrthoSource>,
}

impl OrthoState {
    fn new() -> Self {
        Self {
            basemap: Basemap::Elevation,
            crs_override: None,
            source_override: None,
            dem: String::new(),
            cache: HashMap::new(),
            job: None,
            status: String::new(),
            shown: None,
        }
    }
}

/// The CRS detected for `dem` and the orthophoto service that covers it.
fn ortho_defaults(dem: &compute_core::dem::Dem) -> (Option<DemCrs>, Option<OrthoSource>) {
    let crs = orthophoto::detect_crs(&dem.bounds, &dem.projection);
    let source = crs.map(|crs| {
        let (lon, lat) = orthophoto::center_lon_lat(&dem.bounds, crs).unwrap_or((0.0, 0.0));
        OrthoSource::default_for(crs, lon, lat)
    });
    (crs, source)
}

struct ViewerWindow {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

struct Viewer {
    sim: SimulationView,
    /// Settings the running simulation was created from.
    base: Settings,
    /// Settings edited in the panel; applied on the button click.
    draft: Settings,
    /// Testcase names for the dropdown, discovered next to the configured DEM.
    testcases: Vec<String>,
    window: Option<ViewerWindow>,
    cursor: Option<(f64, f64)>,
    orbiting: bool,
    panning: bool,
    overlay: Overlay,
    /// The window listing the shortcuts is open.
    show_shortcuts: bool,
    /// Timeline handle while it is dragged; playback waits meanwhile.
    scrub: Option<Scrub>,
    show_particles: bool,
    /// Lift particles by a random share of the local flow thickness (visual only).
    particle_jitter: bool,
    /// Rendered particle radius in units of the particle-volume sphere radius.
    particle_size_scale: f32,
    /// Input or rebuild changed the view; the next redraw must render. Keeps an
    /// idle viewer at zero GPU work instead of redrawing identical frames.
    dirty: bool,
    /// Simulation state changed since the last rendered frame.
    pending_render: bool,
    /// Start of the last rendered frame.
    last_render_at: Instant,
    /// When the buffers were last brought between two steps.
    between_steps_at: Instant,
    ortho: OrthoState,
}

impl Viewer {
    fn new(sim: SimulationView, settings: Settings) -> Self {
        let testcases = discover_testcases(&testcase_dir(&settings));
        Self {
            draft: settings.clone(),
            base: settings,
            testcases,
            sim,
            window: None,
            cursor: None,
            orbiting: false,
            panning: false,
            overlay: Overlay::PeakFlowThickness,
            show_shortcuts: false,
            scrub: None,
            show_particles: true,
            particle_jitter: true,
            particle_size_scale: DEFAULT_PARTICLE_SIZE_SCALE,
            dirty: true,
            pending_render: false,
            last_render_at: Instant::now(),
            between_steps_at: Instant::now(),
            ortho: OrthoState::new(),
        }
    }

    /// The orthophoto the panel asks for, or why there is none.
    fn ortho_target(&mut self) -> Result<OrthoKey, String> {
        let dem = &self.sim.simulation.dem;
        if self.ortho.dem != dem.source {
            // overrides belong to the DEM they were chosen for
            self.ortho.dem = dem.source.clone();
            self.ortho.crs_override = None;
            self.ortho.source_override = None;
        }
        let (detected_crs, _) = ortho_defaults(dem);
        let crs = self
            .ortho
            .crs_override
            .or(detected_crs)
            .ok_or("the DEM's location is unknown: pick its coordinate system".to_string())?;
        let source = match self.ortho.source_override {
            Some(source) => source,
            None => {
                let (lon, lat) =
                    orthophoto::center_lon_lat(&dem.bounds, crs).map_err(|e| e.to_string())?;
                OrthoSource::default_for(crs, lon, lat)
            }
        };
        let b = &dem.bounds;
        Ok(OrthoKey {
            dem: dem.source.clone(),
            bounds: [b.xmin, b.ymin, b.xmax, b.ymax].map(f32::to_bits),
            crs,
            source,
        })
    }

    /// Shows the orthophoto the panel asks for: from memory, or after a
    /// background download (the elevation colours stay until it arrives).
    fn refresh_orthophoto(&mut self) {
        let target = match self.ortho.basemap {
            Basemap::Elevation => None,
            Basemap::Orthophoto => match self.ortho_target() {
                Ok(key) => Some(key),
                Err(reason) => {
                    self.ortho.status = reason;
                    None
                }
            },
        };
        let image = target
            .as_ref()
            .and_then(|key| self.ortho.cache.get(key).cloned());
        if let (Some(key), None) = (&target, &image) {
            let running = self.ortho.job.as_ref().is_some_and(|(job, _)| job == key);
            if !running {
                self.start_ortho_download(key.clone());
            }
        }
        if let Some(image) = &image {
            self.ortho.status = format!("{} x {} px", image.width, image.height);
        } else if target.is_none() && self.ortho.basemap == Basemap::Elevation {
            self.ortho.status.clear();
        }
        self.ortho.shown = image.as_ref().and(target.as_ref()).map(|key| key.source);
        if let Some(view) = self.window.as_mut() {
            view.renderer.set_orthophoto(
                &self.sim.device,
                &self.sim.queue,
                image
                    .as_ref()
                    .map(|image| (image.width, image.height, image.rgba.as_slice())),
            );
        }
        self.mark_dirty();
    }

    fn start_ortho_download(&mut self, key: OrthoKey) {
        let dem = &self.sim.simulation.dem;
        let bounds = dem.bounds.clone();
        let max_dim = self
            .sim
            .device
            .limits()
            .max_texture_dimension_2d
            .min(ORTHO_MAX_DIM);
        let (crs, source) = (key.crs, key.source);
        let (sender, receiver) = mpsc::channel();
        // A superseded download finishes in the background and is dropped.
        self.ortho.job = Some((key, receiver));
        self.ortho.status = format!("loading {} …", source.label());
        tracing::info!(
            "Loading the {} orthophoto for {} ({})",
            source.label(),
            dem.source,
            crs.label()
        );
        std::thread::spawn(move || {
            let result = pollster::block_on(orthophoto::fetch_orthophoto(
                &bounds,
                crs,
                source,
                max_dim,
                Path::new(orthophoto::DEFAULT_CACHE_DIR),
            ));
            let _ = sender.send(result.map(Arc::new).map_err(|e| e.to_string()));
        });
    }

    /// Picks up a finished orthophoto download.
    fn poll_orthophoto(&mut self) {
        let Some((key, receiver)) = self.ortho.job.as_ref() else {
            return;
        };
        let result = match receiver.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                Err("the orthophoto download stopped".to_string())
            }
        };
        let key = key.clone();
        self.ortho.job = None;
        match result {
            Ok(image) => {
                if self.ortho.cache.len() >= ORTHO_MEMORY_CACHE {
                    self.ortho.cache.clear();
                }
                self.ortho.cache.insert(key, image);
                self.refresh_orthophoto();
            }
            Err(error) => {
                tracing::warn!("Could not load the orthophoto: {error}");
                self.ortho.status = error;
                self.mark_dirty();
            }
        }
    }

    /// Flags the view as changed and wakes the event loop for a redraw.
    fn mark_dirty(&mut self) {
        self.dirty = true;
        if let Some(view) = self.window.as_ref() {
            view.window.request_redraw();
        }
    }

    /// Earliest time to compute the next state between two steps. Independent of the
    /// drawn frames: input redraws the window at any time, and a hidden one never.
    fn next_frame_between_steps(&self) -> Instant {
        self.between_steps_at + MIN_RENDER_INTERVAL
    }

    /// Whether an open popup or a focused text field needs the keyboard.
    fn egui_needs_keys(&self) -> bool {
        self.window.as_ref().is_some_and(|view| {
            let ctx = view.egui_state.egui_ctx();
            ctx.any_popup_open() || ctx.text_edit_focused()
        })
    }

    fn apply_overlay(&mut self) {
        let Some(view) = self.window.as_mut() else {
            return;
        };
        let buffer = self.overlay.buffer_name().map(|name| self.sim.grid(&name));
        let momentum_unit = self.sim.momentum_unit();
        attach_overlay(
            &mut view.renderer,
            &self.sim.device,
            self.overlay,
            buffer,
            self.sim.grid(&BufferName::ForestCover),
            momentum_unit,
        );
        self.dirty = true;
        tracing::info!("Overlay: {}", self.overlay.label());
    }

    /// Hands the renderer the integer grid factors again after the adaptive
    /// ranges changed (quantization.wgsl).
    fn refresh_grid_encoding(&mut self) {
        let Some(view) = self.window.as_mut() else {
            return;
        };
        if self.overlay == Overlay::GridMomentum {
            let buffer = self.overlay.buffer_name().map(|name| self.sim.grid(&name));
            attach_overlay(
                &mut view.renderer,
                &self.sim.device,
                self.overlay,
                buffer,
                self.sim.grid(&BufferName::ForestCover),
                self.sim.momentum_unit(),
            );
        }
        let (mass_to_thickness, mass_is_f32) = self.sim.grid_mass_encoding();
        let amplitude = if self.particle_jitter { 1.0 } else { 0.0 };
        view.renderer.particles_mut().set_elevation_jitter(
            amplitude,
            mass_to_thickness,
            mass_is_f32,
        );
        self.dirty = true;
    }

    fn apply_particles(&mut self) {
        let Some(view) = self.window.as_mut() else {
            return;
        };
        let buffers = self.show_particles.then(|| ParticleBuffers {
            position: &self.sim.particles[0],
            velocity: &self.sim.particles[1],
            velocity_z: self.sim.velocity_z.as_ref(),
            stopped: &self.sim.particles[2],
            elevation: &self.sim.particles[3],
            grid_mass: Some(self.sim.grid(&BufferName::GridMass)),
        });
        view.renderer.set_particles(&self.sim.device, buffers);
        let (mass_to_thickness, mass_is_f32) = self.sim.grid_mass_encoding();
        let amplitude = if self.particle_jitter { 1.0 } else { 0.0 };
        view.renderer.particles_mut().set_elevation_jitter(
            amplitude,
            mass_to_thickness,
            mass_is_f32,
        );
        self.dirty = true;
    }

    /// Rendered particle radius: the particle-volume sphere times the size scale.
    fn particle_radius(&self) -> f32 {
        self.sim.particle_volume_radius * self.particle_size_scale
    }

    fn apply_particle_size(&mut self) {
        let radius = self.particle_radius();
        if let Some(view) = self.window.as_mut() {
            view.renderer.particles_mut().set_radius(radius);
        }
        self.dirty = true;
    }

    /// Points the renderer at the buffers of a restarted or rewound simulation.
    fn after_rewind(&mut self) {
        self.apply_overlay();
        self.apply_particles();
        self.apply_particle_size();
        self.mark_dirty();
    }

    fn seek(&mut self, target: u32) {
        match self.sim.seek(target) {
            Ok(true) => self.after_rewind(),
            Ok(false) => {
                // an earlier state can come with other quantization ranges
                self.refresh_grid_encoding();
                self.mark_dirty();
            }
            Err(error) => {
                self.sim.failed = true;
                self.mark_dirty();
                tracing::error!("Could not rewind the simulation: {error}");
            }
        }
    }

    /// Applies `settings` to the running simulation. Every panel change needs
    /// this, since settings are baked in when the simulation prepares. The
    /// renderer is recreated because a testcase switch can change the terrain's
    /// size and cell size; the device/instance (and surface) are kept.
    fn rebuild(&mut self, settings: Settings) -> anyhow::Result<()> {
        let terrain_switched = self.sim.apply_settings(&settings)?;
        self.base = settings;
        self.draft = self.base.clone();

        if let Some(view) = self.window.as_mut() {
            let size = view.window.inner_size();
            let (width, height) = (size.width.max(1), size.height.max(1));
            view.config.width = width;
            view.config.height = height;
            view.surface.configure(&self.sim.device, &view.config);
            view.renderer = Renderer::new(
                &self.sim.device,
                &self.sim.queue,
                view.config.format,
                width,
                height,
                &self.sim.terrain,
            );
            // A different DEM needs a fresh framing; same-DEM restarts keep the camera.
            if terrain_switched {
                let aspect = width as f32 / height as f32;
                view.renderer.camera = OrbitCamera::framing(&self.sim.terrain, aspect);
            }
        }
        self.apply_overlay();
        self.apply_particles();
        // the fresh renderer has no orthophoto; a new DEM needs another one
        self.refresh_orthophoto();
        let radius = self.particle_radius();
        if let Some(view) = self.window.as_mut() {
            let particles = view.renderer.particles_mut();
            particles.set_count(self.sim.particle_count);
            particles.set_max_velocity(30.0);
            particles.set_radius(radius);
            view.window.request_redraw();
        }
        Ok(())
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        let device = &self.sim.device;
        let Some(view) = self.window.as_mut() else {
            return;
        };
        view.config.width = width;
        view.config.height = height;
        view.surface.configure(device, &view.config);
        view.renderer.resize(device, width, height);
        self.mark_dirty();
    }
}

impl ApplicationHandler for Viewer {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let icon = match window_icon() {
            Ok(icon) => Some(icon),
            Err(error) => {
                tracing::warn!("Could not load the window icon: {error}");
                None
            }
        };
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Avalanchers - Live Simulation")
                        .with_window_icon(icon)
                        .with_maximized(true),
                )
                .expect("failed to create window"),
        );

        let surface = self
            .sim
            .instance
            .create_surface(window.clone())
            .expect("failed to create surface");

        let size = window.inner_size();
        let (width, height) = (size.width.max(1), size.height.max(1));
        let config = surface
            .get_default_config(&self.sim.adapter, width, height)
            .expect("the simulation adapter cannot present to this window");
        surface.configure(&self.sim.device, &config);

        let renderer = Renderer::new(
            &self.sim.device,
            &self.sim.queue,
            config.format,
            width,
            height,
            &self.sim.terrain,
        );

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx,
            egui::ViewportId::ROOT,
            window.as_ref(),
            None,
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &self.sim.device,
            config.format,
            egui_wgpu::RendererOptions::default(),
        );

        self.window = Some(ViewerWindow {
            window,
            surface,
            config,
            renderer,
            egui_state,
            egui_renderer,
        });
        if let Some(view) = self.window.as_ref() {
            view.window.request_redraw();
        }

        self.apply_overlay();
        self.apply_particles();
        self.refresh_orthophoto();
        let radius = self.particle_radius();
        if let Some(view) = self.window.as_mut() {
            let particles = view.renderer.particles_mut();
            particles.set_count(self.sim.particle_count);
            particles.set_max_velocity(30.0);
            particles.set_radius(radius);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        // Handled before egui, which would also click the focused widget on Space.
        if let WindowEvent::KeyboardInput { event: key, .. } = &event
            && key.logical_key == Key::Named(NamedKey::Space)
            && !self.egui_needs_keys()
        {
            if key.state == ElementState::Pressed && !key.repeat && self.sim.unfinished() {
                self.sim.toggle_pause();
                self.mark_dirty();
            }
            return;
        }

        // RedrawRequested is not user input: egui_winit answers it with another
        // repaint request, which would keep an idle viewer rendering forever.
        if !matches!(event, WindowEvent::RedrawRequested) {
            // egui sees every event first. Pointer events consumed by egui (over the panel)
            // must not drive the camera, but keyboard focus alone must not swallow the
            // viewer's single-key shortcuts: egui grabs focus from any click on the panel
            // and keeps it, so keys are only consumed while a popup is open or a text
            // field is focused.
            let egui_needs_keys = self.egui_needs_keys();
            if let Some(view) = self.window.as_mut() {
                let response = view.egui_state.on_window_event(&view.window, &event);
                let egui_wants_repaint = response.repaint;
                let consumed = match event {
                    WindowEvent::KeyboardInput { .. } => response.consumed && egui_needs_keys,
                    _ => response.consumed,
                };
                if consumed {
                    if egui_wants_repaint {
                        self.mark_dirty();
                    }
                    return;
                }
                // egui wants repaints for almost every event (any cursor move),
                // so this must not return: camera input below still needs to run.
                if egui_wants_repaint {
                    self.mark_dirty();
                }
            }
        }

        let mut pending_settings: Option<Settings> = None;
        let mut seek_to: Option<u32> = None;
        let mut ortho_changed = false;
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => self.resize(size.width, size.height),
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.orbiting = pressed,
                    MouseButton::Right | MouseButton::Middle => self.panning = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let last = self.cursor.replace((position.x, position.y));
                let (Some((last_x, last_y)), Some(view)) = (last, self.window.as_mut()) else {
                    return;
                };
                let dx = (position.x - last_x) as f32;
                let dy = (position.y - last_y) as f32;

                if self.orbiting {
                    view.renderer
                        .camera
                        .orbit(dx * ORBIT_SPEED, dy * ORBIT_SPEED);
                } else if self.panning {
                    let width = view.config.width.max(1) as f32;
                    let height = view.config.height.max(1) as f32;
                    view.renderer.camera.pan(dx / width, dy / height);
                } else {
                    return;
                }
                self.mark_dirty();
            }
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 / 60.0,
                };
                if let Some(view) = self.window.as_mut() {
                    view.renderer.camera.zoom(scroll * ZOOM_SPEED);
                    self.mark_dirty();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state != ElementState::Pressed {
                    return;
                }
                if event.logical_key == Key::Named(NamedKey::Escape) {
                    event_loop.exit();
                    return;
                }

                match event.logical_key.as_ref() {
                    Key::Character("0") => {
                        self.overlay = Overlay::None;
                        self.apply_overlay();
                    }
                    Key::Character("1") => {
                        self.overlay = Overlay::PeakFlowThickness;
                        self.apply_overlay();
                    }
                    Key::Character("2") => {
                        self.overlay = Overlay::PeakFlowVelocity;
                        self.apply_overlay();
                    }
                    Key::Character("3") => {
                        self.overlay = Overlay::GridMass;
                        self.apply_overlay();
                    }
                    Key::Character("4") => {
                        self.overlay = Overlay::ReleaseAreas;
                        self.apply_overlay();
                    }
                    Key::Character("5") => {
                        self.overlay = Overlay::SlopeAngle;
                        self.apply_overlay();
                    }
                    Key::Character("6") => {
                        self.overlay = Overlay::SlopeAspect;
                        self.apply_overlay();
                    }
                    Key::Character("7") => {
                        self.overlay = Overlay::Roughness;
                        self.apply_overlay();
                    }
                    Key::Character("8") => {
                        self.overlay = Overlay::GridMomentum;
                        self.apply_overlay();
                    }
                    Key::Character("9") => {
                        self.overlay = if self.overlay == Overlay::ForestStanding {
                            Overlay::ForestCover
                        } else {
                            Overlay::ForestStanding
                        };
                        self.apply_overlay();
                    }
                    Key::Character("o" | "O") => {
                        self.ortho.basemap = match self.ortho.basemap {
                            Basemap::Elevation => Basemap::Orthophoto,
                            Basemap::Orthophoto => Basemap::Elevation,
                        };
                        tracing::info!("Basemap: {}", self.ortho.basemap.label());
                        self.refresh_orthophoto();
                    }
                    Key::Character("p" | "P") => {
                        self.show_particles = !self.show_particles;
                        self.apply_particles();
                    }
                    Key::Character("j" | "J") => {
                        self.particle_jitter = !self.particle_jitter;
                        self.apply_particles();
                        tracing::info!(
                            "Particle elevation jitter: {}",
                            if self.particle_jitter { "on" } else { "off" }
                        );
                    }
                    Key::Character("+") => self.sim.adjust_speed(2.0),
                    Key::Character("-") => self.sim.adjust_speed(0.5),
                    Key::Character("r" | "R") => {
                        if let Err(error) = self.sim.restart() {
                            self.sim.failed = true;
                            tracing::error!("Could not restart the simulation: {error}");
                        } else {
                            self.after_rewind();
                        }
                    }
                    Key::Character("v" | "V") => {
                        if let Some(view) = self.window.as_mut() {
                            let aspect =
                                view.config.width as f32 / view.config.height.max(1) as f32;
                            view.renderer.camera =
                                render_core::OrbitCamera::framing(&self.sim.terrain, aspect);
                        }
                        self.mark_dirty();
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                // Stepping happens in about_to_wait; a redraw only presents state.
                // Clean, unchanged frames keep the previous swapchain image.
                let Some(view) = self.window.as_mut() else {
                    return;
                };
                if !self.dirty && !self.pending_render {
                    return;
                }
                // The buffers hold intermediate steps: keep the last frame until the
                // jump back arrives.
                if self.sim.seek.is_some_and(|seek| seek.hidden) {
                    return;
                }

                let render_started_at = Instant::now();
                let device = self.sim.device.clone();
                let queue = self.sim.queue.clone();

                let frame = match view.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        view.surface.configure(&device, &view.config);
                        view.window.request_redraw();
                        return;
                    }
                    other => {
                        tracing::debug!("Skipping a frame: the window surface is {other:?}");
                        view.window.request_redraw();
                        return;
                    }
                };

                let overlay = self.overlay.label();
                let title = if self.sim.failed {
                    format!("Avalanchers - Simulation Failed - overlay: {overlay}")
                } else if self.sim.unfinished() {
                    let mode = match self.sim.seek {
                        Some(seek) => format!("Fast-forward to step {} - ", seek.target),
                        None if self.sim.paused => "Paused - ".to_string(),
                        None => String::new(),
                    };
                    format!(
                        "Avalanchers - {mode}step {} - {:.2} s - {:.2}x - overlay: {overlay}",
                        self.sim.info.timestep,
                        self.sim.shown_info().elapsed_time,
                        self.sim.sim_speed
                    )
                } else {
                    format!(
                        "Avalanchers - Simulation Finished - step {} - {:.2} s - {:.2}x - overlay: {overlay}",
                        self.sim.info.timestep, self.sim.info.elapsed_time, self.sim.sim_speed
                    )
                };
                view.window.set_title(&title);
                let target = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                view.renderer.render(&device, &queue, &target);

                // Settings panel, painted over the scene in the same frame.
                let timestep = self.sim.info.timestep;
                let elapsed = self.sim.shown_info().elapsed_time;
                let base = &self.base;
                let cases = &self.testcases;
                let testcase_dir = testcase_dir(base);
                // The dropdown follows the draft, so a selection stays visible
                // until it is applied (the draft's paths are resolved below).
                let draft_case_before = testcase_name(&self.draft);
                let mut draft = self.draft.clone();
                let mut draft_case = draft_case_before.clone();
                let mut apply_clicked = false;
                let mut pause_clicked = false;
                let mut show_shortcuts = self.show_shortcuts;
                // Fast-forwarding can be paused even if playback was paused before.
                let paused = self.sim.paused && self.sim.seek.is_none();
                let unfinished = self.sim.unfinished();
                let mut scrub = self.scrub;
                let timeline_end = self.sim.timeline_end();
                let failed = self.sim.failed;
                // Visual only: applied immediately, not through the draft settings.
                let mut particle_size = Some(self.particle_size_scale);
                let volume_radius = self.sim.particle_volume_radius;
                // Basemap choices, applied after the frame like the settings.
                let mut basemap = self.ortho.basemap;
                let mut crs_choice = self.ortho.crs_override;
                let mut source_choice = self.ortho.source_override;
                let (detected_crs, auto_source) = ortho_defaults(&self.sim.simulation.dem);
                let ortho_status = self.ortho.status.clone();
                let ortho_shown = self.ortho.shown;
                let egui_ctx = view.egui_state.egui_ctx().clone();
                let input = view.egui_state.take_egui_input(&view.window);
                // `run_ui` (not bare `begin_pass`) so egui knows the root UI covers the
                // viewport; otherwise it treats the whole background as an egui surface
                // and consumes every mouse event meant for the camera.
                let mut full_output = egui_ctx.run_ui(input, |root| {
                    // Anchored top-right so the panel stays clear of the terrain drag area.
                    egui::Window::new("Simulation")
                        .pivot(egui::Align2::RIGHT_TOP)
                        .default_pos(
                            root.ctx().viewport_rect().right_top() + egui::vec2(-16.0, 16.0),
                        )
                        .default_width(280.0)
                        .show(root.ctx(), |ui| {
                            ui.label(format!("step {timestep} — {elapsed:.2} s"));
                            ui.horizontal(|ui| {
                                let label = if paused { "resume" } else { "pause" };
                                pause_clicked = ui
                                    .add_enabled(unfinished, egui::Button::new(label))
                                    .clicked();
                                shortcut_info(ui, &mut show_shortcuts);
                            });
                            ui.add_enabled_ui(!failed, |ui| {
                                seek_to = timeline_slider(ui, timestep, timeline_end, &mut scrub);
                            });
                            ui.add_space(4.0);

                            let scale = particle_size.unwrap_or(DEFAULT_PARTICLE_SIZE_SCALE);
                            f32_slider(
                                ui,
                                "particle size",
                                DEFAULT_PARTICLE_SIZE_SCALE,
                                &mut particle_size,
                                0.1..=10.0,
                                0.05,
                            )
                            .0
                            .on_hover_text(format!(
                                "Rendered radius {:.2} m. 1 = a sphere of the particle volume \
                                 (mass / density, r = {volume_radius:.2} m)",
                                volume_radius * scale
                            ));
                            ui.add_space(4.0);

                            ui.horizontal(|ui| {
                                ui.label("basemap");
                                egui::ComboBox::from_id_salt("basemap")
                                    .selected_text(basemap.label())
                                    .show_ui(ui, |ui| {
                                        for choice in [Basemap::Elevation, Basemap::Orthophoto] {
                                            ui.selectable_value(
                                                &mut basemap,
                                                choice,
                                                choice.label(),
                                            );
                                        }
                                    });
                            })
                            .response
                            .on_hover_text("O toggles the orthophoto");
                            if basemap == Basemap::Orthophoto {
                                ui.horizontal(|ui| {
                                    ui.label("imagery");
                                    let auto = format!(
                                        "auto: {}",
                                        auto_source.map_or("none", OrthoSource::label)
                                    );
                                    egui::ComboBox::from_id_salt("ortho_source")
                                        .selected_text(
                                            source_choice
                                                .map_or(auto.clone(), |s| s.label().to_string()),
                                        )
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(&mut source_choice, None, auto);
                                            for source in OrthoSource::ALL {
                                                ui.selectable_value(
                                                    &mut source_choice,
                                                    Some(source),
                                                    source.label(),
                                                );
                                            }
                                        });
                                });
                                ui.horizontal(|ui| {
                                    ui.label("DEM CRS");
                                    let auto = format!(
                                        "auto: {}",
                                        detected_crs.map_or("unknown", DemCrs::label)
                                    );
                                    egui::ComboBox::from_id_salt("ortho_crs")
                                        .width(220.0)
                                        .selected_text(
                                            crs_choice
                                                .map_or(auto.clone(), |c| c.label().to_string()),
                                        )
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(&mut crs_choice, None, auto);
                                            for crs in DemCrs::ALL {
                                                ui.selectable_value(
                                                    &mut crs_choice,
                                                    Some(crs),
                                                    crs.label(),
                                                );
                                            }
                                        });
                                });
                                if !ortho_status.is_empty() {
                                    ui.label(egui::RichText::new(&ortho_status).small());
                                }
                                if let Some(source) = ortho_shown {
                                    ui.label(egui::RichText::new(source.attribution()).small());
                                }
                            }
                            ui.add_space(4.0);

                            ui.horizontal(|ui| {
                                ui.label("test case");
                                egui::ComboBox::from_id_salt("testcase")
                                    .selected_text(draft_case.as_str())
                                    .show_ui(ui, |ui| {
                                        for case in cases {
                                            ui.selectable_value(
                                                &mut draft_case,
                                                case.clone(),
                                                case.as_str(),
                                            );
                                        }
                                    });
                            });
                            // A testcase switch swaps the DEM and its release texture;
                            // a missing texture falls back to derived release areas.
                            if draft_case != draft_case_before {
                                let (dem_path, release_areas_path) =
                                    testcase_paths(&testcase_dir, &draft_case);
                                draft.dem_path = Some(dem_path);
                                draft.release_areas_path = release_areas_path;
                                draft.forest_cover_path =
                                    testcase_forest_path(&testcase_dir, &draft_case);
                            }

                            ui.horizontal(|ui| {
                                ui.label("model");
                                let mut model =
                                    draft.sim_model.unwrap_or(SimModel::TerrainFollowing);
                                egui::ComboBox::from_id_salt("sim_model")
                                    .selected_text(model.to_string())
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut model,
                                            SimModel::TerrainFollowing,
                                            "DAMPM terrain-following",
                                        );
                                        ui.selectable_value(
                                            &mut model,
                                            SimModel::GlobalCartesian,
                                            "DAMPM global",
                                        );
                                        ui.selectable_value(
                                            &mut model,
                                            SimModel::Curvilinear,
                                            "DAMPM curvilinear",
                                        );
                                        ui.selectable_value(&mut model, SimModel::MpmDaC, "MPMDAC");
                                        ui.selectable_value(
                                            &mut model,
                                            SimModel::SlidingBlock,
                                            "Sliding block",
                                        );
                                    });
                                draft.sim_model = Some(model);
                            });

                            ui.horizontal(|ui| {
                                ui.label("friction");
                                let mut friction =
                                    draft.friction_model.unwrap_or(FrictionModel::Voellmy);
                                egui::ComboBox::from_id_salt("friction_model")
                                    .selected_text(friction.to_string())
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut friction,
                                            FrictionModel::Coulomb,
                                            "Coulomb",
                                        );
                                        ui.selectable_value(
                                            &mut friction,
                                            FrictionModel::Voellmy,
                                            "Voellmy",
                                        );
                                        ui.selectable_value(
                                            &mut friction,
                                            FrictionModel::VoellmyMinShear,
                                            "Voellmy-min-shear",
                                        );
                                        ui.selectable_value(
                                            &mut friction,
                                            FrictionModel::SamosAT,
                                            "SamosAT",
                                        );
                                    });
                                if Some(friction) != draft.friction_model {
                                    // Same preset the web frontend applies for Coulomb.
                                    if friction == FrictionModel::Coulomb {
                                        draft.friction_coefficient = Some(0.4663);
                                    }
                                    draft.friction_model = Some(friction);
                                }
                            });

                            egui::CollapsingHeader::new("parameters")
                                .default_open(true)
                                .show(ui, |ui| {
                                    f32_slider(
                                        ui,
                                        "density",
                                        DEFAULT_DENSITY,
                                        &mut draft.density,
                                        50.0..=500.0,
                                        5.0,
                                    );
                                    let mut override_thickness = draft.release_thickness.is_some();
                                    ui.checkbox(
                                        &mut override_thickness,
                                        "override release thickness",
                                    );
                                    if override_thickness {
                                        f32_slider(
                                            ui,
                                            "release thickness",
                                            DEFAULT_RELEASE_THICKNESS,
                                            &mut draft.release_thickness,
                                            0.1..=5.0,
                                            0.05,
                                        );
                                    } else {
                                        draft.release_thickness = None;
                                    }
                                    f32_slider(
                                        ui,
                                        "friction coefficient",
                                        DEFAULT_FRICTION_COEFFICIENT,
                                        &mut draft.friction_coefficient,
                                        0.05..=1.0,
                                        0.005,
                                    );
                                    // Coulomb and SamosAT have no drag term, like the
                                    // web frontend.
                                    let drag_active = !matches!(
                                        draft.friction_model,
                                        Some(FrictionModel::Coulomb | FrictionModel::SamosAT)
                                    );
                                    ui.add_enabled_ui(drag_active, |ui| {
                                        f32_slider(
                                            ui,
                                            "drag coefficient",
                                            DEFAULT_DRAG_COEFFICIENT,
                                            &mut draft.drag_coefficient,
                                            50.0..=10000.0,
                                            50.0,
                                        );
                                    });
                                    u32_slider(
                                        ui,
                                        "particles per cell",
                                        DEFAULT_RELEASED_PARTICLES_PER_CELL,
                                        &mut draft.released_particles_per_cell,
                                        1..=256,
                                    );
                                    f32_slider(
                                        ui,
                                        "CFL",
                                        DEFAULT_CFL,
                                        &mut draft.cfl,
                                        0.1..=1.0,
                                        0.05,
                                    );
                                    u32_slider(
                                        ui,
                                        "max steps",
                                        DEFAULT_MAX_STEPS,
                                        &mut draft.max_steps,
                                        1..=10000,
                                    );
                                    f32_slider(
                                        ui,
                                        "internal friction angle",
                                        DEFAULT_INTERNAL_FRICTION_ANGLE,
                                        &mut draft.internal_friction_angle,
                                        0.0..=60.0,
                                        0.1,
                                    );
                                });

                            egui::CollapsingHeader::new("terrain & release").show(ui, |ui| {
                                f32_slider(
                                    ui,
                                    "min slope angle",
                                    DEFAULT_MIN_SLOPE_ANGLE,
                                    &mut draft.min_slope_angle,
                                    0.0..=60.0,
                                    0.5,
                                );
                                f32_slider(
                                    ui,
                                    "max slope angle",
                                    DEFAULT_MAX_SLOPE_ANGLE,
                                    &mut draft.max_slope_angle,
                                    5.0..=90.0,
                                    0.5,
                                );
                                f32_slider(
                                    ui,
                                    "release min elevation",
                                    DEFAULT_RELEASE_MIN_ELEVATION,
                                    &mut draft.release_min_elevation,
                                    0.0..=5000.0,
                                    10.0,
                                );
                                f32_slider(
                                    ui,
                                    "release max elevation",
                                    DEFAULT_RELEASE_MAX_ELEVATION,
                                    &mut draft.release_max_elevation,
                                    0.0..=9000.0,
                                    10.0,
                                );
                                f32_slider(
                                    ui,
                                    "roughness threshold",
                                    DEFAULT_ROUGHNESS_THRESHOLD,
                                    &mut draft.roughness_threshold,
                                    0.001..=1.0,
                                    0.001,
                                );
                                // grid flow models only; 0 disables the gully confinement
                                ui.add_enabled_ui(
                                    !matches!(
                                        draft.sim_model,
                                        Some(SimModel::MpmDaC | SimModel::SlidingBlock)
                                    ),
                                    |ui| {
                                        f32_slider(
                                            ui,
                                            "reference surface length (m)",
                                            DEFAULT_REFERENCE_SURFACE_LENGTH,
                                            &mut draft.reference_surface_length,
                                            0.0..=100.0,
                                            1.0,
                                        )
                                        .0
                                        .on_hover_text(
                                            "Gully confinement: terrain narrower than this \
                                             Gaussian width counts as gully walls with \
                                             extra friction. 0 = off",
                                        );
                                    },
                                );
                            });

                            egui::CollapsingHeader::new("features").show(ui, |ui| {
                                bool_checkbox(ui, "curvature", &mut draft.enable_curvature);
                                ui.horizontal(|ui| {
                                    ui.label("detachment (3D)");
                                    let detachment = draft.detachment.get_or_insert_default();
                                    egui::ComboBox::from_id_salt("detachment")
                                        .selected_text(detachment.to_string())
                                        .show_ui(ui, |ui| {
                                            for option in [
                                                Detachment::None,
                                                Detachment::FreeFall,
                                                Detachment::Curvature,
                                            ] {
                                                ui.selectable_value(
                                                    detachment,
                                                    option,
                                                    option.to_string(),
                                                );
                                            }
                                        });
                                });
                                let detachment_enabled = draft
                                    .detachment
                                    .is_some_and(|mode| mode != Detachment::None);
                                ui.add_enabled_ui(detachment_enabled, |ui| {
                                    f32_slider(
                                        ui,
                                        "flight terminal velocity (m/s)",
                                        DEFAULT_FLIGHT_TERMINAL_VELOCITY,
                                        &mut draft.flight_terminal_velocity,
                                        0.0..=150.0,
                                        1.0,
                                    )
                                    .0
                                    .on_hover_text("Air drag on flying particles. 0 = no drag");
                                });
                                bool_checkbox(
                                    ui,
                                    "particle interaction",
                                    &mut draft.enable_particle_interaction,
                                );
                                ui.horizontal(|ui| {
                                    ui.label("particle placement");
                                    let placement =
                                        draft.particle_placement.get_or_insert_default();
                                    egui::ComboBox::from_id_salt("particle_placement")
                                        .selected_text(placement.to_string())
                                        .show_ui(ui, |ui| {
                                            for option in [
                                                ParticlePlacement::Random,
                                                ParticlePlacement::Relaxed,
                                                ParticlePlacement::UniformRandom,
                                                ParticlePlacement::UniformRelaxed,
                                            ] {
                                                ui.selectable_value(
                                                    placement,
                                                    option,
                                                    option.to_string(),
                                                );
                                            }
                                        });
                                });
                                bool_checkbox(
                                    ui,
                                    "earth pressure coefficient",
                                    &mut draft.enable_earth_pressure_coefficient,
                                );
                            });

                            ui.add_space(4.0);
                            ui.add_enabled_ui(draft != *base, |ui| {
                                if ui.button("apply & restart").clicked() {
                                    apply_clicked = true;
                                }
                            });
                        });
                });
                // egui lays a new window out invisibly and then fades it in, which
                // takes further frames even if no more input arrives.
                let egui_animating = full_output
                    .viewport_output
                    .get(&egui::ViewportId::ROOT)
                    .is_some_and(|output| output.repaint_delay.is_zero());
                view.egui_state
                    .handle_platform_output(&view.window, full_output.platform_output);
                self.draft = draft;
                self.show_shortcuts = show_shortcuts;
                if self.scrub.is_none() && scrub.is_some() {
                    self.sim.save_checkpoint();
                }
                self.scrub = scrub;
                // The run follows the handle.
                if let Some(scrub) = scrub.filter(|scrub| scrub.moved) {
                    if scrub.backward && scrub.position < self.sim.info.timestep {
                        seek_to = Some(scrub.position);
                    } else {
                        self.sim.seek_forward(scrub.position);
                    }
                }
                if pause_clicked {
                    self.sim.toggle_pause();
                }
                if apply_clicked {
                    pending_settings = Some(self.draft.clone());
                }
                ortho_changed = basemap != self.ortho.basemap
                    || crs_choice != self.ortho.crs_override
                    || source_choice != self.ortho.source_override;
                if ortho_changed {
                    self.ortho.basemap = basemap;
                    self.ortho.crs_override = crs_choice;
                    self.ortho.source_override = source_choice;
                }
                // The scene above was drawn with the previous size; redraw once more.
                let particle_size = particle_size.unwrap_or(DEFAULT_PARTICLE_SIZE_SCALE);
                let particle_size_changed = particle_size != self.particle_size_scale;
                if particle_size_changed {
                    self.particle_size_scale = particle_size;
                    view.renderer
                        .particles_mut()
                        .set_radius(self.sim.particle_volume_radius * particle_size);
                }

                let pixels_per_point = egui_ctx.pixels_per_point();
                let screen_descriptor = egui_wgpu::ScreenDescriptor {
                    size_in_pixels: [view.config.width, view.config.height],
                    pixels_per_point,
                };
                let paint_jobs = egui_ctx.tessellate(full_output.shapes, pixels_per_point);
                for (id, deltas) in &full_output.textures_delta.set {
                    for delta in deltas {
                        view.egui_renderer
                            .update_texture(&device, &queue, *id, delta);
                    }
                }
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("egui Encoder"),
                });
                view.egui_renderer.update_buffers(
                    &device,
                    &queue,
                    &mut encoder,
                    &paint_jobs,
                    &screen_descriptor,
                );
                {
                    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("egui Pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    view.egui_renderer.render(
                        &mut pass.forget_lifetime(),
                        &paint_jobs,
                        &screen_descriptor,
                    );
                }
                queue.submit(Some(encoder.finish()));
                for id in &full_output.textures_delta.free {
                    view.egui_renderer.free_texture(id);
                }
                // Mark the deltas as handled; epaint panics on drop otherwise.
                full_output.textures_delta.clear();

                queue.present(frame);
                // The button label and title above still show the previous state.
                self.dirty = particle_size_changed || pause_clicked || egui_animating;
                self.pending_render = false;
                self.last_render_at = render_started_at;
                if self.dirty {
                    view.window.request_redraw();
                }
            }
            _ => {}
        }

        if let Some(target) = seek_to {
            self.seek(target);
        }
        // Panel changes rebuild the simulation; running after the frame means the
        // fresh buffers are only drawn on the next redraw.
        if let Some(settings) = pending_settings
            && let Err(error) = self.rebuild(settings)
        {
            tracing::error!("Could not apply the new settings: {error}");
        }
        if ortho_changed {
            self.refresh_orthophoto();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            return;
        }
        self.poll_orthophoto();

        // Drain every due step batch (bounded); rendering is capped separately so
        // fast runs are not throttled to the display rate.
        let scales = self.sim.quantization_scales();
        let mut stepped = false;
        if self.sim.seek.is_some() {
            self.sim.advance_seek();
            stepped = true;
        } else if self.scrub.is_some() {
            // Hold the run, and do not catch up on the wait afterwards.
            self.sim.schedule_next_step();
        } else {
            for _ in 0..MAX_STEP_BATCHES_PER_WAKE {
                match self.sim.advance_frame() {
                    true => stepped = true,
                    false => break,
                }
            }
            // Slow motion: every frame shows its own time between the steps.
            let now = Instant::now();
            if now >= self.next_frame_between_steps() && self.sim.advance_between_steps() {
                self.between_steps_at = now;
                stepped = true;
            }
        }
        if stepped {
            self.pending_render = true;
        }
        if self.sim.quantization_scales() != scales {
            self.refresh_grid_encoding();
        }
        let Some(view) = self.window.as_ref() else {
            return;
        };

        if let Some(seek) = self.sim.seek.filter(|seek| seek.hidden) {
            // No frame is drawn meanwhile, so the title is the only progress display.
            // The short jumps while the handle is dragged back would only make it flicker.
            if self.scrub.is_none() {
                view.window.set_title(&format!(
                    "Avalanchers - Recalculating - step {} of {}",
                    self.sim.info.timestep, seek.target
                ));
            }
            event_loop.set_control_flow(ControlFlow::Poll);
            return;
        }

        let playing = self.scrub.is_none() && !self.sim.paused && self.sim.unfinished();
        let active = self.sim.seek.is_some() || playing;
        let render_slot = self.last_render_at + MIN_RENDER_INTERVAL;
        if self.dirty || (self.pending_render && Instant::now() >= render_slot) {
            view.window.request_redraw();
        } else if active || self.pending_render {
            // Sleep until the earlier of the next due step and — only when a
            // frame is waiting — the next render slot; input wakes us earlier.
            let mut wake = self.sim.next_step_at;
            if self.pending_render {
                wake = wake.min(render_slot);
            }
            if playing && self.sim.needs_frames_between_steps() {
                wake = wake.min(self.next_frame_between_steps());
            }
            event_loop.set_control_flow(ControlFlow::WaitUntil(wake.max(Instant::now())));
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
        // An orthophoto download runs on its own thread; wake up to collect it.
        if self.ortho.job.is_some() {
            let poll_at = Instant::now() + ORTHO_POLL_INTERVAL;
            match event_loop.control_flow() {
                ControlFlow::Poll => {}
                ControlFlow::WaitUntil(wake) if wake <= poll_at => {}
                _ => event_loop.set_control_flow(ControlFlow::WaitUntil(poll_at)),
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    // Network-backed loaders (reqwest/hyper) need a Tokio reactor even though the
    // examples drive futures with pollster; a multi-thread runtime runs the IO driver
    // on its worker threads so pollster::block_on can make progress.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");
    let _runtime_guard = runtime.enter();
    // interactive tool: progress messages by default, AVALANCHERS_LOG overrides
    simulation::init_logging_with_default(simulation::LogLevel::Info);

    let mut args = std::env::args().skip(1);
    let settings_path = args.next().unwrap_or_else(|| DEFAULT_SETTINGS.to_string());
    let exaggeration: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let snapshot = std::env::var("LIVE_SIM_SNAPSHOT").ok();
    tracing::debug!(
        "Settings {settings_path}, vertical exaggeration {exaggeration}, snapshot {snapshot:?}"
    );

    let mut settings = Settings::from_json(&settings_path)
        .with_context(|| format!("failed to load settings from {settings_path}"))?;
    apply_panel_defaults(&mut settings);

    let mut sim = start_simulation(settings.clone(), exaggeration)?;

    if let Some(path) = snapshot {
        sim.run_to_completion()?;
        // LIVE_SIM_SNAPSHOT_OVERLAY picks the overlay by its label, e.g.
        // "standing forest cover"; peak flow velocity by default
        let overlay = std::env::var("LIVE_SIM_SNAPSHOT_OVERLAY")
            .ok()
            .and_then(|label| Overlay::ALL.into_iter().find(|o| o.label() == label))
            .unwrap_or(Overlay::PeakFlowVelocity);
        write_snapshot(&sim, overlay, &path)?;
        return Ok(());
    }

    let event_loop = EventLoop::new()?;
    // The viewer switches to WaitUntil dynamically; idle frames cost nothing.
    event_loop.set_control_flow(ControlFlow::Wait);
    event_loop.run_app(&mut Viewer::new(sim, settings))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn avaframe_dir() -> String {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/avaframe").to_string()
    }

    #[test]
    fn discovers_avaframe_cases_by_the_frontend_naming_convention() {
        let dir = avaframe_dir();
        let cases = discover_testcases(&dir);
        assert!(cases.contains(&"avaGar".to_string()));
        assert!(cases.contains(&"avaChannel".to_string()));
        assert!(cases.contains(&"avaFlowPy".to_string()));
        assert!(
            !cases
                .iter()
                .any(|case| case.ends_with(RELEASE_TEXTURE_SUFFIX))
        );
        let mut sorted = cases.clone();
        sorted.sort();
        assert_eq!(cases, sorted, "cases must be sorted for the dropdown");
    }

    #[test]
    fn release_path_is_none_without_a_release_texture() {
        let dir = avaframe_dir();
        let (dem, release) = testcase_paths(&dir, "avaGar");
        assert!(Path::new(&dem).is_file());
        assert!(
            release
                .as_deref()
                .is_some_and(|path| Path::new(path).is_file())
        );
        let (_, release) = testcase_paths(&dir, "avaFlowPy");
        assert!(release.is_none(), "avaFlowPy ships no release texture");
    }

    #[test]
    fn testcase_dir_falls_back_to_data_avaframe() {
        assert_eq!(testcase_dir(&Settings::default()), DEFAULT_TESTCASE_DIR);
        let custom = Settings {
            dem_path: Some("no/such/dir/avaX.png".to_string()),
            ..Settings::default()
        };
        assert_eq!(testcase_dir(&custom), DEFAULT_TESTCASE_DIR);
    }

    #[test]
    fn panel_defaults_match_the_engine_fallbacks() {
        let mut settings = Settings::default();
        apply_panel_defaults(&mut settings);
        let sim_settings = settings.get_sim_settings();
        assert_eq!(sim_settings.density, 200.0);
        assert_eq!(sim_settings.max_steps, 6000);
        assert_eq!(sim_settings.released_particles_per_cell, 8);
        assert_eq!(sim_settings.friction_model, FrictionModel::Voellmy.as_int());
        assert_eq!(sim_settings.min_slope_angle, 28.0);
        assert_eq!(sim_settings.max_slope_angle, 60.0);
    }

    /// The apply-button path: reload the same `Simulation` in place — once with
    /// a different testcase and once with a different model — and keep stepping.
    #[test]
    fn apply_settings_reloads_in_place_across_testcases_and_models() {
        let avaframe = format!("{}/../../data/avaframe", env!("CARGO_MANIFEST_DIR"));
        let mut view = start_simulation(
            Settings {
                dem_path: Some(format!("{avaframe}/avaGar.png")),
                release_areas_path: Some(format!("{avaframe}/avaGarreleaseTexture.png")),
                max_steps: Some(10),
                ..Settings::default()
            },
            1.0,
        )
        .unwrap();
        let first_particle_count = view.particle_count;
        let first_width = view.simulation.dem.width;
        // r^3 = 3 V / (4 pi) with V = total volume / particle count
        let volume = pollster::block_on(view.simulation.get_total_volume()).unwrap();
        let mean_volume = volume / view.particle_count as f32;
        let sphere_volume = 4.0 / 3.0 * std::f32::consts::PI * view.particle_volume_radius.powi(3);
        assert!(
            (sphere_volume - mean_volume).abs() < 1e-3 * mean_volume,
            "particle sphere {sphere_volume} m3 vs particle volume {mean_volume} m3"
        );
        eprintln!("particle sphere radius {} m", view.particle_volume_radius);

        view.apply_settings(&Settings {
            dem_path: Some(format!("{avaframe}/avaParabola.png")),
            release_areas_path: Some(format!("{avaframe}/avaParabolareleaseTexture.png")),
            max_steps: Some(10),
            ..Settings::default()
        })
        .unwrap();
        assert!(
            view.simulation.dem.width != first_width,
            "different testcase should switch the terrain"
        );
        assert_eq!(view.grids.len(), GRID_BUFFERS.len());
        assert_eq!(view.particles.len(), 4);
        assert_eq!(view.particle_count, view.info.number_particles);
        assert!(view.particle_count > 0);

        view.apply_settings(&Settings {
            dem_path: Some(format!("{avaframe}/avaParabola.png")),
            release_areas_path: Some(format!("{avaframe}/avaParabolareleaseTexture.png")),
            sim_model: Some(SimModel::MpmDaC),
            max_steps: Some(10),
            ..Settings::default()
        })
        .unwrap();
        let info = pollster::block_on(view.simulation.run_n_steps(5)).unwrap();
        assert_eq!(info.timestep, 5);
    }

    /// Pausing must hold the timestep, resuming must continue from it, and a
    /// restart must run again even when it was triggered while paused.
    #[test]
    fn pause_holds_the_timestep_until_resumed_or_restarted() {
        let avaframe = avaframe_dir();
        let mut view = start_simulation(
            Settings {
                dem_path: Some(format!("{avaframe}/avaParabola.png")),
                release_areas_path: Some(format!("{avaframe}/avaParabolareleaseTexture.png")),
                max_steps: Some(10),
                ..Settings::default()
            },
            1.0,
        )
        .unwrap();
        view.next_step_at = Instant::now();
        assert!(view.advance_frame());
        let timestep = view.info.timestep;
        assert!(timestep > 0);

        view.toggle_pause();
        // due by the clock, so only the pause can hold the step back
        view.next_step_at = Instant::now();
        assert!(!view.advance_frame());
        assert_eq!(view.info.timestep, timestep);
        assert!(view.unfinished());

        view.toggle_pause();
        view.next_step_at = Instant::now();
        assert!(view.advance_frame());
        assert!(view.info.timestep > timestep);

        view.toggle_pause();
        view.restart().unwrap();
        assert_eq!(view.info.timestep, 0);
        view.next_step_at = Instant::now();
        assert!(view.advance_frame());
    }

    /// In slow motion the frames between two steps must show the time in between
    /// without changing the run, whatever is done with it meanwhile.
    #[test]
    fn frames_between_steps_leave_the_run_unchanged() {
        let avaframe = avaframe_dir();
        let mut view = start_simulation(
            Settings {
                dem_path: Some(format!("{avaframe}/avaParabola.png")),
                release_areas_path: Some(format!("{avaframe}/avaParabolareleaseTexture.png")),
                max_steps: Some(40),
                ..Settings::default()
            },
            1.0,
        )
        .unwrap();
        let state = |view: &SimulationView| {
            [
                BufferName::SimInfo,
                BufferName::ParticlesPosition,
                BufferName::ParticlesVelocity,
                BufferName::GridPeakVelocity,
                BufferName::GridPeakFlowThickness,
            ]
            .map(|name| {
                pollster::block_on(view.simulation.orchestrator().read_buffer::<u32>(name)).unwrap()
            })
        };
        view.step(20);
        let before = state(&view);
        view.step(1);
        let next = state(&view);
        view.step(100);
        let end = state(&view);
        assert!(!view.unfinished());

        view.seek(20).unwrap();
        while view.seek.is_some() {
            view.advance_seek();
        }
        view.sim_speed = 0.25;
        assert!(view.needs_frames_between_steps());
        let (start, dt) = (view.info.elapsed_time, view.info.dt);
        for phase in [0.25, 0.5, 0.75] {
            view.show_between_steps(phase).unwrap();
            assert_eq!(view.info.timestep, 20);
            let shown = (view.shown_info().elapsed_time - start) / dt;
            assert!((shown - phase).abs() < 1e-3, "{shown} instead of {phase}");
            assert!(state(&view) != before && state(&view) != next);
        }

        // pausing keeps the shown state, and resuming continues from its time
        view.toggle_pause();
        assert!(!view.advance_between_steps());
        view.toggle_pause();
        let remaining = (view.next_step_at - Instant::now()).div_duration_f32(view.step_interval());
        assert!((0.1..=0.25).contains(&remaining), "{remaining}");

        // a state saved now is that of the step, not the one on the screen
        view.save_checkpoint();
        view.step(1);
        assert!(view.between.is_none());
        assert!(state(&view) == next, "the next step differs");
        view.seek(20).unwrap();
        assert!(state(&view) == before, "the saved step differs");

        // up to the end, where the time between two steps can already be the last
        while view.unfinished() {
            view.show_between_steps(0.5).unwrap();
            assert!(view.unfinished());
            view.step(1);
        }
        assert!(state(&view) == end, "the end differs");
        assert!(!view.advance_between_steps(), "nothing moves after the end");
    }

    /// Jumping back must reproduce the state the run had at that step, and jumping
    /// past the end must stop there and fix the length of the timeline.
    #[test]
    fn seeking_reproduces_earlier_steps_and_finds_the_end() {
        let avaframe = avaframe_dir();
        let mut view = start_simulation(
            Settings {
                dem_path: Some(format!("{avaframe}/avaParabola.png")),
                release_areas_path: Some(format!("{avaframe}/avaParabolareleaseTexture.png")),
                max_steps: Some(100),
                ..Settings::default()
            },
            1.0,
        )
        .unwrap();
        let arrive = |view: &mut SimulationView| {
            while view.seek.is_some() {
                view.advance_seek();
            }
        };
        let state = |view: &mut SimulationView| {
            let read = |name| {
                pollster::block_on(view.simulation.orchestrator().read_buffer::<u32>(name)).unwrap()
            };
            (
                view.info.timestep,
                view.info.elapsed_time,
                read(BufferName::GridPeakVelocity),
                read(BufferName::GridPeakFlowThickness),
            )
        };

        assert!(!view.seek(40).unwrap(), "forward must not rewind");
        assert_eq!(
            view.seek,
            Some(Seek {
                target: 40,
                hidden: false
            })
        );
        arrive(&mut view);
        let first = state(&mut view);
        assert_eq!(first.0, 40);
        view.seek(50).unwrap();
        arrive(&mut view);
        let checkpointed = state(&mut view);
        view.save_checkpoint();
        view.seek(60).unwrap();
        arrive(&mut view);
        let second = state(&mut view);
        view.seek(70).unwrap();
        arrive(&mut view);
        assert_eq!(view.info.timestep, 70);

        // only the steps from the closest saved state are computed again: the
        // checkpoint at 50 is closer to 60 than the keyframe at 48
        assert!(!view.seek(60).unwrap(), "the buffers are kept");
        assert_eq!(view.info.timestep, 50);
        arrive(&mut view);
        assert!(
            state(&mut view) == second,
            "step 60 differs after going back"
        );
        // the checkpoint itself is there at once
        view.seek(50).unwrap();
        assert_eq!((view.seek, view.info.timestep), (None, 50));
        assert!(state(&mut view) == checkpointed, "step 50 was not restored");

        // before the checkpoint: from a keyframe
        view.toggle_pause();
        view.seek(40).unwrap();
        assert_eq!(view.info.timestep, 32);
        assert!(view.seek.unwrap().hidden);
        arrive(&mut view);
        assert!(state(&mut view) == first, "step 40 differs after rewinding");
        assert!(view.paused, "a jump keeps the run paused");
        assert!(!view.advance_frame());

        view.seek(100).unwrap();
        view.toggle_pause();
        assert!(view.seek.is_none() && view.paused, "pause stops the jump");

        assert_eq!(view.final_step, None);
        view.seek(100).unwrap();
        arrive(&mut view);
        assert!(!view.unfinished());
        let end = view.info.timestep;
        assert_eq!(view.timeline_end(), end);

        // from the finished state back to the start, which needs no steps
        view.seek(0).unwrap();
        assert_eq!((view.seek, view.info.timestep), (None, 0));
        assert_eq!(view.timeline_end(), end, "the known end is kept");

        // without any saved state the run is prepared again
        view.seek(60).unwrap();
        arrive(&mut view);
        view.keyframes.clear();
        view.checkpoint = None;
        assert!(view.seek(40).unwrap(), "the buffers are replaced");
        arrive(&mut view);
        assert!(state(&mut view) == first, "step 40 differs after rewinding");
    }

    /// The keyframes must cover the whole run from step 0 within their memory, also
    /// after going back and computing steps again.
    #[test]
    fn keyframes_cover_the_run_within_their_memory() {
        let avaframe = avaframe_dir();
        let mut view = start_simulation(
            Settings {
                dem_path: Some(format!("{avaframe}/avaParabola.png")),
                release_areas_path: Some(format!("{avaframe}/avaParabolareleaseTexture.png")),
                max_steps: Some(300),
                ..Settings::default()
            },
            1.0,
        )
        .unwrap();
        let steps = |view: &SimulationView| -> Vec<u32> {
            view.keyframes.iter().map(Checkpoint::timestep).collect()
        };
        let go_to = |view: &mut SimulationView, target| {
            view.seek(target).unwrap();
            while view.seek.is_some() {
                view.advance_seek();
            }
            assert_eq!(view.info.timestep, target);
        };
        assert_eq!(steps(&view), [0]);
        let size = view.keyframes[0].size();
        assert!(size > 0);
        view.keyframe_memory = 5 * size;

        go_to(&mut view, 70);
        assert_eq!(steps(&view), [0, 16, 32, 48, 64]);
        go_to(&mut view, 80);
        assert_eq!(
            (steps(&view), view.keyframe_interval),
            (vec![0, 32, 64], 32)
        );
        go_to(&mut view, 200);
        assert_eq!(
            (steps(&view), view.keyframe_interval),
            (vec![0, 64, 128, 192], 64)
        );

        // the known steps are not saved again
        go_to(&mut view, 10);
        go_to(&mut view, 199);
        view.restart().unwrap();
        assert_eq!(steps(&view), [0, 64, 128, 192]);
    }

    /// Dragging must hold the handle and jump once on release, but neither a plain
    /// click on the handle nor a slightly shaky hand may send the run back.
    #[test]
    fn timeline_jumps_on_release_but_ignores_jitter() {
        let ctx = egui::Context::default();
        let row = std::cell::Cell::new(egui::Rect::NOTHING);
        let scrub = std::cell::Cell::new(None::<Scrub>);
        let pass = |events: Vec<egui::Event>, timestep: u32| {
            let mut target = None;
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(400.0, 200.0),
                    )),
                    events,
                    ..egui::RawInput::default()
                },
                |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let mut held = scrub.get();
                        let response = ui.scope(|ui| timeline_slider(ui, timestep, 500, &mut held));
                        row.set(response.response.rect);
                        // egui may lay a frame out twice
                        target = target.or(response.inner);
                        scrub.set(held);
                    });
                },
            );
            output.textures_delta.clear();
            target
        };
        let at = |x: f32| egui::pos2(row.get().left() + x, row.get().center().y);
        let moved = |x: f32| egui::Event::PointerMoved(at(x));
        let button = |x: f32, pressed| egui::Event::PointerButton {
            pos: at(x),
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        };
        let position = || scrub.get().expect("the handle is held").position;

        assert_eq!(pass(vec![], 250), None);
        // playback moves the handle without asking for a jump
        assert_eq!(pass(vec![moved(90.0)], 251), None);
        assert_eq!(pass(vec![], 250), None);

        // grab the handle a little off its middle and let go again
        for offset in [-5.0, 5.0] {
            pass(vec![moved(90.0 + offset)], 250);
            assert_eq!(pass(vec![button(90.0 + offset, true)], 250), None);
            assert!(!scrub.get().unwrap().moved, "{offset} is still a click");
            assert_eq!(pass(vec![button(90.0 + offset, false)], 250), None);
            assert_eq!(scrub.get(), None);
        }

        // drag forward: the run follows, and the hand shakes back at the end
        pass(vec![moved(90.0)], 250);
        pass(vec![button(90.0, true)], 250);
        assert_eq!(pass(vec![moved(140.0)], 250), None);
        assert!(scrub.get().unwrap().moved);
        let reached = position();
        assert!((350..450).contains(&reached), "{reached}");
        assert_eq!(pass(vec![moved(137.0)], reached), None);
        assert!(position() < reached);
        assert_eq!(pass(vec![button(137.0, false)], reached), None);

        // released before the run got there: carry on to the target
        pass(vec![button(137.0, true)], 250);
        let target = position();
        assert_eq!(pass(vec![button(137.0, false)], 300), Some(target));
        assert_eq!(pass(vec![], 300), None, "one jump per release");

        // a deliberate drag back: from the dead zone on, the run follows every step
        pass(vec![button(140.0, true)], reached);
        pass(vec![moved(135.0)], reached);
        assert!(!scrub.get().unwrap().backward, "still in the dead zone");
        pass(vec![moved(50.0)], reached);
        assert!(scrub.get().unwrap().backward);
        let target = position();
        assert!(target < 200, "{target}");
        pass(vec![moved(49.0)], target);
        assert!(scrub.get().unwrap().backward && position() < target);
        // the run is at the handle: nothing is left to do on release
        let target = position();
        assert_eq!(pass(vec![button(49.0, false)], target), None);

        // released before the run got back
        pass(vec![button(140.0, true)], reached);
        pass(vec![moved(50.0)], reached);
        let target = position();
        assert_eq!(pass(vec![button(50.0, false)], reached), Some(target));

        // turning around ends the drag back, and the dead zone applies again
        pass(vec![button(140.0, true)], reached);
        pass(vec![moved(50.0)], reached);
        let target = position();
        pass(vec![moved(60.0)], target);
        assert!(!scrub.get().unwrap().backward);
        let turned = position();
        pass(vec![moved(58.0)], turned);
        assert!(!scrub.get().unwrap().backward);
        assert_eq!(pass(vec![button(58.0, false)], turned), None);

        // the arrow keys move by single steps, without a dead zone
        let left = vec![key_press(egui::Key::ArrowLeft)];
        assert_eq!(pass(left, turned), Some(turned - 1));
    }

    /// Clicking the info icon must list every shortcut until it is clicked again,
    /// and egui must stop asking for repaints so that an idle viewer stays idle.
    #[test]
    fn info_icon_toggles_the_shortcut_list() {
        fn texts(shape: &egui::Shape, out: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(text) => out.push(text.galley.text().to_owned()),
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| texts(s, out)),
                _ => {}
            }
        }
        let ctx = egui::Context::default();
        let icon = std::cell::Cell::new(egui::Rect::NOTHING);
        let open = std::cell::Cell::new(false);
        let time = std::cell::Cell::new(0.0);
        let pass = |events: Vec<egui::Event>| {
            time.set(time.get() + 0.1);
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1200.0, 800.0),
                    )),
                    time: Some(time.get()),
                    events,
                    ..egui::RawInput::default()
                },
                |ui| {
                    // the panel sits on the right, as in the viewer
                    egui::Window::new("panel")
                        .fixed_pos(egui::pos2(900.0, 16.0))
                        .show(ui.ctx(), |ui| {
                            let mut is_open = open.get();
                            icon.set(ui.scope(|ui| shortcut_info(ui, &mut is_open)).response.rect);
                            open.set(is_open);
                        });
                },
            );
            output.textures_delta.clear();
            let mut found = Vec::new();
            for clipped in &output.shapes {
                texts(&clipped.shape, &mut found);
            }
            let delay = output.viewport_output[&egui::ViewportId::ROOT].repaint_delay;
            (found, !delay.is_zero())
        };
        // Without further input: only the repaints egui asks for.
        let settle = || {
            (0..20)
                .map(|_| pass(vec![]))
                .find(|(_, idle)| *idle)
                .expect("egui keeps asking for repaints")
                .0
        };
        let click = || {
            let pos = icon.get().center();
            let button = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::default(),
            };
            pass(vec![egui::Event::PointerMoved(pos)]);
            pass(vec![button(true)]);
            pass(vec![button(false)]);
            // the list must not depend on the pointer staying on the icon
            pass(vec![egui::Event::PointerMoved(egui::pos2(5.0, 700.0))]);
        };
        let listed = |found: &[String], text: &str| found.iter().any(|t| t == text);

        let found = settle();
        assert!(!listed(&found, "Space"), "the list starts closed");

        click();
        let found = settle();
        assert!(open.get());
        for (keys, action) in SHORTCUTS {
            assert!(listed(&found, keys), "{keys} is missing");
            assert!(listed(&found, action), "{action} is missing");
        }
        let list = ctx
            .memory(|mem| mem.area_rect(egui::Id::new("shortcuts_window")))
            .unwrap();
        assert_eq!(list.min, egui::pos2(16.0, 16.0), "not at the left edge");

        click();
        let found = settle();
        assert!(!open.get());
        assert!(!listed(&found, "Space"), "the second click closes the list");
    }

    /// Clicking a slider or its label must focus it, a focused slider must
    /// fine-tune by the configured step with the arrow keys, and double-clicking
    /// the label must reset the value to the default — driven through the real
    /// `f32_slider` helper with synthetic input, headless.
    #[test]
    fn slider_focuses_on_click_and_fine_tunes_with_arrow_keys() {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 200.0));
        let (default, step) = (1.0_f32, 0.5_f32);
        let value = std::cell::Cell::new(Some(6.0_f32));
        let slider_id = std::cell::Cell::new(egui::Id::NULL);
        let slider_rect = std::cell::Cell::new(egui::Rect::ZERO);
        let label_rect = std::cell::Cell::new(egui::Rect::ZERO);

        let pass = |events: Vec<egui::Event>, time: f64| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    time: Some(time),
                    screen_rect: Some(screen),
                    events,
                    ..egui::RawInput::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let mut draft = value.get();
                        let (slider, label) =
                            f32_slider(ui, "v", default, &mut draft, 0.0..=10.0, step);
                        value.set(draft);
                        slider_id.set(slider.id);
                        slider_rect.set(slider.rect);
                        label_rect.set(label.rect);
                    });
                },
            );
            // epaint panics on drop if deltas are left unhandled.
            output.textures_delta.clear();
        };

        // Layout pass, then a click on the slider: the drag must focus it.
        pass(vec![], 0.0);
        assert!(slider_rect.get().width() > 0.0, "slider must be laid out");
        assert!(label_rect.get().width() > 0.0, "label must be laid out");
        let click = slider_rect.get().center();
        pass(
            vec![
                egui::Event::PointerMoved(click),
                egui::Event::PointerButton {
                    pos: click,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
            0.1,
        );
        pass(
            vec![egui::Event::PointerButton {
                pos: click,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
            0.2,
        );
        assert_eq!(
            ctx.memory(|memory| memory.focused()),
            Some(slider_id.get()),
            "clicking a slider must give it keyboard focus"
        );

        let before = value.get();
        pass(vec![key_press(egui::Key::ArrowRight)], 0.3);
        let after_right = value.get();
        assert_eq!(after_right, before.map(|v| v + step));
        pass(vec![key_press(egui::Key::ArrowLeft)], 0.4);
        assert_eq!(value.get(), before, "ArrowLeft must undo the step");

        // A double click on the label (two clicks inside the double-click
        // window) resets the value to the default.
        let label_center = label_rect.get().center();
        let button = |pos: egui::Pos2, pressed: bool| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        };
        pass(vec![egui::Event::PointerMoved(label_center)], 0.5);
        pass(vec![button(label_center, true)], 0.6);
        pass(vec![button(label_center, false)], 0.7);
        pass(vec![button(label_center, true)], 0.8);
        pass(vec![button(label_center, false)], 0.9);
        assert_eq!(value.get(), Some(default), "double click must reset");
        assert_eq!(
            ctx.memory(|memory| memory.focused()),
            Some(slider_id.get()),
            "the reset slider stays focused"
        );
        pass(vec![key_press(egui::Key::ArrowRight)], 1.0);
        assert_eq!(value.get(), Some(default + step));
    }

    fn key_press(key: egui::Key) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::default(),
        }
    }
}
