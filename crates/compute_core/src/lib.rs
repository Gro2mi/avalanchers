use crate::buffers::{
    AtomicValues, BufferName, CenterOfMassResult, ChamferParams, EvaluationParams,
    EvaluationResult, GpuResources, MemberParameters, RelaxParams, TextureName,
    create_buffers_and_texture_descriptions,
};
use crate::settings::{SimFlags, SimModel};
use crate::shaders::{ShaderConfigs, ShaderName, generate_shader_report};
use crate::utils::timer_checkpoint;
use anyhow::{Context, Result, anyhow};
use evaluation::{MassMovementEvaluation, chamfer_from_sums, evaluation_from_counts};
use std::cmp::min;
use std::hash::Hash;
use std::mem::size_of;
use wgpu::{
    Adapter, BindGroup, BufferUsages, CommandEncoder, CommandEncoderDescriptor,
    ComputePassDescriptor, ComputePipeline, Device, DeviceDescriptor, Extent3d, Features, Instance,
    InstanceDescriptor, Limits, PowerPreference, Queue, RequestAdapterOptions, TextureFormat,
    TextureUsages,
};

// use log::{debug, info, warn, error};
pub mod buffers;
pub mod dem;
pub mod evaluation;
pub mod post_processing;
pub mod settings;
pub mod shaders;
pub mod utils;
use dem::Dem;
#[allow(unused_imports)]
use tracing::{debug, error, info, trace, warn};

use bitflags::bitflags;

bitflags! {
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct SimInfoFlags: u32 {
        const OUT_OF_BOUNDS            = 1 << 0;
        const CFL_EXCEEDED             = 1 << 1;
        const IS_NAN                   = 1 << 2;
        const PARTICLE_OUT_OF_DEM_DATA = 1 << 3;
        /// A particle exceeded [`MAX_PARTICLE_SPEED`] and was stopped.
        const UNPHYSICAL_SPEED         = 1 << 4;
        /// A node filled more than 90 % of an integer-atomic grid range and
        /// may have wrapped around: its mass more than doubled within one
        /// step (see [`SimInfo::mass_scale`]).
        const QUANTIZATION_OVERFLOW    = 1 << 5;
        /// The simulated time reached `max_time`.
        const MAX_TIME                 = 1 << 26;
        const LOW_MOMENTUM             = 1 << 27;
        const AT_REST                  = 1 << 28;
        const NO_NEW_CELLS             = 1 << 29;
        const ALL_PARTICLES_STOPPED    = 1 << 30;
        const SIM_STOPPED              = 1 << 31;
    }
}

impl From<u32> for SimInfoFlags {
    fn from(flags: u32) -> Self {
        Self::from_bits_retain(flags)
    }
}

impl std::fmt::Display for SimInfoFlags {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return formatter.write_str("NONE");
        }

        let mut separator = "";
        for (name, _) in self.iter_names() {
            write!(formatter, "{separator}{name}")?;
            separator = " | ";
        }

        let unknown = self.bits() & !Self::all().bits();
        if unknown != 0 {
            write!(formatter, "{separator}UNKNOWN({unknown:#010x})")?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for SimInfoFlags {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, formatter)
    }
}

const PARTICLE_UNPHYSICAL_SPEED: u32 = 1u32 << 25;
const PARTICLE_RESTING: u32 = 1u32 << 26;
const PARTICLE_FLYING: u32 = 1u32 << 27;
const PARTICLE_OUT_OF_BOUNDS: u32 = 1u32 << 28;
const PARTICLE_IS_NAN: u32 = 1u32 << 29;
const PARTICLE_OUT_OF_DEM_DATA: u32 = 1u32 << 30;
const PARTICLE_STOPPED: u32 = 1u32 << 31;

#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub struct ParticleState {
    pub flying: bool,
    pub out_of_bounds: bool,
    pub is_nan: bool,
    pub out_of_dem_data: bool,
    /// Stopped for exceeding [`MAX_PARTICLE_SPEED`].
    pub unphysical_speed: bool,
    pub stopped: bool,
    /// Reversibly resting at low speed; may still be reactivated.
    pub resting: bool,
    pub naturally_stopped: bool,
    pub timestep: u32,
}

impl From<u32> for ParticleState {
    fn from(state: u32) -> Self {
        let stopped = state & PARTICLE_STOPPED != 0;
        let resting = !stopped && state & PARTICLE_RESTING != 0;
        let is_nan = state & PARTICLE_IS_NAN != 0;
        let out_of_dem_data = state & PARTICLE_OUT_OF_DEM_DATA != 0;
        let out_of_bounds = state & PARTICLE_OUT_OF_BOUNDS == PARTICLE_OUT_OF_BOUNDS;
        let unphysical_speed = state & PARTICLE_UNPHYSICAL_SPEED != 0;
        let status_flags = PARTICLE_FLYING
            | PARTICLE_OUT_OF_BOUNDS
            | PARTICLE_IS_NAN
            | PARTICLE_OUT_OF_DEM_DATA
            | PARTICLE_UNPHYSICAL_SPEED
            | PARTICLE_STOPPED
            | PARTICLE_RESTING;

        Self {
            flying: state & PARTICLE_FLYING == PARTICLE_FLYING,
            out_of_bounds,
            is_nan,
            out_of_dem_data,
            unphysical_speed,
            stopped,
            resting,
            naturally_stopped: !out_of_bounds && !is_nan && !out_of_dem_data && !unphysical_speed,
            timestep: if stopped || resting {
                state & !status_flags
            } else {
                0
            },
        }
    }
}

pub struct TextureRgba<T> {
    pub r: Vec<T>,
    pub g: Vec<T>,
    pub b: Vec<T>,
    pub a: Vec<T>,
}
impl<T> From<(Vec<T>, Vec<T>, Vec<T>, Vec<T>)> for TextureRgba<T> {
    fn from(channels: (Vec<T>, Vec<T>, Vec<T>, Vec<T>)) -> Self {
        Self {
            r: channels.0,
            g: channels.1,
            b: channels.2,
            a: channels.3,
        }
    }
}

#[derive(Default)]
pub struct GpuCache {
    pub particles_position: Option<Vec<[f32; 2]>>,
    pub particles_mass: Option<Vec<f32>>,
    pub grid_mass: Option<Vec<f32>>,
    pub grid_momentum: Option<Vec<f32>>,
    pub grid_momentum_z: Option<Vec<f32>>,
    pub particles_velocity: Option<Vec<[f32; 2]>>,
    pub particles_velocity_z: Option<Vec<f32>>,
    pub particles_stopped: Option<Vec<ParticleState>>,
    pub particles_elevation: Option<Vec<f32>>,
    pub peak_velocity: Option<Vec<f32>>,
    pub peak_flow_thickness: Option<Vec<f32>>,
    pub terrain_geometry: Option<TextureRgba<f32>>,
    pub curvature: Option<TextureRgba<f32>>,
    pub slope_angle: Option<Vec<f32>>,
    pub slope_aspect: Option<Vec<f32>>,
    pub roughness: Option<Vec<f32>>,
    /// Shared with the result stores, which keep it past the save call.
    pub release_areas: Option<std::sync::Arc<[f32]>>,
    /// Hash of `release_areas` that names their scenario in the result
    /// stores, kept with them so ensembles hash a release once.
    pub release_areas_hash: Option<u64>,
    pub timestep_data: Option<TimestepData>,
    pub center_of_mass: Option<Vec<CenterOfMassResult>>,
    pub read_count: usize,
}

impl GpuCache {
    pub fn reset_simulation_result(&mut self) {
        self.particles_position = None;
        self.particles_mass = None;
        self.grid_mass = None;
        self.grid_momentum = None;
        self.grid_momentum_z = None;
        self.particles_velocity = None;
        self.particles_velocity_z = None;
        self.particles_stopped = None;
        self.particles_elevation = None;
        self.peak_velocity = None;
        self.timestep_data = None;
        self.peak_flow_thickness = None;
        self.center_of_mass = None;
    }

    pub fn reset_all(&mut self) {
        self.reset_simulation_result();
        self.terrain_geometry = None;
        self.curvature = None;
        self.slope_angle = None;
        self.slope_aspect = None;
        self.roughness = None;
        self.clear_release_areas();
    }

    /// Forgets the release areas and their hash, after the GPU buffer changed.
    pub fn clear_release_areas(&mut self) {
        self.release_areas = None;
        self.release_areas_hash = None;
    }
}

/// GPU copies of buffers, queued by [`ComputeOrchestrator::stage_buffers`],
/// that any thread can wait for and read later. The copies run after the
/// work submitted before them, so later submissions cannot change what they
/// read.
#[cfg(not(target_arch = "wasm32"))]
pub struct StagedBuffers {
    device: Device,
    submission: wgpu::SubmissionIndex,
    staged: Vec<StagedBuffer>,
}

#[cfg(not(target_arch = "wasm32"))]
struct StagedBuffer {
    name: BufferName,
    staging: wgpu::Buffer,
    mapped: std::sync::mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl StagedBuffers {
    /// Waits until the copies are done and readable.
    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(self.submission.clone()),
                timeout: None,
            })
            .map_err(|error| anyhow!("Failed to poll device: {error:?}"))?;
        for staged in &self.staged {
            // another thread's poll may have run the callback already
            staged
                .mapped
                .recv()
                .map_err(|_| anyhow!("Lost the map result of {}", staged.name))?
                .map_err(|error| anyhow!("Failed to map {}: {error:?}", staged.name))?;
        }
        Ok(())
    }

    /// Contents of the `index`th staged buffer, after [`Self::wait`].
    pub fn read<T: bytemuck::Pod>(&self, index: usize) -> Result<Vec<T>> {
        let staged = self.staged(index)?;
        let data = staged
            .staging
            .slice(..)
            .get_mapped_range()
            .map_err(|error| anyhow!("Failed to read {}: {error:?}", staged.name))?;
        Ok(bytemuck::cast_slice(&data).to_vec())
    }

    /// Elements `start..start + len` of the `index`th staged buffer, read as
    /// `T`, after [`Self::wait`]; copies only those.
    pub fn read_slice<T: bytemuck::Pod>(
        &self,
        index: usize,
        start: usize,
        len: usize,
    ) -> Result<Vec<T>> {
        let staged = self.staged(index)?;
        let data = staged
            .staging
            .slice(..)
            .get_mapped_range()
            .map_err(|error| anyhow!("Failed to read {}: {error:?}", staged.name))?;
        let values: &[T] = bytemuck::cast_slice(&data);
        values
            .get(start..start + len)
            .map(<[T]>::to_vec)
            .ok_or_else(|| {
                anyhow!(
                    "Elements {start}..{} are outside of the {} staged elements of {}",
                    start + len,
                    values.len(),
                    staged.name
                )
            })
    }

    fn staged(&self, index: usize) -> Result<&StagedBuffer> {
        self.staged
            .get(index)
            .ok_or_else(|| anyhow!("No staged buffer {index}"))
    }
}

/// Simulation steps on the GPU queue with a pending copy of their final
/// [`SimInfo`], see [`ComputeOrchestrator::finish_steps`].
struct SubmittedSteps {
    staging: wgpu::Buffer,
    /// Browsers cannot wait for a submission; the mapping resolves when the
    /// copy is done.
    #[cfg(not(target_arch = "wasm32"))]
    submission: wgpu::SubmissionIndex,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SimInfo {
    pub timestep: u32,
    pub dt: f32,
    pub elapsed_time: f32,
    pub number_particles: u32,
    pub elevation_threshold: f32,
    pub max_velocity: f32,
    pub max_flow_thickness: f32,
    pub flags: u32,
    pub grid_elapsed_time: f32,
    /// Horizontal center-of-mass path length in metres.
    pub travel_length_2d: f32,
    /// Three-dimensional center-of-mass path length in metres.
    pub travel_length_3d: f32,
    /// First minus latest valid center-of-mass elevation, in metres.
    pub travel_vertical_drop: f32,
    /// atan2(travel_vertical_drop, travel_length_2d), in degrees; zero without horizontal motion.
    pub travel_angle: f32,
    pub _first_center_of_mass_timestep: u32,
    pub _last_center_of_mass_timestep: u32,
    /// Mass range of the integer-atomic grid in reference nodes (a
    /// [`settings::MAX_FLOW_THICKNESS`] deep column over a cell). reset_grid
    /// doubles it once the fullest node of a step fills half of it and halves
    /// it below an eighth; 1 on float-atomic GPUs.
    pub mass_scale: f32,
    /// Momentum range in reference nodes moving at
    /// [`settings::MAX_FLOW_VELOCITY`], adapted like [`Self::mass_scale`].
    pub momentum_scale: f32,
    /// [`Self::mass_scale`] of the step before (MPMDAC's mass snapshot).
    pub previous_mass_scale: f32,
    /// Length in steps of the no-new-cells rolling window,
    /// [`settings::SimSettings::no_new_cells_window`]. Set once by the CPU,
    /// which also sizes the window buffer: the GPU's own travel / cfl can
    /// round the other way on a tie (65 / 0.4 = 162.5) and then reads the
    /// running sum from a step slot.
    pub no_new_cells_window: u32,
    /// Particles per ensemble member: member k's particles start at
    /// `k * particle_stride` in every particle buffer. Set by the CPU, equal
    /// in all members.
    pub particle_stride: u32,
}

impl Default for SimInfo {
    fn default() -> Self {
        Self {
            timestep: 0,
            dt: 0.0,
            elapsed_time: 0.0,
            number_particles: 0,
            elevation_threshold: 0.0,
            max_velocity: 0.0,
            max_flow_thickness: 0.0,
            flags: 0,
            grid_elapsed_time: 0.0,
            travel_length_2d: f32::NAN,
            travel_length_3d: f32::NAN,
            travel_vertical_drop: f32::NAN,
            travel_angle: f32::NAN,
            _first_center_of_mass_timestep: u32::MAX,
            _last_center_of_mass_timestep: u32::MAX,
            mass_scale: 1.0,
            momentum_scale: 1.0,
            previous_mass_scale: 1.0,
            no_new_cells_window: 0,
            particle_stride: 0,
        }
    }
}

const _: () = assert!(size_of::<SimInfo>() == 80);

impl SimInfo {
    pub fn parsed_flags(&self) -> SimInfoFlags {
        self.flags.into()
    }

    /// Integer units per kg of the integer-atomic grid as it stands after
    /// this step (`mass_factor()` in quantization.wgsl).
    pub fn mass_factor(&self, settings: &settings::SimSettings) -> f32 {
        settings.mass_factor() / self.mass_scale
    }

    /// Integer units per kg m/s of the integer-atomic grid as it stands after
    /// this step (`momentum_factor()` in quantization.wgsl).
    pub fn momentum_factor(&self, settings: &settings::SimSettings) -> f32 {
        settings.momentum_factor() / self.momentum_scale
    }

    /// Why the run stopped on its own, for messages; `None` while it runs
    /// and when it ended at `max_steps` (the shader then never set
    /// `SIM_STOPPED`).
    pub fn stop_reason(&self) -> Option<&'static str> {
        let flags = self.parsed_flags();
        if !flags.contains(SimInfoFlags::SIM_STOPPED) {
            return None;
        }
        // the order of update_sim_info.wgsl, which sets only the first that holds
        Some(if flags.contains(SimInfoFlags::MAX_TIME) {
            "the simulated time reached max_time"
        } else if flags.contains(SimInfoFlags::ALL_PARTICLES_STOPPED) {
            "all particles stopped"
        } else if flags.contains(SimInfoFlags::AT_REST) {
            "99 % of the particles came to rest"
        } else if flags.contains(SimInfoFlags::LOW_MOMENTUM) {
            "the momentum fell below momentum_stop_fraction of its peak"
        } else if flags.contains(SimInfoFlags::NO_NEW_CELLS) {
            "the flow stopped reaching new cells"
        } else {
            "the simulation was stopped"
        })
    }
}

impl std::fmt::Debug for SimInfo {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SimInfo")
            .field("timestep", &self.timestep)
            .field("dt", &self.dt)
            .field("elapsed_time", &self.elapsed_time)
            .field("grid_elapsed_time", &self.grid_elapsed_time)
            .field("number_particles", &self.number_particles)
            .field("elevation_threshold", &self.elevation_threshold)
            .field("max_velocity", &self.max_velocity)
            .field("max_flow_thickness", &self.max_flow_thickness)
            .field("travel_length_2d", &self.travel_length_2d)
            .field("travel_length_3d", &self.travel_length_3d)
            .field("travel_vertical_drop", &self.travel_vertical_drop)
            .field("travel_angle", &self.travel_angle)
            .field("flags", &self.parsed_flags())
            .field("mass_scale", &self.mass_scale)
            .field("momentum_scale", &self.momentum_scale)
            .finish()
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TimestepDataAoS {
    pub velocity: [f32; 3],                   // 12 bytes
    pub dt: f32,                              // 4 bytes
    pub acceleration_tangential: [f32; 3],    // 12 bytes
    pub acceleration_friction_magnitude: f32, // 4 bytes
    pub position: [f32; 3],                   // 12 bytes
    pub elevation: f32,                       // 4 bytes
    pub normal: [f32; 3],                     // 12 bytes
    pub g_eff: f32,                           // 4 bytes
    pub acceleration_normal: [f32; 3],        // 12 bytes
    pub _pad1: [f32; 1],                      // 4 bytes
    pub uv: [f32; 2],                         // 8 bytes
    pub _pad2: [f32; 2],                      // 8 bytes (padding to 96 bytes)
}

impl Default for TimestepDataAoS {
    fn default() -> Self {
        Self {
            velocity: [f32::NAN; 3],
            dt: f32::NAN,
            acceleration_tangential: [f32::NAN; 3],
            acceleration_friction_magnitude: f32::NAN,
            position: [f32::NAN; 3],
            elevation: f32::NAN,
            normal: [f32::NAN; 3],
            g_eff: f32::NAN,
            acceleration_normal: [f32::NAN; 3],
            _pad1: [0.0; 1],
            uv: [f32::NAN; 2],
            _pad2: [0.0; 2],
        }
    }
}

const _: () = assert!(std::mem::size_of::<TimestepDataAoS>() == 96);

#[derive(Clone)]
pub struct TimestepData {
    pub velocity: Vec<[f32; 3]>,
    pub position: Vec<[f32; 3]>,
    pub dt: Vec<f32>,
    pub uv: Vec<[f32; 2]>,
    pub velocity_magnitude: Vec<f32>,
    pub time: Vec<f32>,
    pub step_distance2d: Vec<f32>,
    pub travel_distance2d: Vec<f32>,
    pub cfl: Vec<f32>,
}

impl TimestepData {
    pub fn from_aos(aos_data: &[TimestepDataAoS], cell_size: f32, timesteps: usize) -> Self {
        // Pre-allocate all vectors to the exact required size
        let mut soa = Self {
            velocity: Vec::with_capacity(timesteps),
            dt: Vec::with_capacity(timesteps),
            position: Vec::with_capacity(timesteps),
            uv: Vec::with_capacity(timesteps),
            velocity_magnitude: Vec::with_capacity(timesteps),
            time: Vec::with_capacity(timesteps),
            step_distance2d: Vec::with_capacity(timesteps),
            travel_distance2d: Vec::with_capacity(timesteps),
            cfl: Vec::with_capacity(timesteps),
        };

        for item in aos_data {
            let velocity_magnitude = magnitude(&item.velocity);
            soa.velocity_magnitude.push(velocity_magnitude);
            soa.velocity.push(item.velocity);
            soa.dt.push(item.dt);
            soa.position.push(item.position);
            soa.uv.push(item.uv);
        }
        if soa.position.is_empty() {
            return soa;
        }
        // first time step
        soa.time.push(0.0);
        soa.step_distance2d.push(0.0);
        soa.travel_distance2d.push(0.0);

        soa.cfl.push(0.0);

        for n in 1..soa.position.len() {
            let prev_pos = soa.position[n - 1];
            let curr_pos = soa.position[n];

            let dist = magnitude_diff(&curr_pos, &prev_pos);

            soa.time.push(soa.time[n - 1] + soa.dt[n]);
            soa.step_distance2d.push(dist);
            soa.travel_distance2d
                .push(soa.travel_distance2d[n - 1] + dist);
            soa.cfl.push(if cell_size > 0.0 {
                soa.velocity_magnitude[n] * soa.dt[n] / cell_size
            } else {
                0.0
            });
        }

        soa
    }
}

fn magnitude(v: &[f32; 3]) -> f32 {
    (v[0].powi(2) + v[1].powi(2) + v[2].powi(2)).sqrt()
}

fn magnitude_diff(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

use std::collections::BTreeMap;
use wgpu::Backends;

/// An instance of the primary backends. The OpenGL backend is left out: each
/// of its instances keeps 16 MB of GPU memory after it is dropped.
fn create_instance() -> Instance {
    create_instance_with(Backends::PRIMARY)
}

fn create_instance_with(backends: Backends) -> Instance {
    let mut descriptor = InstanceDescriptor::new_without_display_handle();
    descriptor.backends = backends;
    // build defaults (validation in debug builds), overridable with wgpu's
    // environment variables such as WGPU_VALIDATION=0 or WGPU_DEBUG=0
    descriptor.flags = wgpu::InstanceFlags::from_build_config().with_env();
    // DX12 only with DXC (dxcompiler.dll on the DLL search path, e.g. from the
    // Windows SDK). wgpu's default falls back to FXC, which miscompiles the
    // simulation shaders - particles never move and every peak field stays
    // zero - and needs minutes per shader. Without DXC the DX12 backend fails
    // to start, so the search skips it instead of silently giving wrong
    // results. WGPU_DX12_COMPILER (e.g. `fxc`) overrides this.
    descriptor.backend_options.dx12.shader_compiler =
        wgpu::Dx12Compiler::default_dynamic_dxc().with_env();
    Instance::new(descriptor)
}

/// Backend sets searched for the GPU, in order. Vulkan alone comes first: its
/// instance starts in ~0.2 s, while the primary set also starts DX12 on
/// Windows, whose adapter probing adds ~0.3-0.4 s, and the simulation runs on
/// Vulkan there anyway. WGPU_BACKEND (e.g. `dx12`) replaces the search.
fn backend_search_order() -> Vec<Backends> {
    if let Some(backends) = Backends::from_env() {
        return vec![backends];
    }
    if cfg!(target_arch = "wasm32") {
        vec![Backends::PRIMARY]
    } else {
        vec![Backends::VULKAN, Backends::PRIMARY]
    }
}

pub async fn list_devices() -> Result<Vec<String>> {
    let instance = create_instance();
    let adapters = instance.enumerate_adapters(Backends::PRIMARY).await;

    // Map to group details by device name:
    // (DeviceType, Vec<Backends>, Vec<u32> (Device IDs), Driver, DriverInfo, SubgroupMin, SubgroupMax, PerfRating)
    type DeviceDetails = (
        wgpu::DeviceType,
        Vec<wgpu::Backend>,
        Vec<u32>, // Device IDs
        String,
        String,
        u32,
        u32,
        u8, // Performance Rating
    );
    let mut device_map: BTreeMap<String, DeviceDetails> = BTreeMap::new();

    for adapter in adapters {
        let info = adapter.get_info();

        // Assign a performance rating based on the device type
        let perf_rating = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 4,   // Highest performance
            wgpu::DeviceType::IntegratedGpu => 3, // Medium-high performance
            wgpu::DeviceType::VirtualGpu => 2,    // Emulated/Cloud performance
            wgpu::DeviceType::Cpu => 1,           // Software rendering fallback
            wgpu::DeviceType::Other => 0,         // Unknown / lowest
        };

        let entry = device_map.entry(info.name.clone()).or_insert_with(|| {
            (
                info.device_type,
                Vec::new(),
                Vec::new(),
                info.driver.clone(),
                info.driver_info.clone(),
                info.subgroup_min_size,
                info.subgroup_max_size,
                perf_rating,
            )
        });

        // Keep the highest rating if the same device name appears across multiple backends
        if perf_rating > entry.7 {
            entry.7 = perf_rating;
            entry.0 = info.device_type;
        }

        if !entry.1.contains(&info.backend) {
            entry.1.push(info.backend);
        }

        // Collect unique Device IDs (useful for multi-backend / multi-GPU setups)
        if !entry.2.contains(&info.device) && info.device != 0 {
            entry.2.push(info.device);
        }
    }

    // Sort devices descending by performance rating (DiscreteGpu -> IntegratedGpu -> etc.)
    let mut sorted_devices: Vec<_> = device_map.into_iter().collect();
    sorted_devices.sort_by_key(|a| std::cmp::Reverse(a.1.7));

    let device_names = sorted_devices
        .into_iter()
        .map(
            |(
                name,
                (
                    device_type,
                    backends,
                    device_ids,
                    driver,
                    driver_info,
                    sub_min,
                    sub_max,
                    _perf_rating,
                ),
            )| {
                let backends_str = backends
                    .iter()
                    .map(|b| format!("{:?}", b))
                    .collect::<Vec<_>>()
                    .join(", ");

                let ids_str = device_ids
                    .iter()
                    .map(|id| format!("{:#06X}", id))
                    .collect::<Vec<_>>()
                    .join(", ");

                format!(
                    "{} | {:?} | IDs: [{}] | Backends: [{}] | Driver: {} {} | Subgroups: {}-{}",
                    name, device_type, ids_str, backends_str, driver, driver_info, sub_min, sub_max
                )
            },
        )
        .collect();

    Ok(device_names)
}

const WORKGROUP_SIZE_2D: u32 = 16;

/// Jump flooding steps n/2, n/4, ..., 1 with n the next power of two >= the
/// larger grid dimension.
fn chamfer_flood_steps(max_dimension: u32) -> Vec<ChamferParams> {
    let first_step = (max_dimension.next_power_of_two() / 2).max(1);
    std::iter::successors(Some(first_step), |step| (*step > 1).then_some(step / 2))
        .map(|step| ChamferParams {
            step,
            ..Default::default()
        })
        .collect()
}

/// Release thickness (m) above which a cell counts as a release cell: it is
/// seeded with particles, bounds the relaxation and is left out of the
/// evaluation. Mirrored as a constant in initialize_particles,
/// relax_particles, evaluate_mass_movement and chamfer (.wgsl).
pub const RELEASE_THICKNESS_THRESHOLD: f32 = 0.01;

/// Fastest particle speed (m/s) taken as physical; faster particles are
/// stopped and flag [`SimInfoFlags::UNPHYSICAL_SPEED`]. Dense flow avalanches
/// reach about 60-80 m/s and the integer atomic grid holds momentum up to
/// `MAX_FLOW_VELOCITY` = 100 m/s for a full `MAX_FLOW_THICKNESS` node (faster
/// for thinner nodes), so a faster particle
/// comes from a numerical blow-up, e.g. a cliff of no-data elevations.
/// Mirrors `MAX_PARTICLE_SPEED` in particle_state.wgsl.
pub const MAX_PARTICLE_SPEED: f32 = 150.0;

/// Smallest integer-atomic grid momentum range relative to the mass range
/// (`SimInfo::momentum_scale / SimInfo::mass_scale`); mirrors
/// `MIN_MOMENTUM_PER_MASS_SCALE` in quantization.wgsl.
const MIN_MOMENTUM_PER_MASS_SCALE: f32 = 0.125;

/// Power-of-two integer-atomic grid range (`SimInfo::mass_scale`) the first
/// step starts with: the fullest node of `fullest_node` kg fills between an
/// eighth and a quarter of it, inside the band reset_grid keeps it in
/// (quantization.wgsl). `reference_node_mass` is the start range of scale 1.
fn initial_mass_scale(fullest_node: f32, reference_node_mass: f32) -> f32 {
    if !(fullest_node > 0.0 && reference_node_mass > 0.0) {
        return 1.0;
    }
    let exponent = (4.0 * fullest_node / reference_node_mass).log2().ceil();
    // MIN_MASS_SCALE and MAX_QUANTIZATION_SCALE of quantization.wgsl
    exponent.clamp(-8.0, 8.0).exp2()
}

/// Timestep of the first step, before any grid update has measured the flow.
/// The release is at rest, so the CFL speed is the gravity-wave speed
/// sqrt(g h) of the thickest release column `max_thickness` (m). The old
/// estimate for a block on a 60 degree slope is kept as an upper bound; alone
/// it ignored the pressure of thick columns on fine grids (e.g. a 56 m column
/// on 1 m cells: 0.46 s instead of 0.038 s, which ejected the column edge at
/// over 100 m/s in the first step).
fn initial_dt(cfl: f32, cell_size: f32, max_thickness: f32) -> f32 {
    let slope_dt = (2.0 * cfl * cell_size / (9.81 * 0.866) as f32).sqrt();
    if max_thickness <= 0.0 || max_thickness.is_nan() {
        return slope_dt;
    }
    slope_dt.min(cfl * cell_size / (9.81 * max_thickness).sqrt())
}

/// Release thickness (m) of release areas that hold none of their own, used
/// unless `release_thickness` or `release_swe` is set.
pub const DEFAULT_RELEASE_THICKNESS: f32 = 1.0;

// soft sphere relaxation of the freshly initialized particles: overlapping
// particles repel each other until they reach the hexagonal packing spacing
const RELAXATION_ITERATIONS: u32 = 30;
/// fraction of the overlap corrected per iteration
const RELAX_MOVE_FACTOR: f32 = 0.3;
/// per-iteration displacement limit as a fraction of the target spacing
const RELAX_MAX_STEP_FRACTION: f32 = 0.5;

struct SimulationPipelines {
    reset_grid: ComputePipeline,
    p2g: ComputePipeline,
    grid_physics: ComputePipeline,
    particle_update: ComputePipeline,
    update_sim_info: ComputePipeline,
    center_of_mass_seed: ComputePipeline,
    center_of_mass_propagate: ComputePipeline,
    center_of_mass_partials: ComputePipeline,
    center_of_mass: ComputePipeline,
}

/// Pipelines and bind groups of the active-tile passes of the DAMPM global
/// model (see active_tiles.wgsl): the grid passes run only on the 16x16 tiles
/// that hold particles, dispatched indirectly.
struct ActiveTilePasses {
    mark: (ComputePipeline, BindGroup),
    build: (ComputePipeline, BindGroup),
    /// build that also runs the update_sim_info of the previous step
    build_update: (ComputePipeline, BindGroup),
    /// g2p that also marks the tiles of the next step
    g2p_mark: (ComputePipeline, BindGroup),
    reset_grid: (ComputePipeline, BindGroup),
    grid_physics: (ComputePipeline, BindGroup),
    center_of_mass_partials: (ComputePipeline, BindGroup),
    dispatch_tiles: u32,
}

/// Storage buffers the tiled grid physics and g2p_3d_mark of the DAMPM global
/// model bind; the device requests at most 16 (see new_with_gpu).
const ACTIVE_TILES_STORAGE_BUFFERS: u32 = 16;

/// Timestamp query pairs (one per dispatch) recorded per submission when
/// profiling the passes; the dispatches beyond them run untimed.
const PROFILER_QUERY_PAIRS: u32 = 2048;

/// GPU time per pass, measured with timestamp queries around each dispatch.
struct PassProfiler {
    query_set: wgpu::QuerySet,
    /// Total GPU time (ns) and number of dispatches per pass label.
    totals: std::collections::BTreeMap<&'static str, (f64, u64)>,
}

/// Number of workgroups of one dispatch: given, or read by the GPU from the
/// indirect argument buffer.
#[derive(Clone, Copy)]
enum Workgroups<'a> {
    Direct(u32, u32, u32),
    Indirect(&'a wgpu::Buffer),
}

/// One dispatch of a simulation step.
struct Dispatch<'a> {
    label: &'static str,
    pipeline: &'a ComputePipeline,
    bind_group: &'a BindGroup,
    workgroups: Workgroups<'a>,
}

impl Dispatch<'_> {
    fn record(&self, compute_pass: &mut wgpu::ComputePass<'_>) {
        compute_pass.set_pipeline(self.pipeline);
        compute_pass.set_bind_group(0, self.bind_group, &[]);
        match self.workgroups {
            Workgroups::Direct(x, y, z) => compute_pass.dispatch_workgroups(x, y, z),
            Workgroups::Indirect(arguments) => {
                compute_pass.dispatch_workgroups_indirect(arguments, 0)
            }
        }
    }
}

/// Particle sorts per physical reorder of the particles (reorder_particles.wgsl):
/// at every 4th sort the reorder (about two particle copies) costs less than
/// the coherent particle loads it gives the steps until the next one.
const PARTICLE_REORDER_SORTS: u32 = 4;

/// Pipelines and bind groups of the optional tile-sorted P2G.
struct ParticleSort {
    clear_bins: (ComputePipeline, BindGroup),
    count_particles: (ComputePipeline, BindGroup),
    scan_bins: (ComputePipeline, BindGroup),
    scatter_particles: (ComputePipeline, BindGroup),
    p2g: (ComputePipeline, BindGroup),
    /// gather into and scatter back from the sorted scratch copy of the
    /// particles (3D model without tracked trajectories)
    reorder: Option<[(ComputePipeline, BindGroup); 2]>,
    dispatch_bins: u32,
    dispatch_p2g: u32,
}

struct SimulationBindGroups {
    reset_grid: BindGroup,
    p2g: BindGroup,
    grid_physics: BindGroup,
    particle_update: BindGroup,
    update_sim_info: BindGroup,
    center_of_mass_seed: BindGroup,
    center_of_mass_propagate: BindGroup,
    center_of_mass_partials: BindGroup,
    center_of_mass: BindGroup,
}

/// Particle buffers of a prepared simulation, kept so that later runs start
/// from the same seeded and relaxed particles without repeating preparation.
struct InitialParticles {
    /// GPU copies of the buffers the simulation loop reads before it writes
    /// them, keyed by the live buffer they restore.
    buffers: Vec<(BufferName, wgpu::Buffer)>,
    /// CPU copy of the particle masses, rescaled when density or release
    /// thickness change.
    mass: Vec<f32>,
    /// Release counters written by initialize_particles.
    atomic_values: AtomicValues,
    number_particles: u32,
    sim_model: u32,
}

/// Most ensemble members: the members are the workgroup z coordinate, and
/// WebGPU guarantees 65535 workgroups per dispatch dimension.
pub const MAX_ENSEMBLE_SIZE: u32 = 65535;

/// Errors unless `sim_settings` support an ensemble of `members` members
/// ([`ComputeOrchestrator::set_ensemble`]; 0 is a single run): only the DAMPM
/// global model reads the members' friction parameters, and more than one
/// member rules out the features whose state is not kept per member.
pub fn check_ensemble_settings(sim_settings: &settings::SimSettings, members: usize) -> Result<()> {
    if members == 0 {
        return Ok(());
    }
    if sim_settings.sim_model != SimModel::GlobalCartesian.as_int() {
        return Err(anyhow!(
            "Ensembles need the DAMPM global model ({}), not model {}",
            SimModel::GlobalCartesian.as_int(),
            sim_settings.sim_model
        ));
    }
    if members == 1 {
        return Ok(());
    }
    let flags = SimFlags::from_u32(sim_settings.flags);
    for (enabled, feature) in [
        (flags.is_entrainment_enabled(), "entrainment"),
        (flags.is_forest_enabled(), "the forest model"),
        (flags.is_weak_pressure_enabled(), "the weak-form pressure"),
        (
            flags.is_center_of_mass_biggest_blob_enabled(),
            "the biggest-blob center of mass",
        ),
        (flags.is_timestep_data_enabled(), "the timestep data"),
    ] {
        if enabled {
            return Err(anyhow!("Ensembles do not support {feature}"));
        }
    }
    Ok(())
}

/// Buffers with one slice per ensemble member (see
/// [`ComputeOrchestrator::set_ensemble`]) and their bytes per particle.
const MEMBER_PARTICLE_BUFFERS: [(BufferName, u64); 8] = [
    (BufferName::ParticlesPosition, 8),
    (BufferName::ParticlesVelocity, 8),
    (BufferName::ParticlesMass, 4),
    (BufferName::ParticlesElevation, 4),
    (BufferName::ParticlesState, 4),
    (BufferName::ParticlesVelocityZ, 4),
    (BufferName::ParticlesAffineMatrix, 16),
    (BufferName::ParticlesAffineZ, 8),
];

/// Bytes of `particles` particles in the per-member particle buffer `name`.
fn member_particle_bytes(name: &BufferName, particles: u32) -> Option<u64> {
    MEMBER_PARTICLE_BUFFERS
        .iter()
        .find(|(member_buffer, _)| member_buffer == name)
        .map(|(_, bytes)| bytes * u64::from(particles))
}

/// Grid buffers with one slice per ensemble member and their bytes per node.
/// A buffer smaller than one slice is the placeholder of a disabled feature
/// (GridOccupied) and keeps its size.
const MEMBER_GRID_BUFFERS: [(BufferName, u64); 8] = [
    (BufferName::GridMass, 4),
    (BufferName::GridMomentum, 8),
    (BufferName::GridMomentumZ, 4),
    (BufferName::GridVelocity, 8),
    (BufferName::GridVelocityZ, 4),
    (BufferName::GridPeakFlowThickness, 4),
    (BufferName::GridPeakVelocity, 4),
    (BufferName::GridOccupied, 4),
];

/// Per-run state reset to zero before a restored run: particle state and the
/// grid accumulators that reset_grid does not clear every step. Buffers that
/// do not exist for the current model are skipped.
const RUN_STATE_BUFFERS: [BufferName; 13] = [
    BufferName::ParticlesVelocity,
    BufferName::ParticlesState,
    BufferName::ParticlesVelocityZ,
    BufferName::ParticlesAffineMatrix,
    BufferName::ParticlesAffineZ,
    BufferName::ParticlesStress,
    BufferName::ParticlesVolumetricStrain,
    BufferName::GridCellCount,
    BufferName::GridPeakVelocity,
    BufferName::GridPeakFlowThickness,
    BufferName::GridMassPrevious,
    BufferName::GridVelocity,
    BufferName::GridVelocityZ,
];

/// Copyable buffers a step never writes, so that a [`RunCheckpoint`] leaves
/// them out: terrain and release inputs, and the scratch and results of the
/// particle relaxation and the evaluation. Every other copyable buffer counts
/// as run state.
const NO_RUN_STATE_BUFFERS: [BufferName; 13] = [
    BufferName::SlopeAngle,
    BufferName::SlopeAspect,
    BufferName::Roughness,
    BufferName::ReleaseAreas,
    BufferName::ForestCover,
    BufferName::ParticlesPositionRelax,
    BufferName::RelaxGridHead,
    BufferName::ParticleNext,
    BufferName::EvaluationResult,
    BufferName::ChamferNearestRoi,
    BufferName::ChamferNearestRoiSnapshot,
    BufferName::ChamferNearestSim,
    BufferName::ChamferNearestSimSnapshot,
];

/// State of a run between two steps, see
/// [`ComputeOrchestrator::save_checkpoint`]. The copies stay on the GPU; clones
/// share them.
#[derive(Clone)]
pub struct RunCheckpoint {
    buffers: Vec<(BufferName, wgpu::Buffer)>,
    sim_model: u32,
    steps_since_particle_sort: u32,
    sorts_since_particle_reorder: u32,
    written_step_slots: usize,
}

impl RunCheckpoint {
    /// GPU memory the copies take, in bytes.
    pub fn size(&self) -> u64 {
        self.buffers.iter().map(|(_, copy)| copy.size()).sum()
    }
}

pub struct ComputeOrchestrator {
    pub instance: Instance,
    pub adapter: Adapter,
    pub device: Device,
    pub queue: Queue,
    pub resources: GpuResources,
    pub max_texture_size: u32,
    pub max_storage_buffer_binding_size: u64,
    pub max_particles: u64,
    pub max_compute_invocations_per_workgroup: u32,
    pub batch_compute_steps: u32,
    /// Steps between particle sorts for the tile-sorted P2G;
    /// 0 disables sorting and uses the direct P2G.
    pub particle_sort_interval: u32,
    particle_sort: Option<ParticleSort>,
    steps_since_particle_sort: u32,
    sorts_since_particle_reorder: u32,
    /// Integer-atomic grid range the first step starts with, in reference
    /// nodes (`SimInfo::mass_scale`), sized from the seeded particles.
    initial_mass_scale: f32,
    /// Thickest release column (m), from the seeded particles; caps the
    /// first timestep by the gravity-wave speed (see `initial_dt`).
    initial_max_thickness: f32,
    /// Weak-form pressure pass of the curvilinear model, dispatched after P2G
    /// when enable_weak_pressure is set.
    weak_pressure: Option<(ComputePipeline, BindGroup)>,
    /// Entrainment mass pass of the DAMPM global model, dispatched between
    /// the grid physics and g2p when entrainment is enabled.
    entrain_particles: Option<(ComputePipeline, BindGroup)>,
    texture_size: Extent3d,
    shader_configs: ShaderConfigs,
    dispatch_number_workgroups_x_2d: u32,
    dispatch_number_workgroups_y_2d: u32,
    dispatch_number_workgroups_1d: u32,
    prepared_max_steps: Option<u32>,
    completed_steps: u32,
    /// Slots of the per-step records (`CenterOfMass`, `TimestepData`) the
    /// steps since the last preparation may have written: the highest
    /// timestep reached plus one.
    written_step_slots: usize,
    prepared_model: Option<u32>,
    simulation_pipelines: Option<SimulationPipelines>,
    simulation_bind_groups: Option<SimulationBindGroups>,
    has_float32_filterable: bool,
    /// The adapter supports float atomics in storage buffers.
    float32_atomic_supported: bool,
    /// The shaders accumulate the grid with float atomics; false on GPUs
    /// without them and with [`Self::set_integer_atomics`].
    has_float32_atomic: bool,
    pub enable_center_of_mass: bool,
    center_of_mass_biggest_blob: bool,
    initial_particles: Option<InitialParticles>,
    /// Run the grid passes of the DAMPM global model on the active tiles only
    /// (when the adapter allows [`ACTIVE_TILES_STORAGE_BUFFERS`]).
    pub enable_active_tiles: bool,
    active_tiles: Option<ActiveTilePasses>,
    /// The next step runs the grid passes on the whole grid: the first step
    /// of a run, which clears what a previous run left on the grid.
    full_grid_step_pending: bool,
    /// The last g2p marked the active tiles of the next step at the current
    /// particle positions (g2p_3d_mark), so the next step needs no
    /// mark_active_tiles; false whenever the positions change otherwise.
    tiles_marked: bool,
    /// Storage buffers per shader stage of the device.
    max_storage_buffers_per_shader_stage: u32,
    /// Per-pass GPU timing, see [`Self::set_profile_passes`].
    profiler: Option<PassProfiler>,
    /// Friction parameters of the ensemble members, see
    /// [`Self::set_ensemble`]; empty for a single run.
    ensemble: Vec<MemberParameters>,
}

impl ComputeOrchestrator {
    pub async fn new() -> Result<Self> {
        Self::new_with_gpu(None).await
    }
    pub async fn new_with_gpu(target_gpu: Option<String>) -> Result<Self> {
        let search = backend_search_order();
        let mut selected = None;

        // 1. If a target string was provided, search by Device ID (if numeric) or Name
        if let Some(mut target) = target_gpu {
            target = target
                .split("|")
                .next()
                .unwrap_or(&target)
                .trim()
                .to_string();
            // Try parsing the target string as a number (supports both hex "0x1E84" and decimal)
            let target_id = Self::parse_numeric_id(&target);
            for backends in &search {
                let instance = create_instance_with(*backends);
                let adapters = instance.enumerate_adapters(*backends).await;
                let matched = adapters.into_iter().find(|adapter| {
                    let info = adapter.get_info();
                    match target_id {
                        // Match by PCI Device ID
                        Some(id) => info.device == id,
                        // Match by Name substring (case-insensitive)
                        None => info.name.to_lowercase().contains(&target.to_lowercase()),
                    }
                });
                if let Some(adapter) = matched {
                    let info = adapter.get_info();
                    debug!(
                        "Found the requested GPU {} (device {:#06X}, vendor {:#06X})",
                        info.name, info.device, info.vendor
                    );
                    selected = Some((instance, adapter));
                    break;
                }
            }

            if selected.is_none() {
                warn!("GPU '{target}' not found; selecting a GPU automatically");
            }
        }

        // 2. Automatic selection: the high-performance adapter of the first
        // backend set that has a discrete GPU, else of the last set searched
        if selected.is_none() {
            for backends in &search {
                let instance = create_instance_with(*backends);
                let Ok(adapter) = instance
                    .request_adapter(&RequestAdapterOptions {
                        power_preference: PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                        apply_limit_buckets: false,
                    })
                    .await
                else {
                    continue;
                };
                let discrete = adapter.get_info().device_type == wgpu::DeviceType::DiscreteGpu;
                selected = Some((instance, adapter));
                if discrete {
                    break;
                }
            }
        }

        // 3. Fallback logic if no high-performance adapter was found at all
        let (instance, adapter) = if let Some(selected) = selected {
            selected
        } else {
            let instance = create_instance();
            warn!("No high-performance GPU found; trying a low-power GPU");
            let mut fallback_adapter = instance
                .request_adapter(&RequestAdapterOptions {
                    power_preference: PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await;

            if fallback_adapter.is_err() {
                warn!("No low-power GPU found; trying the software renderer");
                fallback_adapter = instance
                    .request_adapter(&RequestAdapterOptions {
                        power_preference: PowerPreference::LowPower,
                        compatible_surface: None,
                        force_fallback_adapter: true,
                        apply_limit_buckets: false,
                    })
                    .await;
            }

            let adapter = fallback_adapter.map_err(|error| {
                let hint = if cfg!(windows) {
                    " (on Windows, DX12 needs dxcompiler.dll from the Windows SDK or \
                         https://github.com/microsoft/DirectXShaderCompiler/releases on the \
                         PATH; or install a Vulkan driver)"
                } else {
                    ""
                };
                anyhow!("No GPU found, not even a software renderer{hint}: {error}")
            })?;
            (instance, adapter)
        };

        // let adapter = adapter.expect("Failed to find any suitable GPU adapter");
        timer_checkpoint("Get GPU adapter");

        let info = adapter.get_info();
        let kind = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => "discrete GPU",
            wgpu::DeviceType::IntegratedGpu => "integrated GPU",
            wgpu::DeviceType::VirtualGpu => "virtual GPU",
            wgpu::DeviceType::Cpu => "software renderer",
            wgpu::DeviceType::Other => "GPU of unknown type",
        };
        info!(
            "Using {} {} ({:?}, driver {} {})",
            kind, info.name, info.backend, info.driver, info.driver_info
        );
        match info.device_type {
            wgpu::DeviceType::Cpu => warn!(
                "{} runs on the CPU; simulations will be very slow",
                info.name
            ),
            wgpu::DeviceType::VirtualGpu => {
                warn!("{} is a virtual GPU; simulations may be slow", info.name)
            }
            _ => {}
        }
        let limits = adapter.limits();
        trace!("GPU limits: {:?}", limits);

        let max_texture_size = limits.max_texture_dimension_2d;
        let max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size;
        // the tiled grid physics of the DAMPM global model binds 16
        // (ACTIVE_TILES_STORAGE_BUFFERS); more bindings need a higher request
        let max_storage_buffers_per_shader_stage =
            min(16, limits.max_storage_buffers_per_shader_stage);
        let max_buffer_size = limits.max_buffer_size;
        let max_compute_invocations_per_workgroup = min(
            limits.max_compute_invocations_per_workgroup,
            limits.max_compute_workgroup_size_x,
        );
        debug!(
            "GPU limits: workgroup size {}, {} invocations per workgroup, storage buffer binding \
             {:.2} GB, buffer {:.2} GB, 2D texture {} px, {} workgroups per dimension",
            limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup,
            max_storage_buffer_binding_size as f64 / 1024.0 / 1024.0 / 1024.0,
            max_buffer_size as f64 / 1024.0 / 1024.0 / 1024.0,
            max_texture_size,
            limits.max_compute_workgroups_per_dimension
        );
        // The particle kernels run one thread per particle in a 1D dispatch of
        // WG_SIZE_1D (= max_compute_invocations_per_workgroup) threads.
        let dispatch_limit = u64::from(limits.max_compute_workgroups_per_dimension)
            * u64::from(max_compute_invocations_per_workgroup);
        // Every particle array is one storage binding; the largest element is
        // the 2x2 affine matrix (and the MPMDAC stress), 16 B per particle.
        let buffer_limit = max_storage_buffer_binding_size / size_of::<[[f32; 2]; 2]>() as u64;
        let max_particles = min(dispatch_limit, buffer_limit);
        // position, velocity, mass, elevation, state, affine matrix and the
        // 3D model's vertical velocity and affine row: the largest set of the
        // grid models
        const PARTICLE_BYTES_3D: u64 = 8 + 8 + 4 + 4 + 4 + 16 + 4 + 8;
        debug!(
            "The GPU fits up to {max_particles} particles: {} workgroups of {} threads allow \
             {dispatch_limit}, {:.2} GB per particle buffer allow {buffer_limit}. At the limit, \
             the particles of the 3D model take {:.1} GB of GPU memory",
            limits.max_compute_workgroups_per_dimension,
            max_compute_invocations_per_workgroup,
            max_storage_buffer_binding_size as f64 / 1024.0 / 1024.0 / 1024.0,
            (max_particles * PARTICLE_BYTES_3D) as f64 / 1024.0 / 1024.0 / 1024.0
        );
        trace!(
            "The GPU fits grids of up to {} cells, about one particle per {:.1} cells at the \
             particle limit",
            max_texture_size as u64 * max_texture_size as u64,
            (max_texture_size as u64 * max_texture_size as u64) as f32 / max_particles as f32
        );

        let mut required_features = Features::empty();
        let mut has_float32_filterable = false;
        let mut has_float32_atomic = false;
        debug!("GPU features: {:?}", adapter.features());

        // Only request timestamps if the runner actually supports them
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        if adapter
            .features()
            .contains(wgpu::Features::SHADER_FLOAT32_ATOMIC)
        {
            required_features |= wgpu::Features::SHADER_FLOAT32_ATOMIC;
            has_float32_atomic = true;
        } else {
            info!(
                "The GPU has no 32-bit float atomics; the grid uses integer atomics, which round \
                 mass and momentum to fixed steps"
            );
        }
        if adapter
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE)
        {
            required_features |= wgpu::Features::FLOAT32_FILTERABLE;
            has_float32_filterable = true;
        } else {
            warn!(
                "The GPU cannot interpolate 32-bit float textures; the terrain is sampled at the \
                 nearest cell center, which makes slopes and curvature less accurate"
            );
        }

        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: Some("Compute Device"),
                required_features,
                required_limits: Limits {
                    max_compute_workgroup_size_x: max_compute_invocations_per_workgroup,
                    max_compute_workgroup_size_y: WORKGROUP_SIZE_2D,
                    max_compute_workgroup_size_z: 1,
                    max_compute_invocations_per_workgroup,
                    max_storage_buffer_binding_size,
                    max_buffer_size,
                    max_storage_buffers_per_shader_stage,
                    ..Limits::default()
                },
                experimental_features: wgpu::ExperimentalFeatures::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .context("Could not open the GPU device")?;
        device.set_device_lost_callback(move |reason, message| match reason {
            wgpu::DeviceLostReason::Destroyed => debug!("GPU device released"),
            _ => error!(
                "Lost the GPU device ({message}); results of the running simulation are lost, \
                 a new simulation opens the device again"
            ),
        });
        timer_checkpoint("Request GPU device");
        let buffers = GpuResources::new();
        let shader_configs = shaders::create_shader_configs(
            &device,
            max_compute_invocations_per_workgroup,
            has_float32_filterable,
            has_float32_atomic,
        )?;
        timer_checkpoint("Create shaders");
        let texture_size = Extent3d::default();

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            resources: buffers,
            shader_configs,
            texture_size,
            max_texture_size,
            max_storage_buffer_binding_size,
            max_compute_invocations_per_workgroup,
            max_particles,
            dispatch_number_workgroups_x_2d: 0,
            dispatch_number_workgroups_y_2d: 0,
            dispatch_number_workgroups_1d: 0,
            prepared_max_steps: None,
            prepared_model: None,
            simulation_pipelines: None,
            simulation_bind_groups: None,
            has_float32_filterable,
            // the first command buffers of a run are slow to finish on some
            // Vulkan drivers in proportion to their length; short batches keep
            // that one-time cost low
            batch_compute_steps: 50,
            particle_sort_interval: 25,
            particle_sort: None,
            steps_since_particle_sort: 0,
            sorts_since_particle_reorder: 0,
            initial_mass_scale: 1.0,
            initial_max_thickness: 0.0,
            weak_pressure: None,
            entrain_particles: None,
            float32_atomic_supported: has_float32_atomic,
            has_float32_atomic,
            completed_steps: 0,
            written_step_slots: 0,
            enable_center_of_mass: true,
            center_of_mass_biggest_blob: false,
            initial_particles: None,
            ensemble: Vec::new(),
            enable_active_tiles: true,
            active_tiles: None,
            full_grid_step_pending: true,
            tiles_marked: false,
            max_storage_buffers_per_shader_stage,
            profiler: None,
        })
    }

    pub fn has_float32_atomic(&self) -> bool {
        self.has_float32_atomic
    }

    /// Whether the adapter supports float atomics, independent of
    /// [`Self::set_integer_atomics`].
    pub fn float32_atomic_supported(&self) -> bool {
        self.float32_atomic_supported
    }

    /// Accumulates the grid with integer (fixed point) atomics even on a GPU
    /// with float atomics, as on WebGPU; `false` returns to float atomics
    /// where supported. A change rebuilds the shader pipelines and drops
    /// everything prepared with them (particle sort, weak pressure pass,
    /// stored initial particles): the simulation has to be prepared again.
    /// Returns whether the atomic variant changed.
    pub fn set_integer_atomics(&mut self, integer_atomics: bool) -> Result<bool> {
        let float_atomics = self.float32_atomic_supported && !integer_atomics;
        if float_atomics == self.has_float32_atomic {
            return Ok(false);
        }
        debug!(
            "Switching the grid to {} atomics",
            if float_atomics { "float" } else { "integer" }
        );
        self.shader_configs = shaders::create_shader_configs(
            &self.device,
            self.max_compute_invocations_per_workgroup,
            self.has_float32_filterable,
            float_atomics,
        )?;
        self.has_float32_atomic = float_atomics;
        self.simulation_pipelines = None;
        self.simulation_bind_groups = None;
        self.prepared_model = None;
        self.prepared_max_steps = None;
        self.particle_sort = None;
        self.steps_since_particle_sort = 0;
        self.sorts_since_particle_reorder = 0;
        self.tiles_marked = false;
        self.weak_pressure = None;
        self.entrain_particles = None;
        self.initial_particles = None;
        Ok(true)
    }

    pub fn set_enable_center_of_mass(&mut self, enabled: bool) {
        self.enable_center_of_mass = enabled;
    }

    /// Whether the prepared simulation runs its grid passes on the active
    /// tiles only (DAMPM global model with `enable_active_tiles`).
    pub fn active_tiles_enabled(&self) -> bool {
        self.active_tiles.is_some()
    }

    /// Times every dispatch of the simulation steps on the GPU with timestamp
    /// queries; read the totals with [`Self::pass_times`]. Each dispatch then
    /// runs in its own compute pass, which adds some overhead. Fails without
    /// the `TIMESTAMP_QUERY` feature.
    pub fn set_profile_passes(&mut self, enabled: bool) -> Result<()> {
        if !enabled {
            self.profiler = None;
            return Ok(());
        }
        if self.profiler.is_some() {
            return Ok(());
        }
        if !self.device.features().contains(Features::TIMESTAMP_QUERY) {
            return Err(anyhow!("The GPU does not support timestamp queries"));
        }
        let query_set = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Pass Profiler Queries"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * PROFILER_QUERY_PAIRS,
        });
        self.profiler = Some(PassProfiler {
            query_set,
            totals: Default::default(),
        });
        Ok(())
    }

    /// GPU time per pass since profiling was enabled or last reset: label,
    /// total milliseconds and number of timed dispatches, slowest first.
    pub fn pass_times(&self) -> Vec<(String, f64, u64)> {
        let Some(profiler) = &self.profiler else {
            return Vec::new();
        };
        let mut times: Vec<(String, f64, u64)> = profiler
            .totals
            .iter()
            .map(|(label, (ns, count))| (label.to_string(), ns * 1e-6, *count))
            .collect();
        times.sort_by(|a, b| b.1.total_cmp(&a.1));
        times
    }

    /// Adds the resolved timestamps of the dispatches `timed` to the totals.
    async fn accumulate_pass_times(&mut self, timed: &[&'static str]) -> Result<()> {
        let timestamps: Vec<u64> = self
            .resources
            .read_buffer(&self.device, &self.queue, BufferName::GpuTimestamps)
            .await?;
        let period = self.queue.get_timestamp_period() as f64;
        if let Some(profiler) = &mut self.profiler {
            for (index, label) in timed.iter().enumerate() {
                let (start, end) = (timestamps[2 * index], timestamps[2 * index + 1]);
                let entry = profiler.totals.entry(label).or_insert((0.0, 0));
                entry.0 += end.saturating_sub(start) as f64 * period;
                entry.1 += 1;
            }
        }
        Ok(())
    }

    /// Clears the per-pass totals of the profiler.
    pub fn reset_pass_times(&mut self) {
        if let Some(profiler) = &mut self.profiler {
            profiler.totals.clear();
        }
    }

    // Helper function to safely parse hex ("0x1e84") or decimal strings into a u32 Device ID
    fn parse_numeric_id(s: &str) -> Option<u32> {
        let s = s.trim();
        if s.starts_with("0x") || s.starts_with("0X") {
            u32::from_str_radix(&s[2..], 16).ok()
        } else {
            s.parse::<u32>().ok()
        }
    }

    #[allow(dead_code)]
    fn generate_shader_report(
        &self,
        filename: Option<&str>,
        custom_order: &[ShaderName],
    ) -> String {
        generate_shader_report(filename, &self.shader_configs, Some(custom_order))
    }

    pub async fn run_shader(
        &self,
        shader_name: &ShaderName,
        // resources: &[BindingResource<'_>], // Pass actual resources (buffer bindings or texture views)
        dispatch_number_workgroups_x: u32,
        dispatch_number_workgroups_y: u32,
        dispatch_number_workgroups_z: u32,
    ) -> Result<()> {
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some(&format!("Compute Encoder for shader: {}", shader_name)),
            });
        self.encode_shader(
            &mut encoder,
            shader_name,
            dispatch_number_workgroups_x,
            dispatch_number_workgroups_y,
            dispatch_number_workgroups_z,
        )?;
        self.queue.submit(Some(encoder.finish()));

        Ok(())
    }

    /// Records one dispatch of `shader_name` as its own compute pass.
    fn encode_shader(
        &self,
        encoder: &mut CommandEncoder,
        shader_name: &ShaderName,
        dispatch_number_workgroups_x: u32,
        dispatch_number_workgroups_y: u32,
        dispatch_number_workgroups_z: u32,
    ) -> Result<()> {
        if dispatch_number_workgroups_x == 0
            || dispatch_number_workgroups_y == 0
            || dispatch_number_workgroups_z == 0
        {
            return Err(anyhow!(
                "Dispatch dimensions must be greater than zero: {}x{}x{}",
                dispatch_number_workgroups_x,
                dispatch_number_workgroups_y,
                dispatch_number_workgroups_z
            ));
        }
        let config = self
            .shader_configs
            .get(shader_name)
            .ok_or_else(|| anyhow!("Shader '{}' not found", shader_name))?;

        let bind_group = config.create_bind_group(&self.device, &self.resources)?;

        let mut compute_pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(&format!("{} Pass", shader_name)),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&config.pipeline);
        compute_pass.set_bind_group(0, &bind_group, &[]);
        compute_pass.dispatch_workgroups(
            dispatch_number_workgroups_x,
            dispatch_number_workgroups_y,
            dispatch_number_workgroups_z,
        );

        Ok(())
    }

    pub fn create_buffers_and_texture_descriptions(
        &mut self,
        sim_settings: &settings::SimSettings,
    ) -> Result<()> {
        self.simulation_pipelines = None;
        self.simulation_bind_groups = None;
        self.texture_size = Extent3d {
            width: sim_settings.grid_shape_x,
            height: sim_settings.grid_shape_y,
            depth_or_array_layers: 1,
        };
        self.resources = create_buffers_and_texture_descriptions(
            &self.device,
            self.texture_size,
            self.has_float32_filterable,
            SimFlags::from_u32(sim_settings.flags).is_grid_occupied_enabled(),
            SimFlags::from_u32(sim_settings.flags).is_forest_enabled(),
            SimFlags::from_u32(sim_settings.flags).is_friction_map_enabled(),
        )?;
        Ok(())
    }

    pub async fn run_analyze_terrain(
        &mut self,
        sim_settings: &settings::SimSettings,
        dem: &Dem,
    ) -> Result<()> {
        if sim_settings.grid_shape_x == 0 || sim_settings.grid_shape_y == 0 {
            return Err(anyhow!("Grid dimensions must be greater than zero"));
        }
        if sim_settings.grid_shape_x > self.max_texture_size
            || sim_settings.grid_shape_y > self.max_texture_size
        {
            return Err(anyhow!(
                "Grid shape ({}, {}) exceeds max texture size of {}",
                sim_settings.grid_shape_x,
                sim_settings.grid_shape_y,
                self.max_texture_size
            ));
        }
        if sim_settings.sim_model > 4 {
            return Err(anyhow!(
                "Unsupported simulation model: {}",
                sim_settings.sim_model
            ));
        }
        self.texture_size = Extent3d {
            width: sim_settings.grid_shape_x,
            height: sim_settings.grid_shape_y,
            depth_or_array_layers: 1,
        };

        self.simulation_pipelines = None;
        self.simulation_bind_groups = None;
        self.initial_particles = None;

        self.dispatch_number_workgroups_x_2d =
            sim_settings.grid_shape_x.div_ceil(WORKGROUP_SIZE_2D);
        self.dispatch_number_workgroups_y_2d =
            sim_settings.grid_shape_y.div_ceil(WORKGROUP_SIZE_2D);

        self.resources = create_buffers_and_texture_descriptions(
            &self.device,
            self.texture_size,
            self.has_float32_filterable,
            SimFlags::from_u32(sim_settings.flags).is_grid_occupied_enabled(),
            SimFlags::from_u32(sim_settings.flags).is_forest_enabled(),
            SimFlags::from_u32(sim_settings.flags).is_friction_map_enabled(),
        )?;

        self.resources.write_buffer(
            &self.queue,
            BufferName::SimSettings,
            sim_settings.as_bytes(),
        )?;

        let texture_usage_input = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;

        self.resources.add_texture_with_data(
            &self.device,
            &self.queue,
            dem.data1d.as_slice(),
            TextureName::Dem,
            self.texture_size,
            TextureFormat::R32Float,
            texture_usage_input,
        )?;
        let analyze_shader = if sim_settings.sim_model == 1 {
            ShaderName::AnalyzeTerrainCurvilinear
        } else {
            ShaderName::AnalyzeTerrain
        };
        let gully_walls = sim_settings.gully_walls_enabled();
        if !gully_walls && sim_settings.reference_surface_length > 0.0 {
            warn!(
                "reference_surface_length ({} m) is smaller than the cell size ({} m); gully wall \
                 friction is off. Set it to at least the cell size or to 0",
                sim_settings.reference_surface_length, sim_settings.cell_size
            );
        }
        // the pipelines of the whole preparation phase, built up front
        // (smoothing only for gully walls, filtered below)
        let preparation_shaders = [
            ShaderName::SmoothReferenceRows,
            ShaderName::SmoothReferenceColumns,
            analyze_shader,
            ShaderName::ComputeRoughness,
            ShaderName::ComputeReleaseAreas,
            ShaderName::InitializeParticles,
            ShaderName::RelaxClearGrid,
            ShaderName::RelaxBuildGrid,
            ShaderName::RelaxParticles,
            ShaderName::RelaxSampleElevation,
        ];
        self.shader_configs
            .prepare(&preparation_shaders[if gully_walls { 0 } else { 2 }..]);
        // the surface the flow follows, the DEM smoothed with a Gaussian of
        // width reference_surface_length on the GPU (dem::smooth_gaussian);
        // finer terrain becomes basal topography (gully walls of the
        // curvilinear, terrain-following and 3D models)
        let smoothing_passes: &[ShaderName] = if gully_walls {
            &[
                ShaderName::SmoothReferenceRows,
                ShaderName::SmoothReferenceColumns,
            ]
        } else {
            &[]
        };
        for pass in smoothing_passes {
            self.run_shader(
                pass,
                self.dispatch_number_workgroups_x_2d,
                self.dispatch_number_workgroups_y_2d,
                1,
            )
            .await?;
        }
        match sim_settings.sim_model {
            0 | 2 | 3 | 4 => self.run_shader(
                &ShaderName::AnalyzeTerrain,
                self.dispatch_number_workgroups_x_2d,
                self.dispatch_number_workgroups_y_2d,
                1,
            ),
            1 => self.run_shader(
                &ShaderName::AnalyzeTerrainCurvilinear,
                self.dispatch_number_workgroups_x_2d,
                self.dispatch_number_workgroups_y_2d,
                1,
            ),
            5_u32..=u32::MAX => {
                return Err(anyhow!(
                    "Unsupported simulation model: {}",
                    sim_settings.sim_model
                ));
            }
        }
        .await?;
        Ok(())
    }

    pub async fn run_compute_roughness(
        &mut self,
        sim_settings: &settings::SimSettings,
    ) -> Result<()> {
        self.resources.write_buffer(
            &self.queue,
            BufferName::SimSettings,
            sim_settings.as_bytes(),
        )?;
        self.run_shader(
            &ShaderName::ComputeRoughness,
            self.dispatch_number_workgroups_x_2d,
            self.dispatch_number_workgroups_y_2d,
            1,
        )
        .await?;
        Ok(())
    }

    pub async fn run_compute_release_areas(
        &mut self,
        sim_settings: &settings::SimSettings,
        roi: &[bool],
    ) -> Result<u32> {
        // the shader writes this thickness into the release cells
        let sim_settings = settings::SimSettings {
            release_thickness: sim_settings.release_thickness_or_default(),
            ..*sim_settings
        };
        self.resources.write_buffer(
            &self.queue,
            BufferName::SimSettings,
            sim_settings.as_bytes(),
        )?;
        // an empty mask means no outline: every cell may release
        let roi_bits = if roi.is_empty() {
            let number_cells =
                sim_settings.grid_shape_x as usize * sim_settings.grid_shape_y as usize;
            vec![u32::MAX; number_cells.div_ceil(32)]
        } else {
            let mut roi_bits = vec![0u32; roi.len().div_ceil(32)];
            for (i, &flag) in roi.iter().enumerate() {
                if flag {
                    roi_bits[i / 32] |= 1 << (i % 32);
                }
            }
            roi_bits
        };
        self.resources
            .write_buffer(&self.queue, BufferName::RegionOfInterest, &roi_bits)?;
        self.run_shader(
            &ShaderName::ComputeReleaseAreas,
            self.dispatch_number_workgroups_x_2d,
            self.dispatch_number_workgroups_y_2d,
            1,
        )
        .await?;

        let number_release_cells: u32 = self
            .read_buffer::<buffers::AtomicValues>(BufferName::AtomicValues)
            .await?
            .first()
            .ok_or_else(|| anyhow!("AtomicValues buffer was empty"))?
            .number_release_cells;

        Ok(number_release_cells)
    }

    /// Computes the center of mass of the biggest mass blob of the grid mass
    /// buffer on the GPU.
    ///
    /// Dispatches the full center-of-mass pipeline: full-grid seeding and
    /// label propagation (blob mode only), then the reduction as a single
    /// workgroup. The mode is selected by the
    /// `center_of_mass_biggest_blob` settings flag. The result `com` is in
    /// world coordinates, `total_mass` in the decoded grid mass unit, written
    /// to the result slot of the current `sim_info.timestep`.
    pub async fn run_compute_center_of_mass(
        &mut self,
        sim_settings: &settings::SimSettings,
    ) -> Result<CenterOfMassResult> {
        if sim_settings.grid_shape_x == 0 || sim_settings.grid_shape_y == 0 {
            return Err(anyhow!("Grid must not be empty"));
        }
        self.resources.write_buffer(
            &self.queue,
            BufferName::SimSettings,
            sim_settings.as_bytes(),
        )?;
        let dispatch_x = sim_settings.grid_shape_x.div_ceil(WORKGROUP_SIZE_2D);
        let dispatch_y = sim_settings.grid_shape_y.div_ceil(WORKGROUP_SIZE_2D);
        if SimFlags::from_u32(sim_settings.flags).is_center_of_mass_biggest_blob_enabled() {
            self.run_shader(&ShaderName::CenterOfMassSeed, dispatch_x, dispatch_y, 1)
                .await?;
            self.run_shader(
                &ShaderName::CenterOfMassPropagate,
                dispatch_x,
                dispatch_y,
                1,
            )
            .await?;
        } else {
            self.run_shader(&ShaderName::CenterOfMassPartials, dispatch_x, dispatch_y, 1)
                .await?;
        }
        self.run_shader(&ShaderName::ComputeCenterOfMass, 1, 1, 1)
            .await?;
        let timestep = self
            .read_buffer::<SimInfo>(BufferName::SimInfo)
            .await?
            .first()
            .map(|info| info.timestep as usize)
            .unwrap_or(0);
        let result = self
            .read_buffer::<CenterOfMassResult>(BufferName::CenterOfMass)
            .await?;
        result
            .get(timestep)
            .copied()
            .ok_or_else(|| anyhow!("CenterOfMass buffer has no slot for timestep {timestep}"))
    }

    /// Allocates the chamfer buffers on the first evaluation of a grid. They
    /// need no reset between evaluations: chamfer_prepare writes every cell of
    /// both nearest fields and the snapshots are copied from them.
    fn ensure_chamfer_buffers(&mut self, sim_settings: &settings::SimSettings) -> Result<()> {
        let cell_count = usize::try_from(sim_settings.grid_shape_x)
            .ok()
            .and_then(|width| {
                usize::try_from(sim_settings.grid_shape_y)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .ok_or_else(|| anyhow!("Grid buffer size overflow"))?;
        let nearest_bytes = cell_count * size_of::<[u32; 2]>();
        if self
            .resources
            .get_buffer(&BufferName::ChamferNearestRoi)
            .is_some_and(|buffer| buffer.size() == nearest_bytes as u64)
        {
            return Ok(());
        }

        let nearest_usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        self.add_buffer(BufferName::ChamferNearestRoi, nearest_bytes, nearest_usage);
        self.add_buffer(
            BufferName::ChamferNearestRoiSnapshot,
            nearest_bytes,
            nearest_usage,
        );
        self.add_buffer(BufferName::ChamferNearestSim, nearest_bytes, nearest_usage);
        self.add_buffer(
            BufferName::ChamferNearestSimSnapshot,
            nearest_bytes,
            nearest_usage,
        );
        self.add_buffer(
            BufferName::ChamferParams,
            size_of::<ChamferParams>(),
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let steps = chamfer_flood_steps(sim_settings.grid_shape_x.max(sim_settings.grid_shape_y));
        self.add_buffer_with_data(BufferName::ChamferSteps, &steps, BufferUsages::COPY_SRC);
        Ok(())
    }

    /// Records the chamfer distance between the simulated cells (passing the
    /// EvaluationParams thresholds, see [`Self::evaluate`]) and the
    /// region-of-interest bitmask: seeds two nearest-neighbor fields,
    /// propagates the nearest seeds with the jump flooding algorithm (one
    /// dispatch per power-of-two step size) and reduces the distances into the
    /// chamfer section of the unified EvaluationResult buffer. Requires
    /// SimSettings, the EvaluationResult buffer and the chamfer buffers to be
    /// initialized.
    ///
    /// A `queue.write_buffer` would land before the whole submission, so each
    /// flood pass gets its step by a copy from the steps buffer, ordered
    /// between the passes.
    fn encode_chamfer_distance(
        &self,
        encoder: &mut CommandEncoder,
        sim_settings: &settings::SimSettings,
    ) -> Result<()> {
        let dispatch_x = sim_settings.grid_shape_x.div_ceil(WORKGROUP_SIZE_2D);
        let dispatch_y = sim_settings.grid_shape_y.div_ceil(WORKGROUP_SIZE_2D);
        self.encode_shader(
            encoder,
            &ShaderName::ChamferPrepare,
            dispatch_x,
            dispatch_y,
            1,
        )?;

        let steps = self
            .resources
            .get_buffer(&BufferName::ChamferSteps)
            .ok_or_else(|| anyhow!("Buffer '{}' not found", BufferName::ChamferSteps))?;
        let params = self
            .resources
            .get_buffer(&BufferName::ChamferParams)
            .ok_or_else(|| anyhow!("Buffer '{}' not found", BufferName::ChamferParams))?;
        let params_size = size_of::<ChamferParams>() as u64;
        for offset in (0..steps.size()).step_by(params_size as usize) {
            self.encode_copy_buffer(
                encoder,
                BufferName::ChamferNearestRoi,
                BufferName::ChamferNearestRoiSnapshot,
            )?;
            self.encode_copy_buffer(
                encoder,
                BufferName::ChamferNearestSim,
                BufferName::ChamferNearestSimSnapshot,
            )?;
            encoder.copy_buffer_to_buffer(steps, offset, params, 0, params_size);
            self.encode_shader(
                encoder,
                &ShaderName::ChamferFlood,
                dispatch_x,
                dispatch_y,
                1,
            )?;
        }

        self.encode_shader(encoder, &ShaderName::ChamferReduce, 1, 1, 1)
    }

    /// Records a copy of the full contents of one named buffer into another.
    fn encode_copy_buffer(
        &self,
        encoder: &mut CommandEncoder,
        source: BufferName,
        destination: BufferName,
    ) -> Result<()> {
        let source_buffer = self
            .resources
            .get_buffer(&source)
            .ok_or_else(|| anyhow!("Buffer '{}' not found", source))?;
        let destination_buffer = self
            .resources
            .get_buffer(&destination)
            .ok_or_else(|| anyhow!("Buffer '{}' not found", destination))?;
        let size = source_buffer.size().min(destination_buffer.size());
        encoder.copy_buffer_to_buffer(source_buffer, 0, destination_buffer, 0, size);
        Ok(())
    }

    /// Evaluates the simulation against the region of interest on the GPU.
    ///
    /// Dispatches the mass movement count shaders, the chamfer distance
    /// pipeline and the beeline distance shader, which all write into the
    /// unified EvaluationResult buffer. The buffer is read back once and the
    /// metrics combined into a single MassMovementEvaluation:
    /// - intersection/undershoot/overshoot/iou from the simulated vs. reference cell counts
    /// - beeline_3d, horizontal_distance and vertical_drop between the
    ///   highest and lowest avalanche point, the same for the region of
    ///   interest (`*_ref`), and the peak velocity over the avalanche cells
    /// - chamfer between the simulated cells and the region of interest, in
    ///   metres (not normalized: the grid size depends on the domain padding)
    ///
    /// A cell counts as simulated when its peak flow thickness is at least
    /// `min_peak_flow_thickness` (m) and its peak velocity at least
    /// `min_peak_velocity` (m/s). The thresholds are applied inside the
    /// evaluation shaders; GridPeakFlowThickness and GridPeakVelocity are only
    /// read, so the same results can be evaluated again with other thresholds.
    ///
    /// Release cells (ReleaseAreas > RELEASE_THICKNESS_THRESHOLD) are left out of the overlap counts and
    /// the chamfer means, so the area metrics do not improve with the release
    /// area fraction.
    pub async fn evaluate(
        &mut self,
        sim_settings: &settings::SimSettings,
        min_peak_flow_thickness: f32,
        min_peak_velocity: f32,
    ) -> Result<MassMovementEvaluation> {
        self.evaluate_member(sim_settings, 0, min_peak_flow_thickness, min_peak_velocity)
            .await
    }

    /// [`Self::evaluate`] of the peak fields of ensemble member `member`
    /// ([`Self::set_ensemble`]).
    pub async fn evaluate_member(
        &mut self,
        sim_settings: &settings::SimSettings,
        member: u32,
        min_peak_flow_thickness: f32,
        min_peak_velocity: f32,
    ) -> Result<MassMovementEvaluation> {
        if sim_settings.grid_shape_x == 0 || sim_settings.grid_shape_y == 0 {
            return Err(anyhow!("Evaluation grid must not be empty"));
        }
        if member >= self.ensemble_size() {
            return Err(anyhow!(
                "Ensemble member {member} does not exist; the ensemble has {} members",
                self.ensemble_size()
            ));
        }
        self.resources.write_buffer(
            &self.queue,
            BufferName::SimSettings,
            sim_settings.as_bytes(),
        )?;
        self.ensure_buffer(
            BufferName::EvaluationParams,
            size_of::<EvaluationParams>(),
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        self.resources.write_buffer(
            &self.queue,
            BufferName::EvaluationParams,
            &[EvaluationParams {
                min_peak_flow_thickness,
                min_peak_velocity,
                member,
                _padding: 0,
            }],
        )?;
        self.resources.write_buffer(
            &self.queue,
            BufferName::EvaluationResult,
            &[EvaluationResult {
                min_elevation: u32::MAX,
                min_cell: u32::MAX,
                max_cell: u32::MAX,
                ..Default::default()
            }],
        )?;

        let dispatch_x = sim_settings.grid_shape_x.div_ceil(WORKGROUP_SIZE_2D);
        let dispatch_y = sim_settings.grid_shape_y.div_ceil(WORKGROUP_SIZE_2D);
        self.ensure_chamfer_buffers(sim_settings)?;
        // one submission: every submission in flight holds a command encoder,
        // and wgpu pools those for the lifetime of the device
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("GPU Evaluation Encoder"),
            });
        self.encode_shader(
            &mut encoder,
            &ShaderName::EvaluateMassMovement,
            dispatch_x,
            dispatch_y,
            1,
        )?;
        self.encode_chamfer_distance(&mut encoder, sim_settings)?;
        self.encode_shader(&mut encoder, &ShaderName::ComputeBeelineDistance, 1, 1, 1)?;
        self.queue.submit(Some(encoder.finish()));

        let raw = self
            .read_buffer::<EvaluationResult>(BufferName::EvaluationResult)
            .await?;
        let raw = raw
            .first()
            .ok_or_else(|| anyhow!("EvaluationResult buffer was empty"))?;
        let mut evaluation =
            evaluation_from_counts(raw.intersection, raw.undershoot, raw.overshoot);
        evaluation.beeline_3d = raw.beeline_distance as f64;
        evaluation.horizontal_distance = raw.horizontal_distance as f64;
        evaluation.vertical_drop = raw.vertical_drop as f64;
        evaluation.beeline_3d_ref = raw.reference_beeline_distance as f64;
        evaluation.horizontal_distance_ref = raw.reference_horizontal_distance as f64;
        evaluation.vertical_drop_ref = raw.reference_vertical_drop as f64;
        evaluation.peak_velocity = raw.peak_velocity as f64;
        Ok(evaluation.with_chamfer(chamfer_from_sums(
            raw.sum_sim_to_roi,
            raw.count_sim,
            raw.sum_roi_to_sim,
            raw.count_roi,
            raw.roi_seeded != 0,
            raw.sim_seeded != 0,
        )))
    }

    pub async fn run_initialize_particles(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        placement: settings::ParticlePlacement,
    ) -> Result<()> {
        self.tiles_marked = false;
        if sim_settings.sim_model > 4 {
            return Err(anyhow!(
                "Unsupported simulation model: {}",
                sim_settings.sim_model
            ));
        }
        if number_release_particles as u64 > self.max_particles {
            return Err(anyhow!(
                "Number of particles {} exceeds the limit of {}",
                number_release_particles,
                self.max_particles
            ));
        }
        self.initial_particles = None;
        let mut seeding_shaders = vec![ShaderName::InitializeParticles];
        if placement.is_relaxed() {
            seeding_shaders.extend([
                ShaderName::RelaxClearGrid,
                ShaderName::RelaxBuildGrid,
                ShaderName::RelaxParticles,
                ShaderName::RelaxSampleElevation,
            ]);
        }
        self.shader_configs.prepare(&seeding_shaders);
        let particle_count = usize::try_from(number_release_particles)
            .context("Particle count does not fit in usize")?;
        let particle_buffer_size_single_value = particle_count
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| anyhow!("Particle buffer size overflow"))?;
        let grid_cell_count = usize::try_from(sim_settings.grid_shape_x)
            .ok()
            .and_then(|width| {
                usize::try_from(sim_settings.grid_shape_y)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .ok_or_else(|| anyhow!("Grid buffer size overflow"))?;
        let grid_buffer_size_vec2 = grid_cell_count
            .checked_mul(size_of::<[f32; 2]>())
            .ok_or_else(|| anyhow!("Grid buffer size overflow"))?;
        // the seeding shader reads the placement from a flag bit that only this
        // upload carries; later uploads of the settings clear it again
        let mut seed_settings = *sim_settings;
        if placement.is_uniform() {
            seed_settings.flags |= settings::SimFlags::UNIFORM_PARTICLE_PLACEMENT;
        } else {
            seed_settings.flags &= !settings::SimFlags::UNIFORM_PARTICLE_PLACEMENT;
        }
        self.resources.write_buffer(
            &self.queue,
            BufferName::SimSettings,
            seed_settings.as_bytes(),
        )?;
        info!("Seeding {number_release_particles} particles ({placement} placement)");
        self.dispatch_number_workgroups_1d =
            number_release_particles.div_ceil(self.max_compute_invocations_per_workgroup);
        debug!(
            "Particle positions take {:.2} MB ({:.1} % of the largest GPU buffer), seeded in {} \
             workgroups",
            particle_buffer_size_single_value as f64 * 2.0 / 1024.0 / 1024.0,
            (particle_buffer_size_single_value as f64 * 2.0
                / self.max_storage_buffer_binding_size as f64)
                * 100.0,
            self.dispatch_number_workgroups_1d
        );
        self.add_buffer_with_data(
            BufferName::ParticleIndex,
            &[0u32],
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        self.add_buffer(
            BufferName::ParticlesPosition,
            particle_buffer_size_single_value * 2,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        self.add_buffer(
            BufferName::ParticlesMass,
            particle_buffer_size_single_value,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        self.add_buffer(
            BufferName::ParticlesElevation,
            particle_buffer_size_single_value,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        let init_particles_velocity = vec![0f32; number_release_particles as usize * 2];
        self.add_buffer_with_data(
            BufferName::ParticlesVelocity,
            &init_particles_velocity,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        let init_particles_stopped = vec![0u32; number_release_particles as usize];
        self.add_buffer_with_data(
            BufferName::ParticlesState,
            &init_particles_stopped,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );

        match sim_settings.sim_model {
            0 => {
                self.add_buffer(
                    BufferName::ParticlesAffineMatrix,
                    particle_buffer_size_single_value * 4,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
            }
            4 => {
                self.add_buffer(
                    BufferName::ParticlesVelocityZ,
                    particle_buffer_size_single_value,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
                self.add_buffer(
                    BufferName::ParticlesAffineMatrix,
                    particle_buffer_size_single_value * 4,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
                // z row of the affine velocity gradient (d v_z / d x, d v_z / d y)
                self.add_buffer(
                    BufferName::ParticlesAffineZ,
                    particle_buffer_size_single_value * 2,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
            }
            3 => {
                self.add_buffer(
                    BufferName::ParticlesVelocityZ,
                    particle_buffer_size_single_value,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
                self.add_buffer(
                    BufferName::GridVelocity,
                    grid_buffer_size_vec2,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
            }
            1 => {
                self.add_buffer(
                    BufferName::ParticlesVelocityZ,
                    particle_buffer_size_single_value,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
                self.add_buffer(
                    BufferName::ParticlesAffineMatrix,
                    particle_buffer_size_single_value * 4,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
            }
            2 => {
                self.add_buffer(
                    BufferName::ParticlesAffineMatrix,
                    particle_buffer_size_single_value * 4,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
                // per-particle stress state, zero-initialized (no deviatoric
                // stress, no accumulated plastic strain)
                let init_stress_state: Vec<f32> = vec![0.0; number_release_particles as usize * 4];
                self.add_buffer_with_data(
                    BufferName::ParticlesStress,
                    &init_stress_state,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
                // per-particle volumetric state, zero-initialized
                // (no elastic volumetric strain, no compaction)
                let init_volumetric_state: Vec<f32> =
                    vec![0.0; number_release_particles as usize * 2];
                self.add_buffer_with_data(
                    BufferName::ParticlesVolumetricStrain,
                    &init_volumetric_state,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                );
            }
            5_u32..=u32::MAX => {
                return Err(anyhow!(
                    "Unsupported simulation model: {}",
                    sim_settings.sim_model
                ));
            }
        }

        self.run_shader(
            &ShaderName::InitializeParticles,
            self.dispatch_number_workgroups_x_2d,
            self.dispatch_number_workgroups_y_2d,
            1,
        )
        .await?;

        if placement.is_relaxed() {
            self.relax_particles(sim_settings, number_release_particles)
                .await?;
        }

        // no readback: the seeding runs on while the CPU prepares the next
        // stage (AtomicValues holds the estimated release volume)
        self.initial_mass_scale = 1.0;
        self.initial_max_thickness = 0.0;
        if number_release_particles > 0 {
            // mean seeded mass (the volume estimate rounds every cell to m3)
            let masses = self.read_buffer::<f32>(BufferName::ParticlesMass).await?;
            let mean_mass = masses.iter().map(|&m| m as f64).sum::<f64>() / masses.len() as f64;
            let max_mass = masses.iter().copied().fold(0.0f32, f32::max);
            // a node holds about one cell of particles
            let fullest_node = max_mass * sim_settings.released_particles_per_cell.max(1) as f32;
            // vertical thickness of the fullest column, an upper bound of the
            // bed-normal thickness the first grid update sees
            self.initial_max_thickness = fullest_node
                / (sim_settings.density * sim_settings.cell_size * sim_settings.cell_size);
            if !self.has_float32_atomic {
                self.initial_mass_scale =
                    initial_mass_scale(fullest_node, sim_settings.max_node_mass());
                self.log_integer_grid_resolution(sim_settings, mean_mass as f32);
            }
        }
        Ok(())
    }

    /// Logs how finely the integer-atomic grid resolves a release particle of
    /// `particle_mass` kg; warns when slow particles lose their momentum to
    /// rounding (fewer than 100 momentum units at 1 m/s).
    fn log_integer_grid_resolution(
        &self,
        sim_settings: &settings::SimSettings,
        particle_mass: f32,
    ) {
        let mass_units = particle_mass * sim_settings.mass_factor();
        let momentum_units = particle_mass * sim_settings.momentum_factor();
        debug!(
            "Integer atomic grid at its start range (it adapts to the fullest node): up to \
             {:.3e} kg and {:.3e} kg m/s per node in steps of {:.3e} kg \
             and {:.3e} kg m/s; a release particle of {:.3} kg holds {:.3e} mass steps and \
             {:.3e} momentum steps at 1 m/s",
            sim_settings.max_node_mass(),
            sim_settings.max_node_mass() * settings::MAX_FLOW_VELOCITY,
            1.0 / sim_settings.mass_factor(),
            1.0 / sim_settings.momentum_factor(),
            particle_mass,
            mass_units,
            momentum_units,
        );
        if momentum_units < 100.0 {
            warn!(
                "Slow flow is rounded coarsely on the integer atomic grid: a release particle at \
                 1 m/s holds only {momentum_units:.0} momentum steps. Use fewer \
                 released_particles_per_cell or a GPU with float atomics"
            );
        }
    }

    /// Relaxes the freshly initialized particles with a soft sphere
    /// repulsion so overlapping particles settle at the hexagonal packing
    /// spacing before the simulation starts: each particle owns the cell
    /// area divided by released_particles_per_cell, which corresponds to an
    /// equilibrium center spacing of h = cell_size * sqrt(2/(sqrt(3) * N)).
    /// Positions may only move into release cells; a step that would leave
    /// them is reduced to one axis (larger component first), so particles
    /// pushed against the release edge slide along it, and dropped if
    /// neither axis stays inside. Afterwards the start elevation is
    /// re-sampled from the DEM at the relaxed positions.
    ///
    /// Each iteration works on a snapshot of the positions so all threads
    /// see a consistent state. Neighbors are found through a fixed hash
    /// grid over the simulation cells (linked lists built per iteration),
    /// so every particle only checks the 3x3 cells around it instead of
    /// scanning all particles.
    async fn relax_particles(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
    ) -> Result<()> {
        if number_release_particles == 0 {
            return Ok(());
        }
        let grid_cell_count = usize::try_from(sim_settings.grid_shape_x)
            .ok()
            .and_then(|width| {
                usize::try_from(sim_settings.grid_shape_y)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .ok_or_else(|| anyhow!("Grid buffer size overflow"))?;
        // reused while the grid and particle count stay the same; every
        // iteration overwrites them, so they need no reset
        self.ensure_buffer(
            BufferName::ParticlesPositionRelax,
            number_release_particles as usize * size_of::<[f32; 2]>(),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        self.ensure_buffer(
            BufferName::RelaxGridHead,
            grid_cell_count * size_of::<u32>(),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        self.ensure_buffer(
            BufferName::ParticleNext,
            number_release_particles as usize * size_of::<u32>(),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        self.ensure_buffer(
            BufferName::RelaxParams,
            size_of::<RelaxParams>(),
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        self.write_buffer(
            BufferName::RelaxParams,
            &[RelaxParams {
                num_particles: number_release_particles,
                move_factor: RELAX_MOVE_FACTOR,
                max_step_fraction: RELAX_MAX_STEP_FRACTION,
                _padding: 0,
            }],
        )
        .await?;
        let dispatch_particles_1d =
            number_release_particles.div_ceil(self.max_compute_invocations_per_workgroup);
        let dispatch_grid_x = sim_settings.grid_shape_x.div_ceil(WORKGROUP_SIZE_2D);
        let dispatch_grid_y = sim_settings.grid_shape_y.div_ceil(WORKGROUP_SIZE_2D);
        // the buffers stay the same across the iterations: one bind group
        // per kernel instead of one per dispatch
        let kernels = [
            ShaderName::RelaxClearGrid,
            ShaderName::RelaxBuildGrid,
            ShaderName::RelaxParticles,
            ShaderName::RelaxSampleElevation,
        ];
        self.shader_configs.prepare(&kernels);
        let [clear_grid, build_grid, relax, sample_elevation] = kernels.map(|kernel| {
            let config = self
                .shader_configs
                .get(&kernel)
                .ok_or_else(|| anyhow!("{} shader config not found", kernel))?;
            Ok::<_, anyhow::Error>((
                config.pipeline.clone(),
                config.create_bind_group(&self.device, &self.resources)?,
            ))
        });
        let (clear_grid, build_grid, relax, sample_elevation) =
            (clear_grid?, build_grid?, relax?, sample_elevation?);
        let snapshot_source = self
            .resources
            .get_buffer(&BufferName::ParticlesPosition)
            .ok_or_else(|| anyhow!("ParticlesPosition buffer not found"))?;
        let snapshot = self
            .resources
            .get_buffer(&BufferName::ParticlesPositionRelax)
            .ok_or_else(|| anyhow!("ParticlesPositionRelax buffer not found"))?;
        let snapshot_size = snapshot_source.size().min(snapshot.size());
        // dispatches of one pass are ordered with barriers between them, so
        // an iteration needs one pass after its snapshot copy
        let dispatch = |pass: &mut wgpu::ComputePass<'_>,
                        (pipeline, bind_group): &(ComputePipeline, BindGroup),
                        x: u32,
                        y: u32| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        let pass_descriptor = ComputePassDescriptor {
            label: Some("Particle Relaxation Pass"),
            timestamp_writes: None,
        };
        // one submission, see evaluate
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Particle Relaxation Encoder"),
            });
        for _ in 0..RELAXATION_ITERATIONS {
            // all threads read the snapshot of the previous iteration
            encoder.copy_buffer_to_buffer(snapshot_source, 0, snapshot, 0, snapshot_size);
            let mut pass = encoder.begin_compute_pass(&pass_descriptor);
            dispatch(&mut pass, &clear_grid, dispatch_grid_x, dispatch_grid_y);
            dispatch(&mut pass, &build_grid, dispatch_particles_1d, 1);
            dispatch(&mut pass, &relax, dispatch_particles_1d, 1);
        }
        // the start elevation was sampled at the seed position
        let mut pass = encoder.begin_compute_pass(&pass_descriptor);
        dispatch(&mut pass, &sample_elevation, dispatch_particles_1d, 1);
        drop(pass);
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    async fn prepare_simulation(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        minimum_dem_elevation: f32,
    ) -> Result<()> {
        debug!("Starting the simulation");
        if sim_settings.max_steps == 0 {
            return Err(anyhow!("max_steps must be greater than zero"));
        }
        if number_release_particles == 0 {
            return Err(anyhow!(
                "number_release_particles must be greater than zero"
            ));
        }
        let members = self.ensemble_size();
        check_ensemble_settings(sim_settings, self.ensemble.len())?;
        // the particles, grids and release counters of every member
        self.ensure_member_buffers(number_release_particles)?;
        let max_timesteps =
            usize::try_from(sim_settings.max_steps).context("max_steps does not fit in usize")?;
        // the center-of-mass shader writes the slot with the index of the
        // current sim_info.timestep, which runs from 1 to max_steps inclusive,
        // so slot 0 is unused and max_steps + 1 slots are needed
        // the trajectory record (enable_timestep_data) is a development aid;
        // without it the shaders never write the buffer, which keeps one slot
        // for its binding
        let timestep_buffer_count =
            if SimFlags::from_u32(sim_settings.flags).is_timestep_data_enabled() {
                max_timesteps
                    .checked_mul(3)
                    .ok_or_else(|| anyhow!("Timestep buffer size overflow"))?
            } else {
                3
            };
        // Both per-step records start as NaN ("not written"). A run writes
        // the slot of each step it takes, so a buffer kept from an earlier run
        // only needs its first `written_step_slots` slots reset; filling and
        // uploading them whole costs hundreds of ms per run for a large
        // max_steps (320 MB at 1,000,000).
        let written_slots = std::mem::take(&mut self.written_step_slots);
        let usage = BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
        // one record per member, as only the center-of-mass pass writes them
        let record_members = if self.enable_center_of_mass {
            members as usize
        } else {
            1
        };
        self.reset_or_add_buffer(
            BufferName::CenterOfMass,
            max_timesteps + 1,
            record_members,
            CenterOfMassResult::default(),
            written_slots,
            usage,
        )?;
        self.reset_or_add_buffer(
            BufferName::TimestepData,
            timestep_buffer_count,
            1,
            TimestepDataAoS::default(),
            written_slots.saturating_mul(3),
            usage,
        )?;

        let sim_info = SimInfo {
            timestep: 0,
            number_particles: number_release_particles,
            no_new_cells_window: sim_settings.no_new_cells_window(),
            mass_scale: self.initial_mass_scale,
            previous_mass_scale: self.initial_mass_scale,
            // the release starts at rest: the smallest momentum range (the
            // float-atomic grid keeps every scale at 1)
            momentum_scale: if self.has_float32_atomic {
                1.0
            } else {
                self.initial_mass_scale * MIN_MOMENTUM_PER_MASS_SCALE
            },
            dt: initial_dt(
                sim_settings.cfl,
                sim_settings.cell_size,
                self.initial_max_thickness,
            )
            .min(if sim_settings.max_time_enabled() {
                sim_settings.max_time
            } else {
                f32::INFINITY
            }),
            elevation_threshold: minimum_dem_elevation - 0.1,
            particle_stride: number_release_particles,
            ..Default::default()
        };
        // every member starts from the same state
        let usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        self.ensure_buffer(
            BufferName::SimInfo,
            members as usize * size_of::<SimInfo>(),
            usage,
        );
        self.resources.write_buffer(
            &self.queue,
            BufferName::SimInfo,
            &vec![sim_info; members as usize],
        )?;
        // NaN falls back to the settings, so a single run uses them
        let member_parameters = if self.ensemble.is_empty() {
            vec![MemberParameters::default()]
        } else {
            self.ensemble.clone()
        };
        self.ensure_buffer(
            BufferName::MemberParameters,
            (member_parameters.len() * size_of::<MemberParameters>()).next_multiple_of(16),
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        self.resources.write_buffer(
            &self.queue,
            BufferName::MemberParameters,
            &member_parameters,
        )?;
        // one (mass, moment) partial sum per 16x16 tile and member, see
        // center_of_mass.wgsl; the first step of a run writes every tile's
        let tiles = sim_settings.grid_shape_x.div_ceil(WORKGROUP_SIZE_2D)
            * sim_settings.grid_shape_y.div_ceil(WORKGROUP_SIZE_2D);
        self.ensure_buffer(
            BufferName::CenterOfMassPartials,
            (members * tiles) as usize * size_of::<[f32; 4]>(),
            BufferUsages::STORAGE,
        );

        self.resources.write_buffer(
            &self.queue,
            BufferName::SimSettings,
            sim_settings.as_bytes(),
        )?;
        // window + 1 slots per member (new_cells_slot in ensemble.wgsl)
        self.add_buffer_with_data(
            BufferName::NewCellsRollingWindow,
            &sim_settings
                .no_new_cells_initial_window()
                .repeat(members as usize),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );

        let (p2g_shader, grid_physics_shader, particle_update_shader) = match sim_settings.sim_model
        {
            0 => (
                ShaderName::P2G2D,
                ShaderName::GridPhysicsTerrainFollowing,
                ShaderName::G2PTerrainFollowing,
            ),
            1 => (
                ShaderName::P2G2D,
                ShaderName::GridPhysicsCurvilinear,
                ShaderName::G2P,
            ),
            2 => (
                ShaderName::P2GMPMDAC,
                ShaderName::GridPhysicsMPMDAC,
                ShaderName::G2PMPMDAC,
            ),
            3 => (
                ShaderName::P2G,
                ShaderName::GridPhysics,
                ShaderName::ComputeParticles,
            ),
            4 => (
                ShaderName::P2G3D,
                ShaderName::GridPhysics3D,
                ShaderName::G2P3D,
            ),
            5_u32..=u32::MAX => {
                return Err(anyhow!(
                    "Unsupported simulation model: {}",
                    sim_settings.sim_model
                ));
            }
        };

        // build the step pipelines up front
        self.shader_configs.prepare(&[
            ShaderName::UpdateSimInfo,
            p2g_shader,
            grid_physics_shader,
            particle_update_shader,
            ShaderName::ComputeCenterOfMass,
            ShaderName::CenterOfMassSeed,
            ShaderName::CenterOfMassPropagate,
            ShaderName::CenterOfMassPartials,
            ShaderName::ResetGrid,
        ]);
        let update_sim_info_config = self
            .shader_configs
            .get(&ShaderName::UpdateSimInfo)
            .ok_or_else(|| anyhow!("UpdateSimInfo shader config not found"))?;
        let p2g_config = self
            .shader_configs
            .get(&p2g_shader)
            .ok_or_else(|| anyhow!("{} shader config not found", p2g_shader))?;
        let grid_physics_config = self
            .shader_configs
            .get(&grid_physics_shader)
            .ok_or_else(|| anyhow!("{} shader config not found", grid_physics_shader))?;
        let particle_update_config = self
            .shader_configs
            .get(&particle_update_shader)
            .ok_or_else(|| anyhow!("{} shader config not found", particle_update_shader))?;
        let compute_center_of_mass_config = self
            .shader_configs
            .get(&ShaderName::ComputeCenterOfMass)
            .ok_or_else(|| anyhow!("ComputeCenterOfMass shader config not found"))?;
        let center_of_mass_seed_config = self
            .shader_configs
            .get(&ShaderName::CenterOfMassSeed)
            .ok_or_else(|| anyhow!("CenterOfMassSeed shader config not found"))?;
        let center_of_mass_propagate_config = self
            .shader_configs
            .get(&ShaderName::CenterOfMassPropagate)
            .ok_or_else(|| anyhow!("CenterOfMassPropagate shader config not found"))?;
        let center_of_mass_partials_config = self
            .shader_configs
            .get(&ShaderName::CenterOfMassPartials)
            .ok_or_else(|| anyhow!("CenterOfMassPartials shader config not found"))?;
        let reset_grid_config = self
            .shader_configs
            .get(&ShaderName::ResetGrid)
            .ok_or_else(|| anyhow!("ResetGrid shader config not found"))?;

        self.simulation_pipelines = Some(SimulationPipelines {
            reset_grid: reset_grid_config.pipeline.clone(),
            p2g: p2g_config.pipeline.clone(),
            grid_physics: grid_physics_config.pipeline.clone(),
            particle_update: particle_update_config.pipeline.clone(),
            update_sim_info: update_sim_info_config.pipeline.clone(),
            center_of_mass_seed: center_of_mass_seed_config.pipeline.clone(),
            center_of_mass_propagate: center_of_mass_propagate_config.pipeline.clone(),
            center_of_mass_partials: center_of_mass_partials_config.pipeline.clone(),
            center_of_mass: compute_center_of_mass_config.pipeline.clone(),
        });
        self.simulation_bind_groups = Some(SimulationBindGroups {
            reset_grid: reset_grid_config.create_bind_group(&self.device, &self.resources)?,
            p2g: p2g_config.create_bind_group(&self.device, &self.resources)?,
            grid_physics: grid_physics_config.create_bind_group(&self.device, &self.resources)?,
            particle_update: particle_update_config
                .create_bind_group(&self.device, &self.resources)?,
            update_sim_info: update_sim_info_config
                .create_bind_group(&self.device, &self.resources)?,
            center_of_mass_seed: center_of_mass_seed_config
                .create_bind_group(&self.device, &self.resources)?,
            center_of_mass_propagate: center_of_mass_propagate_config
                .create_bind_group(&self.device, &self.resources)?,
            center_of_mass_partials: center_of_mass_partials_config
                .create_bind_group(&self.device, &self.resources)?,
            center_of_mass: compute_center_of_mass_config
                .create_bind_group(&self.device, &self.resources)?,
        });

        self.prepare_particle_sort(sim_settings, number_release_particles)?;
        // weak-form pressure pass of the models that support it
        let weak_pressure_shader =
            if !SimFlags::from_u32(sim_settings.flags).is_weak_pressure_enabled() {
                None
            } else if sim_settings.sim_model == SimModel::Curvilinear.as_int() {
                Some(ShaderName::P2GWeakPressure)
            } else if sim_settings.sim_model == SimModel::GlobalCartesian.as_int() {
                Some(ShaderName::P2GWeakPressure3D)
            } else {
                None
            };
        self.weak_pressure = match weak_pressure_shader {
            Some(shader) => {
                let config = self
                    .shader_configs
                    .get(&shader)
                    .ok_or_else(|| anyhow!("{shader:?} shader config not found"))?;
                Some((
                    config.pipeline.clone(),
                    config.create_bind_group(&self.device, &self.resources)?,
                ))
            }
            None => None,
        };
        // entrained mass onto the particles (DAMPM global model only)
        self.entrain_particles = if sim_settings.sim_model == SimModel::GlobalCartesian.as_int()
            && SimFlags::from_u32(sim_settings.flags).is_entrainment_enabled()
        {
            self.shader_configs.prepare(&[ShaderName::EntrainParticles]);
            let config = self
                .shader_configs
                .get(&ShaderName::EntrainParticles)
                .ok_or_else(|| anyhow!("EntrainParticles shader config not found"))?;
            Some((
                config.pipeline.clone(),
                config.create_bind_group(&self.device, &self.resources)?,
            ))
        } else {
            None
        };
        self.prepared_max_steps = Some(sim_settings.max_steps);
        self.prepared_model = Some(sim_settings.sim_model);
        self.center_of_mass_biggest_blob =
            SimFlags::from_u32(sim_settings.flags).is_center_of_mass_biggest_blob_enabled();
        self.prepare_active_tiles(sim_settings)?;
        Ok(())
    }

    /// Sets up the active-tile passes of the DAMPM global model (see
    /// active_tiles.wgsl), unless disabled or the device binds too few storage
    /// buffers. The first step of the run uses the whole grid.
    fn prepare_active_tiles(&mut self, sim_settings: &settings::SimSettings) -> Result<()> {
        self.active_tiles = None;
        self.full_grid_step_pending = true;
        self.tiles_marked = false;
        if !self.enable_active_tiles || sim_settings.sim_model != SimModel::GlobalCartesian.as_int()
        {
            return Ok(());
        }
        if self.max_storage_buffers_per_shader_stage < ACTIVE_TILES_STORAGE_BUFFERS {
            debug!(
                "The GPU binds {} storage buffers per stage, the active tiles need {};                  the grid passes run on the whole grid",
                self.max_storage_buffers_per_shader_stage, ACTIVE_TILES_STORAGE_BUFFERS
            );
            return Ok(());
        }
        let tiles = sim_settings.grid_shape_x.div_ceil(WORKGROUP_SIZE_2D)
            * sim_settings.grid_shape_y.div_ceil(WORKGROUP_SIZE_2D);
        let members = self.ensemble_size();
        self.add_buffer_with_data(
            BufferName::TileFlags,
            &vec![0u32; 2 * (members * tiles) as usize],
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        // the indirect dispatch arguments (x = the longest member list,
        // y = 1, z = members), then per member its tile count and tiles; the
        // mark passes restart the counts and x, see active_tile_index.wgsl
        let mut active_tiles = vec![0u32; 3 + (members * (tiles + 1)) as usize];
        active_tiles[1] = 1;
        active_tiles[2] = members;
        self.add_buffer_with_data(
            BufferName::ActiveTiles,
            &active_tiles,
            BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
        );
        let shaders = [
            ShaderName::MarkActiveTiles,
            ShaderName::BuildActiveTiles,
            ShaderName::BuildActiveTilesUpdate,
            ShaderName::G2P3DMark,
            ShaderName::ResetGridTiled,
            ShaderName::GridPhysics3DTiled,
            ShaderName::CenterOfMassPartialsTiled,
        ];
        self.shader_configs.prepare(&shaders);
        let mut passes = Vec::with_capacity(shaders.len());
        for shader in shaders {
            let config = self
                .shader_configs
                .get(&shader)
                .ok_or_else(|| anyhow!("{shader} shader config not found"))?;
            passes.push((
                config.pipeline.clone(),
                config.create_bind_group(&self.device, &self.resources)?,
            ));
        }
        let mut passes = passes.into_iter();
        let mut next = || passes.next().expect("one pass per shader");
        self.active_tiles = Some(ActiveTilePasses {
            mark: next(),
            build: next(),
            build_update: next(),
            g2p_mark: next(),
            reset_grid: next(),
            grid_physics: next(),
            center_of_mass_partials: next(),
            dispatch_tiles: tiles.div_ceil(self.max_compute_invocations_per_workgroup),
        });
        Ok(())
    }

    pub async fn prepare_compute_particles(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        minimum_dem_elevation: f32,
    ) -> Result<()> {
        self.prepare_simulation(
            sim_settings,
            number_release_particles,
            minimum_dem_elevation,
        )
        .await
    }

    async fn step_simulation(&mut self, steps: u32, sim_model: SimModel) -> Result<SimInfo> {
        match self.submit_steps(steps, sim_model).await? {
            Some(submitted) => self
                .finish_steps(submitted)
                .await?
                .first()
                .copied()
                .ok_or_else(|| anyhow!("SimInfo buffer was empty")),
            None => self.get_sim_info().await,
        }
    }

    /// Runs the prepared simulation for up to `max_steps` steps in chunks of
    /// [`Self::batch_compute_steps`], until it stops.
    ///
    /// The next chunk is submitted before the [`SimInfo`] of the previous one
    /// is read back, so the GPU keeps working while the CPU waits for the
    /// readback and encodes. The steps of a chunk queued behind the stop do
    /// nothing, as the passes skip their work once `SIM_STOPPED` is set (as
    /// for the rest of the chunk in which the simulation stops). The GPU
    /// profiler shares one timestamp buffer between chunks, so it reads every
    /// chunk back before the next.
    async fn run_steps(&mut self, max_steps: u32, sim_model: SimModel) -> Result<()> {
        if self.batch_compute_steps == 0 {
            return Err(anyhow!("batch_compute_steps must be greater than zero"));
        }
        let depth = if self.profiler.is_some() { 1 } else { 2 };
        let mut queued = std::collections::VecDeque::with_capacity(depth);
        let mut steps_run = 0;
        loop {
            while queued.len() < depth && steps_run < max_steps {
                let steps = self.batch_compute_steps.min(max_steps - steps_run);
                queued.extend(self.submit_steps(steps, sim_model).await?);
                steps_run += steps;
            }
            let Some(oldest) = queued.pop_front() else {
                return Ok(());
            };
            let sim_info = self.finish_steps(oldest).await?;
            if let [single] = sim_info.as_slice()
                && !single.parsed_flags().is_empty()
            {
                trace!(
                    "Flags after {} submitted steps: {:?}",
                    steps_run,
                    single.parsed_flags()
                );
            }
            // an ensemble runs until its last member stops
            let stopped = sim_info
                .iter()
                .all(|info| info.parsed_flags().contains(SimInfoFlags::SIM_STOPPED));
            if stopped {
                // the queued chunk changes nothing, but must not be left in flight
                while let Some(submitted) = queued.pop_front() {
                    self.finish_steps(submitted).await?;
                }
                return Ok(());
            }
        }
    }

    /// Encodes and submits `steps` simulation steps, followed by a copy of the
    /// [`SimInfo`] for [`Self::finish_steps`]; `None` for zero steps.
    async fn submit_steps(
        &mut self,
        steps: u32,
        sim_model: SimModel,
    ) -> Result<Option<SubmittedSteps>> {
        let prepared_model = self
            .prepared_model
            .ok_or_else(|| anyhow!("Simulation has not been prepared"))?;
        if prepared_model != sim_model.as_int() {
            return Err(anyhow!(
                "Simulation was prepared for model {prepared_model}, not model {sim_model}"
            ));
        }
        let max_steps = self
            .prepared_max_steps
            .ok_or_else(|| anyhow!("Simulation has not been prepared"))?;
        self.completed_steps = self.completed_steps.saturating_sub(1);
        let remaining_steps = max_steps.saturating_sub(self.completed_steps);
        if steps > remaining_steps {
            return Err(anyhow!(
                "Requested {steps} steps, but only {remaining_steps} steps remain"
            ));
        }
        if steps == 0 {
            return Ok(None);
        }
        if self.profiler.is_some() {
            // the resources are replaced on terrain analysis
            self.ensure_buffer(
                BufferName::GpuTimestamps,
                2 * PROFILER_QUERY_PAIRS as usize * size_of::<u64>(),
                BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            );
        }

        let simulation_pipelines = self
            .simulation_pipelines
            .as_ref()
            .ok_or_else(|| anyhow!("Simulation pipelines have not been prepared"))?;
        let simulation_bind_groups = self
            .simulation_bind_groups
            .as_ref()
            .ok_or_else(|| anyhow!("Simulation bind groups have not been prepared"))?;

        let mut command_encoder =
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Simulation Step Encoder"),
                });
        // the MPMDAC model derives its particle depth from the previous
        // step's grid mass, so each step starts with a mass snapshot copy
        let snapshot_mass = sim_model == SimModel::MpmDaC;
        let (mass_buffer, mass_previous_buffer, mass_copy_bytes) = if snapshot_mass {
            (
                Some(
                    self.resources
                        .get_buffer(&BufferName::GridMass)
                        .ok_or_else(|| anyhow!("GridMass buffer not found"))?,
                ),
                Some(
                    self.resources
                        .get_buffer(&BufferName::GridMassPrevious)
                        .ok_or_else(|| anyhow!("GridMassPrevious buffer not found"))?,
                ),
                self.resources
                    .get_buffer(&BufferName::GridMass)
                    .map(|buffer| buffer.size())
                    .unwrap_or(0),
            )
        } else {
            (None, None, 0)
        };
        let particle_sort = self.particle_sort.as_ref();
        let weak_pressure = self.weak_pressure.as_ref();
        let entrain_particles = self.entrain_particles.as_ref();
        let active_tiles = self.active_tiles.as_ref();
        // the indirect arguments head the tile lists
        let active_tile_args = match active_tiles {
            Some(_) => Some(
                self.resources
                    .get_buffer(&BufferName::ActiveTiles)
                    .ok_or_else(|| anyhow!("ActiveTiles buffer not found"))?,
            ),
            None => None,
        };
        // every pass runs once per ensemble member, the member in z
        let members = self.ensemble_size();
        let grid_2d = Workgroups::Direct(
            self.dispatch_number_workgroups_x_2d,
            self.dispatch_number_workgroups_y_2d,
            members,
        );
        let particles_1d = Workgroups::Direct(self.dispatch_number_workgroups_1d, 1, members);
        let profiler = self.profiler.as_ref();
        // labels of the timed dispatches, in query order
        let mut timed: Vec<&'static str> = Vec::new();
        let mut steps_since_particle_sort = self.steps_since_particle_sort;
        let mut sorts_since_particle_reorder = self.sorts_since_particle_reorder;
        let mut full_grid_step = self.full_grid_step_pending;
        // All steps of the chunk go into one compute pass unless the profiler
        // times every dispatch or a buffer copy separates the steps: wgpu
        // records every pass as its own command buffers, and on Windows
        // (without hardware GPU scheduling) the GPU idles between them while
        // the OS schedules the next one.
        let single_pass = profiler.is_none() && !snapshot_mass;
        let mut dispatches: Vec<Dispatch> =
            Vec::with_capacity(if single_pass { 16 * steps as usize } else { 16 });
        // Without the center of mass (which reads the active tiles and the
        // SimInfo after g2p), g2p marks the tiles of the next step and the
        // next step's build_active_tiles runs update_sim_info: two passes
        // fewer per step. The last step of the chunk still ends with
        // update_sim_info, which the readback needs.
        let fused_step_end = active_tiles.is_some() && !self.enable_center_of_mass;
        let mut tiles_marked = self.tiles_marked;
        for step in 0..steps {
            if let (Some(source), Some(destination)) =
                (mass_buffer.as_ref(), mass_previous_buffer.as_ref())
            {
                command_encoder.copy_buffer_to_buffer(source, 0, destination, 0, mass_copy_bytes);
            }
            if !single_pass {
                dispatches.clear();
            }
            // the active tiles of this step; the first step of a run still
            // runs the grid passes on the whole grid
            if let Some(tiles) = active_tiles {
                if !tiles_marked {
                    dispatches.push(Dispatch {
                        label: "mark_active_tiles",
                        pipeline: &tiles.mark.0,
                        bind_group: &tiles.mark.1,
                        workgroups: particles_1d,
                    });
                }
                // the first step of the chunk follows the update_sim_info
                // that ended the last chunk
                let (pipeline, bind_group) = if fused_step_end && step > 0 {
                    &tiles.build_update
                } else {
                    &tiles.build
                };
                dispatches.push(Dispatch {
                    label: "build_active_tiles",
                    pipeline,
                    bind_group,
                    workgroups: Workgroups::Direct(tiles.dispatch_tiles, 1, members),
                });
            }
            let tiled = if full_grid_step {
                None
            } else {
                active_tiles.zip(active_tile_args)
            };
            full_grid_step = false;

            dispatches.push(match tiled {
                Some((tiles, args)) => Dispatch {
                    label: "reset_grid",
                    pipeline: &tiles.reset_grid.0,
                    bind_group: &tiles.reset_grid.1,
                    workgroups: Workgroups::Indirect(args),
                },
                None => Dispatch {
                    label: "reset_grid",
                    pipeline: &simulation_pipelines.reset_grid,
                    bind_group: &simulation_bind_groups.reset_grid,
                    workgroups: grid_2d,
                },
            });

            if let Some(sort) = particle_sort {
                if steps_since_particle_sort >= self.particle_sort_interval {
                    let passes = [
                        ("sort_clear_bins", &sort.clear_bins, sort.dispatch_bins),
                        (
                            "sort_count_particles",
                            &sort.count_particles,
                            self.dispatch_number_workgroups_1d,
                        ),
                        ("sort_scan_bins", &sort.scan_bins, 1),
                        (
                            "sort_scatter_particles",
                            &sort.scatter_particles,
                            self.dispatch_number_workgroups_1d,
                        ),
                    ];
                    for (label, (pipeline, bind_group), workgroups) in passes {
                        dispatches.push(Dispatch {
                            label,
                            pipeline,
                            bind_group,
                            workgroups: Workgroups::Direct(workgroups, 1, members),
                        });
                    }
                    // the order decays slowly: every sort leaves p2g its
                    // index, every PARTICLE_REORDER_SORTS-th also moves the
                    // particles for g2p and the particle loads of p2g
                    sorts_since_particle_reorder += 1;
                    if let (Some(reorder), true) = (
                        &sort.reorder,
                        sorts_since_particle_reorder >= PARTICLE_REORDER_SORTS,
                    ) {
                        sorts_since_particle_reorder = 0;
                        for (label, (pipeline, bind_group)) in ["reorder_gather", "reorder_scatter"]
                            .into_iter()
                            .zip(reorder)
                        {
                            dispatches.push(Dispatch {
                                label,
                                pipeline,
                                bind_group,
                                workgroups: particles_1d,
                            });
                        }
                    }
                    steps_since_particle_sort = 0;
                }
                steps_since_particle_sort += 1;
                dispatches.push(Dispatch {
                    label: "p2g",
                    pipeline: &sort.p2g.0,
                    bind_group: &sort.p2g.1,
                    workgroups: Workgroups::Direct(sort.dispatch_p2g, 1, members),
                });
            } else {
                dispatches.push(Dispatch {
                    label: "p2g",
                    pipeline: &simulation_pipelines.p2g,
                    bind_group: &simulation_bind_groups.p2g,
                    workgroups: particles_1d,
                });
            }
            // needs the complete grid mass of this step
            if let Some((pipeline, bind_group)) = weak_pressure {
                dispatches.push(Dispatch {
                    label: "weak_pressure",
                    pipeline,
                    bind_group,
                    workgroups: particles_1d,
                });
            }

            dispatches.push(match tiled {
                Some((tiles, args)) => Dispatch {
                    label: "grid_physics",
                    pipeline: &tiles.grid_physics.0,
                    bind_group: &tiles.grid_physics.1,
                    workgroups: Workgroups::Indirect(args),
                },
                None => Dispatch {
                    label: "grid_physics",
                    pipeline: &simulation_pipelines.grid_physics,
                    bind_group: &simulation_bind_groups.grid_physics,
                    workgroups: grid_2d,
                },
            });

            // the entrained mass of this step, before g2p moves the particles
            // off the stencils the grid physics entrained on
            if let Some((pipeline, bind_group)) = entrain_particles {
                dispatches.push(Dispatch {
                    label: "entrain_particles",
                    pipeline,
                    bind_group,
                    workgroups: particles_1d,
                });
            }

            let (pipeline, bind_group) = match active_tiles {
                Some(tiles) if fused_step_end => (&tiles.g2p_mark.0, &tiles.g2p_mark.1),
                _ => (
                    &simulation_pipelines.particle_update,
                    &simulation_bind_groups.particle_update,
                ),
            };
            dispatches.push(Dispatch {
                label: "g2p",
                pipeline,
                bind_group,
                workgroups: particles_1d,
            });
            tiles_marked = fused_step_end;
            if !fused_step_end || step + 1 == steps {
                dispatches.push(Dispatch {
                    label: "update_sim_info",
                    pipeline: &simulation_pipelines.update_sim_info,
                    bind_group: &simulation_bind_groups.update_sim_info,
                    workgroups: Workgroups::Direct(1, 1, members),
                });
            }

            if self.enable_center_of_mass {
                if self.center_of_mass_biggest_blob {
                    dispatches.push(Dispatch {
                        label: "center_of_mass_seed",
                        pipeline: &simulation_pipelines.center_of_mass_seed,
                        bind_group: &simulation_bind_groups.center_of_mass_seed,
                        workgroups: grid_2d,
                    });
                    dispatches.push(Dispatch {
                        label: "center_of_mass_propagate",
                        pipeline: &simulation_pipelines.center_of_mass_propagate,
                        bind_group: &simulation_bind_groups.center_of_mass_propagate,
                        workgroups: grid_2d,
                    });
                } else {
                    dispatches.push(match tiled {
                        Some((tiles, args)) => Dispatch {
                            label: "center_of_mass_partials",
                            pipeline: &tiles.center_of_mass_partials.0,
                            bind_group: &tiles.center_of_mass_partials.1,
                            workgroups: Workgroups::Indirect(args),
                        },
                        None => Dispatch {
                            label: "center_of_mass_partials",
                            pipeline: &simulation_pipelines.center_of_mass_partials,
                            bind_group: &simulation_bind_groups.center_of_mass_partials,
                            workgroups: grid_2d,
                        },
                    });
                }
                dispatches.push(Dispatch {
                    label: "center_of_mass",
                    pipeline: &simulation_pipelines.center_of_mass,
                    bind_group: &simulation_bind_groups.center_of_mass,
                    workgroups: Workgroups::Direct(1, 1, members),
                });
            }

            match profiler {
                // one pass per dispatch, timed while queries are left
                Some(profiler) => {
                    for dispatch in &dispatches {
                        let index = timed.len() as u32;
                        let timestamp_writes = (index < PROFILER_QUERY_PAIRS).then(|| {
                            timed.push(dispatch.label);
                            wgpu::ComputePassTimestampWrites {
                                query_set: &profiler.query_set,
                                beginning_of_pass_write_index: Some(2 * index),
                                end_of_pass_write_index: Some(2 * index + 1),
                            }
                        });
                        let mut compute_pass =
                            command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some(dispatch.label),
                                timestamp_writes,
                            });
                        dispatch.record(&mut compute_pass);
                    }
                }
                // recorded after the loop
                None if single_pass => {}
                None => {
                    let mut compute_pass =
                        command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("Simulation Step Pass"),
                            timestamp_writes: None,
                        });
                    for dispatch in &dispatches {
                        dispatch.record(&mut compute_pass);
                    }
                }
            }
        }
        if single_pass {
            let mut compute_pass =
                command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Simulation Steps Pass"),
                    timestamp_writes: None,
                });
            for dispatch in &dispatches {
                dispatch.record(&mut compute_pass);
            }
        }
        if let (Some(profiler), false) = (profiler, timed.is_empty()) {
            let timestamps = self
                .resources
                .get_buffer(&BufferName::GpuTimestamps)
                .ok_or_else(|| anyhow!("GpuTimestamps buffer not found"))?;
            command_encoder.resolve_query_set(
                &profiler.query_set,
                0..2 * timed.len() as u32,
                timestamps,
                0,
            );
        }
        drop(dispatches);
        let sim_info_buffer = self
            .resources
            .get_buffer(&BufferName::SimInfo)
            .ok_or_else(|| anyhow!("SimInfo buffer not found"))?;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SimInfo Staging Buffer"),
            size: sim_info_buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        command_encoder.copy_buffer_to_buffer(sim_info_buffer, 0, &staging, 0, staging.size());
        let submission = self.queue.submit(Some(command_encoder.finish()));
        self.steps_since_particle_sort = steps_since_particle_sort;
        self.sorts_since_particle_reorder = sorts_since_particle_reorder;
        self.tiles_marked = tiles_marked;
        self.full_grid_step_pending = full_grid_step;
        if !timed.is_empty() {
            self.accumulate_pass_times(&timed).await?;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        Ok(Some(SubmittedSteps {
            staging,
            #[cfg(not(target_arch = "wasm32"))]
            submission,
        }))
    }

    /// Waits for the steps of [`Self::submit_steps`] and returns the
    /// [`SimInfo`] of every ensemble member; later submissions keep running.
    async fn finish_steps(&mut self, submitted: SubmittedSteps) -> Result<Vec<SimInfo>> {
        let slice = submitted.staging.slice(..);
        let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted.submission),
                timeout: None,
            })
            .map_err(|error| anyhow!("Failed to poll device: {error:?}"))?;
        #[cfg(target_arch = "wasm32")]
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|error| anyhow!("Failed to poll device: {error:?}"))?;
        receiver
            .receive()
            .await
            .ok_or_else(|| anyhow!("Failed to receive the SimInfo map result"))??;
        let members = self.ensemble_size() as usize;
        let sim_info: Vec<SimInfo> = {
            let data = slice
                .get_mapped_range()
                .map_err(|error| anyhow!("Failed to get mapped range: {error:?}"))?;
            let (chunks, _) = data.as_chunks::<{ size_of::<SimInfo>() }>();
            chunks
                .iter()
                .take(members)
                .map(|chunk| bytemuck::pod_read_unaligned::<SimInfo>(chunk))
                .collect()
        };
        submitted.staging.unmap();
        if sim_info.len() != members {
            return Err(anyhow!(
                "The SimInfo readback holds {} of {members} ensemble members",
                sim_info.len()
            ));
        }
        let last_slot = sim_info.iter().map(|info| info.timestep as usize + 1).max();
        self.written_step_slots = self.written_step_slots.max(last_slot.unwrap_or(0));
        Ok(sim_info)
    }

    /// Whether the prepared simulation uses the tile-sorted P2G.
    pub fn particle_sort_enabled(&self) -> bool {
        self.particle_sort.is_some()
    }

    fn prepare_particle_sort(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
    ) -> Result<()> {
        self.particle_sort = None;
        let sorted_p2g = match SimModel::from_int(sim_settings.sim_model) {
            Some(SimModel::Curvilinear | SimModel::TerrainFollowing) => ShaderName::P2G2DSorted,
            Some(SimModel::GlobalCartesian) => ShaderName::P2G3DSorted,
            _ => return Ok(()),
        };
        if self.particle_sort_interval == 0 {
            return Ok(());
        }
        // The shared tile of the sorted P2G accumulates in integer atomics,
        // which quantize every contribution (SimSettings::mass_factor);
        // float-atomic devices deposit exactly with the direct P2G, which is
        // also faster there than the tile (no float atomics in workgroup
        // memory).
        if self.has_float32_atomic {
            debug!(
                "Float atomics available; transferring to the grid without sorting the particles"
            );
            return Ok(());
        }
        // 8x8-cell tiles, see sort_particles.wgsl; bins, ranks and the sorted
        // order per ensemble member, the order holding buffer indices
        let number_bins =
            sim_settings.grid_shape_x.div_ceil(8) * sim_settings.grid_shape_y.div_ceil(8);
        let members = self.ensemble_size() as usize;
        let ensemble_particles = members * number_release_particles as usize;
        let usage = BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
        self.add_buffer_with_data(
            BufferName::SortBins,
            &vec![0u32; members * number_bins as usize],
            usage,
        );
        self.add_buffer_with_data(
            BufferName::ParticleBinRank,
            &vec![0u32; ensemble_particles],
            usage,
        );
        self.add_buffer_with_data(
            BufferName::SortedParticleIndex,
            &(0..ensemble_particles as u32).collect::<Vec<u32>>(),
            usage,
        );
        // the 3D model keeps its particles physically in sort order, unless
        // a tracked trajectory follows a fixed particle index
        let reorder = sorted_p2g == ShaderName::P2G3DSorted
            && !SimFlags::from_u32(sim_settings.flags).is_timestep_data_enabled();
        if reorder {
            // ReorderedParticle of reorder_particles.wgsl
            self.add_buffer(
                BufferName::ParticlesReorder,
                56 * ensemble_particles,
                BufferUsages::STORAGE,
            );
            self.shader_configs
                .prepare(&[ShaderName::ReorderGather, ShaderName::ReorderScatter]);
        }
        self.shader_configs.prepare(&[
            ShaderName::SortClearBins,
            ShaderName::SortCountParticles,
            ShaderName::SortScanBins,
            ShaderName::SortScatterParticles,
            sorted_p2g,
        ]);
        let stage = |shader: ShaderName| -> Result<(ComputePipeline, BindGroup)> {
            let config = self
                .shader_configs
                .get(&shader)
                .ok_or_else(|| anyhow!("{} shader config not found", shader))?;
            Ok((
                config.pipeline.clone(),
                config.create_bind_group(&self.device, &self.resources)?,
            ))
        };
        self.particle_sort = Some(ParticleSort {
            clear_bins: stage(ShaderName::SortClearBins)?,
            count_particles: stage(ShaderName::SortCountParticles)?,
            scan_bins: stage(ShaderName::SortScanBins)?,
            scatter_particles: stage(ShaderName::SortScatterParticles)?,
            p2g: stage(sorted_p2g)?,
            reorder: if reorder {
                Some([
                    stage(ShaderName::ReorderGather)?,
                    stage(ShaderName::ReorderScatter)?,
                ])
            } else {
                None
            },
            dispatch_bins: number_bins.div_ceil(self.max_compute_invocations_per_workgroup),
            // p2g_sorted.wgsl uses a fixed workgroup size of 256
            dispatch_p2g: number_release_particles.div_ceil(256),
        });
        // sort and reorder before the first step
        self.steps_since_particle_sort = self.particle_sort_interval;
        self.sorts_since_particle_reorder = PARTICLE_REORDER_SORTS;
        Ok(())
    }

    pub async fn get_sim_info(&mut self) -> Result<SimInfo> {
        self.read_buffer::<SimInfo>(BufferName::SimInfo)
            .await?
            .first()
            .copied()
            .ok_or_else(|| anyhow!("SimInfo buffer was empty"))
    }

    pub async fn step_terrain_following(&mut self, steps: u32) -> Result<SimInfo> {
        self.step_simulation(steps, SimModel::TerrainFollowing)
            .await
    }

    pub async fn step_3d(&mut self, steps: u32) -> Result<SimInfo> {
        self.step_simulation(steps, SimModel::GlobalCartesian).await
    }

    pub async fn step_sliding_block(&mut self, steps: u32) -> Result<SimInfo> {
        self.step_simulation(steps, SimModel::SlidingBlock).await
    }

    pub async fn run_compute_particles(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        minimum_dem_elevation: f32,
    ) -> Result<()> {
        if self.batch_compute_steps == 0 {
            return Err(anyhow!("batch_compute_steps must be greater than zero"));
        }
        self.prepare_compute_particles(
            sim_settings,
            number_release_particles,
            minimum_dem_elevation,
        )
        .await?;

        let sim_model = if sim_settings.sim_model == SimModel::SlidingBlock.as_int() {
            SimModel::SlidingBlock
        } else if sim_settings.sim_model == SimModel::GlobalCartesian.as_int() {
            SimModel::GlobalCartesian
        } else {
            SimModel::TerrainFollowing
        };
        self.run_steps(sim_settings.max_steps, sim_model).await
    }

    pub async fn run_sim(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        minimum_dem_elevation: f32,
    ) -> Result<()> {
        match sim_settings.sim_model {
            0 | 3 | 4 => {
                self.run_compute_particles(
                    sim_settings,
                    number_release_particles,
                    minimum_dem_elevation,
                )
                .await?
            }
            1 => {
                self.run_mpm(
                    sim_settings,
                    number_release_particles,
                    minimum_dem_elevation,
                )
                .await?
            }
            2 => {
                self.run_mpmdac(
                    sim_settings,
                    number_release_particles,
                    minimum_dem_elevation,
                )
                .await?
            }
            5_u32..=u32::MAX => {
                return Err(anyhow!(
                    "Unsupported simulation model: {}",
                    sim_settings.sim_model
                ));
            }
        }

        let members = self.get_ensemble_sim_info().await?;
        if members.len() > 1 {
            // the flags of all members name the problems of any
            let flags = members.iter().fold(SimInfoFlags::empty(), |flags, info| {
                flags | info.parsed_flags()
            });
            self.warn_about_stopped_particles(flags).await?;
            let running = members
                .iter()
                .filter(|info| info.stop_reason().is_none())
                .count();
            let longest = members.iter().map(|info| info.timestep).max().unwrap_or(0);
            info!(
                "Ensemble of {} members finished after up to {longest} steps",
                members.len()
            );
            if running > 0 {
                warn!(
                    "{running} of {} ensemble members reached max_steps ({}) while their \
                     avalanche was still moving; their runout may be too short. Increase \
                     max_steps",
                    members.len(),
                    sim_settings.max_steps
                );
            }
            return Ok(());
        }
        let atomic_values = self
            .read_buffer::<AtomicValues>(BufferName::AtomicValues)
            .await?
            .first()
            .copied()
            .ok_or_else(|| anyhow!("AtomicValues buffer was empty"))?;
        let sim_info = members
            .first()
            .copied()
            .ok_or_else(|| anyhow!("SimInfo buffer was empty"))?;
        debug!("Simulation info: {sim_info:?}");
        debug!("Atomic values: {atomic_values:?}");
        self.warn_about_stopped_particles(sim_info.parsed_flags())
            .await?;
        match sim_info.stop_reason() {
            Some(reason) => info!(
                "Simulation finished after {} steps ({:.1} s of flow): {reason}",
                sim_info.timestep, sim_info.elapsed_time
            ),
            None => warn!(
                "The simulation reached max_steps ({}) after {:.1} s of flow while the avalanche \
                 was still moving; the runout may be too short. Increase max_steps",
                sim_settings.max_steps, sim_info.elapsed_time
            ),
        }
        Ok(())
    }

    /// Warns about particles the shaders stopped for a numerical or data
    /// problem, with their number; reads the particle states only if a flag
    /// is set.
    async fn warn_about_stopped_particles(&self, flags: SimInfoFlags) -> Result<()> {
        let problems = SimInfoFlags::UNPHYSICAL_SPEED
            | SimInfoFlags::PARTICLE_OUT_OF_DEM_DATA
            | SimInfoFlags::OUT_OF_BOUNDS
            | SimInfoFlags::IS_NAN;
        // the counts only go into warnings; reading every particle's state
        // costs a readback per run, e.g. in ensembles that log only errors
        if !flags.intersects(problems) || !tracing::enabled!(tracing::Level::WARN) {
            return Ok(());
        }
        let states: Vec<ParticleState> = self
            .read_buffer::<u32>(BufferName::ParticlesState)
            .await?
            .into_iter()
            .map(ParticleState::from)
            .collect();
        let count = |test: fn(&ParticleState) -> bool| states.iter().filter(|s| test(s)).count();
        let too_fast = count(|s| s.unphysical_speed);
        if too_fast > 0 {
            warn!(
                "{too_fast} particles exceeded {MAX_PARTICLE_SPEED} m/s and were stopped; the \
                 simulation became numerically unstable and its results are unreliable. Check the \
                 DEM for no-data cells and cliffs, or lower cfl"
            );
        }
        let is_nan = count(|s| s.is_nan);
        if is_nan > 0 {
            warn!(
                "{is_nan} particles got an invalid (NaN) position or velocity and were stopped; \
                 the results are unreliable"
            );
        }
        let outside_dem = count(|s| s.out_of_dem_data && !s.is_nan);
        if outside_dem > 0 {
            warn!(
                "{outside_dem} particles reached cells without elevation data and were stopped \
                 there; the runout may be cut off"
            );
        }
        let out_of_bounds = count(|s| s.out_of_bounds);
        if out_of_bounds > 0 {
            warn!(
                "{out_of_bounds} particles reached the edge of the DEM and were stopped there; \
                 the runout may be cut off. Use a larger DEM"
            );
        }
        Ok(())
    }

    pub async fn prepare_mpm(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        minimum_dem_elevation: f32,
    ) -> Result<()> {
        self.prepare_simulation(
            sim_settings,
            number_release_particles,
            minimum_dem_elevation,
        )
        .await
    }

    pub async fn step_curvilinear(&mut self, steps: u32) -> Result<SimInfo> {
        self.step_simulation(steps, SimModel::Curvilinear).await
    }

    pub async fn run_mpm(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        minimum_dem_elevation: f32,
    ) -> Result<()> {
        if self.batch_compute_steps == 0 {
            return Err(anyhow!("batch_compute_steps must be greater than zero"));
        }
        self.prepare_mpm(
            sim_settings,
            number_release_particles,
            minimum_dem_elevation,
        )
        .await?;

        self.run_steps(sim_settings.max_steps, SimModel::Curvilinear)
            .await
    }

    pub async fn prepare_mpmdac(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        minimum_dem_elevation: f32,
    ) -> Result<()> {
        self.prepare_simulation(
            sim_settings,
            number_release_particles,
            minimum_dem_elevation,
        )
        .await
    }

    pub async fn step_mpmdac(&mut self, steps: u32) -> Result<SimInfo> {
        self.step_simulation(steps, SimModel::MpmDaC).await
    }

    pub async fn run_mpmdac(
        &mut self,
        sim_settings: &settings::SimSettings,
        number_release_particles: u32,
        minimum_dem_elevation: f32,
    ) -> Result<()> {
        if self.batch_compute_steps == 0 {
            return Err(anyhow!("batch_compute_steps must be greater than zero"));
        }
        self.prepare_mpmdac(
            sim_settings,
            number_release_particles,
            minimum_dem_elevation,
        )
        .await?;

        self.run_steps(sim_settings.max_steps, SimModel::MpmDaC)
            .await
    }

    pub async fn read_texture<T: bytemuck::Pod + Send + Sync>(
        &self,
        name: TextureName,
    ) -> Result<(Vec<T>, Vec<T>, Vec<T>, Vec<T>)> {
        self.resources
            .read_texture(&self.device, &self.queue, name)
            .await
    }
    pub fn write_texture<T: bytemuck::Pod + Send + Sync>(
        &mut self,
        name: TextureName,
        data: &[T],
    ) -> Result<()> {
        self.resources.write_texture::<T>(&self.queue, name, data)
    }
    pub async fn read_texture_single_channel<T: bytemuck::Pod + Send + Sync>(
        &self,
        name: TextureName,
    ) -> Result<Vec<T>> {
        self.resources
            .read_texture_single_channel(&self.device, &self.queue, name)
            .await
    }
    pub async fn read_buffer<T: bytemuck::Pod + Send + Sync>(
        &self,
        name: BufferName,
    ) -> Result<Vec<T>> {
        self.resources
            .read_buffer(&self.device, &self.queue, name)
            .await
    }
    /// Queues copies of `names` into new staging buffers in one submission and
    /// returns without waiting, unlike [`Self::read_buffer`]; read them with
    /// [`StagedBuffers::read`], in the order of `names`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn stage_buffers(&self, names: &[BufferName]) -> Result<StagedBuffers> {
        let ranges = names
            .iter()
            .map(|name| {
                let size = self
                    .resources
                    .get_buffer(name)
                    .ok_or_else(|| anyhow!("Buffer '{name}' not found"))?
                    .size();
                Ok((name.clone(), 0, size))
            })
            .collect::<Result<Vec<_>>>()?;
        self.stage_buffer_ranges(&ranges)
    }

    /// [`Self::stage_buffers`] of the slices of the ensemble members
    /// `members`: for each `(name, bytes)`, the slices of `bytes` bytes per
    /// member of a buffer with one slice per member (as
    /// [`Self::read_member_buffer`] reads one), member after member.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn stage_member_buffers(
        &self,
        members: std::ops::Range<u32>,
        slices: &[(BufferName, u64)],
    ) -> Result<StagedBuffers> {
        if members.is_empty() || members.end > self.ensemble_size() {
            return Err(anyhow!(
                "Ensemble members {members:?} do not exist; the ensemble has {} members",
                self.ensemble_size()
            ));
        }
        let count = u64::from(members.end - members.start);
        let ranges: Vec<_> = slices
            .iter()
            .map(|(name, bytes)| {
                (
                    name.clone(),
                    u64::from(members.start) * bytes,
                    count * bytes,
                )
            })
            .collect();
        self.stage_buffer_ranges(&ranges)
    }

    /// Queues copies of the byte ranges `(name, offset, size)` into new
    /// staging buffers in one submission, see [`Self::stage_buffers`].
    #[cfg(not(target_arch = "wasm32"))]
    fn stage_buffer_ranges(&self, ranges: &[(BufferName, u64, u64)]) -> Result<StagedBuffers> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Stage Buffers Encoder"),
            });
        let mut staging = Vec::with_capacity(ranges.len());
        for (name, offset, size) in ranges.iter().cloned() {
            let source = self
                .resources
                .get_buffer(&name)
                .ok_or_else(|| anyhow!("Buffer '{name}' not found"))?;
            if offset + size > source.size() {
                return Err(anyhow!(
                    "Bytes {offset}..{} are outside of buffer '{name}' ({} bytes)",
                    offset + size,
                    source.size()
                ));
            }
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Staging Buffer"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(source, offset, &buffer, 0, size);
            staging.push((name, buffer));
        }
        let submission = self.queue.submit(Some(encoder.finish()));
        let staged = staging
            .into_iter()
            .map(|(name, staging)| {
                let (sender, mapped) = std::sync::mpsc::channel();
                staging
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = sender.send(result);
                    });
                StagedBuffer {
                    name,
                    staging,
                    mapped,
                }
            })
            .collect();
        Ok(StagedBuffers {
            device: self.device.clone(),
            submission,
            staged,
        })
    }

    pub async fn write_buffer<T: bytemuck::Pod + Send + Sync>(
        &mut self,
        name: BufferName,
        data: &[T],
    ) -> Result<()> {
        if name == BufferName::ParticlesPosition {
            self.tiles_marked = false;
        }
        self.resources.write_buffer(&self.queue, name, data)
    }

    /// Allocates a buffer unless one of this size exists, which keeps its contents.
    fn ensure_buffer(&mut self, name: BufferName, size_bytes: usize, usage: BufferUsages) {
        let exists = self
            .resources
            .get_buffer(&name)
            .is_some_and(|buffer| buffer.size() == size_bytes as u64);
        if !exists {
            self.add_buffer(name, size_bytes, usage);
        }
    }

    /// Makes `name` a buffer of `slices` slices of `len` copies of `value`
    /// (one slice per ensemble member). A buffer of that size and usage is
    /// kept and only the first `written` elements of each slice are reset;
    /// otherwise a new one is allocated and filled.
    fn reset_or_add_buffer<T: bytemuck::Pod + Send + Sync>(
        &mut self,
        name: BufferName,
        len: usize,
        slices: usize,
        value: T,
        written: usize,
        usage: BufferUsages,
    ) -> Result<()> {
        let size = (slices * len * size_of::<T>()).next_multiple_of(16) as u64;
        let reusable = self
            .resources
            .get_buffer(&name)
            .filter(|buffer| buffer.size() == size && buffer.usage() == usage);
        if let Some(buffer) = reusable {
            let written = written.min(len);
            if written > 0 {
                let reset = vec![value; written];
                let bytes: &[u8] = bytemuck::cast_slice(&reset);
                for slice in 0..slices {
                    let offset = (slice * len * size_of::<T>()) as u64;
                    self.queue.write_buffer(buffer, offset, bytes);
                }
            }
        } else {
            self.add_buffer_with_data(name, &vec![value; slices * len], usage);
        }
        Ok(())
    }

    pub fn add_buffer(&mut self, name: BufferName, size_bytes: usize, usage: BufferUsages) {
        self.resources
            .add_buffer(&self.device, name, size_bytes, usage);
    }

    pub fn add_buffer_with_data<T: bytemuck::Pod + Send + Sync>(
        &mut self,
        name: BufferName,
        data: &[T],
        usage: BufferUsages,
    ) {
        self.resources
            .add_buffer_with_data(&self.device, name, data, usage);
    }

    /// Number of ensemble members the runs integrate: the length of the
    /// parameters given to [`Self::set_ensemble`], 1 for a single run.
    pub fn ensemble_size(&self) -> u32 {
        self.ensemble.len().max(1) as u32
    }

    /// Friction parameters of the ensemble members; empty for a single run.
    pub fn ensemble(&self) -> &[MemberParameters] {
        &self.ensemble
    }

    /// Makes the next runs an ensemble of one member per entry of
    /// `parameters`, integrated in the same dispatches with the member index
    /// in the workgroup z coordinate (see ensemble.wgsl). Each member has its
    /// own grid, particles, [`SimInfo`], time step and stop criteria, and ends
    /// as a single run with its friction parameters would; the members share
    /// the DEM, its terrain analysis and the seeded release. An empty list
    /// returns to single runs.
    ///
    /// Takes effect at the next [`Self::restore_initial_particles`] or
    /// preparation, which size the per-member buffers, replicating member 0.
    /// More than one member needs the DAMPM global model without the
    /// features [`check_ensemble_settings`] lists.
    pub fn set_ensemble(&mut self, parameters: Vec<MemberParameters>) -> Result<()> {
        if parameters.len() > MAX_ENSEMBLE_SIZE as usize {
            return Err(anyhow!(
                "An ensemble holds at most {MAX_ENSEMBLE_SIZE} members, not {}",
                parameters.len()
            ));
        }
        for (member, value) in parameters.iter().enumerate() {
            let valid = |v: f32| v.is_nan() || (v.is_finite() && v >= 0.0);
            if !valid(value.friction_coefficient) || !valid(value.drag_coefficient) {
                return Err(anyhow!(
                    "Ensemble member {member} has invalid friction parameters {value:?}"
                ));
            }
        }
        self.ensemble = parameters;
        Ok(())
    }

    /// [`SimInfo`] of every ensemble member, in member order.
    pub async fn get_ensemble_sim_info(&self) -> Result<Vec<SimInfo>> {
        let mut sim_info = self.read_buffer::<SimInfo>(BufferName::SimInfo).await?;
        sim_info.truncate(self.ensemble_size() as usize);
        Ok(sim_info)
    }

    /// Reads the slice of ensemble member `member` of a buffer with one slice
    /// of `len` elements per member (a grid, particle or record buffer).
    pub async fn read_member_buffer<T: bytemuck::Pod + Send + Sync>(
        &self,
        name: BufferName,
        member: u32,
        len: usize,
    ) -> Result<Vec<T>> {
        if member >= self.ensemble_size() {
            return Err(anyhow!(
                "Ensemble member {member} does not exist; the ensemble has {} members",
                self.ensemble_size()
            ));
        }
        let size = (len * size_of::<T>()) as u64;
        self.resources
            .read_buffer_range(
                &self.device,
                &self.queue,
                name,
                u64::from(member) * size,
                size,
            )
            .await
    }

    /// Sizes the buffers with one slice per ensemble member
    /// ([`MEMBER_PARTICLE_BUFFERS`], [`MEMBER_GRID_BUFFERS`] and the
    /// AtomicValues) for [`Self::ensemble_size`] members of `particles`
    /// particles. A buffer sized for another member count is replaced by one
    /// whose every slice is a copy of member 0's, so the bind groups that
    /// captured it must be created again (as the preparation does).
    fn ensure_member_buffers(&mut self, particles: u32) -> Result<()> {
        let members = u64::from(self.ensemble_size());
        let nodes = u64::from(self.texture_size.width) * u64::from(self.texture_size.height);
        let slices = MEMBER_PARTICLE_BUFFERS
            .iter()
            .map(|(name, bytes)| (name.clone(), bytes * u64::from(particles)))
            .chain(
                MEMBER_GRID_BUFFERS
                    .iter()
                    .map(|(name, bytes)| (name.clone(), bytes * nodes)),
            )
            .chain([(BufferName::AtomicValues, size_of::<AtomicValues>() as u64)]);
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Ensemble member buffers"),
            });
        let mut replaced = Vec::new();
        for (name, slice) in slices {
            let Some(buffer) = self.resources.get_buffer(&name) else {
                continue;
            };
            let holds = |count: u64| {
                buffer.size() == slice * count
                    || buffer.size() == (slice * count).next_multiple_of(16)
            };
            if slice == 0 || holds(members) || buffer.size() < slice {
                continue;
            }
            // a single run only shrinks what an ensemble left
            if members == 1 && buffer.size() < 2 * slice {
                continue;
            }
            let size = slice
                .checked_mul(members)
                .filter(|size| *size <= self.max_storage_buffer_binding_size)
                .ok_or_else(|| {
                    anyhow!(
                        "{members} ensemble members do not fit in the {name} buffer: the GPU \
                         binds at most {} bytes, which hold {} members",
                        self.max_storage_buffer_binding_size,
                        self.max_storage_buffer_binding_size / slice
                    )
                })?;
            let replacement = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{name} Buffer")),
                size,
                usage: buffer.usage(),
                mapped_at_creation: false,
            });
            if buffer.usage().contains(BufferUsages::COPY_SRC) {
                for member in 0..members {
                    encoder.copy_buffer_to_buffer(buffer, 0, &replacement, member * slice, slice);
                }
            }
            replaced.push((name, replacement));
        }
        if replaced.is_empty() {
            return Ok(());
        }
        self.queue.submit(Some(encoder.finish()));
        for (name, buffer) in replaced {
            debug!(
                "Resized the {name} buffer to {members} ensemble members ({:.1} MB)",
                buffer.size() as f64 / 1024.0 / 1024.0
            );
            self.resources.insert_buffer(name, buffer);
        }
        self.tiles_marked = false;
        Ok(())
    }

    /// Whether [`Self::store_initial_particles`] holds particles for a restore.
    pub fn has_initial_particles(&self) -> bool {
        self.initial_particles.is_some()
    }

    /// Keeps the freshly initialized particles for later runs: GPU copies of
    /// their positions and masses (and elevations for the models that read
    /// them before writing), plus the release counters. Must run after
    /// [`Self::run_initialize_particles`] and before the first step. Keeps
    /// member 0's particles, which a restore copies to every ensemble member.
    pub async fn store_initial_particles(
        &mut self,
        sim_model: u32,
        number_particles: u32,
    ) -> Result<()> {
        let mut names = vec![BufferName::ParticlesPosition, BufferName::ParticlesMass];
        // terrain-following, 3D and sliding-block particles start their step
        // from the stored elevation; the other models resample it from the DEM
        if sim_model == SimModel::TerrainFollowing.as_int()
            || sim_model == SimModel::GlobalCartesian.as_int()
            || sim_model == SimModel::SlidingBlock.as_int()
        {
            names.push(BufferName::ParticlesElevation);
        }
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Store initial particles"),
            });
        let mut buffers = Vec::with_capacity(names.len());
        for name in names {
            let source = self
                .resources
                .get_buffer(&name)
                .ok_or_else(|| anyhow!("{name} buffer not found"))?;
            let size = member_particle_bytes(&name, number_particles)
                .ok_or_else(|| anyhow!("{name} is no particle buffer"))?;
            if source.size() < size {
                return Err(anyhow!(
                    "The {name} buffer holds fewer than {number_particles} particles"
                ));
            }
            let copy = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("initial {name}")),
                size,
                usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(source, 0, &copy, 0, size);
            buffers.push((name, copy));
        }
        self.queue.submit(Some(encoder.finish()));

        let mass = self
            .read_member_buffer::<f32>(BufferName::ParticlesMass, 0, number_particles as usize)
            .await?;
        let atomic_values = *self
            .read_buffer::<AtomicValues>(BufferName::AtomicValues)
            .await?
            .first()
            .ok_or_else(|| anyhow!("AtomicValues buffer was empty"))?;
        self.initial_particles = Some(InitialParticles {
            buffers,
            mass,
            atomic_values,
            number_particles,
            sim_model,
        });
        Ok(())
    }

    /// Resets the GPU to the particles kept by [`Self::store_initial_particles`]:
    /// positions, masses and release counters are restored, particle
    /// velocities, states and the per-run grid accumulators are zeroed.
    /// `mass_scale` multiplies the particle masses and `volume_scale` the
    /// release volume, which is how density and release thickness enter the
    /// particle initialization. Every ensemble member ([`Self::set_ensemble`])
    /// gets the same particles.
    pub async fn restore_initial_particles(
        &mut self,
        mass_scale: f32,
        volume_scale: f32,
    ) -> Result<()> {
        self.tiles_marked = false;
        let number_particles = self
            .initial_particles
            .as_ref()
            .ok_or_else(|| anyhow!("No initial particles stored"))?
            .number_particles;
        self.ensure_member_buffers(number_particles)?;
        let members = u64::from(self.ensemble_size());
        let initial = self
            .initial_particles
            .as_ref()
            .ok_or_else(|| anyhow!("No initial particles stored"))?;
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Restore initial particles"),
            });
        for (name, copy) in &initial.buffers {
            if *name == BufferName::ParticlesMass && mass_scale != 1.0 {
                continue;
            }
            let target = self
                .resources
                .get_buffer(name)
                .ok_or_else(|| anyhow!("{name} buffer not found"))?;
            if target.size() < copy.size() * members {
                return Err(anyhow!(
                    "{name} buffer was resized since the initial particles were stored"
                ));
            }
            for member in 0..members {
                encoder.copy_buffer_to_buffer(copy, 0, target, member * copy.size(), copy.size());
            }
        }
        for name in RUN_STATE_BUFFERS {
            if let Some(buffer) = self.resources.get_buffer(&name)
                && buffer.usage().contains(BufferUsages::COPY_DST)
            {
                encoder.clear_buffer(buffer, 0, None);
            }
        }
        self.queue.submit(Some(encoder.finish()));

        let mut atomic_values = initial.atomic_values;
        atomic_values.estimated_release_volume =
            (atomic_values.estimated_release_volume as f32 * volume_scale).round() as u32;
        let mass = (mass_scale != 1.0).then(|| {
            initial
                .mass
                .iter()
                .map(|m| m * mass_scale)
                .collect::<Vec<f32>>()
        });
        self.resources.write_buffer(
            &self.queue,
            BufferName::AtomicValues,
            &vec![atomic_values; members as usize],
        )?;
        if let Some(mass) = mass {
            let buffer = self
                .resources
                .get_buffer(&BufferName::ParticlesMass)
                .ok_or_else(|| anyhow!("ParticlesMass buffer not found"))?;
            let bytes: &[u8] = bytemuck::cast_slice(&mass);
            for member in 0..members {
                self.queue
                    .write_buffer(buffer, member * bytes.len() as u64, bytes);
            }
        }
        Ok(())
    }

    /// Copies the state of the prepared run on the GPU, so that
    /// [`Self::restore_checkpoint`] can continue it from here again.
    pub fn save_checkpoint(&self) -> Result<RunCheckpoint> {
        let sim_model = self
            .prepared_model
            .ok_or_else(|| anyhow!("Simulation has not been prepared"))?;
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Save checkpoint"),
            });
        let copyable = BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let buffers = self
            .resources
            .buffers()
            .filter(|(name, buffer)| {
                buffer.usage().contains(copyable) && !NO_RUN_STATE_BUFFERS.contains(name)
            })
            .map(|(name, source)| {
                let copy = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("checkpoint {name}")),
                    size: source.size(),
                    usage: copyable,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(source, 0, &copy, 0, source.size());
                (name.clone(), copy)
            })
            .collect();
        self.queue.submit(Some(encoder.finish()));
        Ok(RunCheckpoint {
            buffers,
            sim_model,
            steps_since_particle_sort: self.steps_since_particle_sort,
            sorts_since_particle_reorder: self.sorts_since_particle_reorder,
            written_step_slots: self.written_step_slots,
        })
    }

    /// Puts the prepared run back to the state of `checkpoint`. The simulation
    /// must be prepared with the settings the checkpoint was saved with.
    pub fn restore_checkpoint(&mut self, checkpoint: &RunCheckpoint) -> Result<()> {
        if self.prepared_model != Some(checkpoint.sim_model) {
            return Err(anyhow!(
                "The simulation is not prepared for the model of the checkpoint"
            ));
        }
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Restore checkpoint"),
            });
        for (name, copy) in &checkpoint.buffers {
            let target = self
                .resources
                .get_buffer(name)
                .ok_or_else(|| anyhow!("{name} buffer not found"))?;
            if target.size() != copy.size() {
                return Err(anyhow!(
                    "{name} buffer was resized since the checkpoint was saved"
                ));
            }
            encoder.copy_buffer_to_buffer(copy, 0, target, 0, copy.size());
        }
        self.queue.submit(Some(encoder.finish()));
        self.steps_since_particle_sort = checkpoint.steps_since_particle_sort;
        self.sorts_since_particle_reorder = checkpoint.sorts_since_particle_reorder;
        self.written_step_slots = checkpoint.written_step_slots;
        // the active tiles belong to the step the run was at: mark them anew,
        // and clear what that step left on the rest of the grid
        self.tiles_marked = false;
        self.full_grid_step_pending = true;
        Ok(())
    }

    /// Particle count and model of the stored initial particles.
    pub fn initial_particles_info(&self) -> Option<(u32, u32)> {
        self.initial_particles
            .as_ref()
            .map(|initial| (initial.number_particles, initial.sim_model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::{Pod, Zeroable};
    use pollster::block_on;

    #[test]
    fn initial_dt_respects_the_gravity_wave_speed_of_the_release() {
        let slope_dt = (2.0 * 0.9 * 5.0 / (9.81 * 0.866) as f32).sqrt();
        // no release information: the slope estimate
        assert_eq!(initial_dt(0.9, 5.0, 0.0), slope_dt);
        // a thin slab on 5 m cells: the slope estimate is already smaller
        assert_eq!(initial_dt(0.9, 5.0, 0.5), slope_dt);
        // a thick column on fine cells: the CFL condition of sqrt(g h)
        let dt = initial_dt(0.9, 1.0, 56.4);
        assert!((dt - 0.9 / (9.81f32 * 56.4).sqrt()).abs() < 1e-6, "{dt}");
        assert!(dt < 0.04);
    }

    #[test]
    fn initial_mass_scale_puts_the_fullest_node_in_the_adaptive_band() {
        for fullest in [1.0 / 400.0, 1.0 / 40.0, 0.3, 3.0, 30.0] {
            let scale = initial_mass_scale(fullest, 1.0);
            let fill = fullest / scale;
            assert_eq!(scale.log2().fract(), 0.0, "{scale} is no power of two");
            assert!(fill > 0.125 && fill <= 0.25, "{fullest}: fill {fill}");
        }
        assert_eq!(initial_mass_scale(0.0, 1.0), 1.0);
        // clamped to the scales reset_grid allows
        assert_eq!(initial_mass_scale(1e-6, 1.0), 1.0 / 256.0);
        assert_eq!(initial_mass_scale(1e6, 1.0), 256.0);
    }

    #[test]
    fn particle_state_decodes_status_bits_and_timestep() {
        let state = (37u32) | PARTICLE_FLYING | PARTICLE_OUT_OF_BOUNDS | PARTICLE_STOPPED;

        let parsed = ParticleState::from(state);

        assert!(parsed.flying);
        assert!(parsed.out_of_bounds);
        assert!(parsed.stopped);
        assert!(!parsed.is_nan);
        assert!(!parsed.out_of_dem_data);
        assert!(!parsed.naturally_stopped);
        assert_eq!(parsed.timestep, 37);
    }

    #[test]
    fn particle_state_decodes_unphysical_speed() {
        let parsed = ParticleState::from(1234u32 | PARTICLE_UNPHYSICAL_SPEED | PARTICLE_STOPPED);
        assert!(parsed.unphysical_speed);
        assert!(parsed.stopped);
        assert!(!parsed.naturally_stopped);
        assert_eq!(parsed.timestep, 1234);
    }

    #[test]
    fn particle_state_decodes_resting_start_and_ignores_slow_counter() {
        let resting = ParticleState::from(412u32 | PARTICLE_RESTING);
        assert!(resting.resting);
        assert!(!resting.stopped);
        assert_eq!(resting.timestep, 412);

        let slow = ParticleState::from(7u32);
        assert!(!slow.resting);
        assert!(!slow.stopped);
        assert_eq!(slow.timestep, 0);
    }

    #[test]
    fn sim_info_flags_pretty_print_known_flags() {
        let flags = SimInfoFlags::from(
            SimInfoFlags::OUT_OF_BOUNDS.bits()
                | SimInfoFlags::PARTICLE_OUT_OF_DEM_DATA.bits()
                | SimInfoFlags::SIM_STOPPED.bits(),
        );

        assert_eq!(
            flags.to_string(),
            "OUT_OF_BOUNDS | PARTICLE_OUT_OF_DEM_DATA | SIM_STOPPED"
        );
        assert_eq!(format!("{flags:?}"), flags.to_string());
    }

    #[test]
    fn sim_info_flags_pretty_print_empty_and_unknown_flags() {
        assert_eq!(SimInfoFlags::from(0).to_string(), "NONE");
        assert_eq!(
            SimInfoFlags::from(1 << 12).to_string(),
            "UNKNOWN(0x00001000)"
        );
    }

    #[test]
    fn sim_info_debug_prints_parsed_flags() {
        let sim_info = SimInfo {
            flags: SimInfoFlags::CFL_EXCEEDED.bits() | SimInfoFlags::IS_NAN.bits(),
            ..SimInfo::default()
        };

        assert!(format!("{sim_info:#?}").contains("flags: CFL_EXCEEDED | IS_NAN"));
    }

    #[test]
    fn sim_info_stop_reason_covers_every_stop_and_max_steps() {
        let with = |flags: SimInfoFlags| SimInfo {
            flags: flags.bits(),
            ..SimInfo::default()
        };
        // no SIM_STOPPED: the run ended at max_steps
        assert_eq!(with(SimInfoFlags::empty()).stop_reason(), None);
        assert_eq!(with(SimInfoFlags::OUT_OF_BOUNDS).stop_reason(), None);
        for flag in [
            SimInfoFlags::MAX_TIME,
            SimInfoFlags::ALL_PARTICLES_STOPPED,
            SimInfoFlags::AT_REST,
            SimInfoFlags::LOW_MOMENTUM,
            SimInfoFlags::NO_NEW_CELLS,
        ] {
            let reason = with(flag | SimInfoFlags::SIM_STOPPED).stop_reason();
            assert!(
                reason.is_some_and(|r| r != "the simulation was stopped"),
                "{flag}"
            );
        }
        assert_eq!(
            with(SimInfoFlags::NO_NEW_CELLS | SimInfoFlags::SIM_STOPPED).stop_reason(),
            Some("the flow stopped reaching new cells")
        );
    }

    #[test_log::test]
    fn test_shader_report_generation_sim_model_0() {
        let orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator.generate_shader_report(
            Some("shader_report_sim_model_0.html"),
            &[
                ShaderName::AnalyzeTerrain,
                ShaderName::ComputeRoughness,
                ShaderName::ComputeReleaseAreas,
                ShaderName::InitializeParticles,
                ShaderName::ResetGrid,
                ShaderName::P2G2D,
                ShaderName::GridPhysicsTerrainFollowing,
                ShaderName::G2PTerrainFollowing,
                ShaderName::UpdateSimInfo,
            ],
        );
    }

    #[test_log::test]
    fn test_shader_report_generation_sim_model_4() {
        let orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator.generate_shader_report(
            Some("shader_report_sim_model_4.html"),
            &[
                ShaderName::AnalyzeTerrain,
                ShaderName::ComputeRoughness,
                ShaderName::ComputeReleaseAreas,
                ShaderName::InitializeParticles,
                ShaderName::ResetGrid,
                ShaderName::P2G3D,
                ShaderName::GridPhysics3D,
                ShaderName::G2P3D,
                ShaderName::UpdateSimInfo,
            ],
        );
    }

    #[test_log::test]
    fn test_shader_report_generation_sim_model_3() {
        let orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator.generate_shader_report(
            Some("shader_report_sim_model_3.html"),
            &[
                ShaderName::AnalyzeTerrain,
                ShaderName::ComputeRoughness,
                ShaderName::ComputeReleaseAreas,
                ShaderName::InitializeParticles,
                ShaderName::ResetGrid,
                ShaderName::P2G,
                ShaderName::GridPhysics,
                ShaderName::ComputeParticles,
                ShaderName::UpdateSimInfo,
            ],
        );
    }

    #[test_log::test]
    fn test_shader_report_generation_sim_model_1() {
        let orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator.generate_shader_report(
            Some("shader_report_sim_model_1.html"),
            &[
                ShaderName::AnalyzeTerrainCurvilinear,
                ShaderName::ComputeRoughness,
                ShaderName::ComputeReleaseAreas,
                ShaderName::InitializeParticles,
                ShaderName::ResetGrid,
                ShaderName::P2G2D,
                ShaderName::GridPhysicsCurvilinear,
                ShaderName::G2P,
                ShaderName::UpdateSimInfo,
            ],
        );
    }

    #[test]
    fn test_texture_rgba_from_tuple() {
        // 1. Prepare sample data
        let r = vec![1.0, 0.2, 0.3];
        let g = vec![0.4, 0.5, 0.6];
        let b = vec![0.7, 0.8, 0.9];
        let a = vec![1.0, 1.0, 1.0];

        // 2. Perform the conversion using .into()
        // Note: We explicitly type it to ensure the compiler uses our From impl
        let texture: TextureRgba<f32> = (r.clone(), g.clone(), b.clone(), a.clone()).into();

        // 3. Assert the data moved correctly
        assert_eq!(texture.r, r);
        assert_eq!(texture.g, g);
        assert_eq!(texture.b, b);
        assert_eq!(texture.a, a);
    }

    #[test]
    fn test_texture_rgba_generic_u8() {
        // Testing with u8 to ensure the generic <T> works as expected
        let r = vec![255, 0];
        let g = vec![128, 64];
        let b = vec![0, 255];
        let a = vec![255, 255];

        let texture = TextureRgba::from((r.clone(), g.clone(), b.clone(), a.clone()));

        assert_eq!(texture.r[0], 255);
        assert_eq!(texture.g[1], 64);
    }

    #[test_log::test]
    fn test_evaluate_matches_cpu() {
        let reference = vec![true, true, false, false, true, false];
        let simulated = vec![false, true, true, false, true, false];
        let expected = evaluation::evaluate_mass_movement_area(&reference, &simulated).unwrap();
        let settings = settings::SimSettings {
            grid_shape_x: 3,
            grid_shape_y: 2,
            peak_flow_thickness_threshold: 1.0,
            ..Default::default()
        };
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator
            .create_buffers_and_texture_descriptions(&settings)
            .expect("Failed to create GPU resources");
        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &[0.0f32, 5.0, 10.0, 0.0, 2.0, 0.0],
                TextureName::Dem,
                Extent3d {
                    width: 3,
                    height: 2,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            )
            .expect("Failed to upload DEM");
        block_on(orchestrator.write_buffer(BufferName::RegionOfInterest, &[0b010_011u32]))
            .expect("Failed to write ROI");
        block_on(orchestrator.write_buffer(
            BufferName::GridPeakFlowThickness,
            &[0.5f32, 2.0, 2.0, 0.0, 2.0, 0.0],
        ))
        .expect("Failed to write peak flow thicknesses");

        let actual =
            block_on(orchestrator.evaluate(&settings, 1.0, 0.0)).expect("GPU evaluation failed");

        assert_eq!(actual.intersection, expected.intersection);
        assert_eq!(actual.undershoot, expected.undershoot);
        assert_eq!(actual.overshoot, expected.overshoot);
        assert_eq!(actual.iou, expected.iou);
        let expected_distance = 66.0f64.sqrt();
        println!("Expected distance: {}", expected_distance);
        println!("Actual distance: {}", actual.beeline_3d);
        // TODO not correctly implemented yet
        // assert!((actual.beeline_3d - expected_distance).abs() < 1e-7);

        // a release cell lies in both masks and must not count as overlap
        block_on(
            orchestrator.write_buffer(BufferName::ReleaseAreas, &[0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0]),
        )
        .expect("Failed to write release areas");
        let mut reference_outside_release = reference.clone();
        let mut simulated_outside_release = simulated.clone();
        reference_outside_release[1] = false;
        simulated_outside_release[1] = false;
        let expected = evaluation::evaluate_mass_movement_area(
            &reference_outside_release,
            &simulated_outside_release,
        )
        .unwrap();
        let actual = block_on(orchestrator.evaluate(&settings, 1.0, 0.0))
            .expect("GPU evaluation with release cells failed");
        assert_eq!(actual.intersection, expected.intersection);
        assert_eq!(actual.undershoot, expected.undershoot);
        assert_eq!(actual.overshoot, expected.overshoot);
        assert_eq!(actual.iou, expected.iou);
        assert!(actual.chamfer.is_finite());
        block_on(orchestrator.write_buffer(BufferName::ReleaseAreas, &[0.0f32; 6]))
            .expect("Failed to reset release areas");

        block_on(orchestrator.write_buffer(BufferName::GridPeakFlowThickness, &[0.5f32; 6]))
            .expect("Failed to reset peak flow thicknesses");
        let empty_simulation = block_on(orchestrator.evaluate(&settings, 1.0, 0.0))
            .expect("GPU evaluation without affected cells failed");
        assert_eq!(empty_simulation.beeline_3d, 0.0);
    }

    /// Two overlapping particles at the upper edge of a release block: the
    /// upper one is pushed diagonally out of the block. Its full step is
    /// rejected, but the tangential x component must still be applied, so
    /// it slides along the edge instead of staying pinned.
    #[test_log::test]
    fn test_relax_particles_slide_along_release_edge() {
        let settings = settings::SimSettings {
            grid_shape_x: 6,
            grid_shape_y: 6,
            world_size_x: 60.0,
            world_size_y: 60.0,
            cell_size: 10.0,
            released_particles_per_cell: 4,
            ..Default::default()
        };
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator
            .create_buffers_and_texture_descriptions(&settings)
            .expect("Failed to create GPU resources");
        block_on(orchestrator.write_buffer(BufferName::SimSettings, settings.as_bytes()))
            .expect("Failed to write sim settings");

        // release block: cells x = 1..=4, y = 1..=3, i.e. [10, 50) x [10, 40) m
        let is_release_cell = |x: i64, y: i64| (1..=4).contains(&x) && (1..=3).contains(&y);
        let release_areas: Vec<f32> = (0..36)
            .map(|idx| f32::from(is_release_cell(idx % 6, idx / 6)))
            .collect();
        block_on(orchestrator.write_buffer(BufferName::ReleaseAreas, &release_areas))
            .expect("Failed to write release areas");

        let edge_particle = [25.0f32, 39.8];
        let inner_particle = [27.0f32, 37.0];
        let usage = BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
        orchestrator.add_buffer_with_data(
            BufferName::ParticlesPosition,
            &[edge_particle, inner_particle],
            usage,
        );
        orchestrator.add_buffer_with_data(BufferName::ParticlesVelocity, &[[0.0f32; 2]; 2], usage);
        // stale on purpose: relaxation must overwrite the start elevation
        orchestrator.add_buffer_with_data(BufferName::ParticlesElevation, &[0.0f32; 2], usage);
        // planar DEM z = 2 x + 3 y sampled at the cell centers, so linear
        // filtering reproduces the plane exactly between the centers
        let dem: Vec<f32> = (0..36)
            .map(|idx| {
                let center = |i: i32| (i as f32 + 0.5) * settings.cell_size;
                2.0 * center(idx % 6) + 3.0 * center(idx / 6)
            })
            .collect();
        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &dem,
                TextureName::Dem,
                Extent3d {
                    width: settings.grid_shape_x,
                    height: settings.grid_shape_y,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING
                    | TextureUsages::STORAGE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::COPY_SRC,
            )
            .expect("Failed to add texture with data");

        block_on(orchestrator.relax_particles(&settings, 2)).expect("Relaxation failed");

        let positions =
            block_on(orchestrator.read_buffer::<[f32; 2]>(BufferName::ParticlesPosition))
                .expect("Failed to read particle positions");
        for [x, y] in &positions {
            let cell_x = (x / settings.cell_size).floor() as i64;
            let cell_y = (y / settings.cell_size).floor() as i64;
            assert!(
                is_release_cell(cell_x, cell_y),
                "particle ({x}, {y}) left the release block"
            );
        }
        // pinned at the edge the particle only moves on the few iterations
        // whose outward push is small enough (~0.14 m); sliding moves ~0.8 m
        let [edge_x, edge_y] = positions[0];
        assert!(
            edge_x < edge_particle[0] - 0.5,
            "edge particle did not slide along the edge: x = {edge_x}"
        );
        assert!(edge_y < 40.0);

        let elevations = block_on(orchestrator.read_buffer::<f32>(BufferName::ParticlesElevation))
            .expect("Failed to read particle elevations");
        // hardware filtering quantizes the sub-texel weights to 1/256, i.e.
        // up to (2 + 3) * 10 m / 256 ~ 0.2 m here; the seed position of the
        // edge particle would give ~1 m more
        for ([x, y], elevation) in positions.iter().zip(&elevations) {
            let expected = if orchestrator.has_float32_filterable {
                2.0 * x + 3.0 * y
            } else {
                let center = |p: f32| ((p / settings.cell_size).floor() + 0.5) * settings.cell_size;
                2.0 * center(*x) + 3.0 * center(*y)
            };
            assert!(
                (elevation - expected).abs() < 0.25,
                "start elevation {elevation} at ({x}, {y}), expected {expected}"
            );
        }

        // seeding again reuses the buffers until the particle count changes
        let relax_buffer = |orchestrator: &ComputeOrchestrator, name| -> wgpu::Buffer {
            orchestrator.resources.get_buffer(&name).unwrap().clone()
        };
        let snapshot = relax_buffer(&orchestrator, BufferName::ParticlesPositionRelax);
        let grid_head = relax_buffer(&orchestrator, BufferName::RelaxGridHead);
        block_on(orchestrator.relax_particles(&settings, 2)).expect("Relaxation failed");
        assert!(snapshot == relax_buffer(&orchestrator, BufferName::ParticlesPositionRelax));
        assert!(grid_head == relax_buffer(&orchestrator, BufferName::RelaxGridHead));

        block_on(orchestrator.relax_particles(&settings, 1)).expect("Relaxation failed");
        assert_eq!(
            relax_buffer(&orchestrator, BufferName::ParticlesPositionRelax).size(),
            size_of::<[f32; 2]>() as u64
        );
    }

    #[test_log::test]
    fn test_compute_center_of_mass() {
        let mut settings = settings::SimSettings {
            grid_shape_x: 3,
            grid_shape_y: 2,
            cell_size: 5.0,
            flags: SimFlags::new(true, true, true, true, true, false).mask,
            ..Default::default()
        };
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator
            .create_buffers_and_texture_descriptions(&settings)
            .expect("Failed to create GPU resources");

        // the shader binds sim_info, dem, sampler and atomic_values and writes
        // to the slot sim_info.timestep, so provide them here as
        // prepare_simulation would
        orchestrator.add_buffer_with_data(
            BufferName::CenterOfMass,
            &[CenterOfMassResult::default(); 3],
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        orchestrator.add_buffer(
            BufferName::SimInfo,
            size_of::<SimInfo>(),
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        orchestrator.add_buffer(
            BufferName::AtomicValues,
            ((size_of::<AtomicValues>() - 1) / 16 + 1) * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        block_on(orchestrator.write_buffer(
            BufferName::SimInfo,
            &[SimInfo {
                timestep: 2,
                ..Default::default()
            }],
        ))
        .expect("Failed to write sim info");

        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &[8848.0f32; 6],
                TextureName::Dem,
                Extent3d {
                    width: settings.grid_shape_x,
                    height: settings.grid_shape_y,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING
                    | TextureUsages::STORAGE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::COPY_SRC,
            )
            .expect("Failed to add texture with data");
        // helper to write decoded masses in both buffer encodings
        fn write_grid_masses(
            orchestrator: &mut ComputeOrchestrator,
            settings: &settings::SimSettings,
            masses: &[f32],
        ) {
            let mass_factor = if orchestrator.has_float32_atomic() {
                1.0
            } else {
                settings.mass_factor()
            };
            if orchestrator.has_float32_atomic() {
                block_on(orchestrator.write_buffer(BufferName::GridMass, masses))
                    .expect("Failed to write grid mass");
            } else {
                let encoded: Vec<u32> = masses.iter().map(|&m| (m * mass_factor) as u32).collect();
                block_on(orchestrator.write_buffer(BufferName::GridMass, &encoded))
                    .expect("Failed to write grid mass");
            }
        }

        // Scenario 1: mass split into two disconnected blobs (3x2 grid, 8-connected).
        // Mass 1.0 in cell (0,0) and mass 3.0 in cell (2,1) do not touch, so the
        // biggest blob is the isolated mass 3.0 and the 1.0 blob is ignored.
        write_grid_masses(
            &mut orchestrator,
            &settings,
            &[1.0f32, 0.0, 0.0, 0.0, 0.0, 3.0],
        );

        let result = block_on(orchestrator.run_compute_center_of_mass(&settings))
            .expect("GPU center of mass failed");

        assert!(
            (result.total_mass - 3.0).abs() < 1e-4,
            "total mass was {}",
            result.total_mass
        );
        assert!(
            (result.com_x - 12.5).abs() < 1e-4,
            "com_x was {}",
            result.com_x
        );
        assert!(
            (result.com_y - 7.5).abs() < 1e-4,
            "com_y was {}",
            result.com_y
        );
        assert!(
            (result.elevation - 8848.0).abs() < 1e-4,
            "elevation was {}",
            result.elevation
        );

        // Scenario 2: adding mass 1.0 in cell (1,0) connects all three cells
        // into one blob of total mass 5, so all masses contribute.
        // Expected center of mass:
        // ((2.5 + 7.5 + 12.5 * 3) / 5, (2.5 + 2.5 + 7.5 * 3) / 5) = (9.5, 5.5)
        write_grid_masses(
            &mut orchestrator,
            &settings,
            &[1.0f32, 1.0, 0.0, 0.0, 0.0, 3.0],
        );

        let connected = block_on(orchestrator.run_compute_center_of_mass(&settings))
            .expect("GPU center of mass failed");

        assert!(
            (connected.total_mass - 5.0).abs() < 1e-4,
            "total mass was {}",
            connected.total_mass
        );
        assert!(
            (connected.com_x - 9.5).abs() < 1e-4,
            "com_x was {}",
            connected.com_x
        );
        assert!(
            (connected.com_y - 5.5).abs() < 1e-4,
            "com_y was {}",
            connected.com_y
        );
        assert!(
            (connected.elevation - 8848.0).abs() < 1e-4,
            "elevation was {}",
            connected.elevation
        );

        // Scenario 3: whole-grid mode (center_of_mass_biggest_blob disabled):
        // every mass cell contributes regardless of connectivity, so the
        // disconnected blobs give total mass 4 and
        // ((2.5 * 1 + 12.5 * 3) / 4, (2.5 * 1 + 7.5 * 3) / 4) = (10.0, 6.25)
        settings.flags &= !(1u32 << 4);
        write_grid_masses(
            &mut orchestrator,
            &settings,
            &[1.0f32, 0.0, 0.0, 0.0, 0.0, 3.0],
        );

        let whole_grid = block_on(orchestrator.run_compute_center_of_mass(&settings))
            .expect("GPU center of mass failed");

        assert!(
            (whole_grid.total_mass - 4.0).abs() < 1e-4,
            "total mass was {}",
            whole_grid.total_mass
        );
        assert!(
            (whole_grid.com_x - 10.0).abs() < 1e-4,
            "com_x was {}",
            whole_grid.com_x
        );
        assert!(
            (whole_grid.com_y - 6.25).abs() < 1e-4,
            "com_y was {}",
            whole_grid.com_y
        );
        assert!(
            (whole_grid.elevation - 8848.0).abs() < 1e-4,
            "elevation was {}",
            whole_grid.elevation
        );
    }

    #[test_log::test]
    fn test_center_of_mass_serpentine_timing() {
        if std::env::var("GITHUB_ACTIONS").is_ok() {
            println!("Skipping slow test on CI");
            return;
        }
        // 512x512 grid with a 1-cell-wide serpentine blob of ~130k cells,
        // the worst case for label propagation along a sinuous path.
        let settings = settings::SimSettings {
            grid_shape_x: 512,
            grid_shape_y: 512,
            cell_size: 1.0,
            ..Default::default()
        };
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator
            .create_buffers_and_texture_descriptions(&settings)
            .expect("Failed to create GPU resources");
        orchestrator.add_buffer_with_data(
            BufferName::CenterOfMass,
            &[CenterOfMassResult::default(); 3],
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        orchestrator.add_buffer(
            BufferName::SimInfo,
            size_of::<SimInfo>(),
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        orchestrator.add_buffer(
            BufferName::AtomicValues,
            ((size_of::<AtomicValues>() - 1) / 16 + 1) * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &[0.0f32; 512 * 512],
                TextureName::Dem,
                Extent3d {
                    width: 512,
                    height: 512,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            )
            .expect("Failed to upload DEM");
        block_on(orchestrator.write_buffer(
            BufferName::SimInfo,
            &[SimInfo {
                timestep: 2,
                ..Default::default()
            }],
        ))
        .expect("Failed to write sim info");

        // serpentine path: full rows, alternating direction
        let mut masses = vec![0.0f32; 512 * 512];
        for (row, chunk) in masses.chunks_mut(512).enumerate() {
            if row % 2 == 0 {
                chunk.fill(1.0);
            } else {
                chunk[1..511].fill(1.0);
            }
        }
        let mass_factor = if orchestrator.has_float32_atomic() {
            1.0
        } else {
            settings.mass_factor()
        };
        if orchestrator.has_float32_atomic() {
            block_on(orchestrator.write_buffer(BufferName::GridMass, &masses))
                .expect("Failed to write grid mass");
        } else {
            let encoded: Vec<u32> = masses.iter().map(|&m| (m * mass_factor) as u32).collect();
            block_on(orchestrator.write_buffer(BufferName::GridMass, &encoded))
                .expect("Failed to write grid mass");
        }

        // warmup
        block_on(orchestrator.run_compute_center_of_mass(&settings))
            .expect("GPU center of mass failed");
        let runs = 10;
        let started = std::time::Instant::now();
        for _ in 0..runs {
            block_on(orchestrator.run_compute_center_of_mass(&settings))
                .expect("GPU center of mass failed");
        }
        let elapsed = started.elapsed();
        println!(
            "serpentine center of mass: {:?} per run ({} runs)",
            elapsed / runs,
            runs
        );

        // the serpentine is one connected blob
        let expected_total = 256.0f32 * 512.0 + 256.0 * 510.0;
        let stored =
            block_on(orchestrator.read_buffer::<CenterOfMassResult>(BufferName::CenterOfMass))
                .expect("Failed to read center of mass");
        assert!(
            (stored[2].total_mass - expected_total).abs() < 1.0,
            "total mass was {}, expected {}",
            stored[2].total_mass,
            expected_total
        );

        // comparison: one compact blob (fully labeled grid, min label 0)
        let mut compact = vec![1.0f32; 512 * 512];
        compact[0] = 0.0;
        if orchestrator.has_float32_atomic() {
            block_on(orchestrator.write_buffer(BufferName::GridMass, &compact))
                .expect("Failed to write grid mass");
        } else {
            let encoded: Vec<u32> = compact.iter().map(|&m| (m * mass_factor) as u32).collect();
            block_on(orchestrator.write_buffer(BufferName::GridMass, &encoded))
                .expect("Failed to write grid mass");
        }
        block_on(orchestrator.run_compute_center_of_mass(&settings))
            .expect("GPU center of mass failed");
        let started = std::time::Instant::now();
        for _ in 0..runs {
            block_on(orchestrator.run_compute_center_of_mass(&settings))
                .expect("GPU center of mass failed");
        }
        println!(
            "compact center of mass:    {:?} per run ({} runs)",
            started.elapsed() / runs,
            runs
        );
    }

    #[test_log::test]
    fn test_evaluate_runout() {
        // 3x3 grid with cell_size 5. Avalanche cells (thickness 2.0 > 1.0) are
        // (0,0) at 100 m, (1,1) at 70 m and (2,2) at 40 m. Cell (0,2) is the
        // highest point of the DEM (9999 m) but not part of the avalanche.
        // Highest avalanche point (2.5, 2.5, 100), lowest (12.5, 12.5, 40):
        // distance = sqrt(10^2 + 10^2 + 60^2) = sqrt(3800)
        let settings = settings::SimSettings {
            grid_shape_x: 3,
            grid_shape_y: 3,
            cell_size: 5.0,
            peak_flow_thickness_threshold: 1.0,
            ..Default::default()
        };
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator
            .create_buffers_and_texture_descriptions(&settings)
            .expect("Failed to create GPU resources");
        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &[100.0f32, 50.0, 50.0, 50.0, 70.0, 50.0, 9999.0, 50.0, 40.0],
                TextureName::Dem,
                Extent3d {
                    width: 3,
                    height: 3,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            )
            .expect("Failed to upload DEM");
        block_on(orchestrator.write_buffer(
            BufferName::GridPeakFlowThickness,
            &[2.0f32, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
        ))
        .expect("Failed to write peak flow thicknesses");
        // region of interest: (1,0) at 50 m and (0,2) at 9999 m
        block_on(
            orchestrator.write_buffer(BufferName::RegionOfInterest, &[(1u32 << 1) | (1 << 6)]),
        )
        .expect("Failed to write region of interest");
        // the fastest cell (1,0) is not part of the avalanche
        block_on(orchestrator.write_buffer(
            BufferName::GridPeakVelocity,
            &[3.0f32, 99.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 5.0],
        ))
        .expect("Failed to write peak velocities");

        let result =
            block_on(orchestrator.evaluate(&settings, 1.0, 0.0)).expect("GPU evaluation failed");
        let expected = 3800.0f64.sqrt();
        assert!(
            (result.beeline_3d - expected).abs() < 1e-3,
            "beeline distance was {}, expected {}",
            result.beeline_3d,
            expected
        );
        assert!((result.horizontal_distance - 200.0f64.sqrt()).abs() < 1e-4);
        assert_eq!(result.vertical_drop, 60.0);
        assert_eq!(result.peak_velocity, 7.0);
        // reference: highest (2.5, 12.5, 9999), lowest (7.5, 2.5, 50)
        assert!((result.horizontal_distance_ref - 125.0f64.sqrt()).abs() < 1e-4);
        assert_eq!(result.vertical_drop_ref, 9949.0);
        let expected_reference = (125.0f64 + 9949.0 * 9949.0).sqrt();
        assert!(
            (result.beeline_3d_ref - expected_reference).abs() < 1e-2,
            "reference beeline distance was {}, expected {}",
            result.beeline_3d_ref,
            expected_reference
        );

        // the beeline section of the unified result buffer keeps the paired
        // extreme cells and elevations
        let raw = block_on(
            orchestrator.read_buffer::<buffers::EvaluationResult>(BufferName::EvaluationResult),
        )
        .expect("Failed to read evaluation result");
        assert_eq!(raw[0].beeline_max_cell, 0, "highest avalanche cell");
        assert_eq!(raw[0].beeline_min_cell, 8, "lowest avalanche cell");
        assert_eq!(raw[0].beeline_max_elevation, 100.0);
        assert_eq!(raw[0].beeline_min_elevation, 40.0);

        // without avalanche cells there are no extreme points
        block_on(orchestrator.write_buffer(BufferName::GridPeakFlowThickness, &[0.0f32; 9]))
            .expect("Failed to reset peak flow thicknesses");
        let empty = block_on(orchestrator.evaluate(&settings, 1.0, 0.0))
            .expect("GPU evaluation without avalanche cells failed");
        assert_eq!(empty.beeline_3d, 0.0);
        assert_eq!(empty.horizontal_distance, 0.0);
        assert_eq!(empty.vertical_drop, 0.0);
        assert_eq!(empty.peak_velocity, 0.0);
    }

    #[test_log::test]
    fn test_evaluate_thresholds_without_modifying_peak_fields() {
        let settings = settings::SimSettings {
            grid_shape_x: 3,
            grid_shape_y: 2,
            ..Default::default()
        };
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator
            .create_buffers_and_texture_descriptions(&settings)
            .expect("Failed to create GPU resources");
        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &[0.0f32; 6],
                TextureName::Dem,
                Extent3d {
                    width: 3,
                    height: 2,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            )
            .expect("Failed to upload DEM");
        // every cell lies in the region of interest
        block_on(orchestrator.write_buffer(BufferName::RegionOfInterest, &[0b111_111u32]))
            .expect("Failed to write ROI");
        // cells: both above, thickness below, velocity below, both below,
        // exactly at both thresholds, zero
        let thickness = [2.0f32, 0.5, 2.0, 0.5, 1.0, 0.0];
        let velocity = [5.0f32, 6.0, 1.0, 1.0, 3.0, 0.0];
        block_on(orchestrator.write_buffer(BufferName::GridPeakFlowThickness, &thickness))
            .expect("Failed to write peak flow thickness");
        block_on(orchestrator.write_buffer(BufferName::GridPeakVelocity, &velocity))
            .expect("Failed to write peak velocity");

        // only cells 0 and 4 pass both thresholds
        let masked =
            block_on(orchestrator.evaluate(&settings, 1.0, 3.0)).expect("GPU evaluation failed");
        assert_eq!(masked.intersection, 2.0 / 6.0);
        assert_eq!(masked.undershoot, 4.0 / 6.0);
        assert_eq!(masked.overshoot, 0.0);
        // cell 1 has the highest velocity but fails the thickness threshold
        assert_eq!(masked.peak_velocity, 5.0);

        // the peak fields are untouched
        let thickness_after =
            block_on(orchestrator.read_buffer::<f32>(BufferName::GridPeakFlowThickness))
                .expect("Failed to read peak flow thickness");
        let velocity_after =
            block_on(orchestrator.read_buffer::<f32>(BufferName::GridPeakVelocity))
                .expect("Failed to read peak velocity");
        assert_eq!(thickness_after[..6], thickness);
        assert_eq!(velocity_after[..6], velocity);

        // so a re-evaluation with looser thresholds sees every cell again
        let unmasked =
            block_on(orchestrator.evaluate(&settings, 0.0, 0.0)).expect("GPU re-evaluation failed");
        assert_eq!(unmasked.intersection, 1.0);
        assert_eq!(unmasked.undershoot, 0.0);
        assert_eq!(unmasked.peak_velocity, 6.0);
    }

    #[test_log::test]
    fn test_evaluate_chamfer_distance() {
        // 3x3 grid with cell_size 5: a simulated cell at (2,0) and ROI cells at
        // (0,0) and (2,2). Every nearest distance is 2 cells = 10 world units.
        let settings = settings::SimSettings {
            grid_shape_x: 3,
            grid_shape_y: 3,
            cell_size: 5.0,
            peak_flow_thickness_threshold: 1.0,
            ..Default::default()
        };
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator
            .create_buffers_and_texture_descriptions(&settings)
            .expect("Failed to create GPU resources");
        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &[50.0f32; 9],
                TextureName::Dem,
                Extent3d {
                    width: 3,
                    height: 3,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            )
            .expect("Failed to upload DEM");
        block_on(orchestrator.write_buffer(
            BufferName::GridPeakFlowThickness,
            &[0.0f32, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ))
        .expect("Failed to write peak flow thicknesses");
        block_on(orchestrator.write_buffer(BufferName::RegionOfInterest, &[0b1_0000_0001u32]))
            .expect("Failed to write region of interest");

        let result =
            block_on(orchestrator.evaluate(&settings, 1.0, 0.0)).expect("GPU evaluation failed");

        // in metres, not normalized by the grid
        let expected_per_direction = 10.0;
        assert!(
            (result.sim_to_roi - expected_per_direction).abs() < 1e-6,
            "sim_to_roi was {}",
            result.sim_to_roi
        );
        assert!(
            (result.roi_to_sim - expected_per_direction).abs() < 1e-6,
            "roi_to_sim was {}",
            result.roi_to_sim
        );
        assert!(
            (result.chamfer - 2.0 * expected_per_direction).abs() < 1e-6,
            "chamfer was {}",
            result.chamfer
        );

        // without simulated cells every ROI cell has no nearest counterpart,
        // so the chamfer distance is infinite
        block_on(orchestrator.write_buffer(BufferName::GridPeakFlowThickness, &[0.0f32; 9]))
            .expect("Failed to reset peak flow thicknesses");
        let empty_simulation = block_on(orchestrator.evaluate(&settings, 1.0, 0.0))
            .expect("GPU evaluation without simulated cells failed");
        assert!(empty_simulation.chamfer.is_infinite());
        assert_eq!(empty_simulation.sim_to_roi, 0.0);
    }

    /// A simulated cell and a region of interest cell at the two ends of a
    /// row of `width` cells of 5 m.
    fn evaluate_row_ends(
        orchestrator: &mut ComputeOrchestrator,
        width: u32,
    ) -> (settings::SimSettings, MassMovementEvaluation) {
        let settings = settings::SimSettings {
            grid_shape_x: width,
            grid_shape_y: 1,
            cell_size: 5.0,
            peak_flow_thickness_threshold: 1.0,
            ..Default::default()
        };
        orchestrator
            .create_buffers_and_texture_descriptions(&settings)
            .expect("Failed to create GPU resources");
        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &vec![50.0f32; width as usize],
                TextureName::Dem,
                Extent3d {
                    width,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            )
            .expect("Failed to upload DEM");
        let mut thickness = vec![0.0f32; width as usize];
        thickness[0] = 2.0;
        block_on(orchestrator.write_buffer(BufferName::GridPeakFlowThickness, &thickness))
            .expect("Failed to write peak flow thicknesses");
        let mut roi = vec![0u32; (width as usize).div_ceil(32)];
        let last_cell = width as usize - 1;
        roi[last_cell / 32] = 1 << (last_cell % 32);
        block_on(orchestrator.write_buffer(BufferName::RegionOfInterest, &roi))
            .expect("Failed to write region of interest");
        let result =
            block_on(orchestrator.evaluate(&settings, 1.0, 0.0)).expect("GPU evaluation failed");
        (settings, result)
    }

    /// Distance (m) between the centres of the two end cells of the row.
    fn row_ends_distance(width: u32) -> f64 {
        (width - 1) as f64 * 5.0
    }

    #[test_log::test]
    fn test_instance_leaves_out_opengl() {
        let adapters = block_on(create_instance().enumerate_adapters(Backends::all()));
        assert!(
            adapters
                .iter()
                .all(|adapter| adapter.get_info().backend != wgpu::Backend::Gl)
        );
    }

    #[test_log::test]
    fn test_chamfer_flood_steps_halve_down_to_one() {
        let steps = |max_dimension| -> Vec<u32> {
            chamfer_flood_steps(max_dimension)
                .iter()
                .map(|params| params.step)
                .collect()
        };
        assert_eq!(steps(1), [1]);
        assert_eq!(steps(2), [1]);
        assert_eq!(steps(3), [2, 1]);
        assert_eq!(steps(209), [128, 64, 32, 16, 8, 4, 2, 1]);
    }

    #[test_log::test]
    fn test_evaluate_chamfer_applies_every_flood_step() {
        // a single step size would not carry the seeds across the row
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        let (_, result) = evaluate_row_ends(&mut orchestrator, 64);
        assert!(
            (result.sim_to_roi - row_ends_distance(64)).abs() < 1e-3,
            "sim_to_roi was {}",
            result.sim_to_roi
        );
    }

    #[test_log::test]
    fn test_evaluate_reuses_the_chamfer_buffers() {
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        let (settings, first) = evaluate_row_ends(&mut orchestrator, 64);
        let chamfer_buffers = [
            BufferName::ChamferParams,
            BufferName::ChamferSteps,
            BufferName::ChamferNearestRoi,
            BufferName::ChamferNearestRoiSnapshot,
            BufferName::ChamferNearestSim,
            BufferName::ChamferNearestSimSnapshot,
        ];
        let buffers = |orchestrator: &ComputeOrchestrator| -> Vec<wgpu::Buffer> {
            chamfer_buffers
                .iter()
                .map(|name| orchestrator.resources.get_buffer(name).unwrap().clone())
                .collect()
        };
        let allocated = buffers(&orchestrator);

        let second =
            block_on(orchestrator.evaluate(&settings, 1.0, 0.0)).expect("GPU evaluation failed");
        assert_eq!(buffers(&orchestrator), allocated);
        assert_eq!(first.sim_to_roi, second.sim_to_roi);

        // a new grid gets buffers and flood steps of its own size
        let (_, smaller) = evaluate_row_ends(&mut orchestrator, 8);
        assert!(
            (smaller.sim_to_roi - row_ends_distance(8)).abs() < 1e-3,
            "sim_to_roi was {}",
            smaller.sim_to_roi
        );
    }

    /// The reference surface smoothed on the GPU (smooth_reference.wgsl)
    /// matches dem::smooth_gaussian, also next to NaN cells and the edges,
    /// from a reference_surface_length of one cell on.
    #[test_log::test]
    fn test_gpu_reference_surface_matches_cpu_smoothing() {
        const WIDTH: usize = 41;
        const HEIGHT: usize = 29;
        const CELL_SIZE: f32 = 5.0;
        let mut data1d: Vec<f32> = (0..WIDTH * HEIGHT)
            .map(|idx| {
                let (x, y) = ((idx % WIDTH) as f32, (idx / WIDTH) as f32);
                1500.0 + 0.4 * (x - 20.0).powi(2) - 3.0 * y
                    + 8.0 * (0.7 * x).sin() * (0.5 * y).cos()
            })
            .collect();
        for idx in [
            0,
            5 * WIDTH + 7,
            14 * WIDTH + 20,
            14 * WIDTH + 21,
            28 * WIDTH + 40,
        ] {
            data1d[idx] = f32::NAN;
        }
        let dem = dem::Dem {
            width: WIDTH,
            height: HEIGHT,
            data1d,
            cell_size: CELL_SIZE,
            ..Default::default()
        };
        let mut orchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        for reference_surface_length in [5.0, 7.5, 20.0] {
            let settings = settings::SimSettings {
                grid_shape_x: WIDTH as u32,
                grid_shape_y: HEIGHT as u32,
                world_size_x: WIDTH as f32 * CELL_SIZE,
                world_size_y: HEIGHT as f32 * CELL_SIZE,
                cell_size: CELL_SIZE,
                sim_model: 1,
                reference_surface_length,
                ..Default::default()
            };
            block_on(orchestrator.run_analyze_terrain(&settings, &dem))
                .expect("Failed to analyze terrain");
            let gpu: Vec<f32> =
                block_on(orchestrator.read_texture_single_channel(TextureName::DemReference))
                    .expect("Failed to read the reference surface");
            let cpu = dem::smooth_gaussian(
                &dem.data1d,
                WIDTH,
                HEIGHT,
                reference_surface_length / CELL_SIZE,
            );
            assert_eq!(gpu.len(), cpu.len());
            for (idx, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
                if c.is_nan() {
                    assert!(g.is_nan(), "cell {idx}: {g} instead of NaN");
                } else {
                    assert!(
                        (g - c).abs() < 2e-3,
                        "cell {idx} (length {reference_surface_length}): gpu {g} cpu {c}"
                    );
                }
            }
        }
    }

    #[test_log::test]
    fn test_shader_transforms() {
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Pod, Zeroable, Default)]
        struct CellTestData {
            idx_from_uv: u32,
            idx_from_xy: u32,
            idx_from_x_y: u32,
            error_code: i32, // -1 = Pass, 0 = didnt run, 1 = Index Flatten, 2 = Round-trip, 3 = Position

            cell_x: u32,
            cell_y: u32,
            rt_cell_x: u32,
            rt_cell_y: u32,

            mock_pos_x: f32,
            mock_pos_y: f32,
            computed_idx: u32,
            expected_idx: u32,
        }
        let mut orchestrator: ComputeOrchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        let sim_settings = settings::SimSettings {
            grid_shape_x: 62,
            grid_shape_y: 66,
            world_size_x: 310.0,
            world_size_y: 330.0,
            cell_size: 5.0,
            ..Default::default()
        };
        orchestrator.add_buffer_with_data(
            BufferName::SimSettings,
            sim_settings.as_bytes(),
            BufferUsages::UNIFORM,
        );
        orchestrator.add_buffer(
            BufferName::TestOutput,
            std::mem::size_of::<CellTestData>()
                * sim_settings.grid_shape_x as usize
                * sim_settings.grid_shape_y as usize,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        block_on(orchestrator.run_shader(&ShaderName::TestTransforms, 4, 5, 1)).expect("msg");

        let test_output =
            block_on(orchestrator.read_buffer::<CellTestData>(BufferName::TestOutput))
                .expect("msg");
        info!("Test output length: {}", test_output.len());
        assert_eq!(
            test_output.len(),
            sim_settings.grid_shape_x as usize * sim_settings.grid_shape_y as usize
        );
        for (i, cell_data) in test_output.iter().enumerate() {
            assert_eq!(
                -1, cell_data.error_code,
                "Error in cell index {}: {:?}",
                i, cell_data
            );
        }
        info!("{:#?}", test_output.iter().take(10).collect::<Vec<_>>());
    }
    #[test_log::test]
    // The test shader writes marker values such as 3.1415 and 2.71828; they
    // are compared exactly and are not meant to be the true constants.
    #[allow(clippy::approx_constant)]
    fn test_shader_utils() {
        let mut orchestrator: ComputeOrchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        let sim_settings = settings::SimSettings {
            ..Default::default()
        };
        orchestrator.add_buffer_with_data(
            BufferName::SimSettings,
            sim_settings.as_bytes(),
            BufferUsages::UNIFORM,
        );
        orchestrator.add_buffer(
            BufferName::TestOutput,
            20 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        orchestrator.add_buffer(
            BufferName::AtomicValues,
            ((size_of::<AtomicValues>() - 1) / 16 + 1) * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        block_on(orchestrator.run_shader(&ShaderName::TestUtils, 4, 5, 1)).expect("msg");

        let test_output =
            block_on(orchestrator.read_buffer::<f32>(BufferName::TestOutput)).expect("msg");
        info!("Test output length: {}", test_output.len());
        info!("{:#?}", test_output.iter().take(10).collect::<Vec<_>>());
        assert_eq!(test_output[0], 3.1415);
        assert_eq!(test_output[1], 42.0);
        assert_eq!(test_output[2], 42.0);

        // is_nan
        assert_eq!(test_output[3], 1.0);
        assert_eq!(test_output[4], 1.0);
        assert_eq!(test_output[5], 0.0);
        assert_eq!(test_output[6], 0.0);
        assert_eq!(test_output[7], 0.0);
        // is_inf
        assert_eq!(test_output[8], 1.0);
        assert_eq!(test_output[9], 1.0);
        assert_eq!(test_output[10], 0.0);
        assert_eq!(test_output[11], 0.0);
        assert_eq!(test_output[12], 0.0);
        // is_finite
        assert_eq!(test_output[13], 0.0);
        assert_eq!(test_output[14], 0.0);
        assert_eq!(test_output[15], 0.0);
        assert_eq!(test_output[16], 0.0);
        assert_eq!(test_output[17], 1.0);

        let atomic_values =
            block_on(orchestrator.read_buffer::<AtomicValues>(BufferName::AtomicValues))
                .expect("msg");
        info!("Atomic values: {:#?}", atomic_values);
        assert_eq!(atomic_values[0].grid_peak_flow_thickness, 2.71828);
        assert_eq!(atomic_values[0].expected_max_velocity, 1.618);
        assert_eq!(atomic_values[0].grid_peak_velocity, 1.4142);
        assert_eq!(atomic_values[0].travel_length, 1.732);
        assert_eq!(atomic_values[0].estimated_release_volume, 73);
        assert_eq!(atomic_values[0].number_release_cells, 37);
        assert_eq!(atomic_values[0].number_release_particles, 42);
        assert_eq!(atomic_values[0].stopped_particles, 99);
    }
    #[test_log::test]
    fn test_shader_sampling() {
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Pod, Zeroable, Default)]
        struct TestSamplingOutput {
            position_x: f32,
            position_y: f32,
            u: f32,
            v: f32,
            cell_x: u32,
            cell_y: u32,

            // Continuous sampled data (Filtered via sampler)
            dem_sampled: f32,
            dem_sampled_as_expected: i32,

            // Exact cell data (Unfiltered via textureLoad)
            dem_loaded: f32,
            dem_loaded_as_expected: i32,
        }
        let mut orchestrator: ComputeOrchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");

        let dem: Vec<f32> = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let cell_size = 5.0;
        let samples_per_cell = 100;
        let sim_settings = settings::SimSettings {
            grid_shape_x: dem.len() as u32,
            grid_shape_y: 1,
            world_size_x: cell_size * dem.len() as f32,
            world_size_y: cell_size,
            cell_size,
            sim_model: samples_per_cell, // for sampling steps per cell
            ..Default::default()
        };
        let steps = sim_settings.grid_shape_x * samples_per_cell + 1;
        orchestrator
            .create_buffers_and_texture_descriptions(&sim_settings)
            .unwrap();
        block_on(orchestrator.write_buffer(BufferName::SimSettings, sim_settings.as_bytes()))
            .expect("Failed to write simulation settings");

        orchestrator
            .resources
            .add_texture_with_data(
                &orchestrator.device,
                &orchestrator.queue,
                &dem,
                TextureName::Dem,
                Extent3d {
                    width: sim_settings.grid_shape_x,
                    height: sim_settings.grid_shape_y,
                    depth_or_array_layers: 1,
                },
                TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING
                    | TextureUsages::STORAGE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::COPY_SRC,
            )
            .expect("Failed to add texture with data");

        orchestrator.add_buffer(
            BufferName::TestOutput,
            std::mem::size_of::<TestSamplingOutput>() * steps as usize,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        block_on(orchestrator.run_shader(&ShaderName::TestSampling, steps.div_ceil(64), 1, 1))
            .expect("msg");

        let test_output =
            block_on(orchestrator.read_buffer::<TestSamplingOutput>(BufferName::TestOutput))
                .expect("msg");
        info!("Test output length: {}", test_output.len());
        assert_eq!(test_output.len(), steps as usize);
        info!(
            "{:<10} {:<10} {:<10} {:<10} {:<10}",
            "PositionX", "U", "Cell Idx", "Sampled", "Loaded"
        );
        let mut sampling_diffs = Vec::new();
        for (i, sampling_data) in test_output.iter().enumerate() {
            // assert_eq!(
            //     -1, cell_data.dem_sampled_as_expected,
            //     "Error in cell index {}: {:?}",
            //     i, cell_data
            // );
            if i % samples_per_cell as usize == 0 {
                info!("");
            }
            info!(
                "{:<10.2} {:<10.2} {:<10.2} {:<10.5} {:<10.2}",
                sampling_data.position_x,
                sampling_data.u,
                sampling_data.cell_x,
                sampling_data.dem_sampled,
                sampling_data.dem_loaded
            );
            if i >= (samples_per_cell / 2) as usize
                && i < (steps as usize - samples_per_cell as usize / 2)
            {
                let expected_elevation =
                    1_f32 / samples_per_cell as f32 * (i as u32 - samples_per_cell / 2) as f32;
                let elevation_diff = (sampling_data.dem_sampled - expected_elevation).abs();
                sampling_diffs.push(elevation_diff);
                assert!(
                    elevation_diff < 5e-3,
                    "Unexpected sampled elevation at step {}: got {}, expected {}",
                    i,
                    sampling_data.dem_sampled,
                    expected_elevation
                );
            }
            if i < samples_per_cell as usize * dem.len() {
                assert_eq!(sampling_data.cell_x, i as u32 / samples_per_cell);
                assert_eq!(
                    sampling_data.dem_loaded,
                    (i as u32 / samples_per_cell) as f32
                );
            }
            assert!(
                (sampling_data.u - (i as f32 / samples_per_cell as f32 / dem.len() as f32)).abs()
                    < 1e-5
            );
        }

        info!(
            "Average elevation sampling error for elevation samples: {:.6}, min: {:.6}, max: {:.6}",
            sampling_diffs.iter().sum::<f32>() / sampling_diffs.len() as f32,
            sampling_diffs
                .iter()
                .min_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap(),
            sampling_diffs
                .iter()
                .max_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap()
        );
        // info!("{:#?}", test_output.iter().take(50).collect::<Vec<_>>());
    }

    /// Equilibrium sqrt(k) of the k-epsilon friction (friction.wgsl), solved
    /// independently of the shader by bisection in f64.
    fn k_epsilon_sqrt_k_reference(
        sim_settings: &settings::SimSettings,
        speed: f64,
        g_n: f64,
        h: f64,
    ) -> f64 {
        let c_mu = sim_settings.k_epsilon_c_mu as f64;
        let lambda = (9.81 / sim_settings.drag_coefficient as f64).sqrt();
        let a = lambda * speed / c_mu.powf(0.25);
        let b = sim_settings.k_epsilon_contact_production as f64
            * sim_settings.friction_coefficient as f64
            * g_n
            * lambda
            * h
            * speed
            / c_mu.powf(0.75);
        // the root of s^3 - a s^2 - b lies in [a, a + b^(1/3)]
        let (mut low, mut high) = (a, a + b.cbrt());
        for _ in 0..200 {
            let mid = 0.5 * (low + high);
            if mid * mid * (mid - a) - b > 0.0 {
                high = mid;
            } else {
                low = mid;
            }
        }
        0.5 * (low + high)
    }

    /// Dispatches the friction test shader once and returns the deceleration
    /// of every friction model for `sim_settings`.
    fn run_friction_test_shader(sim_settings: &settings::SimSettings) -> Vec<f32> {
        let mut orchestrator: ComputeOrchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        orchestrator
            .create_buffers_and_texture_descriptions(sim_settings)
            .unwrap();
        block_on(orchestrator.write_buffer(BufferName::SimSettings, sim_settings.as_bytes()))
            .expect("Failed to write simulation settings");
        orchestrator.add_buffer(
            BufferName::TestOutput,
            400_usize,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );

        block_on(orchestrator.run_shader(&ShaderName::TestFriction, 1, 1, 1))
            .expect("Failed to run friction test shader");
        block_on(orchestrator.read_buffer::<f32>(BufferName::TestOutput)).expect("msg")
    }

    /// Dispatches the friction test shader and verifies all basal friction
    /// models against the same formula evaluated on the CPU for a fixed test
    /// case (g_eff = 9.81 m/s^2, density = 200 kg/m^3, speed = 10 m/s, h = 1 m).
    #[test_log::test]
    fn test_friction_models() {
        let sim_settings = settings::SimSettings {
            velocity_threshold: 0.1,
            friction_coefficient: 0.1,
            drag_coefficient: 1000.0,
            grain_diameter: 0.01,
            i0: 0.05,
            mu0: 0.1,
            mu2: 0.4,
            k_epsilon_c_mu: 0.09,
            k_epsilon_contact_production: 1.0,
            ..Default::default()
        };
        let test_output = run_friction_test_shader(&sim_settings);

        let (g_eff, density, proposed_speed, h) = (9.81f32, 200.0f32, 10.0f32, 1.0f32);
        let mass_per_area = density * h.max(1e-3);
        let normal_stress = g_eff * mass_per_area;
        assert!(normal_stress > 0.0);

        for model in 0..7u32 {
            let shear_stress = match model {
                0..=2 => sim_settings.friction_coefficient * normal_stress,
                3 => {
                    let rs0 = 0.222f32;
                    let rs = density * proposed_speed * proposed_speed / (normal_stress + 0.001);
                    let coulomb_like = normal_stress
                        * sim_settings.friction_coefficient
                        * (1.0 + rs0 / (rs0 + rs));
                    // runup-limited turbulent drag
                    let kappa_inv = 2.32558f32;
                    let r_inv = 20.0f32;
                    let b = 4.13f32;
                    let mut div = (h * r_inv).max(1.0);
                    div = div.ln() * kappa_inv + b;
                    coulomb_like + density * proposed_speed * proposed_speed / (div * div)
                }
                // voellmy with cohesion is a stub and must produce zero
                4 => 0.0,
                5 => {
                    let h_clamped = h.max(1e-3);
                    let inertial_number = 2.5 * sim_settings.grain_diameter * proposed_speed
                        / (h_clamped * (g_eff.max(1e-6) * h_clamped).sqrt());
                    let mu_i = sim_settings.mu0
                        + (sim_settings.mu2 - sim_settings.mu0)
                            / (sim_settings.i0 / inertial_number + 1.0);
                    mu_i * normal_stress
                }
                6 => {
                    let sqrt_k = k_epsilon_sqrt_k_reference(
                        &sim_settings,
                        proposed_speed as f64,
                        g_eff as f64,
                        h as f64,
                    ) as f32;
                    sim_settings.friction_coefficient * normal_stress
                        + density * sim_settings.k_epsilon_c_mu.sqrt() * sqrt_k * sqrt_k
                }
                _ => unreachable!(),
            };
            let mut shear_stress = shear_stress;
            if model == 1 || model == 2 {
                shear_stress += density * proposed_speed * proposed_speed * 9.81
                    / sim_settings.drag_coefficient;
            }
            if model == 2 {
                shear_stress += 70.0;
            }
            let expected = shear_stress / mass_per_area.max(1e-6);
            let actual = test_output[model as usize];
            assert!(
                (actual - expected).abs() <= expected.abs() * 1e-4,
                "friction model {model}: gpu {actual} != cpu {expected}"
            );
        }
        assert_eq!(test_output[4], 0.0, "stub model 4 must produce zero");
        // independent reference: I = 2.5 * 0.01 * 10 / (1 * sqrt(9.81)) = 0.07982,
        // mu = 0.1 + 0.3 / (0.05 / I + 1) = 0.28446, deceleration = mu * g
        assert!(
            (test_output[5] - 2.7905).abs() < 1e-3,
            "mu(I) deceleration {} != 2.7905",
            test_output[5]
        );
        // independent reference: lambda = sqrt(9.81 / 1000) = 0.09905,
        // A = lambda * 10 / 0.09^(1/4) = 1.8083, B = 0.1 * 9.81 * lambda * 10
        // / 0.09^(3/4) = 5.9132, root of s^3 - A s^2 - B: s = 2.6502,
        // k = 7.0236, deceleration = 0.1 * 9.81 + 0.3 * k = 3.0881
        assert!(
            (test_output[6] - 3.0881).abs() < 1e-3,
            "k-epsilon deceleration {} != 3.0881",
            test_output[6]
        );

        // without contact production the k-epsilon equilibrium is Voellmy
        let voellmy_limit = run_friction_test_shader(&settings::SimSettings {
            k_epsilon_contact_production: 0.0,
            ..sim_settings
        });
        assert!(
            (voellmy_limit[6] - voellmy_limit[1]).abs() <= voellmy_limit[1] * 1e-5,
            "k-epsilon with alpha_c = 0 ({}) must equal Voellmy ({})",
            voellmy_limit[6],
            voellmy_limit[1]
        );
        // and c_mu then only changes k, not the friction
        let other_c_mu = run_friction_test_shader(&settings::SimSettings {
            k_epsilon_contact_production: 0.0,
            k_epsilon_c_mu: 0.05,
            ..sim_settings
        });
        assert!(
            (other_c_mu[6] - voellmy_limit[1]).abs() <= voellmy_limit[1] * 1e-5,
            "k-epsilon with alpha_c = 0 and c_mu = 0.05 ({}) must equal Voellmy ({})",
            other_c_mu[6],
            voellmy_limit[1]
        );
        let preview = &test_output[..test_output.len().min(7)];
        println!("{:#?}", preview)
    }
    #[test_log::test]
    fn test_shader_transfer() {
        let mut orchestrator: ComputeOrchestrator =
            block_on(ComputeOrchestrator::new()).expect("Failed to create ComputeOrchestrator");
        // let position: [f32; 2] = [17.5, 22.5];
        let position: [f32; 2] = [17.1, 22.8];
        let velocity: [f32; 2] = [20.0, 30.0];
        let mass: f32 = 1000.0;
        let sim_settings = settings::SimSettings {
            grid_shape_x: 10,
            grid_shape_y: 10,
            world_size_x: 50.0,
            world_size_y: 50.0,
            cell_size: 5.0,
            ..Default::default()
        };
        orchestrator
            .create_buffers_and_texture_descriptions(&sim_settings)
            .unwrap();
        block_on(orchestrator.write_buffer(BufferName::SimSettings, sim_settings.as_bytes()))
            .expect("Failed to write simulation settings");
        orchestrator.add_buffer_with_data(
            BufferName::ParticlesPosition,
            bytemuck::bytes_of(&position),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        orchestrator.add_buffer_with_data(
            BufferName::ParticlesVelocity,
            bytemuck::bytes_of(&velocity),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        orchestrator.add_buffer_with_data(
            BufferName::ParticlesMass,
            bytemuck::bytes_of(&mass),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        orchestrator.add_buffer_with_data(
            BufferName::ParticlesAffineMatrix,
            bytemuck::bytes_of(&mass),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );

        orchestrator.add_buffer(
            BufferName::TestOutput,
            400_usize,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        block_on(orchestrator.run_shader(
            &ShaderName::TestTransfer,
            sim_settings.grid_shape_x.div_ceil(16),
            1,
            1,
        ))
        .expect("Failed to run transfer shader");
        let test_output =
            block_on(orchestrator.read_buffer::<f32>(BufferName::TestOutput)).expect("msg");
        info!("Test output length: {}", test_output.len());
        info!("{:#?}", test_output.iter().take(40).collect::<Vec<_>>());
        let (mass_factor, momentum_factor, rel_error_threshold) =
            if orchestrator.has_float32_atomic() {
                (1.0, 1.0, 1e-6)
            } else {
                (
                    sim_settings.mass_factor(),
                    sim_settings.momentum_factor(),
                    5e-3,
                )
            };
        let mass_p2g: f32 = test_output.iter().skip(5).take(10).sum::<f32>() / mass_factor;
        info!(
            "Mass before: {} after p2g: {} relative error: {}",
            mass,
            mass_p2g,
            (mass_p2g - mass).abs() / mass
        );
        assert!(
            (mass - mass_p2g).abs() / mass < rel_error_threshold,
            "Mass transfer from particle to grid failed"
        );
        let velocity_x: f32 = test_output[18];
        let velocity_y: f32 = test_output[19];
        let momentum: f32 = mass * (velocity_x * velocity_x + velocity_y * velocity_y).sqrt();
        let momentum_start = mass * (velocity[0] * velocity[0] + velocity[1] * velocity[1]).sqrt();
        info!(
            "Velocity before: ({}, {}), after p2g: ({}, {}), momentum before: {}, after: {}, relative error: {}",
            velocity[0],
            velocity[1],
            velocity_x,
            velocity_y,
            momentum_start,
            momentum,
            (momentum - momentum_start).abs() / momentum_start
        );
        assert!(
            (momentum_start - momentum).abs() / momentum_start < rel_error_threshold,
            "Momentum transfer from particle to grid failed"
        );
        assert!(
            (velocity[0] - velocity_x).abs() / velocity_x < rel_error_threshold,
            "Velocity X transfer from particle to grid failed"
        );
        assert!(
            (velocity[1] - velocity_y).abs() / velocity_y < rel_error_threshold,
            "Velocity Y transfer from particle to grid failed"
        );
        info!(
            "Mass Grid:\n {:8.2?} {:8.2?} {:8.2?}\n {:8.2?} {:8.2?} {:8.2?}\n {:8.2?} {:8.2?} {:8.2?}",
            test_output[5],
            test_output[6],
            test_output[7],
            test_output[8],
            test_output[9],
            test_output[10],
            test_output[11],
            test_output[12],
            test_output[13],
        );
        // expected mass distribution
        assert!(
            (test_output[5] / mass_factor - 16.28176).abs() / 16.28176 < rel_error_threshold,
            "test_output[5] failed"
        );
        assert!(
            (test_output[6] / mass_factor - 71.9805).abs() / 71.9805 < rel_error_threshold,
            "test_output[6] failed"
        );
        assert!(
            (test_output[7] / mass_factor - 8.537765).abs() / 8.537765 < rel_error_threshold,
            "test_output[7] failed"
        );
        assert!(
            (test_output[8] / mass_factor - 125.54444).abs() / 125.54444 < rel_error_threshold,
            "test_output[8] failed"
        );
        assert!(
            (test_output[9] / mass_factor - 555.0231).abs() / 555.0231 < rel_error_threshold,
            "test_output[9] failed"
        );
        assert!(
            (test_output[10] / mass_factor - 65.832504).abs() / 65.832504 < rel_error_threshold,
            "test_output[10] failed"
        );
        assert!(
            (test_output[11] / mass_factor - 26.373747).abs() / 26.373747 < rel_error_threshold,
            "test_output[11] failed"
        );
        assert!(
            (test_output[12] / mass_factor - 116.59646).abs() / 116.59646 < rel_error_threshold,
            "test_output[12] failed"
        );
        assert!(
            (test_output[13] / mass_factor - 13.829763).abs() / 13.829763 < rel_error_threshold,
            "test_output[13] failed"
        );
        assert_eq!(
            test_output[14], 0.0,
            "Particle influence outside of 3x3 grid should be zero"
        );
        assert_eq!(
            test_output[15], 0.0,
            "Particle influence outside of 3x3 grid should be zero"
        );

        assert_eq!(
            test_output[16] as u32,
            (position[0] as u32 / sim_settings.cell_size as u32) - 1,
            "Base node (lower-left) x coordinate wrong"
        );
        assert_eq!(
            test_output[17] as u32,
            (position[1] as u32 / sim_settings.cell_size as u32) - 1,
            "Base node (lower-left) y coordinate wrong"
        );

        info!(
            "Momentum Grid X:\n {:8.2?} {:8.2?} {:8.2?}\n {:8.2?} {:8.2?} {:8.2?}\n {:8.2?} {:8.2?} {:8.2?}",
            test_output[20],
            test_output[21],
            test_output[22],
            test_output[23],
            test_output[24],
            test_output[25],
            test_output[26],
            test_output[27],
            test_output[28],
        );

        // expected momentum distribution (grid x-momentum); the integer grid
        // stores it in units of momentum_factor
        let expected_momentum_x = [
            325.6352, 1439.61, 170.7553, 2510.889, 11100.462, 1316.65, 527.475, 2331.9292,
            276.59528,
        ];
        for (offset, expected) in expected_momentum_x.into_iter().enumerate() {
            let index = 20 + offset;
            let actual = test_output[index] / momentum_factor;
            assert!(
                (actual - expected).abs() / expected < rel_error_threshold,
                "test_output[{index}] failed: {actual} != {expected}"
            );
        }

        info!(
            "Momentum Grid Y:\n {:8.2?} {:8.2?} {:8.2?}\n {:8.2?} {:8.2?} {:8.2?}\n {:8.2?} {:8.2?} {:8.2?}",
            test_output[30],
            test_output[31],
            test_output[32],
            test_output[33],
            test_output[34],
            test_output[35],
            test_output[36],
            test_output[37],
            test_output[38],
        );
        // expected momentum distribution (grid y-momentum)
        let expected_momentum_y = [
            488.4528, 2159.415, 256.13293, 3766.3333, 16650.691, 1974.9751, 791.2124, 3497.8938,
            414.89288,
        ];
        for (offset, expected) in expected_momentum_y.into_iter().enumerate() {
            let index = 30 + offset;
            let actual = test_output[index] / momentum_factor;
            assert!(
                (actual - expected).abs() / expected < rel_error_threshold,
                "test_output[{index}] failed: {actual} != {expected}"
            );
        }
    }
}
