use crate::settings::SimSettings;
use anyhow::{Result, anyhow};
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::collections::HashMap;
#[allow(unused_imports)]
use tracing::{debug, info, trace, warn};
use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, COPY_BYTES_PER_ROW_ALIGNMENT, CommandEncoderDescriptor,
    Device, Extent3d, MapMode, Origin3d, Queue, Sampler, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureDescriptor, TextureDimension,
    TextureFormat, TextureUsages, TextureView, TextureViewDescriptor,
    util::{BufferInitDescriptor, DeviceExt},
};

use crate::SimInfo;
use crate::utils::split_channels;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, Default)]
pub struct AtomicValues {
    pub grid_peak_velocity: f32,
    pub grid_peak_flow_thickness: f32,
    pub expected_max_velocity: f32,
    pub travel_length: f32,
    pub estimated_release_volume: u32,
    pub number_release_cells: u32,
    pub number_release_particles: u32,
    pub stopped_particles: u32,
    /// Particles resting during the last step; reset by update_sim_info.
    pub resting_particles: u32,
    /// Total grid momentum of the last step in kg m/s, as low and high 32 bits.
    pub momentum_lo: u32,
    pub momentum_hi: u32,
    /// Largest total momentum so far in kg m/s.
    pub peak_momentum: f32,
    /// Largest integer-atomic grid node mass (u32 units) and momentum
    /// component (|i32| units) of the last step, read and reset by
    /// reset_grid to adapt the ranges (quantization.wgsl).
    pub max_mass_units: u32,
    pub max_momentum_units: u32,
    /// Keeps the size a multiple of 16 bytes, the buffer's size.
    pub _pad: [u32; 2],
}

/// GPU layout mirror of the CenterOfMassResult struct in center_of_mass.wgsl
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CenterOfMassResult {
    pub com_x: f32,
    pub com_y: f32,
    pub elevation: f32,
    pub total_mass: f32,
    /// Simulated time at the end of the step.
    pub time: f32,
    pub _pad: [f32; 3],
}

impl Default for CenterOfMassResult {
    fn default() -> Self {
        Self {
            com_x: f32::NAN,
            com_y: f32::NAN,
            elevation: f32::NAN,
            total_mass: f32::NAN,
            time: f32::NAN,
            _pad: [0.0; 3],
        }
    }
}

/// GPU layout mirror of the ChamferParams struct in chamfer.wgsl
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, Default)]
pub struct ChamferParams {
    pub step: u32,
    pub _padding: [u32; 3],
}

/// GPU layout mirror of the EvaluationParams struct in evaluation_mask.wgsl:
/// the thresholds a cell's peak fields must reach to count as simulated.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, Default)]
pub struct EvaluationParams {
    pub min_peak_flow_thickness: f32,
    pub min_peak_velocity: f32,
    /// Ensemble member whose peak fields are evaluated; 0 for a single run.
    pub member: u32,
    pub _padding: u32,
}

/// GPU layout mirror of the MemberParameters struct in member_parameters.wgsl:
/// the friction parameters of one ensemble member. A NaN value uses the
/// setting ([`SimSettings::friction_coefficient`],
/// [`SimSettings::drag_coefficient`]); a friction map cell overrides both.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MemberParameters {
    pub friction_coefficient: f32,
    pub drag_coefficient: f32,
}

impl Default for MemberParameters {
    fn default() -> Self {
        Self {
            friction_coefficient: f32::NAN,
            drag_coefficient: f32::NAN,
        }
    }
}

/// GPU layout mirror of the RelaxParams struct in relax_particles.wgsl
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RelaxParams {
    pub num_particles: u32,
    /// fraction of the overlap corrected per iteration
    pub move_factor: f32,
    /// per-iteration displacement limit as a fraction of the target spacing
    pub max_step_fraction: f32,
    pub _padding: u32,
}

/// GPU layout mirror of the unified evaluation result buffer. The sections
/// are written by the evaluation shaders:
/// - counts + extremes by evaluate_mass_movement(_points).wgsl
/// - chamfer sums by the chamfer_reduce kernel
/// - beeline distance by compute_beeline_distance.wgsl
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, Default)]
pub struct EvaluationResult {
    // mass movement counts (atomic in the shaders)
    pub intersection: u32,
    pub undershoot: u32,
    pub overshoot: u32,
    pub _padding0: u32,
    /// ordered-bits encoded, u32::MAX-initialized minimum
    pub min_elevation: u32,
    pub max_elevation: u32,
    pub min_cell: u32,
    pub max_cell: u32,
    // chamfer distance sums
    pub sum_sim_to_roi: f32,
    pub count_sim: f32,
    pub sum_roi_to_sim: f32,
    pub count_roi: f32,
    /// 1 if the region of interest / simulation has any cell, release cells
    /// included (those are left out of the counts above)
    pub roi_seeded: u32,
    pub sim_seeded: u32,
    // runout of the avalanche (cells with peak flow thickness at or above
    // the threshold), written by compute_beeline_distance.wgsl:
    // 3D beeline distance between the highest and lowest avalanche point
    pub beeline_distance: f32,
    pub beeline_min_elevation: f32,
    pub beeline_max_elevation: f32,
    pub beeline_min_cell: u32,
    pub beeline_max_cell: u32,
    /// maximum peak velocity over the avalanche cells
    pub peak_velocity: f32,
    pub horizontal_distance: f32,
    pub vertical_drop: f32,
    // the same runout for the region of interest
    pub reference_beeline_distance: f32,
    pub reference_horizontal_distance: f32,
    pub reference_vertical_drop: f32,
    pub _padding: [u32; 3],
}

#[derive(Eq, Hash, PartialEq, Clone)]
pub enum BufferName {
    SimInfo,
    /// Index for initializing particles using atomicAdd in the shader
    ParticleIndex,
    // atomic grids
    GridCellCount,
    GridPeakVelocity,
    GridPeakFlowThickness,
    GridMass,
    /// snapshot of the previous step's GridMass, used by the MPMDAC
    /// model to derive a smooth clump-aware particle depth
    GridMassPrevious,
    /// DEM smoothed along the rows, between the two passes of
    /// smooth_reference.wgsl
    ReferenceRows,
    /// per-tile mass and moment of the whole-grid center of mass
    CenterOfMassPartials,
    GridMomentum,
    /// z component of the grid momentum (terrain-following model), kept
    /// separate so GridMomentum stays interleaved (u, v)
    GridMomentumZ,
    /// 3D model: nonzero for every cell that holds a depositing particle in
    /// the current step. Only these nodes record the peak flow thickness and
    /// velocity, so the B-spline spread of the edge particles does not add a
    /// rim of untouched cells to the footprint. Zeroed by reset_grid.
    GridOccupied,
    GridVelocity,
    /// z component of the grid velocity (terrain-following model)
    GridVelocityZ,
    GridForces,
    // settings/initialization dependent buffers
    SimSettings,

    ParticlesPosition,
    /// read-only snapshot of ParticlesPosition used by the particle
    /// relaxation shader so all threads see the previous iteration's state
    ParticlesPositionRelax,
    ParticlesElevation,
    ParticlesVelocity,
    ParticlesVelocityZ,
    ParticlesMass,
    ParticlesState,
    ParticlesAffineMatrix,
    /// z row of the affine velocity gradient (terrain-following model)
    ParticlesAffineZ,
    /// per-particle stress state of the MPMDAC model: deviatoric stress
    /// (symmetric mat2x2: tau_xx, tau_xy, tau_yy) in [0][0], [0][1], [1][0]
    /// and the cumulative plastic strain in [1][1]
    ParticlesStress,
    /// per-particle volumetric state of the MPMDAC model:
    /// (elastic volumetric strain, plastic compaction strain)
    ParticlesVolumetricStrain,

    /// timestep data of the 0 index particle
    TimestepData,
    // Debug buffers
    Debug,
    AtomicValues,
    NewCellsRollingWindow,

    SlopeAngle,
    SlopeAspect,
    Roughness,
    ReleaseAreas,
    RegionOfInterest,
    /// input canopy cover fraction per cell (forest model)
    ForestCover,
    /// standing canopy cover per cell, lowered by forest destruction
    ForestStanding,
    /// entrainment state per node as vec2f: x = remaining erodible snow depth
    /// (m, bed-normal), lowered by entrainment; y = mass entrained at the node
    /// in the current step divided by the node mass, which the entrainment
    /// mass pass adds to the particles. One buffer for both saves a storage
    /// buffer binding of the grid physics, which with the active tiles needs
    /// all 16 the device requests.
    EntrainmentState,

    /// unified evaluation metrics buffer written by the evaluation shaders
    EvaluationResult,

    CenterOfMass,

    /// per-cell blob label for the biggest-blob detection in compute_center_of_mass
    CenterOfMassLabels,
    /// per-blob accumulated encoded mass for the biggest-blob detection
    CenterOfMassBlobMass,

    // chamfer distance between simulated cells and the region of interest
    ChamferParams,
    ChamferSteps,
    ChamferNearestRoi,
    ChamferNearestRoiSnapshot,
    ChamferNearestSim,
    ChamferNearestSimSnapshot,

    /// simulated-cell thresholds of the evaluation shaders
    EvaluationParams,

    // soft sphere relaxation of the freshly initialized particles
    RelaxParams,
    /// linked list heads over the simulation cells for the relaxation
    /// neighbor search (one u32 per grid cell, LINKED_LIST_END = cleared)
    RelaxGridHead,
    /// linked list tails of RelaxGridHead (one u32 per particle)
    ParticleNext,
    /// per 8x8-cell tile particle counts, then exclusive offsets (particle sort)
    SortBins,
    /// rank of each particle within its sort bin
    ParticleBinRank,
    /// particle indices ordered by sort bin
    SortedParticleIndex,
    /// scratch copy of the particles in sorted order (reorder_particles.wgsl)
    ParticlesReorder,
    /// per 16x16-cell tile and ensemble member: holds particles this step
    /// (first half), held them in the last step (second half), see
    /// active_tiles.wgsl
    TileFlags,
    /// the indirect dispatch arguments of the active-tile passes (x = the
    /// longest tile list, y = 1, z = ensemble members), then per member its
    /// tile count and the indices of its active tiles (active_tile_index.wgsl)
    ActiveTiles,
    /// mu and xi per ensemble member ([`MemberParameters`]); NaN falls back
    /// to the settings
    MemberParameters,
    /// resolved timestamp queries of the pass profiler
    GpuTimestamps,

    TestOutput,
}

impl BufferName {
    pub fn to_str(&self) -> &'static str {
        match self {
            BufferName::Debug => "debug",
            BufferName::SimInfo => "sim_info",
            BufferName::SimSettings => "sim_settings",
            BufferName::GridCellCount => "grid_cell_count",
            BufferName::GridPeakVelocity => "grid_peak_velocity",
            BufferName::ParticleIndex => "particle_index",
            BufferName::ParticlesPosition => "particles_position",
            BufferName::ParticlesVelocity => "particles_velocity",
            BufferName::ParticlesMass => "particles_mass",
            BufferName::ParticlesState => "particles_state",
            BufferName::ParticlesElevation => "particles_elevation",
            BufferName::ParticlesAffineMatrix => "particles_affine_matrix",
            BufferName::ParticlesAffineZ => "particles_affine_z",
            BufferName::ParticlesStress => "particles_stress",
            BufferName::ParticlesVolumetricStrain => "particles_volumetric_strain",
            BufferName::ParticlesVelocityZ => "particles_velocity_z",
            BufferName::TimestepData => "timestep_data",
            BufferName::GridMass => "grid_mass",
            BufferName::GridMassPrevious => "grid_mass_previous",
            BufferName::ReferenceRows => "reference_rows",
            BufferName::CenterOfMassPartials => "center_of_mass_partials",
            BufferName::GridMomentum => "grid_momentum",
            BufferName::GridMomentumZ => "grid_momentum_z",
            BufferName::GridOccupied => "grid_occupied",
            BufferName::GridVelocity => "grid_velocity",
            BufferName::GridVelocityZ => "grid_velocity_z",
            BufferName::GridPeakFlowThickness => "grid_peak_flow_thickness",
            BufferName::AtomicValues => "atomic_values",
            BufferName::NewCellsRollingWindow => "new_cells_rolling_window",
            BufferName::SlopeAngle => "slope_angle",
            BufferName::SlopeAspect => "slope_aspect",
            BufferName::Roughness => "roughness",
            BufferName::ReleaseAreas => "release_areas",
            BufferName::ForestCover => "forest_cover",
            BufferName::ForestStanding => "forest_standing",
            BufferName::EntrainmentState => "entrainment_state",
            BufferName::TestOutput => "test_output",
            BufferName::GridForces => "grid_forces",
            BufferName::RegionOfInterest => "region_of_interest",
            BufferName::EvaluationResult => "evaluation_result",
            BufferName::CenterOfMass => "center_of_mass",
            BufferName::CenterOfMassLabels => "center_of_mass_labels",
            BufferName::CenterOfMassBlobMass => "center_of_mass_blob_mass",
            BufferName::ChamferParams => "chamfer_params",
            BufferName::ChamferSteps => "chamfer_steps",
            BufferName::ChamferNearestRoi => "chamfer_nearest_roi",
            BufferName::ChamferNearestRoiSnapshot => "chamfer_nearest_roi_snapshot",
            BufferName::ChamferNearestSim => "chamfer_nearest_sim",
            BufferName::ChamferNearestSimSnapshot => "chamfer_nearest_sim_snapshot",
            BufferName::EvaluationParams => "evaluation_params",
            BufferName::RelaxParams => "relax_params",
            BufferName::RelaxGridHead => "relax_grid_head",
            BufferName::ParticleNext => "particle_next",
            BufferName::SortBins => "sort_bins",
            BufferName::ParticleBinRank => "particle_bin_rank",
            BufferName::SortedParticleIndex => "sorted_particle_index",
            BufferName::ParticlesReorder => "particles_reorder",
            BufferName::TileFlags => "tile_flags",
            BufferName::ActiveTiles => "active_tiles",
            BufferName::MemberParameters => "member_parameters",
            BufferName::GpuTimestamps => "gpu_timestamps",
            BufferName::ParticlesPositionRelax => "particles_position_relax",
        }
    }
}

impl std::fmt::Display for BufferName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_str())
    }
}

impl std::str::FromStr for BufferName {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "debug" => Ok(BufferName::Debug),
            "sim_info" => Ok(BufferName::SimInfo),
            "sim_settings" => Ok(BufferName::SimSettings),
            "grid_cell_count" => Ok(BufferName::GridCellCount),
            "grid_peak_velocity" => Ok(BufferName::GridPeakVelocity),
            "particle_index" => Ok(BufferName::ParticleIndex),
            "particles_position" => Ok(BufferName::ParticlesPosition),
            "particles_velocity" => Ok(BufferName::ParticlesVelocity),
            "particles_mass" => Ok(BufferName::ParticlesMass),
            "particles_state" => Ok(BufferName::ParticlesState),
            "particles_elevation" => Ok(BufferName::ParticlesElevation),
            "particles_velocity_z" => Ok(BufferName::ParticlesVelocityZ),
            "particles_affine_matrix" => Ok(BufferName::ParticlesAffineMatrix),
            "particles_affine_z" => Ok(BufferName::ParticlesAffineZ),
            "particles_stress" => Ok(BufferName::ParticlesStress),
            "particles_volumetric_strain" => Ok(BufferName::ParticlesVolumetricStrain),
            "timestep_data" => Ok(BufferName::TimestepData),
            "grid_mass" => Ok(BufferName::GridMass),
            "grid_mass_previous" => Ok(BufferName::GridMassPrevious),
            "reference_rows" => Ok(BufferName::ReferenceRows),
            "center_of_mass_partials" => Ok(BufferName::CenterOfMassPartials),
            "grid_momentum" => Ok(BufferName::GridMomentum),
            "grid_momentum_z" => Ok(BufferName::GridMomentumZ),
            "grid_occupied" => Ok(BufferName::GridOccupied),
            "grid_velocity" => Ok(BufferName::GridVelocity),
            "grid_velocity_z" => Ok(BufferName::GridVelocityZ),
            "grid_peak_flow_thickness" => Ok(BufferName::GridPeakFlowThickness),
            "atomic_values" => Ok(BufferName::AtomicValues),
            "new_cells_rolling_window" => Ok(BufferName::NewCellsRollingWindow),
            "slope_angle" => Ok(BufferName::SlopeAngle),
            "slope_aspect" => Ok(BufferName::SlopeAspect),
            "roughness" => Ok(BufferName::Roughness),
            "release_areas" => Ok(BufferName::ReleaseAreas),
            "forest_cover" => Ok(BufferName::ForestCover),
            "forest_standing" => Ok(BufferName::ForestStanding),
            "entrainment_state" => Ok(BufferName::EntrainmentState),
            "test_output" => Ok(BufferName::TestOutput),
            "grid_forces" => Ok(BufferName::GridForces),
            "region_of_interest" => Ok(BufferName::RegionOfInterest),
            "evaluation_result" => Ok(BufferName::EvaluationResult),
            "center_of_mass" => Ok(BufferName::CenterOfMass),
            "center_of_mass_labels" => Ok(BufferName::CenterOfMassLabels),
            "center_of_mass_blob_mass" => Ok(BufferName::CenterOfMassBlobMass),
            "chamfer_params" => Ok(BufferName::ChamferParams),
            "chamfer_steps" => Ok(BufferName::ChamferSteps),
            "chamfer_nearest_roi" => Ok(BufferName::ChamferNearestRoi),
            "chamfer_nearest_roi_snapshot" => Ok(BufferName::ChamferNearestRoiSnapshot),
            "chamfer_nearest_sim" => Ok(BufferName::ChamferNearestSim),
            "chamfer_nearest_sim_snapshot" => Ok(BufferName::ChamferNearestSimSnapshot),
            "evaluation_params" => Ok(BufferName::EvaluationParams),
            "relax_params" => Ok(BufferName::RelaxParams),
            "relax_grid_head" => Ok(BufferName::RelaxGridHead),
            "particle_next" => Ok(BufferName::ParticleNext),
            "sort_bins" => Ok(BufferName::SortBins),
            "particle_bin_rank" => Ok(BufferName::ParticleBinRank),
            "sorted_particle_index" => Ok(BufferName::SortedParticleIndex),
            "particles_reorder" => Ok(BufferName::ParticlesReorder),
            "tile_flags" => Ok(BufferName::TileFlags),
            "active_tiles" => Ok(BufferName::ActiveTiles),
            "member_parameters" => Ok(BufferName::MemberParameters),
            "gpu_timestamps" => Ok(BufferName::GpuTimestamps),
            "particles_position_relax" => Ok(BufferName::ParticlesPositionRelax),
            _ => Err(format!("Unknown buffer name: {}", name)),
        }
    }
}

#[derive(Eq, Hash, PartialEq, Clone)]
pub enum TextureName {
    Dem,
    /// either normals in xyz or  x = l_x, y = l_y, z = J, w = g_y
    TerrainGeometry,
    // x = K_xx, y = K_yy, z = K_xy, w = g_x
    Curvature,
    /// Gaussian-smoothed DEM the curvilinear flow follows
    DemReference,
    /// x = b / J_ref (basal topography normal to the reference surface),
    /// y = cos(beta) between bed and reference surface normals
    BasalTopography,
    /// DAMPM global model: x = friction coefficient, y = drag coefficient per
    /// cell, NaN where the settings apply ([`crate::settings::SimFlags::FRICTION_MAP`])
    FrictionMap,
}

impl TextureName {
    pub fn to_str(&self) -> &'static str {
        match self {
            TextureName::Dem => "dem",
            TextureName::TerrainGeometry => "terrain_geometry",
            TextureName::Curvature => "curvature",
            TextureName::DemReference => "dem_reference",
            TextureName::BasalTopography => "basal_topography",
            TextureName::FrictionMap => "friction_map",
        }
    }
}

impl std::fmt::Display for TextureName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_str())
    }
}
impl std::str::FromStr for TextureName {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "dem" => Ok(TextureName::Dem),
            "terrain_geometry" => Ok(TextureName::TerrainGeometry),
            "curvature" => Ok(TextureName::Curvature),
            "dem_reference" => Ok(TextureName::DemReference),
            "basal_topography" => Ok(TextureName::BasalTopography),
            "friction_map" => Ok(TextureName::FrictionMap),
            _ => Err(format!("Unknown texture name: {}", name)),
        }
    }
}

// Helper function for alignment
fn align_up(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment) * alignment
}

pub struct GpuResources {
    buffers: HashMap<BufferName, Buffer>,
    textures: HashMap<TextureName, Texture>,
    texture_views: HashMap<TextureName, TextureView>,
    samplers: HashMap<String, Sampler>,
}

impl Default for GpuResources {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuResources {
    pub fn new() -> Self {
        Self {
            buffers: HashMap::new(),
            textures: HashMap::new(),
            texture_views: HashMap::new(),
            samplers: HashMap::new(),
        }
    }

    pub fn get_total_allocated_memory_mb(&self) -> f64 {
        let mut total_allocated_memory = 0;
        for buffer in self.buffers.values() {
            total_allocated_memory += buffer.size();
        }
        for texture in self.textures.values() {
            total_allocated_memory += texture.size().width as u64
                * texture.size().height as u64
                * texture.size().depth_or_array_layers as u64
                * texture.format().block_copy_size(None).unwrap_or(4) as u64; // Approximate size for tracking
        }
        total_allocated_memory as f64 / (1024.0 * 1024.0)
    }

    fn poll(&self, device: &Device) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|error| anyhow!("Failed to poll device: {error:?}"))?;
        #[cfg(target_arch = "wasm32")]
        device
            .poll(wgpu::PollType::Poll)
            .map_err(|error| anyhow!("Failed to poll device: {error:?}"))?;
        Ok(())
    }

    pub fn get_sampler(&self, name: &str) -> Option<&Sampler> {
        self.samplers.get(name)
    }

    pub fn add_buffer(
        &mut self,
        device: &Device,
        name: BufferName,
        size_bytes: usize,
        usage: BufferUsages,
    ) {
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some(&format!("{} Buffer", name)),
            size: size_bytes as u64,
            usage,
            mapped_at_creation: false,
        });
        self.buffers.insert(name, buffer);
    }

    pub fn add_buffer_with_data<T: bytemuck::Pod + Send + Sync>(
        &mut self,
        device: &Device,
        name: BufferName,
        data: &[T],
        usage: BufferUsages,
    ) {
        let buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some(name.to_str()),
            contents: &Self::prepare_buffer_contents(data),
            usage,
        });
        self.buffers.insert(name, buffer);
    }

    pub fn prepare_buffer_contents<T: Pod>(original_data: &[T]) -> Cow<'_, [u8]> {
        // 1. Get the raw byte size of the input
        let original_bytes = bytemuck::cast_slice(original_data);
        let len = original_bytes.len();
        let remainder = len % 16;

        if remainder == 0 {
            // Return a borrowed reference to the original data (Zero allocation)
            Cow::Borrowed(original_bytes)
        } else {
            // Create an owned, padded version (Allocation only when needed)
            let padding = 16 - remainder;
            let mut padded_bytes = original_bytes.to_vec();
            padded_bytes.extend(std::iter::repeat_n(0, padding));
            Cow::Owned(padded_bytes)
        }
    }

    pub fn get_buffer(&self, name: &BufferName) -> Option<&Buffer> {
        self.buffers.get(name)
    }

    pub fn get_buffer_mut(&mut self, name: BufferName) -> Option<&mut Buffer> {
        self.buffers.get_mut(&name)
    }

    /// Makes `buffer` the buffer `name`, replacing any buffer of that name.
    pub fn insert_buffer(&mut self, name: BufferName, buffer: Buffer) {
        self.buffers.insert(name, buffer);
    }

    /// The currently allocated buffers by name.
    pub fn buffers(&self) -> impl Iterator<Item = (&BufferName, &Buffer)> {
        self.buffers.iter()
    }

    /// Returns the currently allocated buffers and their GPU allocation sizes.
    pub fn buffer_sizes(&self) -> Vec<(String, u64)> {
        self.buffers
            .iter()
            .map(|(name, buffer)| (name.to_string(), buffer.size()))
            .collect()
    }

    pub async fn read_buffer<T: bytemuck::Pod + Send + Sync>(
        &self,
        device: &Device,
        queue: &Queue,
        buffer_name: BufferName,
    ) -> Result<Vec<T>> {
        let size = self
            .get_buffer(&buffer_name)
            .ok_or_else(|| anyhow!("Buffer '{}' not found", buffer_name))?
            .size();
        self.read_buffer_range(device, queue, buffer_name, 0, size)
            .await
    }

    /// Reads `size` bytes of the buffer from byte `offset` on, e.g. the slice
    /// of one ensemble member. Both must be multiples of 4
    /// (wgpu::COPY_BUFFER_ALIGNMENT).
    pub async fn read_buffer_range<T: bytemuck::Pod + Send + Sync>(
        &self,
        device: &Device,
        queue: &Queue,
        buffer_name: BufferName,
        offset: u64,
        size: u64,
    ) -> Result<Vec<T>> {
        let src_buffer = self
            .get_buffer(&buffer_name)
            .ok_or_else(|| anyhow!("Buffer '{}' not found", buffer_name))?;
        if offset
            .checked_add(size)
            .is_none_or(|end| end > src_buffer.size())
        {
            return Err(anyhow!(
                "Bytes {offset}..{} lie beyond buffer '{buffer_name}' ({} bytes)",
                offset.saturating_add(size),
                src_buffer.size()
            ));
        }
        if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(anyhow!(
                "Reads of buffer '{buffer_name}' must be aligned to {} bytes",
                wgpu::COPY_BUFFER_ALIGNMENT
            ));
        }
        if size == 0 {
            return Ok(Vec::new());
        }
        let staging_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Staging Buffer"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some(&format!("Copy {} Buffer Encoder", buffer_name)),
        });

        encoder.copy_buffer_to_buffer(src_buffer, offset, &staging_buffer, 0, size);

        queue.submit(Some(encoder.finish()));

        // Explicitly poll the device to ensure the copy and map_async are processed

        let buffer_slice = staging_buffer.slice(..);

        let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();

        buffer_slice.map_async(MapMode::Read, move |result| {
            let _ = sender.send(result);
        });

        // Poll again to ensure the map_async callback is processed
        self.poll(device)?;

        // Await the mapping result
        receiver
            .receive()
            .await
            .ok_or_else(|| anyhow!("Failed to receive map result"))??;

        // let data = buffer_slice.get_mapped_range();
        // let result: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        let data = buffer_slice
            .get_mapped_range()
            .map_err(|e| anyhow!("Failed to get mapped range: {:?}", e))?;

        let result: Vec<T> = bytemuck::cast_slice(&data).to_vec();

        drop(data);
        staging_buffer.unmap();
        Ok(result)
    }

    pub fn write_buffer<T: bytemuck::Pod + Send + Sync>(
        &self,
        queue: &Queue,
        buffer_name: BufferName,
        data: &[T],
    ) -> Result<()> {
        let buffer = self
            .get_buffer(&buffer_name)
            .ok_or_else(|| anyhow!("Buffer '{}' not found for writing", buffer_name))?;

        let expected_size = std::mem::size_of_val(data) as u64;
        if expected_size > buffer.size() {
            return Err(anyhow!(
                "Data size ({}) exceeds buffer '{}' capacity ({}).",
                expected_size,
                buffer_name,
                buffer.size()
            ));
        }
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// Adds a new empty texture and its default view.
    pub fn add_texture(
        &mut self,
        device: &Device,
        label: TextureName,
        texture_size: Extent3d,
        format: TextureFormat,
        texture_usage_input: TextureUsages,
    ) {
        let texture = device.create_texture(&texture_descriptor(
            &label,
            texture_size,
            format,
            texture_usage_input,
        ));
        let view = texture.create_view(&TextureViewDescriptor::default());

        self.textures.insert(label.clone(), texture);
        self.texture_views.insert(label, view);
    }

    /// Adds a new texture with initial data, handling 256-byte row alignment.
    /// Data is expected to be in a format compatible with `texture_format` (e.g., f32 for R32Float).
    /// `T` must be a POD type that can be cast to bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn add_texture_with_data<T: bytemuck::Pod + Send + Sync>(
        &mut self,
        device: &Device,
        queue: &Queue,
        data: &[T],
        label: TextureName,
        texture_size: Extent3d,
        format: TextureFormat,
        texture_usage_input: TextureUsages,
    ) -> Result<()> {
        let name = label.to_str();
        let texture = device.create_texture(&texture_descriptor(
            &label,
            texture_size,
            format,
            texture_usage_input,
        ));
        let view = texture.create_view(&TextureViewDescriptor::default());
        let bytes_per_pixel = format
            .block_copy_size(None)
            .ok_or_else(|| anyhow!("Unsupported texture format for copying: {format:?}"))?;
        let unpadded_bytes_per_row = texture_size.width * bytes_per_pixel;
        let padded_bytes_per_row = align_up(unpadded_bytes_per_row, COPY_BYTES_PER_ROW_ALIGNMENT);

        let total_padded_size = padded_bytes_per_row * texture_size.height;

        // Create a staging buffer for the data
        let staging_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some(&format!("Staging Buffer (for texture {})", name)),
            contents: &vec![0; total_padded_size as usize], // Initialize with zeros
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        // Copy user data into the staging buffer, adding padding
        let mut padded_data_bytes = vec![0u8; total_padded_size as usize];
        let data_bytes = bytemuck::cast_slice(data);

        for y in 0..texture_size.height as usize {
            let src_start = y * unpadded_bytes_per_row as usize;
            let src_end = src_start + unpadded_bytes_per_row as usize;
            let dest_start = y * padded_bytes_per_row as usize;
            let dest_end = dest_start + unpadded_bytes_per_row as usize; // Only copy actual data, padding is zeroed by default

            if src_end > data_bytes.len() {
                return Err(anyhow!(
                    "Provided data is too small for texture dimensions."
                ));
            }
            padded_data_bytes[dest_start..dest_end]
                .copy_from_slice(&data_bytes[src_start..src_end]);
        }

        queue.write_buffer(&staging_buffer, 0, &padded_data_bytes);

        // Copy from staging buffer to texture
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some(&format!("{} Texture Data Copy Encoder", name)),
        });

        encoder.copy_buffer_to_texture(
            TexelCopyBufferInfo {
                buffer: &staging_buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(texture_size.height),
                },
            },
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            texture_size,
        );
        queue.submit(Some(encoder.finish()));

        self.textures.insert(label.clone(), texture);
        self.texture_views.insert(label, view);
        Ok(())
    }

    pub fn get_texture(&self, name: &TextureName) -> Option<&Texture> {
        self.textures.get(name)
    }

    pub fn get_texture_view(&self, name: &TextureName) -> Option<&TextureView> {
        self.texture_views.get(name)
    }

    /// Reads data from a texture, handling 256-byte row alignment.
    /// Reads a texture from the GPU and returns a flat Vec<T> of the raw data.
    pub async fn read_texture_flat<T: bytemuck::Pod + Send + Sync>(
        &self,
        device: &Device,
        queue: &Queue,
        texture_name: TextureName,
    ) -> Result<Vec<T>> {
        let texture = self
            .get_texture(&texture_name)
            .ok_or_else(|| anyhow!("Texture '{}' not found", texture_name))?;

        let size = texture.size();
        let format = texture.format();

        // block_copy_size gives us bytes per pixel (e.g., 4 for R32Float, 16 for RGBA32Float)
        let bytes_per_pixel = format
            .block_copy_size(None)
            .ok_or_else(|| anyhow!("Unsupported texture format: {:?}", format))?;

        let unpadded_bytes_per_row = size.width * bytes_per_pixel;
        let padded_bytes_per_row = align_up(unpadded_bytes_per_row, COPY_BYTES_PER_ROW_ALIGNMENT);
        let total_padded_size = (padded_bytes_per_row * size.height) as u64;

        let staging_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Texture Staging Buffer"),
            size: total_padded_size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &staging_buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        queue.submit(Some(encoder.finish()));

        let buffer_slice = staging_buffer.slice(..);
        let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
        buffer_slice.map_async(MapMode::Read, move |res| {
            let _ = sender.send(res);
        });

        self.poll(device)?;
        receiver
            .receive()
            .await
            .ok_or_else(|| anyhow!("Failed to receive map result"))??;

        let padded_range = buffer_slice
            .get_mapped_range()
            .map_err(|e| anyhow!("Failed to get mapped range: {:?}", e))?;
        let mut unpadded_data = Vec::with_capacity((unpadded_bytes_per_row * size.height) as usize);

        for y in 0..size.height as usize {
            let start = y * padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row as usize;
            unpadded_data.extend_from_slice(&padded_range[start..end]);
        }

        drop(padded_range);
        staging_buffer.unmap();

        // Convert raw bytes to Vec<T>
        Ok(bytemuck::cast_slice::<u8, T>(&unpadded_data).to_vec())
    }

    pub async fn read_texture_single_channel<T: bytemuck::Pod + Send + Sync>(
        &self,
        device: &Device,
        queue: &Queue,
        name: TextureName,
    ) -> Result<Vec<T>> {
        // Simply returns the flat vector
        self.read_texture_flat::<T>(device, queue, name).await
    }

    pub async fn read_texture<T: bytemuck::Pod + Send + Sync>(
        &self,
        device: &Device,
        queue: &Queue,
        name: TextureName,
    ) -> Result<(Vec<T>, Vec<T>, Vec<T>, Vec<T>)> {
        let flat_data = self.read_texture_flat::<T>(device, queue, name).await?;

        // Use your existing split_channels logic
        Ok(split_channels::<T>(&flat_data))
    }

    /// Writes data to an existing texture, handling 256-byte row alignment.
    pub fn write_texture<T: bytemuck::Pod + Send + Sync>(
        &self,
        queue: &Queue,
        texture_name: TextureName,
        data: &[T],
    ) -> Result<()> {
        let texture = self
            .get_texture(&texture_name)
            .ok_or_else(|| anyhow!("Texture '{}' not found", texture_name))?;

        let size = texture.size();
        let format = texture.format();

        // Calculate how many bytes one row of pixels actually takes in memory
        let bytes_per_pixel = format
            .block_copy_size(None)
            .ok_or_else(|| anyhow!("Unsupported texture format: {format:?}"))?;
        let bytes_per_row = size.width * bytes_per_pixel;

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(size.height),
            },
            size,
        );

        Ok(())
    }
}

pub fn texture_descriptor(
    label: &TextureName,
    size: Extent3d,
    format: TextureFormat,
    usage: TextureUsages,
) -> TextureDescriptor<'_> {
    TextureDescriptor {
        label: Some(label.to_str()),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    }
}
pub const DEBUG_BUFFER_SIZE: usize = 100 * 4;
pub fn create_buffers_and_texture_descriptions(
    device: &Device,
    texture_size: Extent3d,
    has_float32_filterable: bool,
    grid_occupied: bool,
    forest: bool,
    friction_map: bool,
) -> Result<GpuResources> {
    let mut gpu_resources = GpuResources::default();
    let filter_mode = if has_float32_filterable {
        wgpu::FilterMode::Linear
    } else {
        // reported once at device creation (ComputeOrchestrator::new_with_gpu)
        debug!("Float textures use nearest sampling");
        wgpu::FilterMode::Nearest
    };
    gpu_resources.samplers.insert(
        "sampler".to_string(),
        device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Linear Sampler"),
            mag_filter: filter_mode,
            min_filter: filter_mode,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            lod_min_clamp: 0.0,
            lod_max_clamp: 100.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        }),
    );

    let texture_usage_default = TextureUsages::TEXTURE_BINDING
        | TextureUsages::STORAGE_BINDING
        | TextureUsages::COPY_DST
        | TextureUsages::COPY_SRC;

    // let texture_usage_input = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    // let texture_usage_output =
    //     TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC | TextureUsages::STORAGE_BINDING;
    let buffer_usage_output = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
    let grid_bytes_size = usize::try_from(texture_size.width)
        .ok()
        .and_then(|width| {
            usize::try_from(texture_size.height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|cells| cells.checked_mul(size_of::<f32>()))
        .ok_or_else(|| anyhow!("Grid buffer size overflow"))?;

    gpu_resources.add_texture(
        device,
        TextureName::TerrainGeometry,
        texture_size,
        TextureFormat::Rgba32Float,
        texture_usage_default,
    );
    gpu_resources.add_texture(
        device,
        TextureName::Curvature,
        texture_size,
        TextureFormat::Rgba32Float,
        texture_usage_default,
    );
    gpu_resources.add_texture(
        device,
        TextureName::BasalTopography,
        texture_size,
        TextureFormat::Rgba32Float,
        texture_usage_default,
    );
    // optional (SimFlags::FRICTION_MAP): mu and xi per cell; one texel without
    gpu_resources.add_texture(
        device,
        TextureName::FrictionMap,
        if friction_map {
            texture_size
        } else {
            Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            }
        },
        TextureFormat::Rg32Float,
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::SimSettings,
        ((size_of::<SimSettings>() - 1) / 16 + 1) * 16, // Ensure 16-byte alignment
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::Debug,
        DEBUG_BUFFER_SIZE,
        buffer_usage_output,
    );
    // the integer-atomic grid scales start at 1, not 0
    gpu_resources.add_buffer_with_data(
        device,
        BufferName::SimInfo,
        &[SimInfo::default()],
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    // a single run: NaN uses the settings (resized by the ensemble preparation)
    gpu_resources.add_buffer_with_data(
        device,
        BufferName::MemberParameters,
        &[MemberParameters::default()],
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::GridCellCount,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::GridPeakVelocity,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::RegionOfInterest,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::EvaluationResult,
        ((size_of::<EvaluationResult>() - 1) / 16 + 1) * 16,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::GridMass,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    // previous-step mass snapshot for the MPMDAC model's particle depth
    gpu_resources.add_buffer(
        device,
        BufferName::GridMassPrevious,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    // reference surface: the row pass result, and the smoothed DEM itself
    // (written by smooth_reference.wgsl, sampled by the terrain analysis)
    gpu_resources.add_buffer(
        device,
        BufferName::ReferenceRows,
        grid_bytes_size,
        BufferUsages::STORAGE,
    );
    gpu_resources.add_texture(
        device,
        TextureName::DemReference,
        texture_size,
        TextureFormat::R32Float,
        texture_usage_default,
    );
    // one (mass, moment) partial sum per 16x16 tile, see center_of_mass.wgsl
    gpu_resources.add_buffer(
        device,
        BufferName::CenterOfMassPartials,
        (texture_size.width.div_ceil(16) * texture_size.height.div_ceil(16)) as usize
            * size_of::<[f32; 4]>(),
        BufferUsages::STORAGE,
    );
    // scratch for the biggest-blob detection in compute_center_of_mass
    gpu_resources.add_buffer(
        device,
        BufferName::CenterOfMassLabels,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::CenterOfMassBlobMass,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::GridMomentum,
        grid_bytes_size * 2,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::GridVelocity,
        grid_bytes_size * 2,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    // z components of the terrain-following model's 3D grid momentum and
    // velocity; GridMomentumZ is zeroed by reset_grid for every model
    gpu_resources.add_buffer(
        device,
        BufferName::GridMomentumZ,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::GridVelocityZ,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    // optional (enable_grid_occupied): without it the shaders never touch the
    // buffer, which then only holds one element to satisfy the bindings
    gpu_resources.add_buffer(
        device,
        BufferName::GridOccupied,
        if grid_occupied { grid_bytes_size } else { 4 },
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    // per-cell force vector: written by grid_physics for the terrain-following
    // model, atomically accumulated by p2g_mpmdac for the MPMDAC model,
    // zeroed by reset_grid for every model
    gpu_resources.add_buffer(
        device,
        BufferName::GridForces,
        grid_bytes_size * 2,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::GridPeakFlowThickness,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::AtomicValues,
        ((size_of::<AtomicValues>() - 1) / 16 + 1) * 16,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer_with_data(
        device,
        BufferName::NewCellsRollingWindow,
        &[40u32; 40],
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::SlopeAngle,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::SlopeAspect,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::Roughness,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    );
    gpu_resources.add_buffer(
        device,
        BufferName::ReleaseAreas,
        grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    );
    // optional (SimFlags::FOREST): the input cover and the standing cover the
    // forest destruction lowers; one element each without forest
    for name in [BufferName::ForestCover, BufferName::ForestStanding] {
        gpu_resources.add_buffer(
            device,
            name,
            if forest { grid_bytes_size } else { 4 },
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
    }
    // entrainment (SimFlags::ENTRAINMENT): remaining erodible depth and the
    // per-step growth ratio per node; always full size, so the flag can be
    // toggled between runs without reallocating
    gpu_resources.add_buffer(
        device,
        BufferName::EntrainmentState,
        2 * grid_bytes_size,
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    );

    Ok(gpu_resources)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    #[test]
    fn buffer_name_to_str_covers_all_variants() {
        let cases = [
            (BufferName::Debug, "debug"),
            (BufferName::SimInfo, "sim_info"),
            (BufferName::SimSettings, "sim_settings"),
            (BufferName::GridCellCount, "grid_cell_count"),
            (BufferName::GridPeakVelocity, "grid_peak_velocity"),
            (BufferName::GridMass, "grid_mass"),
            (BufferName::GridMomentum, "grid_momentum"),
            (BufferName::GridMomentumZ, "grid_momentum_z"),
            (BufferName::GridOccupied, "grid_occupied"),
            (BufferName::GridVelocity, "grid_velocity"),
            (BufferName::GridVelocityZ, "grid_velocity_z"),
            (
                BufferName::GridPeakFlowThickness,
                "grid_peak_flow_thickness",
            ),
            (BufferName::AtomicValues, "atomic_values"),
            (BufferName::ParticleIndex, "particle_index"),
            (BufferName::ParticlesPosition, "particles_position"),
            (BufferName::ParticlesVelocity, "particles_velocity"),
            (BufferName::ParticlesMass, "particles_mass"),
            (BufferName::ParticlesState, "particles_state"),
            (BufferName::ParticlesElevation, "particles_elevation"),
            (BufferName::ParticlesAffineMatrix, "particles_affine_matrix"),
            (BufferName::ParticlesAffineZ, "particles_affine_z"),
            (BufferName::TimestepData, "timestep_data"),
            (
                BufferName::NewCellsRollingWindow,
                "new_cells_rolling_window",
            ),
            (BufferName::SlopeAngle, "slope_angle"),
            (BufferName::SlopeAspect, "slope_aspect"),
            (BufferName::Roughness, "roughness"),
            (BufferName::ReleaseAreas, "release_areas"),
            (BufferName::ForestCover, "forest_cover"),
            (BufferName::ForestStanding, "forest_standing"),
            (BufferName::EntrainmentState, "entrainment_state"),
            (BufferName::TestOutput, "test_output"),
            (BufferName::GridForces, "grid_forces"),
            (BufferName::CenterOfMass, "center_of_mass"),
            (BufferName::CenterOfMassLabels, "center_of_mass_labels"),
            (BufferName::CenterOfMassBlobMass, "center_of_mass_blob_mass"),
            (BufferName::ChamferParams, "chamfer_params"),
            (BufferName::ChamferSteps, "chamfer_steps"),
            (BufferName::ChamferNearestRoi, "chamfer_nearest_roi"),
            (
                BufferName::ChamferNearestRoiSnapshot,
                "chamfer_nearest_roi_snapshot",
            ),
            (BufferName::ChamferNearestSim, "chamfer_nearest_sim"),
            (
                BufferName::ChamferNearestSimSnapshot,
                "chamfer_nearest_sim_snapshot",
            ),
            (BufferName::EvaluationResult, "evaluation_result"),
            (BufferName::EvaluationParams, "evaluation_params"),
        ];

        for (name, expected) in cases {
            assert_eq!(name.to_str(), expected);
            assert_eq!(name.to_string(), expected);
        }
    }

    #[test]
    fn texture_name_to_str_covers_all_variants() {
        let cases = [
            (TextureName::Dem, "dem"),
            (TextureName::TerrainGeometry, "terrain_geometry"),
            (TextureName::Curvature, "curvature"),
            (TextureName::DemReference, "dem_reference"),
            (TextureName::BasalTopography, "basal_topography"),
            (TextureName::FrictionMap, "friction_map"),
        ];

        for (name, expected) in cases {
            assert_eq!(name.to_str(), expected);
            assert_eq!(name.to_string(), expected);
        }
    }

    #[test]
    fn align_up_behaves_as_expected() {
        assert_eq!(align_up(0, 16), 0);
        assert_eq!(align_up(1, 16), 16);
        assert_eq!(align_up(15, 16), 16);
        assert_eq!(align_up(16, 16), 16);
        assert_eq!(align_up(17, 16), 32);
        assert_eq!(align_up(255, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
    }

    #[test]
    fn prepare_buffer_contents_returns_borrowed_when_already_16_byte_aligned() {
        let data = [1u32, 2, 3, 4]; // 16 bytes
        let prepared = GpuResources::prepare_buffer_contents(&data);

        assert!(matches!(prepared, Cow::Borrowed(_)));
        assert_eq!(prepared.len(), 16);
        assert_eq!(&prepared[..], bytemuck::cast_slice::<u32, u8>(&data));
    }

    #[test]
    fn prepare_buffer_contents_pads_when_not_16_byte_aligned() {
        let data = [1u32, 2, 3]; // 12 bytes
        let prepared = GpuResources::prepare_buffer_contents(&data);

        assert!(matches!(prepared, Cow::Owned(_)));
        assert_eq!(prepared.len(), 16);
        assert_eq!(&prepared[..12], bytemuck::cast_slice::<u32, u8>(&data));
        assert_eq!(&prepared[12..], &[0, 0, 0, 0]);
    }

    #[test]
    fn prepare_buffer_contents_is_always_multiple_of_16_and_prefix_is_original() {
        for len in 0usize..33 {
            let data: Vec<u8> = (0..len as u8).collect();
            let prepared = GpuResources::prepare_buffer_contents(&data);

            assert_eq!(prepared.len() % 16, 0);
            assert_eq!(&prepared[..data.len()], data.as_slice());
            for b in &prepared[data.len()..] {
                assert_eq!(*b, 0);
            }
        }
    }

    #[test]
    fn texture_descriptor_is_constructed_correctly() {
        let size = Extent3d {
            width: 64,
            height: 32,
            depth_or_array_layers: 1,
        };
        let desc = texture_descriptor(
            &TextureName::TerrainGeometry,
            size,
            TextureFormat::Rgba32Float,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );

        assert_eq!(desc.label, Some("terrain_geometry"));
        assert_eq!(desc.size.width, 64);
        assert_eq!(desc.size.height, 32);
        assert_eq!(desc.size.depth_or_array_layers, 1);
        assert_eq!(desc.dimension, TextureDimension::D2);
        assert_eq!(desc.format, TextureFormat::Rgba32Float);
        assert!(desc.usage.contains(TextureUsages::TEXTURE_BINDING));
        assert!(desc.usage.contains(TextureUsages::COPY_DST));
        assert_eq!(desc.mip_level_count, 1);
        assert_eq!(desc.sample_count, 1);
        assert!(desc.view_formats.is_empty());
    }

    #[test]
    fn compute_buffers_default_starts_empty() {
        let buffers = GpuResources::default();
        assert!(buffers.get_buffer(&BufferName::SimInfo).is_none());
        assert!(buffers.get_texture(&TextureName::TerrainGeometry).is_none());
        assert!(
            buffers
                .get_texture_view(&TextureName::TerrainGeometry)
                .is_none()
        );
    }

    #[test]
    fn debug_buffer_size_constant_is_expected() {
        assert_eq!(DEBUG_BUFFER_SIZE, 100 * 4);
        assert_eq!(DEBUG_BUFFER_SIZE, 400);
    }
}
