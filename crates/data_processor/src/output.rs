//! Native writer of the result stores, see [`crate::store_schema`] for the layout.
//!
//! A save is safe against crashes and other writers: every save holds a lock
//! on its site, a group's metadata is written after its arrays, and a run only
//! counts once `number_of_runs` has been replaced atomically. Anything left by
//! an interrupted save is overwritten by the next one. Saves to different
//! sites share no file, so they run side by side. A writer that is the only
//! one saving to its sites can skip the site locks, see
//! [`Output::without_site_locks`].

use crate::buffered_store::BufferedStore;
use crate::store_schema::{
    self, Attributes, FORMAT_VERSION, Outline, PEAK_FLOW, RUN_VALUES, RUN_VALUES_COLUMNS,
    RunRecord, SOFTWARE_VERSION, TRAJECTORY,
};
use compute_core::dem::Dem;
use half::f16;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[allow(unused_imports)]
use tracing::{debug, error, info, trace, warn};
use zarrs::array::ArraySubset;
use zarrs::array::BytesToBytesCodecTraits;
use zarrs::array::{
    Array, ArrayBuilder, FillValue,
    codec::bytes_to_bytes::blosc::{
        BloscCodec, BloscCompressionLevel, BloscCompressor, BloscShuffleMode,
    },
};
use zarrs::group::{Group, GroupBuilder};
use zarrs::metadata::ChunkKeySeparator;
use zarrs::storage::{ReadableStorageTraits, StorageError};

use zarrs_data_type::DataType;

/// The `run` dimension grows in blocks of this many runs, which saves
/// rewriting the metadata of every array on each run.
const RUN_BLOCK: u64 = 1024;
/// The `value` dimension of `run_values` grows in blocks of this many columns.
const VALUE_BLOCK: u64 = 128;
/// Chunk of `run_values`: many runs with all their values.
const RUN_VALUES_CHUNK: [u64; 2] = [256, VALUE_BLOCK];
/// Chunk of the `(run, quantity, timestep)` trajectory: the whole trajectory
/// of one run (up to 8192 steps), like the grids. A save writes it as one new
/// file and reads nothing; chunks shared by several runs would be read,
/// decoded and written again by every save. The steps past the end of a run
/// are NaN and compress to almost nothing.
const TRAJECTORY_CHUNK: [u64; 3] = [1, 3, 8192];
/// zstd level of the blosc codec. Level 1 compresses the float16 peak fields
/// about 3x faster than level 3 for 2-3 % more bytes (Benchmark 2: 40 instead
/// of 39 MB), and compression is most of the CPU time of a save.
const COMPRESSION_LEVEL: u8 = 1;

#[derive(thiserror::Error, Debug)]
pub enum OutputError {
    #[error(
        "Store '{path}' has format {found}, expected {expected}. New runs are only saved to \
        stores of the current format: choose another output path (older stores stay readable)."
    )]
    Format {
        path: String,
        found: String,
        expected: String,
    },

    #[error("Missing or invalid data: {0}")]
    InvalidData(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error("Zarr storage error: {0}")]
    Zarr(#[from] zarrs::array::ArrayError),

    #[error("Zarr creation error: {0}")]
    ZarrCreate(#[from] zarrs::array::ArrayCreateError),

    #[error(transparent)]
    Store(#[from] StorageError),

    #[error(transparent)]
    GroupCreate(#[from] zarrs::group::GroupCreateError),

    #[error(transparent)]
    PluginCreate(#[from] zarrs_plugin::PluginCreateError),

    #[error(transparent)]
    FilesystemStoreCreate(#[from] zarrs::filesystem::FilesystemStoreCreateError),

    #[error(transparent)]
    ArraySubset(#[from] zarrs::array::ArraySubsetError),
}

pub struct Output {
    path: PathBuf,
    store: Arc<BufferedStore>,
    run_block: u64,
    site_locks: bool,
}

impl Output {
    /// Opens the store at `path`, creating it if needed.
    ///
    /// Errors if the store has another format than [`FORMAT_VERSION`].
    pub fn new(path: &str) -> Result<Self, OutputError> {
        let path = PathBuf::from(path);
        let path = if path.extension().is_some_and(|ext| ext == "zarr") {
            path
        } else {
            path.with_extension("zarr")
        };
        fs::create_dir_all(&path)?;
        let output = Self {
            store: Arc::new(BufferedStore::new(&path)?),
            path,
            run_block: RUN_BLOCK,
            site_locks: true,
        };

        let _lock = output.lock()?;
        if output.node_exists("") {
            check_format(&output.store, &output.path, &[FORMAT_VERSION])?;
        } else {
            let mut root = GroupBuilder::new().build(output.store.clone(), "/")?;
            root.attributes_mut()
                .extend(store_schema::root_attributes());
            root.store_metadata()?;
        }
        Ok(output)
    }

    /// Path of the store.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Saves without locking the site, which saves opening and locking a
    /// file per run (slow on network filesystems, and `flock` may not even
    /// hold across nodes there). Only for a writer that is the only one
    /// saving to its sites, e.g. a calibration shard that owns its
    /// avalanches: two unlocked writers of one site can lose runs.
    pub fn without_site_locks(mut self) -> Self {
        self.site_locks = false;
        self
    }

    /// Whether saves lock their site, see [`Self::without_site_locks`].
    pub fn site_locks(&self) -> bool {
        self.site_locks
    }

    /// Appends a run to `<site>/<scenario>`, creating both as needed, and
    /// returns its run id. The `outline` is stored with the scenario; a
    /// scenario that already holds another outline is not appended to.
    pub fn add_run(
        &self,
        site_name: &str,
        scenario_name: &str,
        dem: &Dem,
        release_area: &[f32],
        outline: Option<Outline<'_>>,
        run: &RunRecord,
    ) -> Result<u64, OutputError> {
        self.add_runs(
            site_name,
            scenario_name,
            dem,
            release_area,
            outline,
            std::slice::from_ref(run),
        )
    }

    /// [`Self::add_run`] of several runs of one scenario, e.g. the members of
    /// an ensemble, which get consecutive run ids; returns the first. They
    /// are written as one save: the scenario is opened, its `run_values`
    /// rows written and its `number_of_runs` committed once, and the chunks
    /// of the runs are encoded side by side on the rayon threads. Either all
    /// of the runs are stored or, if the save fails, none.
    pub fn add_runs(
        &self,
        site_name: &str,
        scenario_name: &str,
        dem: &Dem,
        release_area: &[f32],
        outline: Option<Outline<'_>>,
        runs: &[RunRecord],
    ) -> Result<u64, OutputError> {
        if runs.is_empty() {
            return Err(OutputError::InvalidData("No runs to save".to_string()));
        }
        Self::validate_inputs(dem, release_area, outline)?;
        for run in runs {
            Self::validate(dem, run)?;
        }
        let _lock = self.lock_for_save(site_name)?;
        let scenario = self.create_inputs(site_name, scenario_name, dem, release_area, outline)?;
        self.append_runs(&scenario, dem, runs)
    }

    /// Writes `<site>/<scenario>` with the DEM, release area and outline but
    /// no run, unless they are there already; the runs saved later only add
    /// their own chunks. A site and scenario are most of the files of a save,
    /// so writing them ahead, e.g. while a calibration searches the run to
    /// keep, takes them off the save.
    pub fn add_inputs(
        &self,
        site_name: &str,
        scenario_name: &str,
        dem: &Dem,
        release_area: &[f32],
        outline: Option<Outline<'_>>,
    ) -> Result<(), OutputError> {
        Self::validate_inputs(dem, release_area, outline)?;
        let _lock = self.lock_for_save(site_name)?;
        self.create_inputs(site_name, scenario_name, dem, release_area, outline)?;
        Ok(())
    }

    /// The site lock of a save, or none, see [`Self::without_site_locks`].
    fn lock_for_save(&self, site_name: &str) -> Result<Option<File>, OutputError> {
        match self.site_locks {
            true => self.lock_site(site_name).map(Some),
            false => Ok(None),
        }
    }

    /// Creates what is missing of the site and scenario and returns the
    /// scenario's node.
    fn create_inputs(
        &self,
        site_name: &str,
        scenario_name: &str,
        dem: &Dem,
        release_area: &[f32],
        outline: Option<Outline<'_>>,
    ) -> Result<String, OutputError> {
        if !self.node_exists(site_name) {
            self.create_site(site_name, dem)?;
        }
        let scenario = format!("{site_name}/{scenario_name}");
        if !self.node_exists(&scenario) {
            self.create_scenario(&scenario, dem, release_area)?;
        }
        if let Some(outline) = outline {
            self.store_outline(&scenario, dem, outline)?;
        }
        Ok(scenario)
    }

    fn validate_inputs(
        dem: &Dem,
        release_area: &[f32],
        outline: Option<Outline<'_>>,
    ) -> Result<(), OutputError> {
        let cells = dem.width * dem.height;
        let mut sizes = vec![("release_area", release_area.len())];
        if let Some(outline) = outline {
            sizes.push(("outline", outline.cells.len()));
        }
        for (name, size) in sizes {
            if size != cells {
                return Err(OutputError::InvalidData(format!(
                    "{name} has {size} values, expected {cells}"
                )));
            }
        }
        Ok(())
    }

    fn validate(dem: &Dem, run: &RunRecord) -> Result<(), OutputError> {
        let cells = dem.width * dem.height;
        for grid in run.grids(dem) {
            if grid.data.len() != cells {
                return Err(OutputError::InvalidData(format!(
                    "{} has {} values, expected {cells}",
                    grid.name,
                    grid.data.len()
                )));
            }
        }
        let tracks = run.tracks();
        if tracks.iter().any(|t| t.data.len() != tracks[0].data.len()) {
            return Err(OutputError::InvalidData(
                "Per-timestep series differ in length".to_string(),
            ));
        }
        Ok(())
    }

    /// Exclusive lock on the store, held while its root is created or checked,
    /// released when the returned file is dropped. It sits next to the store
    /// because readers would trip over it inside.
    fn lock(&self) -> Result<File, OutputError> {
        let mut path = self.path.clone().into_os_string();
        path.push(".lock");
        lock_file(Path::new(&path))
    }

    /// Exclusive lock on `site`, held while a run is saved to it. A save only
    /// touches the files of its site (the root is written once, by
    /// [`Self::new`]), so saves to other sites need not wait for it. The lock
    /// files sit in `<store>.zarr.locks/`, next to the store.
    fn lock_site(&self, site: &str) -> Result<File, OutputError> {
        let mut directory = self.path.clone().into_os_string();
        directory.push(".locks");
        let directory = PathBuf::from(directory);
        let path = directory.join(format!("{site}.lock"));
        match lock_file(&path) {
            Err(OutputError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir_all(&directory)?;
                lock_file(&path)
            }
            result => result,
        }
    }

    fn node_path(&self, node: &str) -> PathBuf {
        self.path.join(node.trim_start_matches('/'))
    }

    /// A group only exists once its metadata is there; a directory without it
    /// is what an interrupted save left behind.
    fn node_exists(&self, node: &str) -> bool {
        self.node_path(node).join("zarr.json").is_file()
    }

    fn blosc(typesize: usize) -> Result<Vec<Arc<dyn BytesToBytesCodecTraits>>, OutputError> {
        Ok(vec![Arc::new(BloscCodec::new(
            BloscCompressor::Zstd,
            BloscCompressionLevel::try_from(COMPRESSION_LEVEL).expect("Invalid compression level"),
            None, // automatic blocksize
            BloscShuffleMode::Shuffle,
            Some(typesize),
        )?)])
    }

    #[allow(clippy::too_many_arguments)]
    fn create_array(
        &self,
        node: &str,
        shape: Vec<u64>,
        chunks: Vec<u64>,
        data_type: DataType,
        fill_value: FillValue,
        typesize: usize,
        dimension_names: &[&str],
        attributes: Attributes,
    ) -> Result<Array<BufferedStore>, OutputError> {
        let mut array = ArrayBuilder::new(shape, chunks, data_type, fill_value)
            .chunk_key_encoding_default_separator(ChunkKeySeparator::Dot)
            .bytes_to_bytes_codecs(Self::blosc(typesize)?)
            .dimension_names(Some(
                dimension_names
                    .iter()
                    .map(|d| Some(d.to_string()))
                    .collect::<Vec<_>>(),
            ))
            .build(self.store.clone(), &format!("/{node}"))?;
        array.attributes_mut().extend(attributes);
        array.store_metadata()?;
        Ok(array)
    }

    /// Writes the coordinates shared by the site and scenario groups.
    fn create_coordinates(&self, group: &str, dem: &Dem) -> Result<(), OutputError> {
        let axes = [
            (
                "x",
                store_schema::x_coordinates(dem),
                store_schema::x_attributes(),
            ),
            (
                "y",
                store_schema::y_coordinates(dem),
                store_schema::y_attributes(),
            ),
        ];
        for (axis, coordinates, attributes) in axes {
            let length = coordinates.len() as u64;
            let array = self.create_array(
                &format!("{group}/{axis}"),
                vec![length],
                vec![length],
                zarrs::array::data_type::float64(),
                FillValue::from(f64::NAN),
                8,
                &[axis],
                attributes,
            )?;
            array.store_chunk(&[0], coordinates)?;
        }

        if let Some(attributes) = store_schema::spatial_ref_attributes(dem) {
            let mut spatial_ref = ArrayBuilder::new(
                vec![],
                Vec::<u64>::new(),
                zarrs::array::data_type::int32(),
                FillValue::from(0i32),
            )
            .chunk_key_encoding_default_separator(ChunkKeySeparator::Dot)
            .build(self.store.clone(), &format!("/{group}/spatial_ref"))?;
            spatial_ref.attributes_mut().extend(attributes);
            spatial_ref.store_metadata()?;
        }
        Ok(())
    }

    fn create_group(&self, node: &str, attributes: Attributes) -> Result<(), OutputError> {
        let mut group = GroupBuilder::new().build(self.store.clone(), &format!("/{node}"))?;
        group.attributes_mut().extend(attributes);
        group.store_metadata()?;
        Ok(())
    }

    fn create_site(&self, site: &str, dem: &Dem) -> Result<(), OutputError> {
        let (height, width) = (dem.height as u64, dem.width as u64);
        self.create_coordinates(site, dem)?;
        let array = self.create_array(
            &format!("{site}/dem"),
            vec![height, width],
            vec![height, width],
            zarrs::array::data_type::float32(),
            FillValue::from(f32::NAN),
            4,
            &["y", "x"],
            store_schema::dem_attributes(dem),
        )?;
        array.store_chunk(&[0, 0], dem.data1d.as_slice())?;

        self.create_group(site, store_schema::site_attributes(dem))
    }

    fn create_scenario(
        &self,
        scenario: &str,
        dem: &Dem,
        release_area: &[f32],
    ) -> Result<(), OutputError> {
        let (height, width) = (dem.height as u64, dem.width as u64);
        self.create_coordinates(scenario, dem)?;

        let array = self.create_array(
            &format!("{scenario}/release_area"),
            vec![height, width],
            vec![height, width],
            zarrs::array::data_type::float32(),
            FillValue::from(0.0_f32),
            4,
            &["y", "x"],
            store_schema::release_area_attributes(dem),
        )?;
        array.store_chunk(&[0, 0], release_area)?;

        self.create_array(
            &format!("{scenario}/{PEAK_FLOW}"),
            vec![self.run_block, 2, height, width],
            vec![1, 2, height, width],
            zarrs::array::data_type::float16(),
            FillValue::from(f16::from_f32(0.0)),
            2,
            &["run", "field", "y", "x"],
            store_schema::peak_flow_attributes(dem),
        )?;

        self.create_array(
            &format!("{scenario}/{TRAJECTORY}"),
            vec![self.run_block, 3, track_width(0)],
            TRAJECTORY_CHUNK.to_vec(),
            zarrs::array::data_type::float32(),
            FillValue::from(f32::NAN),
            4,
            &["run", "quantity", "timestep"],
            store_schema::trajectory_attributes(),
        )?;

        self.create_array(
            &format!("{scenario}/{RUN_VALUES}"),
            vec![self.run_block, VALUE_BLOCK],
            RUN_VALUES_CHUNK.to_vec(),
            zarrs::array::data_type::float64(),
            FillValue::from(f64::NAN),
            8,
            &["run", "value"],
            store_schema::run_values_attributes(),
        )?;

        self.create_group(scenario, store_schema::scenario_attributes(0, &[], &[]))
    }

    /// Writes the outline of `scenario` unless it already has it. Its hash in
    /// the scenario attributes is committed after the array, like a run.
    fn store_outline(
        &self,
        scenario: &str,
        dem: &Dem,
        outline: Outline<'_>,
    ) -> Result<(), OutputError> {
        let mut group = Group::open(self.store.clone(), &format!("/{scenario}"))?;
        let hash = outline.hash();
        match group
            .attributes()
            .get("outline_hash")
            .and_then(Value::as_str)
        {
            Some(stored) if stored == hash => return Ok(()),
            Some(stored) => {
                return Err(OutputError::InvalidData(format!(
                    "Scenario '{scenario}' holds another outline (hash {stored}, got {hash})"
                )));
            }
            None => {}
        }
        let (height, width) = (dem.height as u64, dem.width as u64);
        let array = self.create_array(
            &format!("{scenario}/outline"),
            vec![height, width],
            vec![height, width],
            zarrs::array::data_type::uint8(),
            FillValue::from(0u8),
            1,
            &["y", "x"],
            store_schema::outline_attributes(dem, outline.source),
        )?;
        array.store_chunk(&[0, 0], outline.to_u8())?;

        group
            .attributes_mut()
            .insert("outline_hash".to_string(), json!(hash));
        self.commit_group(scenario, &group)
    }

    fn append_runs(
        &self,
        scenario: &str,
        dem: &Dem,
        runs: &[RunRecord],
    ) -> Result<u64, OutputError> {
        let (height, width) = (dem.height as u64, dem.width as u64);
        let count = runs.len() as u64;
        let mut group = Group::open(self.store.clone(), &format!("/{scenario}"))?;
        let first_run = group
            .attributes()
            .get("number_of_runs")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                OutputError::InvalidData(format!("Scenario '{scenario}' has no number_of_runs"))
            })?;
        let software_version = register(
            group.attributes_mut(),
            "software_versions",
            SOFTWARE_VERSION,
        )?;
        let mut labels = Labels::new(group.attributes_mut(), "run_labels")?;
        let rows: Vec<_> = runs
            .iter()
            .map(|run| run.columns(software_version, labels.index(&run.label)))
            .collect();
        labels.store(group.attributes_mut());

        let capacity = self.grow_runs(scenario, first_run + count - 1)?;
        debug_assert!(first_run + count <= capacity);

        let peak_flow = Array::open(self.store.clone(), &format!("/{scenario}/{PEAK_FLOW}"))?;
        let steps = runs.iter().map(RunRecord::steps).max().unwrap_or(0);
        let trajectory = self.grow_trajectory(scenario, steps)?;
        // The whole width is written, as an interrupted save may have left a
        // longer trajectory in this slot.
        let track_width = trajectory.shape()[2];
        // Every run has chunks of its own, so the runs are encoded and
        // written side by side.
        runs.par_iter()
            .enumerate()
            .try_for_each(|(index, run)| -> Result<(), OutputError> {
                let run_id = first_run + index as u64;
                let subset = ArraySubset::new_with_start_shape(
                    vec![run_id, 0, 0, 0],
                    vec![1, 2, height, width],
                )?;
                peak_flow.store_array_subset(&subset, run.peak_flow())?;
                let subset =
                    ArraySubset::new_with_start_shape(vec![run_id, 0, 0], vec![1, 3, track_width])?;
                trajectory.store_array_subset(&subset, run.trajectory(track_width as usize))?;
                Ok(())
            })?;

        self.store_run_values(scenario, first_run, &rows)?;

        group
            .attributes_mut()
            .insert("number_of_runs".to_string(), json!(first_run + count));
        self.commit_group(scenario, &group)?;
        Ok(first_run)
    }

    /// Writes the scalars of the runs as rows `first_run..` of `run_values`,
    /// one row per entry of `rows`. Columns the scenario has not seen yet
    /// (e.g. a setting added in a later version) are appended to its `values`
    /// attribute, so earlier runs read NaN for them.
    fn store_run_values(
        &self,
        scenario: &str,
        first_run: u64,
        rows: &[Vec<store_schema::RunColumn>],
    ) -> Result<(), OutputError> {
        let mut array = Array::open(self.store.clone(), &format!("/{scenario}/{RUN_VALUES}"))?;
        let mut descriptions = array
            .attributes()
            .get(RUN_VALUES_COLUMNS)
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| {
                OutputError::InvalidData(format!(
                    "{scenario}/{RUN_VALUES} has no '{RUN_VALUES_COLUMNS}' attribute"
                ))
            })?;
        let names: Vec<String> = descriptions
            .iter()
            .map(|entry| entry["name"].as_str().unwrap_or_default().to_string())
            .collect();

        let mut indices: std::collections::HashMap<String, usize> = names
            .into_iter()
            .enumerate()
            .map(|(index, name)| (name, index))
            .collect();
        let mut added = false;
        for column in rows.iter().flatten() {
            if !indices.contains_key(&column.name) {
                descriptions.push(column.description());
                indices.insert(column.name.clone(), descriptions.len() - 1);
                added = true;
            }
        }

        let mut shape = array.shape().to_vec();
        let needed = descriptions.len() as u64;
        if added {
            if needed > shape[1] {
                shape[1] = needed.div_ceil(VALUE_BLOCK) * VALUE_BLOCK;
                array.set_shape(shape.clone())?;
            }
            array
                .attributes_mut()
                .insert(RUN_VALUES_COLUMNS.to_string(), Value::Array(descriptions));
            array.store_metadata()?;
        }

        // Whole rows are written, as an interrupted save may have left
        // values in these slots.
        let row_width = shape[1] as usize;
        let mut values = vec![f64::NAN; rows.len() * row_width];
        for (row, columns) in values.chunks_exact_mut(row_width).zip(rows) {
            for column in columns {
                row[indices[&column.name]] = column.value.as_f64();
            }
        }
        let subset = ArraySubset::new_with_start_shape(
            vec![first_run, 0],
            vec![rows.len() as u64, shape[1]],
        )?;
        array.store_array_subset(&subset, &values)?;
        Ok(())
    }

    /// Makes room for `run_id` in every array along `run`, which all have to
    /// stay the same length, and returns the capacity.
    fn grow_runs(&self, scenario: &str, run_id: u64) -> Result<u64, OutputError> {
        const CAPACITY_REFERENCE: &str = PEAK_FLOW;
        let reference = Array::open(
            self.store.clone(),
            &format!("/{scenario}/{CAPACITY_REFERENCE}"),
        )?;
        let capacity = reference.shape()[0];
        if run_id < capacity {
            return Ok(capacity);
        }
        let capacity = (run_id / self.run_block + 1) * self.run_block;

        let mut names = Vec::new();
        for entry in fs::read_dir(self.node_path(scenario))? {
            let name = entry?.file_name().to_string_lossy().to_string();
            if self.node_exists(&format!("{scenario}/{name}")) {
                names.push(name);
            }
        }
        // The reference goes last, so an interrupted save grows them all again.
        names.sort_by_key(|name| name == CAPACITY_REFERENCE);

        for name in names {
            let mut array = Array::open(self.store.clone(), &format!("/{scenario}/{name}"))?;
            let along_run = array
                .dimension_names()
                .as_ref()
                .and_then(|names| names.first().cloned().flatten())
                .is_some_and(|dimension| dimension == "run");
            if along_run {
                let mut shape = array.shape().to_vec();
                shape[0] = capacity;
                array.set_shape(shape)?;
                array.store_metadata()?;
            }
        }
        Ok(capacity)
    }

    /// Opens the trajectory of `scenario`, widened first when a run of
    /// `steps` steps is longer than any run before it.
    fn grow_trajectory(
        &self,
        scenario: &str,
        steps: usize,
    ) -> Result<Array<BufferedStore>, OutputError> {
        let mut array = Array::open(self.store.clone(), &format!("/{scenario}/{TRAJECTORY}"))?;
        let mut shape = array.shape().to_vec();
        if (steps as u64) > shape[2] {
            shape[2] = track_width(steps);
            array.set_shape(shape)?;
            array.store_metadata()?;
        }
        Ok(array)
    }

    /// Replaces the metadata of `group` atomically; this is what commits a run.
    fn commit_group(&self, node: &str, group: &Group<BufferedStore>) -> Result<(), OutputError> {
        let target = self.node_path(node).join("zarr.json");
        let temporary = target.with_extension("json.tmp");
        fs::write(&temporary, serde_json::to_vec_pretty(group.metadata())?)?;
        fs::rename(&temporary, &target)?;
        Ok(())
    }
}

/// Errors unless the store at `path` has one of the `accepted` formats:
/// [`FORMAT_VERSION`] to write, [`store_schema::READABLE_FORMATS`] to read.
pub(crate) fn check_format<S: ReadableStorageTraits + 'static>(
    store: &Arc<S>,
    path: &Path,
    accepted: &[&str],
) -> Result<(), OutputError> {
    let root = Group::open(store.clone(), "/")?;
    let found = root
        .attributes()
        .get("avalanchers_format")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    if !accepted.contains(&found) {
        return Err(OutputError::Format {
            path: path.display().to_string(),
            found: found.to_string(),
            expected: accepted.join(" or "),
        });
    }
    Ok(())
}

/// Opens `path` (creating it) and locks it exclusively, waiting for other
/// holders; the lock is released when the returned file is dropped.
fn lock_file(path: &Path) -> Result<File, OutputError> {
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)?;
    file.lock()?;
    Ok(file)
}

/// Width of the `timestep` dimension for a trajectory of `steps` steps.
fn track_width(steps: usize) -> u64 {
    let chunk = TRAJECTORY_CHUNK[2];
    (steps as u64).div_ceil(chunk).max(1) * chunk
}

/// The list attribute `key` of strings, with an index to look values up
/// in, for registering the labels of many runs at once (see [`register`]).
struct Labels {
    key: &'static str,
    values: Vec<Value>,
    index: std::collections::HashMap<String, u32>,
}

impl Labels {
    fn new(attributes: &Attributes, key: &'static str) -> Result<Self, OutputError> {
        let values = match attributes.get(key) {
            None => Vec::new(),
            Some(Value::Array(values)) => values.clone(),
            Some(_) => return Err(OutputError::InvalidData(format!("{key} is no list"))),
        };
        let mut index = std::collections::HashMap::with_capacity(values.len());
        for (i, value) in values.iter().enumerate() {
            if let Some(value) = value.as_str() {
                // the first entry wins, as in register
                index.entry(value.to_string()).or_insert(i as u32);
            }
        }
        Ok(Self { key, values, index })
    }

    /// Index of `value`, appended if missing.
    fn index(&mut self, value: &str) -> u32 {
        if let Some(&index) = self.index.get(value) {
            return index;
        }
        let index = self.values.len() as u32;
        self.values.push(json!(value));
        self.index.insert(value.to_string(), index);
        index
    }

    /// Writes the list back to `attributes`.
    fn store(self, attributes: &mut Attributes) {
        attributes.insert(self.key.to_string(), Value::Array(self.values));
    }
}

/// Index of `value` in the list attribute `key`, appended if missing.
fn register(attributes: &mut Attributes, key: &str, value: &str) -> Result<u32, OutputError> {
    let values = attributes
        .entry(key)
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .ok_or_else(|| OutputError::InvalidData(format!("{key} is no list")))?;
    let index = values.iter().position(|v| v == value).unwrap_or_else(|| {
        values.push(json!(value));
        values.len() - 1
    });
    Ok(index as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store_schema::{GIT_COMMIT, GIT_DIRTY};
    use crate::zarr_writer::build_result_store;
    use compute_core::dem::Bounds;
    use compute_core::settings::SimSettings;
    use std::collections::BTreeMap;
    use std::path::Path;
    use tempfile::TempDir;

    const WIDTH: usize = 4;
    const HEIGHT: usize = 3;
    const CELLS: usize = WIDTH * HEIGHT;
    const SCENARIO: &str = "Chamonix/Valley_A";

    fn dem() -> Dem {
        let data1d: Vec<f32> = (0..CELLS).map(|i| 2000.0 + i as f32).collect();
        Dem {
            width: WIDTH,
            height: HEIGHT,
            bounds: Bounds {
                xmin: 500.0,
                xmax: 520.0,
                ymin: 900.0,
                ymax: 915.0,
            },
            minimum_elevation: Dem::calculate_minimum_elevation(&data1d),
            data1d,
            data: Vec::new(),
            x: Vec::new(),
            y: Vec::new(),
            cell_size: 5.0,
            map_factor: 1.0,
            source: "test_dem".to_string(),
            projection: "EPSG:2056".to_string(),
        }
    }

    fn run(value: f32, steps: usize) -> RunRecord {
        RunRecord {
            peak_flow_velocity: vec![value; CELLS],
            peak_flow_thickness: vec![value / 2.0; CELLS],
            center_of_mass_x: vec![value; steps],
            center_of_mass_y: vec![value + 1.0; steps],
            time: vec![0.5; steps],
            release_volume_m3: value * 10.0,
            travel_length_2d: value * 100.0,
            travel_length_3d: value * 125.0,
            travel_vertical_drop: value * 75.0,
            travel_angle: 30.0,
            final_timestep: steps as u32,
            simulated_time: 12.5,
            number_particles: 64,
            stop_flags: 1 << 31,
            created_at: 1_790_000_000.0,
            label: String::new(),
            settings: SimSettings {
                released_particles_per_cell: 4,
                friction_coefficient: value,
                ..SimSettings::default()
            },
        }
    }

    fn store(name: &str) -> (TempDir, PathBuf, Output) {
        let tmp_dir = TempDir::new().unwrap();
        let path = tmp_dir.path().join(name);
        let output = Output::new(path.to_str().unwrap()).unwrap();
        (tmp_dir, path, output)
    }

    fn add(output: &Output, run: &RunRecord) -> u64 {
        output
            .add_run("Chamonix", "Valley_A", &dem(), &[1.5; CELLS], None, run)
            .unwrap()
    }

    fn read<T: zarrs::array::FromArrayBytes>(output: &Output, node: &str) -> T {
        let array = Array::open(output.store.clone(), &format!("/{node}")).unwrap();
        let subset = ArraySubset::new_with_shape(array.shape().to_vec());
        array.retrieve_array_subset::<T>(&subset).unwrap()
    }

    fn number_of_runs(output: &Output) -> u64 {
        Group::open(output.store.clone(), &format!("/{SCENARIO}"))
            .unwrap()
            .attributes()["number_of_runs"]
            .as_u64()
            .unwrap()
    }

    /// Column `name` of `run_values`, one value per run slot.
    fn column(output: &Output, name: &str) -> Vec<f64> {
        let array =
            Array::open(output.store.clone(), &format!("/{SCENARIO}/{RUN_VALUES}")).unwrap();
        let index = array.attributes()[RUN_VALUES_COLUMNS]
            .as_array()
            .unwrap()
            .iter()
            .position(|entry| entry["name"] == name)
            .unwrap_or_else(|| panic!("no column {name}"));
        let [runs, width] = array.shape()[..] else {
            panic!("run_values is 2-D")
        };
        let values: Vec<f64> = read(output, &format!("{SCENARIO}/{RUN_VALUES}"));
        (0..runs as usize)
            .map(|run| values[run * width as usize + index])
            .collect()
    }

    /// Renames column `name` of `run_values`, as if a store written before it
    /// existed: the next run appends it as a new column.
    fn forget_column(output: &Output, name: &str) {
        let mut array =
            Array::open(output.store.clone(), &format!("/{SCENARIO}/{RUN_VALUES}")).unwrap();
        let mut columns = array.attributes()[RUN_VALUES_COLUMNS].clone();
        for entry in columns.as_array_mut().unwrap() {
            if entry["name"] == name {
                entry["name"] = json!(format!("{name}_old"));
            }
        }
        array
            .attributes_mut()
            .insert(RUN_VALUES_COLUMNS.to_string(), columns);
        array.store_metadata().unwrap();
    }

    fn shape(output: &Output, name: &str) -> Vec<u64> {
        Array::open(output.store.clone(), &format!("/{SCENARIO}/{name}"))
            .unwrap()
            .shape()
            .to_vec()
    }

    /// The trajectory of the scenario as `at(run_id, quantity, step)`.
    fn trajectory(output: &Output) -> impl Fn(usize, usize, usize) -> f32 {
        let values: Vec<f32> = read(output, &format!("{SCENARIO}/{TRAJECTORY}"));
        let width = shape(output, TRAJECTORY)[2] as usize;
        move |run_id, quantity, step| values[(run_id * 3 + quantity) * width + step]
    }

    #[test_log::test]
    fn test_new_store_records_the_format() {
        let (_tmp_dir, path, output) = store("format.zarr");
        let root = Group::open(output.store.clone(), "/").unwrap();
        assert_eq!(root.attributes()["avalanchers_format"], FORMAT_VERSION);
        assert_eq!(root.attributes()["Conventions"], "CF-1.8");
        assert_eq!(root.attributes()["avalanchers_git_commit"], GIT_COMMIT);
        assert_eq!(
            root.attributes()["avalanchers_software_version"],
            SOFTWARE_VERSION
        );
        assert!(SOFTWARE_VERSION.starts_with(&format!("{}+", env!("CARGO_PKG_VERSION"))));
        assert_eq!(SOFTWARE_VERSION.ends_with(".dirty"), GIT_DIRTY);

        // Reopening a store of this format works.
        Output::new(path.to_str().unwrap()).unwrap();
    }

    #[test_log::test]
    fn test_other_formats_are_rejected() {
        let (_tmp_dir, path, output) = store("old.zarr");
        let mut root = Group::open(output.store.clone(), "/").unwrap();
        root.attributes_mut()
            .insert("avalanchers_format".to_string(), json!("0.1.0"));
        root.store_metadata().unwrap();

        let result = Output::new(path.to_str().unwrap());
        assert!(matches!(result, Err(OutputError::Format { found, .. }) if found == "0.1.0"));

        // Stores of the previous format stay readable but take no new runs.
        root.attributes_mut()
            .insert("avalanchers_format".to_string(), json!("0.2.0"));
        root.store_metadata().unwrap();
        let result = Output::new(path.to_str().unwrap());
        assert!(matches!(result, Err(OutputError::Format { found, .. }) if found == "0.2.0"));
    }

    #[test_log::test]
    fn test_runs_are_stored_at_their_id() {
        let (_tmp_dir, path, output) = store("runs.zarr");
        assert_eq!(add(&output, &run(10.0, 5)), 0);
        assert_eq!(add(&output, &run(20.0, 5)), 1);

        assert_eq!(number_of_runs(&output), 2);
        assert!(path.join("Chamonix/dem/c.0.0").exists());
        assert!(path.join(SCENARIO).join("peak_flow/c.1.0.0.0").exists());

        // Run, then velocity and thickness of the run.
        let peak: Vec<f16> = read(&output, &format!("{SCENARIO}/{PEAK_FLOW}"));
        assert_eq!(peak[0].to_f32(), 10.0);
        assert_eq!(peak[CELLS].to_f32(), 5.0);
        assert_eq!(peak[2 * CELLS].to_f32(), 20.0);
        assert_eq!(peak[3 * CELLS].to_f32(), 10.0);

        let friction = column(&output, "friction_coefficient");
        assert_eq!(friction[..2], [10.0, 20.0]);
        assert!(friction[2].is_nan(), "unwritten runs are NaN, not 0");

        let particles = column(&output, "released_particles_per_cell");
        assert_eq!(particles[..2], [4.0, 4.0]);
        assert!(particles[2].is_nan(), "readers turn this into NO_DATA_U32");

        let volume = column(&output, "release_volume_m3");
        assert_eq!(volume[..2], [100.0, 200.0], "the volume belongs to the run");

        let horizontal = column(&output, "travel_length_2d");
        let length_3d = column(&output, "travel_length_3d");
        assert_eq!(horizontal[..2], [1000.0, 2000.0]);
        assert_eq!(length_3d[..2], [1250.0, 2500.0]);
        assert!(length_3d[2].is_nan(), "unwritten 3D lengths are NaN");
        let drop = column(&output, "travel_vertical_drop");
        assert_eq!(drop[..2], [750.0, 1500.0]);
        assert!(drop[2].is_nan());
    }

    #[test_log::test]
    fn test_run_values_describe_their_columns() {
        let (_tmp_dir, _path, output) = store("described.zarr");
        add(&output, &run(0.1, 5));

        let array =
            Array::open(output.store.clone(), &format!("/{SCENARIO}/{RUN_VALUES}")).unwrap();
        let columns = array.attributes()[RUN_VALUES_COLUMNS].as_array().unwrap();
        let entry = |name: &str| columns.iter().find(|e| e["name"] == name).unwrap();
        assert_eq!(entry("friction_coefficient")["data_type"], "float32");
        assert_eq!(entry("released_particles_per_cell")["data_type"], "uint32");
        assert_eq!(entry("created_at")["data_type"], "float64");
        assert_eq!(entry("drag_coefficient")["units"], "m/s2");
        assert!(entry("stop_flags")["flag_meanings"].is_string());
        assert!(columns.len() as u64 <= array.shape()[1]);

        // float32 values survive the float64 table exactly.
        assert_eq!(column(&output, "friction_coefficient")[0] as f32, 0.1_f32);
    }

    /// A saved run is a few dozen files, not two per value.
    #[test_log::test]
    fn test_a_saved_scenario_has_few_files() {
        let (_tmp_dir, path, output) = store("files.zarr");
        add_with_outline(&output, &OUTLINE, &run(1.0, 5)).unwrap();
        // x, y, spatial_ref, release_area, outline, peak_flow, trajectory,
        // run_values and the group itself; a directory per array and no more,
        // as every chunk is one file.
        assert_eq!(count(&path.join(SCENARIO)), (16, 8));
        // The root, and the site with its DEM and coordinates.
        assert_eq!(count(&path), (25, 14));

        // A second run adds a chunk of peak_flow and of trajectory.
        add_with_outline(&output, &OUTLINE, &run(2.0, 5)).unwrap();
        assert_eq!(count(&path.join(SCENARIO)), (18, 8));
    }

    #[test_log::test]
    fn test_run_labels_tell_runs_of_a_scenario_apart() {
        let (_tmp_dir, _path, output) = store("labels.zarr");
        let labeled = |value, label: &str| RunRecord {
            label: label.to_string(),
            ..run(value, 5)
        };
        add(&output, &labeled(10.0, "cma_best"));
        add(&output, &labeled(20.0, "predicted"));
        add(&output, &labeled(30.0, ""));
        add(&output, &labeled(40.0, "predicted"));

        let group = Group::open(output.store.clone(), &format!("/{SCENARIO}")).unwrap();
        assert_eq!(
            group.attributes()["run_labels"],
            json!(["cma_best", "predicted", ""])
        );
        let labels = column(&output, "run_label");
        assert_eq!(labels[..4], [0.0, 1.0, 2.0, 1.0]);
        assert!(labels[4].is_nan());
    }

    /// Row 0 of every grid is the south edge, so `y` has to ascend with the rows.
    #[test_log::test]
    fn test_coordinates_are_ascending_cell_centers() {
        let (_tmp_dir, _path, output) = store("coordinates.zarr");
        add(&output, &run(1.0, 1));

        for group in ["Chamonix", SCENARIO] {
            let x: Vec<f64> = read(&output, &format!("{group}/x"));
            let y: Vec<f64> = read(&output, &format!("{group}/y"));
            assert_eq!(x, [502.5, 507.5, 512.5, 517.5]);
            assert_eq!(y, [902.5, 907.5, 912.5]);
        }
        let stored: Vec<f32> = read(&output, "Chamonix/dem");
        assert_eq!(stored, dem().data1d);
    }

    #[test_log::test]
    fn test_runs_grow_every_array_past_the_capacity() {
        let (_tmp_dir, _path, mut output) = store("grow.zarr");
        output.run_block = 2;
        for id in 0..5 {
            assert_eq!(add(&output, &run(id as f32 + 1.0, 3)), id);
        }

        assert_eq!(shape(&output, PEAK_FLOW)[0], 6);
        assert_eq!(shape(&output, TRAJECTORY)[0], 6);
        assert_eq!(shape(&output, RUN_VALUES)[0], 6);
        assert_eq!(shape(&output, "x"), [WIDTH as u64], "x is not along run");

        let friction = column(&output, "friction_coefficient");
        assert_eq!(friction[..5], [1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test_log::test]
    fn test_longer_series_widen_the_scenario_without_truncation() {
        let (_tmp_dir, _path, output) = store("tracks.zarr");
        add(&output, &run(1.0, 300));
        let width = shape(&output, TRAJECTORY)[2];

        let steps = width as usize + 7;
        add(&output, &run(2.0, steps));
        assert!(shape(&output, TRAJECTORY)[2] >= steps as u64);

        let at = trajectory(&output);
        for (quantity, value) in [(0, 2.0), (1, 3.0), (2, 0.5)] {
            assert_eq!(at(1, quantity, steps - 1), value, "the last step is kept");
            assert!(at(1, quantity, steps).is_nan());
        }
        assert_eq!(
            (at(0, 0, 299), at(0, 1, 299), at(0, 2, 299)),
            (1.0, 2.0, 0.5)
        );
        assert!(at(0, 0, 300).is_nan() && at(0, 2, 300).is_nan());
    }

    #[test_log::test]
    fn test_travel_length_3d_added_to_existing_store() {
        let (_tmp_dir, _path, output) = store("new_3d_length.zarr");
        add(&output, &run(1.0, 3));
        forget_column(&output, "travel_length_3d");

        add(&output, &run(2.0, 3));
        let length_3d = column(&output, "travel_length_3d");
        assert!(length_3d[0].is_nan(), "older runs have no 3D length");
        assert_eq!(length_3d[1], 250.0);
        let horizontal = column(&output, "travel_length_2d");
        assert_eq!(horizontal[..2], [100.0, 200.0]);
    }

    #[test_log::test]
    fn test_settings_added_later_get_their_own_column() {
        let (_tmp_dir, _path, output) = store("new_setting.zarr");
        add(&output, &run(1.0, 3));
        forget_column(&output, "cfl");

        add(&output, &run(2.0, 3));
        let cfl = column(&output, "cfl");
        assert!(cfl[0].is_nan());
        assert_eq!(cfl[1] as f32, SimSettings::default().cfl);
    }

    #[test_log::test]
    fn test_run_values_widen_past_their_block() {
        let (_tmp_dir, _path, output) = store("wide.zarr");
        add(&output, &run(1.0, 3));
        let width = shape(&output, RUN_VALUES)[1];
        // Rename every column, so the next run appends all of them again.
        let names: Vec<String> = {
            let array =
                Array::open(output.store.clone(), &format!("/{SCENARIO}/{RUN_VALUES}")).unwrap();
            array.attributes()[RUN_VALUES_COLUMNS]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e["name"].as_str().unwrap().to_string())
                .collect()
        };
        for name in &names {
            forget_column(&output, name);
        }

        add(&output, &run(2.0, 3));
        let wider = shape(&output, RUN_VALUES)[1];
        assert!(wider >= 2 * names.len() as u64 && wider > width);
        assert_eq!(column(&output, "friction_coefficient")[1], 2.0);
        assert_eq!(column(&output, "friction_coefficient_old")[0], 1.0);
        assert!(column(&output, "friction_coefficient")[0].is_nan());
    }

    fn add_batch(output: &Output, runs: &[RunRecord]) -> Result<u64, OutputError> {
        output.add_runs("Chamonix", "Valley_A", &dem(), &[1.5; CELLS], None, runs)
    }

    /// The arrays of the scenario along `run`, as bits (NaN compares equal),
    /// and its labels and run count.
    fn scenario_contents(output: &Output) -> (Vec<u16>, Vec<u32>, Vec<u64>, Value, u64) {
        let peak: Vec<f16> = read(output, &format!("{SCENARIO}/{PEAK_FLOW}"));
        let trajectory: Vec<f32> = read(output, &format!("{SCENARIO}/{TRAJECTORY}"));
        let values: Vec<f64> = read(output, &format!("{SCENARIO}/{RUN_VALUES}"));
        let group = Group::open(output.store.clone(), &format!("/{SCENARIO}")).unwrap();
        (
            peak.iter().map(|v| v.to_bits()).collect(),
            trajectory.iter().map(|v| v.to_bits()).collect(),
            values.iter().map(|v| v.to_bits()).collect(),
            group.attributes()["run_labels"].clone(),
            number_of_runs(output),
        )
    }

    /// Runs saved as one batch get consecutive ids and store exactly what
    /// saving them one at a time stores, also when the batch grows the run
    /// capacity and the trajectory and repeats labels.
    #[test_log::test]
    fn test_a_batch_stores_what_single_saves_store() {
        let labeled = |value, steps, label: &str| RunRecord {
            label: label.to_string(),
            ..run(value, steps)
        };
        let first = labeled(1.0, 3, "first");
        let batch = vec![
            labeled(2.0, 5, "member"),
            labeled(3.0, 9, ""),
            labeled(4.0, 2, "member"),
            labeled(5.0, 4, "first"),
        ];

        let (_single_dir, _, mut single) = store("single.zarr");
        single.run_block = 2;
        add(&single, &first);
        for run in &batch {
            add(&single, run);
        }

        let (_batch_dir, _, mut batched) = store("batch.zarr");
        batched.run_block = 2;
        add(&batched, &first);
        assert_eq!(
            add_batch(&batched, &batch).unwrap(),
            1,
            "the first id of the batch"
        );
        assert_eq!(number_of_runs(&batched), 5);
        assert_eq!(shape(&batched, PEAK_FLOW)[0], 6, "grown past the capacity");

        assert_eq!(scenario_contents(&batched), scenario_contents(&single));
        assert_eq!(
            column(&batched, "friction_coefficient")[..5],
            [1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert_eq!(
            column(&batched, "run_label")[..5],
            [0.0, 1.0, 2.0, 1.0, 0.0]
        );
    }

    /// A batch is one save: with an invalid run none of them is stored, and
    /// an empty batch is refused.
    #[test_log::test]
    fn test_an_invalid_run_fails_the_whole_batch() {
        let (_tmp_dir, _path, output) = store("invalid_batch.zarr");
        add(&output, &run(1.0, 3));
        let mut bad = run(3.0, 3);
        bad.peak_flow_thickness.pop();

        let result = add_batch(&output, &[run(2.0, 3), bad]);
        assert!(matches!(result, Err(OutputError::InvalidData(_))));
        assert_eq!(number_of_runs(&output), 1);
        assert!(matches!(
            add_batch(&output, &[]),
            Err(OutputError::InvalidData(_))
        ));
        assert_eq!(add(&output, &run(4.0, 3)), 1);
    }

    #[test_log::test]
    fn test_invalid_runs_leave_the_store_untouched() {
        let (_tmp_dir, path, output) = store("invalid.zarr");
        let mut bad = run(1.0, 3);
        bad.peak_flow_velocity.pop();

        let result = output.add_run("Chamonix", "Valley_A", &dem(), &[1.5; CELLS], None, &bad);
        assert!(matches!(result, Err(OutputError::InvalidData(_))));
        assert!(!path.join("Chamonix").exists());
    }

    #[test_log::test]
    fn test_interrupted_saves_are_recovered() {
        let (_tmp_dir, path, output) = store("interrupted.zarr");

        // A scenario that never reached its group metadata does not exist.
        add(&output, &run(1.0, 3));
        fs::remove_file(path.join(SCENARIO).join("zarr.json")).unwrap();
        assert_eq!(add(&output, &run(2.0, 3)), 0);

        // Data of a run that was not committed is replaced by the next one.
        let group = Group::open(output.store.clone(), &format!("/{SCENARIO}")).unwrap();
        add(&output, &run(3.0, 9));
        output.commit_group(SCENARIO, &group).unwrap();
        assert_eq!(number_of_runs(&output), 1);

        assert_eq!(add(&output, &run(4.0, 3)), 1);
        let at = trajectory(&output);
        assert_eq!(at(1, 0, 2), 4.0);
        for quantity in 0..3 {
            assert!(
                at(1, quantity, 3).is_nan(),
                "the longer abandoned series is gone"
            );
        }
    }

    #[test_log::test]
    fn test_concurrent_writers_do_not_lose_runs() {
        if std::env::var("GITHUB_ACTIONS").is_ok() {
            println!("Skipping slow test on CI");
            return;
        }
        let (_tmp_dir, path, output) = store("concurrent.zarr");
        let path = path.to_str().unwrap().to_string();
        const WRITERS: usize = 4;
        const RUNS: usize = 10;

        std::thread::scope(|scope| {
            for writer in 0..WRITERS {
                let path = path.clone();
                scope.spawn(move || {
                    let output = Output::new(&path).unwrap();
                    for id in 0..RUNS {
                        add(&output, &run((writer * RUNS + id) as f32 + 1.0, 3));
                    }
                });
            }
        });

        assert_eq!(number_of_runs(&output), (WRITERS * RUNS) as u64);
        let friction = column(&output, "friction_coefficient");
        let mut values: Vec<f64> = friction[..WRITERS * RUNS].to_vec();
        values.sort_by(f64::total_cmp);
        let expected: Vec<f64> = (1..=WRITERS * RUNS).map(|v| v as f64).collect();
        assert_eq!(values, expected);
    }

    #[test_log::test]
    fn test_a_save_waits_only_for_its_own_site() {
        let (_tmp_dir, path, output) = store("sites.zarr");
        let held = output.lock_site("Chamonix").unwrap();

        // Another site goes ahead while Chamonix is locked.
        output
            .add_run(
                "Zermatt",
                "Valley_A",
                &dem(),
                &[1.5; CELLS],
                None,
                &run(1.0, 3),
            )
            .unwrap();

        let (done, finished) = std::sync::mpsc::channel();
        let path = path.to_str().unwrap().to_string();
        let writer = std::thread::spawn(move || {
            add(&Output::new(&path).unwrap(), &run(2.0, 3));
            done.send(()).unwrap();
        });
        let waited = finished.recv_timeout(std::time::Duration::from_millis(300));
        assert!(waited.is_err(), "the save to the locked site went ahead");
        drop(held);
        finished
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the save finishes once the lock is released");
        writer.join().unwrap();
        assert_eq!(number_of_runs(&output), 1);
    }

    #[test_log::test]
    fn test_unlocked_saves_ignore_the_site_lock() {
        let (_tmp_dir, path, output) = store("unlocked.zarr");
        let held = output.lock_site("Chamonix").unwrap();
        let unlocked = Output::new(path.to_str().unwrap())
            .unwrap()
            .without_site_locks();
        assert!(output.site_locks() && !unlocked.site_locks());
        assert_eq!(add(&unlocked, &run(1.0, 3)), 0, "did not wait for the lock");
        drop(held);
        assert_eq!(add(&unlocked, &run(2.0, 3)), 1);
        assert_eq!(number_of_runs(&output), 2);
    }

    #[test_log::test]
    fn test_writers_of_different_sites_keep_every_run() {
        let (_tmp_dir, path, _output) = store("many_sites.zarr");
        let path = path.to_str().unwrap().to_string();
        const SITES: usize = 4;
        const RUNS: usize = 3;
        std::thread::scope(|scope| {
            for site in 0..SITES {
                let path = path.clone();
                scope.spawn(move || {
                    let output = Output::new(&path).unwrap();
                    for id in 0..RUNS {
                        let run = run((site * RUNS + id) as f32 + 1.0, 3);
                        let site = format!("site-{site}");
                        output
                            .add_run(&site, "Valley_A", &dem(), &[1.5; CELLS], None, &run)
                            .unwrap();
                    }
                });
            }
        });
        let output = Output::new(&path).unwrap();
        for site in 0..SITES {
            let group = Group::open(output.store.clone(), &format!("/site-{site}/Valley_A"));
            assert_eq!(group.unwrap().attributes()["number_of_runs"], RUNS as u64);
        }
    }

    #[test_log::test]
    fn test_the_trajectory_of_a_run_is_one_chunk() {
        let (_tmp_dir, path, output) = store("one_chunk.zarr");
        add(&output, &run(1.0, 5000));
        add(&output, &run(2.0, 4000));
        let mut files: Vec<String> = fs::read_dir(path.join(SCENARIO).join(TRAJECTORY))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        files.sort();
        assert_eq!(files, ["c.0.0.0", "c.1.0.0", "zarr.json"]);

        let at = trajectory(&output);
        assert_eq!((at(0, 0, 4999), at(1, 0, 3999)), (1.0, 2.0));
        assert_eq!((at(0, 1, 4999), at(1, 2, 3999)), (2.0, 0.5));
        assert!(at(0, 0, 5000).is_nan() && at(1, 2, 4000).is_nan());
    }

    #[test_log::test]
    fn test_the_trajectory_describes_its_rows() {
        let (_tmp_dir, _path, output) = store("described_trajectory.zarr");
        add(&output, &run(1.0, 5));
        let array =
            Array::open(output.store.clone(), &format!("/{SCENARIO}/{TRAJECTORY}")).unwrap();
        let quantities = array.attributes()[store_schema::TRAJECTORY_QUANTITIES]
            .as_array()
            .unwrap();
        let rows: Vec<(&str, &str)> = quantities
            .iter()
            .map(|q| (q["name"].as_str().unwrap(), q["units"].as_str().unwrap()))
            .collect();
        assert_eq!(
            rows,
            [
                ("center_of_mass_x", "m"),
                ("center_of_mass_y", "m"),
                ("time", "s")
            ]
        );
        assert_eq!(
            array.dimension_names().clone().unwrap(),
            [
                Some("run".to_string()),
                Some("quantity".to_string()),
                Some("timestep".to_string())
            ]
        );
    }

    /// `(data_type, dimension_names)` of every array below `path`.
    fn schema(path: &Path) -> BTreeMap<String, (Value, Value)> {
        let mut nodes = BTreeMap::new();
        let mut pending = vec![path.to_path_buf()];
        while let Some(directory) = pending.pop() {
            let metadata = directory.join("zarr.json");
            if metadata.is_file() {
                let parsed: Value = serde_json::from_slice(&fs::read(metadata).unwrap()).unwrap();
                let name = directory.strip_prefix(path).unwrap().display().to_string();
                nodes.insert(
                    name.replace('\\', "/"),
                    (
                        parsed["data_type"].clone(),
                        parsed["dimension_names"].clone(),
                    ),
                );
            }
            for entry in fs::read_dir(&directory).unwrap() {
                let entry = entry.unwrap();
                if entry.path().is_dir() && entry.file_name() != "c" {
                    pending.push(entry.path());
                }
            }
        }
        nodes
    }

    /// Inside the outline: the first cell of the two upper rows.
    const OUTLINE: [bool; CELLS] = {
        let mut cells = [false; CELLS];
        cells[WIDTH] = true;
        cells[2 * WIDTH] = true;
        cells
    };

    /// (files, directories) below `dir`.
    fn count(dir: &Path) -> (usize, usize) {
        let (mut files, mut directories) = (0, 0);
        let mut pending = vec![dir.to_path_buf()];
        while let Some(directory) = pending.pop() {
            for entry in fs::read_dir(directory).unwrap() {
                let entry = entry.unwrap();
                if entry.path().is_dir() {
                    directories += 1;
                    pending.push(entry.path());
                } else {
                    files += 1;
                }
            }
        }
        (files, directories)
    }

    fn add_inputs(output: &Output, cells: &[bool]) -> Result<(), OutputError> {
        output.add_inputs(
            "Chamonix",
            "Valley_A",
            &dem(),
            &[1.5; CELLS],
            outline(cells),
        )
    }

    #[test_log::test]
    fn test_inputs_saved_ahead_leave_two_files_per_run() {
        let (_tmp_dir, path, output) = store("ahead.zarr");
        add_inputs(&output, &OUTLINE).unwrap();
        assert_eq!(number_of_runs(&output), 0);
        let inputs = count(&path);
        assert_eq!(inputs, (22, 14), "the store without the chunks of a run");
        add_inputs(&output, &OUTLINE).unwrap();
        assert_eq!(
            count(&path),
            inputs,
            "saving the inputs again writes nothing"
        );

        assert_eq!(
            add_with_outline(&output, &OUTLINE, &run(1.0, 9000)).unwrap(),
            0
        );
        let (files, directories) = count(&path);
        // The chunks of peak_flow, trajectory (two for 9000 steps) and
        // run_values; the widened trajectory metadata replaces the old one.
        assert_eq!((files - inputs.0, directories), (4, inputs.1));
        assert_eq!(trajectory(&output)(0, 0, 8999), 1.0);

        // A store holding the inputs of another outline takes no run for it.
        let mut other = OUTLINE;
        other[0] = !other[0];
        assert!(matches!(
            add_inputs(&output, &other),
            Err(OutputError::InvalidData(_))
        ));
    }

    fn outline(cells: &[bool]) -> Option<Outline<'_>> {
        Some(Outline {
            cells,
            source: "polygon_7",
        })
    }

    fn add_with_outline(
        output: &Output,
        cells: &[bool],
        run: &RunRecord,
    ) -> Result<u64, OutputError> {
        output.add_run(
            "Chamonix",
            "Valley_A",
            &dem(),
            &[1.5; CELLS],
            outline(cells),
            run,
        )
    }

    #[test_log::test]
    fn test_outline_is_stored_with_the_scenario() {
        let (_tmp_dir, _path, output) = store("outline.zarr");
        add_with_outline(&output, &OUTLINE, &run(1.0, 3)).unwrap();

        let stored: Vec<u8> = read(&output, &format!("{SCENARIO}/outline"));
        let expected: Vec<u8> = OUTLINE.iter().map(|&inside| inside as u8).collect();
        assert_eq!(stored, expected);

        let array = Array::open(output.store.clone(), &format!("/{SCENARIO}/outline")).unwrap();
        assert_eq!(array.attributes()["source"], "polygon_7");
        assert_eq!(array.attributes()["flag_meanings"], "outside inside");
        let group = Group::open(output.store.clone(), &format!("/{SCENARIO}")).unwrap();
        assert_eq!(
            group.attributes()["outline_hash"],
            json!(outline(&OUTLINE).unwrap().hash())
        );
    }

    #[test_log::test]
    fn test_runs_without_outline_store_none() {
        let (_tmp_dir, path, output) = store("no_outline.zarr");
        add(&output, &run(1.0, 3));
        assert!(!path.join(SCENARIO).join("outline").exists());
        let group = Group::open(output.store.clone(), &format!("/{SCENARIO}")).unwrap();
        assert!(group.attributes().get("outline_hash").is_none());
    }

    #[test_log::test]
    fn test_runs_with_the_same_outline_share_the_scenario() {
        let (_tmp_dir, _path, output) = store("same_outline.zarr");
        assert_eq!(
            add_with_outline(&output, &OUTLINE, &run(1.0, 3)).unwrap(),
            0
        );
        assert_eq!(
            add_with_outline(&output, &OUTLINE, &run(2.0, 3)).unwrap(),
            1
        );
        // A run without an outline keeps the stored one.
        assert_eq!(add(&output, &run(3.0, 3)), 2);
        assert_eq!(number_of_runs(&output), 3);
    }

    #[test_log::test]
    fn test_another_outline_is_rejected() {
        let (_tmp_dir, _path, output) = store("other_outline.zarr");
        add_with_outline(&output, &OUTLINE, &run(1.0, 3)).unwrap();

        let mut other = OUTLINE;
        other[0] = true;
        let error = add_with_outline(&output, &other, &run(2.0, 3)).unwrap_err();
        assert!(matches!(error, OutputError::InvalidData(_)), "{error}");
        assert_eq!(number_of_runs(&output), 1);
    }

    #[test_log::test]
    fn test_outline_of_the_wrong_size_is_rejected() {
        let (_tmp_dir, path, output) = store("short_outline.zarr");
        let error = add_with_outline(&output, &OUTLINE[1..], &run(1.0, 3)).unwrap_err();
        assert!(matches!(error, OutputError::InvalidData(_)), "{error}");
        assert!(!path.join("Chamonix").exists());
    }

    /// Writes the reader fixture of `python_module/tests/data`: two labeled runs
    /// with an outline, in the current format. Run with
    /// `AVALANCHERS_FIXTURE=<dir>/store_v<format>.zarr cargo test -p data_processor
    /// write_reader_fixture -- --ignored`; the Python tests compare the fixtures of
    /// all readable formats.
    #[test_log::test]
    #[ignore = "writes the reader fixture on request"]
    fn write_reader_fixture() {
        let path = std::env::var("AVALANCHERS_FIXTURE").expect("set AVALANCHERS_FIXTURE");
        assert!(!Path::new(&path).exists(), "{path} exists already");
        let output = Output::new(&path).unwrap();
        let labeled = |value, label: &str| RunRecord {
            label: label.to_string(),
            stop_flags: 1,
            ..run(value, 5)
        };
        add_with_outline(&output, &OUTLINE, &labeled(0.25, "cma_best")).unwrap();
        add_with_outline(&output, &OUTLINE, &labeled(0.5, "predicted")).unwrap();
    }

    fn write_browser_store(path: &Path) {
        write_browser_store_with(path, None);
    }

    fn write_browser_store_with(path: &Path, outline: Option<Outline<'_>>) {
        let entries = build_result_store(
            "Chamonix",
            "Valley_A",
            &dem(),
            &[1.5; CELLS],
            outline,
            &run(1.0, 5),
        );
        for entry in entries {
            let file = path.join(&entry.path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, entry.bytes).unwrap();
        }
    }

    #[test_log::test]
    fn test_browser_stores_have_the_native_layout() {
        let (tmp_dir, native_path, output) = store("native.zarr");
        add(&output, &run(1.0, 5));

        let browser_path = tmp_dir.path().join("browser.zarr");
        write_browser_store(&browser_path);

        assert_eq!(schema(&browser_path), schema(&native_path));
    }

    #[test_log::test]
    fn test_browser_stores_with_outline_have_the_native_layout() {
        let (tmp_dir, native_path, output) = store("native.zarr");
        add_with_outline(&output, &OUTLINE, &run(1.0, 5)).unwrap();

        let browser_path = tmp_dir.path().join("browser.zarr");
        write_browser_store_with(&browser_path, outline(&OUTLINE));

        assert_eq!(schema(&browser_path), schema(&native_path));
        // The native writer accepts the outline the browser wrote.
        let browser = Output::new(browser_path.to_str().unwrap()).unwrap();
        assert_eq!(
            add_with_outline(&browser, &OUTLINE, &run(2.0, 5)).unwrap(),
            1
        );
    }

    #[test_log::test]
    fn test_native_runs_append_to_browser_stores() {
        let tmp_dir = TempDir::new().unwrap();
        let path = tmp_dir.path().join("browser.zarr");
        write_browser_store(&path);

        let output = Output::new(path.to_str().unwrap()).unwrap();
        assert_eq!(add(&output, &run(2.0, 9)), 1);

        let friction = column(&output, "friction_coefficient");
        assert_eq!(friction[..2], [1.0, 2.0]);
        let peak: Vec<f16> = read(&output, &format!("{SCENARIO}/{PEAK_FLOW}"));
        assert_eq!(peak[2 * CELLS].to_f32(), 2.0);
    }
}
