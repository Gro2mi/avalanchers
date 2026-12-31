//! Python bindings for the avalanchers GPU avalanche simulation engine.
//!
//! The module (``avalanchers._avalanchers``) exposes the [`PySimulation`]
//! entry point, [`PySettings`] for configuration, and read-only result
//! objects ([`PyEvaluation`], [`PySimInfo`], [`PyTimestepData`],
//! [`PyChamferDistance`]) returned by the simulation.
//!
//! Distances are in world units (meters), velocities in m/s, and all grid
//! results are returned as ``(height, width)`` numpy arrays matching the
//! DEM shape.
//!
//! Log messages go to ``sys.stderr``, which notebooks show in the cell
//! output. Release builds report warnings and errors; [`set_log_level`] or
//! the ``AVALANCHERS_LOG`` environment variable (read at import) select
//! another level, see [`simulation::logging`].

use compute_core::{
    SimInfo, TimestepData,
    buffers::MemberParameters,
    evaluation::{ChamferDistance, MassMovementEvaluation},
    list_devices,
    settings::{Settings, SimModel},
};
use data_processor::{settings_from_json_file, settings_to_json_file};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2, ToPyArray};
use pollster::FutureExt;
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyIOError, PyKeyError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use pythonize::depythonize;
use simulation::{
    LogLevel, PendingInputs, PendingSave, RunSummary, SavedInputs, SavedRun, SavedRuns, Simulation,
    init_logging,
};

// A helper trait to make error conversion less verbose
trait IntoPyResult<T> {
    fn map_runtime_err(self) -> PyResult<T>;
}

impl<T, E: std::fmt::Display> IntoPyResult<T> for Result<T, E> {
    fn map_runtime_err(self) -> PyResult<T> {
        self.map_err(|e| PyErr::new::<PyRuntimeError, _>(e.to_string()))
    }
}

/// Return the names of the GPUs available to the simulation backend.
///
/// The names can be passed to :meth:`PySimulation.new` to pin a simulation
/// to a specific device.
///
/// Returns:
///     list[str]: Names of all adapters visible to wgpu.
#[pyfunction]
pub fn list_available_gpus() -> PyResult<Vec<String>> {
    let devices = pollster::block_on(list_devices()).map_runtime_err()?;
    Ok(devices)
}

/// Diagnostic state recorded after a simulation timestep.
///
/// Returned by :meth:`PySimulation.run_n_steps` after each call. Also
/// supports mapping access, e.g. ``info["timestep"]``.
#[pyclass]
pub struct PySimInfo {
    inner: SimInfo,
}

#[pymethods]
impl PySimInfo {
    /// Current timestep number (1-based).
    #[getter]
    fn timestep(&self) -> u32 {
        self.inner.timestep
    }

    /// Length of the next simulation step in seconds.
    #[getter]
    fn dt(&self) -> f32 {
        self.inner.dt
    }

    /// Simulated time in seconds since the simulation started.
    #[getter]
    fn elapsed_time(&self) -> f32 {
        self.inner.elapsed_time
    }

    /// Time of the deposited grid mass/momentum snapshot, before particle advection.
    #[getter]
    fn grid_elapsed_time(&self) -> f32 {
        self.inner.grid_elapsed_time
    }

    /// Number of particles currently alive in the simulation.
    #[getter]
    fn number_particles(&self) -> u32 {
        self.inner.number_particles
    }

    /// DEM elevation below which cells cannot be reached by the avalanche.
    #[getter]
    fn elevation_threshold(&self) -> f32 {
        self.inner.elevation_threshold
    }

    /// Maximum particle velocity of the last step in m/s.
    #[getter]
    fn max_velocity(&self) -> f32 {
        self.inner.max_velocity
    }

    /// Maximum flow thickness of the last step in meters.
    #[getter]
    fn max_flow_thickness(&self) -> f32 {
        self.inner.max_flow_thickness
    }

    /// Horizontal center-of-mass path length in metres.
    #[getter]
    fn travel_length_2d(&self) -> f32 {
        self.inner.travel_length_2d
    }

    /// Three-dimensional center-of-mass path length in metres.
    #[getter]
    fn travel_length_3d(&self) -> f32 {
        self.inner.travel_length_3d
    }

    /// First minus latest valid center-of-mass elevation in metres.
    #[getter]
    fn travel_vertical_drop(&self) -> f32 {
        self.inner.travel_vertical_drop
    }

    /// Center-of-mass travel angle in degrees, based on horizontal path length.
    #[getter]
    fn travel_angle(&self) -> f32 {
        self.inner.travel_angle
    }

    /// Bitmask of simulation status flags.
    #[getter]
    fn flags(&self) -> u32 {
        self.inner.flags
    }

    /// Mapping-style access, e.g. ``info["timestep"]``.
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match key {
            "timestep" => self.inner.timestep.into_py_any(py),
            "dt" => self.inner.dt.into_py_any(py),
            "elapsed_time" => self.inner.elapsed_time.into_py_any(py),
            "grid_elapsed_time" => self.inner.grid_elapsed_time.into_py_any(py),
            "number_particles" => self.inner.number_particles.into_py_any(py),
            "elevation_threshold" => self.inner.elevation_threshold.into_py_any(py),
            "max_velocity" => self.inner.max_velocity.into_py_any(py),
            "max_flow_thickness" => self.inner.max_flow_thickness.into_py_any(py),
            "travel_length_2d" => self.inner.travel_length_2d.into_py_any(py),
            "travel_length_3d" => self.inner.travel_length_3d.into_py_any(py),
            "travel_vertical_drop" => self.inner.travel_vertical_drop.into_py_any(py),
            "travel_angle" => self.inner.travel_angle.into_py_any(py),
            "flags" => self.inner.flags.into_py_any(py),
            other => Err(PyKeyError::new_err(format!(
                "Unknown sim info field: '{other}'"
            ))),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SimInfo(timestep={}, dt={:.4}, elapsed_time={:.3}, number_particles={}, \
             max_velocity={:.3}, max_flow_thickness={:.4}, flags={:#x})",
            self.inner.timestep,
            self.inner.dt,
            self.inner.elapsed_time,
            self.inner.number_particles,
            self.inner.max_velocity,
            self.inner.max_flow_thickness,
            self.inner.flags,
        )
    }
}

/// Chamfer distance between two cell sets.
///
/// All values are distances in world units (m). They are not normalized: the
/// grid size depends on the domain padding, so divide by a length of the
/// avalanche itself (e.g. ``beeline_3d_ref``) to compare avalanches. A value
/// of 0 means the two cell sets coincide.
#[pyclass]
pub struct PyChamferDistance {
    inner: ChamferDistance,
}

#[pymethods]
impl PyChamferDistance {
    /// Mean distance from every simulated cell to the nearest reference
    /// (region of interest) cell, in metres.
    ///
    /// Infinite if the simulation produced cells but the reference is empty.
    #[getter]
    fn sim_to_roi(&self) -> f64 {
        self.inner.sim_to_roi
    }

    /// Mean distance from every reference cell to the nearest simulated
    /// cell, in metres.
    ///
    /// Infinite if the reference has cells but the simulation is empty.
    #[getter]
    fn roi_to_sim(&self) -> f64 {
        self.inner.roi_to_sim
    }

    /// Symmetric chamfer distance, ``sim_to_roi + roi_to_sim``.
    ///
    /// 0.0 if both sets are empty, infinite if exactly one is empty.
    #[getter]
    fn chamfer(&self) -> f64 {
        self.inner.chamfer
    }

    fn __repr__(&self) -> String {
        format!(
            "ChamferDistance(sim_to_roi={:.6}, roi_to_sim={:.6}, chamfer={:.6})",
            self.inner.sim_to_roi, self.inner.roi_to_sim, self.inner.chamfer
        )
    }
}

/// Complete evaluation of a finished simulation.
///
/// Combines the GPU-computed metrics (overlap components, chamfer distance
/// and the beeline distance between the highest and lowest avalanche point)
/// with the reference-based runout and velocity diagnostics. All distances
/// are in meters. Also supports mapping access, e.g. ``result["iou"]``.
#[pyclass]
pub struct PyEvaluation {
    metrics: MassMovementEvaluation,
}

#[pymethods]
impl PyEvaluation {
    /// Overlap normalized component (intersection / union) in [0, 1].
    #[getter]
    fn intersection(&self) -> f64 {
        self.metrics.intersection
    }

    /// Underestimation normalized component: reference cells the simulation
    /// missed, normalized by the union.
    #[getter]
    fn undershoot(&self) -> f64 {
        self.metrics.undershoot
    }

    /// Overestimation normalized component: cells the simulation reached
    /// without a reference, normalized by the union.
    #[getter]
    fn overshoot(&self) -> f64 {
        self.metrics.overshoot
    }

    /// Intersection over Union (IoU), also known as Jaccard index, in [0, 1]. 1.0 is a perfect match.
    #[getter]
    fn iou(&self) -> f64 {
        self.metrics.iou
    }

    /// 3D beeline distance in meters between the highest and the lowest
    /// point of the simulated avalanche (extreme DEM elevations among the
    /// avalanche cells).
    #[getter]
    fn sim_to_roi(&self) -> f64 {
        self.metrics.sim_to_roi
    }

    /// Chamfer distance (m) between the simulated cells and
    /// the reference region of interest (see :class:`PyChamferDistance`).
    #[getter]
    fn roi_to_sim(&self) -> f64 {
        self.metrics.roi_to_sim
    }

    #[getter]
    fn chamfer(&self) -> f64 {
        self.metrics.chamfer
    }

    #[getter]
    fn chamfer_distance(&self) -> PyChamferDistance {
        PyChamferDistance {
            inner: ChamferDistance {
                sim_to_roi: self.metrics.sim_to_roi,
                roi_to_sim: self.metrics.roi_to_sim,
                chamfer: self.metrics.chamfer,
            },
        }
    }

    /// Horizontal (plan view) distance in meters between the highest and
    /// lowest point of the simulated avalanche mask.
    #[getter]
    fn horizontal_distance(&self) -> f32 {
        self.metrics.horizontal_distance as f32
    }

    /// Vertical drop in meters between the highest and lowest point of the
    /// simulated avalanche mask.
    #[getter]
    fn vertical_drop(&self) -> f32 {
        self.metrics.vertical_drop as f32
    }

    /// 3D beeline of the simulated mask,
    /// ``sqrt(horizontal_distance^2 + vertical_drop^2)``, in meters.
    #[getter]
    fn beeline_3d(&self) -> f32 {
        self.metrics.beeline_3d as f32
    }

    /// Horizontal distance in meters covered by the reference region of
    /// interest.
    #[getter]
    fn horizontal_distance_ref(&self) -> f32 {
        self.metrics.horizontal_distance_ref as f32
    }

    /// Vertical drop in meters of the reference region of interest.
    #[getter]
    fn vertical_drop_ref(&self) -> f32 {
        self.metrics.vertical_drop_ref as f32
    }

    /// 3D beeline of the reference region of interest, in meters.
    #[getter]
    fn beeline_3d_ref(&self) -> f32 {
        self.metrics.beeline_3d_ref as f32
    }

    /// Maximum peak flow velocity of the simulation in m/s.
    #[getter]
    fn peak_velocity(&self) -> f32 {
        self.metrics.peak_velocity as f32
    }

    /// Mapping-style access, e.g. ``result["iou"]``.
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match key {
            "intersection" => self.metrics.intersection.into_py_any(py),
            "undershoot" => self.metrics.undershoot.into_py_any(py),
            "overshoot" => self.metrics.overshoot.into_py_any(py),
            "iou" => self.metrics.iou.into_py_any(py),
            "horizontal_distance" => self.metrics.horizontal_distance.into_py_any(py),
            "vertical_drop" => self.metrics.vertical_drop.into_py_any(py),
            "horizontal_distance_ref" => self.metrics.horizontal_distance_ref.into_py_any(py),
            "vertical_drop_ref" => self.metrics.vertical_drop_ref.into_py_any(py),
            "beeline_3d" => self.metrics.beeline_3d.into_py_any(py),
            "beeline_3d_ref" => self.metrics.beeline_3d_ref.into_py_any(py),
            "peak_velocity" => self.metrics.peak_velocity.into_py_any(py),
            "sim_to_roi" => self.metrics.sim_to_roi.into_py_any(py),
            "roi_to_sim" => self.metrics.roi_to_sim.into_py_any(py),
            "chamfer" => self.metrics.chamfer.into_py_any(py),
            "chamfer_distance" => Ok(Py::new(
                py,
                PyChamferDistance {
                    inner: ChamferDistance {
                        sim_to_roi: self.metrics.sim_to_roi,
                        roi_to_sim: self.metrics.roi_to_sim,
                        chamfer: self.metrics.chamfer,
                    },
                },
            )?
            .into_any()),
            other => Err(PyKeyError::new_err(format!(
                "Unknown evaluation metric: '{other}'"
            ))),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Evaluation(intersection={:.4}, undershoot={:.4}, overshoot={:.4}, \
             iou={:.4}, beeline_3d={:.2}, beeline_3d_ref={:.2}, peak_velocity={:.2}, \
             chamfer={:.6})",
            self.metrics.intersection,
            self.metrics.undershoot,
            self.metrics.overshoot,
            self.metrics.iou,
            self.metrics.beeline_3d,
            self.metrics.beeline_3d_ref,
            self.metrics.peak_velocity,
            self.metrics.chamfer,
        )
    }
}

/// Snapshot of a single simulation timestep of one tracked particle.
///
/// Returned by the :attr:`PySimulation.timestep_data` property. All arrays
/// are per-timestep traces of the particle with index 0.
#[pyclass]
pub struct PyTimestepData {
    inner: TimestepData,
}

#[pymethods]
impl PyTimestepData {
    /// ``(timesteps, 3)`` float32 array of the particle x/y/z velocity.
    #[getter]
    fn velocity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        to_2d_numpy(py, &self.inner.velocity)
    }

    /// ``(timesteps, 3)`` float32 array of the particle x/y/z position.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        to_2d_numpy(py, &self.inner.position)
    }

    /// float32 array of the timestep lengths in seconds.
    #[getter]
    fn dt<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.dt.to_pyarray(py)
    }
}

pub fn to_2d_numpy<'py, const N: usize>(
    py: Python<'py>,
    data: &[[f32; N]],
) -> Bound<'py, PyArray2<f32>> {
    let flattened = data.as_flattened();
    let rows = data.len();

    flattened
        .to_pyarray(py)
        .reshape([rows, N])
        .map_err(|_| PyErr::new::<PyValueError, _>("Dimension mismatch during data conversion"))
        .expect("Failed to convert data to numpy array")
}

/// Simulation settings container used by the Python API.
///
/// Wraps the JSON settings schema. Create with default values, or load from
/// / save to JSON files. The full set of physical parameters is configured
/// through :meth:`PySimulation.create` with a dictionary.
#[pyclass]
pub struct PySettings {
    pub inner: Settings,
}

#[allow(clippy::new_without_default)]
#[pymethods]
impl PySettings {
    /// Create a new settings object with default values.
    #[new]
    pub fn new() -> Self {
        Self {
            inner: Settings::default(),
        }
    }

    /// Load settings from a JSON file.
    ///
    /// Args:
    ///     path: Path to a JSON settings file.
    #[staticmethod]
    pub fn from_json(path: String) -> PyResult<Self> {
        let settings = settings_from_json_file(&path)
            .map_err(|e| PyErr::new::<PyIOError, _>(e.to_string()))?;
        Ok(PySettings { inner: settings })
    }

    /// Write the current settings to a JSON file.
    ///
    /// Args:
    ///     path: Destination path for the JSON settings file.
    pub fn to_json(&self, path: String) -> PyResult<()> {
        settings_to_json_file(&self.inner, &path)
            .map_err(|e| PyErr::new::<PyIOError, _>(e.to_string()))
    }

    /// Path to the digital elevation model, or an empty string if unset.
    #[getter]
    pub fn get_dem_path(&self) -> String {
        self.inner.dem_path.clone().unwrap_or_else(|| "".into())
    }

    /// Set the path to the digital elevation model.
    #[setter]
    pub fn set_dem_path(&mut self, path: String) {
        self.inner.dem_path = Some(path);
    }
}

/// Peak velocity (m/s) at which the peak flow pressure `density * v^2`
/// reaches `min_peak_flow_pressure` (Pa): `rho v^2 >= p` is `v >= sqrt(p / rho)`
/// for the non-negative peak velocities, so the pressure threshold folds into
/// the velocity threshold of the evaluation shaders.
fn pressure_threshold_velocity(min_peak_flow_pressure: f32, density: f32) -> PyResult<f32> {
    if min_peak_flow_pressure.is_nan() || min_peak_flow_pressure < 0.0 {
        return Err(PyErr::new::<PyValueError, _>(
            "min_peak_flow_pressure must be a non-negative number",
        ));
    }
    if min_peak_flow_pressure == 0.0 {
        return Ok(0.0);
    }
    if density.is_nan() || density <= 0.0 {
        return Err(PyErr::new::<PyValueError, _>(
            "the density setting must be positive to threshold by peak flow pressure",
        ));
    }
    Ok((min_peak_flow_pressure / density).sqrt())
}

/// Main avalanche simulation object.
///
/// Lifecycle: create with :meth:`new`, configure with :meth:`create` (or one
/// of the ``set_*`` methods / :meth:`create_example`), then :meth:`prepare`,
/// :meth:`run` (or :meth:`run_n_steps`), and finally :meth:`evaluate` and
/// :meth:`save`.
#[pyclass]
pub struct PySimulation {
    inner: Simulation,
}

impl PySimulation {
    /// `labels`, or an empty label per ensemble member.
    fn ensemble_labels(&self, labels: Option<Vec<String>>) -> Vec<String> {
        labels.unwrap_or_else(|| vec![String::new(); self.inner.ensemble_size() as usize])
    }
}

/// The dict :meth:`PySimulation.save` returns.
fn saved_run_dict(py: Python<'_>, saved: SavedRun) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("store", saved.store)?;
    dict.set_item("site", saved.site)?;
    dict.set_item("scenario", saved.scenario)?;
    dict.set_item("run", saved.run_id)?;
    Ok(dict)
}

/// The dict :meth:`PySimulation.save_ensemble` returns.
fn saved_runs_dict(py: Python<'_>, saved: SavedRuns) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("store", saved.store)?;
    dict.set_item("site", saved.site)?;
    dict.set_item("scenario", saved.scenario)?;
    dict.set_item("runs", saved.run_ids.collect::<Vec<u64>>())?;
    Ok(dict)
}

fn saved_inputs_dict(py: Python<'_>, saved: SavedInputs) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("store", saved.store)?;
    dict.set_item("site", saved.site)?;
    dict.set_item("scenario", saved.scenario)?;
    Ok(dict)
}

/// A run, the members of an ensemble or the inputs of a simulation, queued
/// to be written.
enum Pending {
    Run(PendingSave),
    Ensemble(PendingSave),
    Inputs(PendingInputs),
}

impl Pending {
    fn names(&self) -> (&str, &str, &str) {
        match self {
            Pending::Run(p) | Pending::Ensemble(p) => (&p.store, &p.site, &p.scenario),
            Pending::Inputs(p) => (&p.store, &p.site, &p.scenario),
        }
    }

    fn is_done(&mut self) -> bool {
        match self {
            Pending::Run(p) | Pending::Ensemble(p) => p.is_done(),
            Pending::Inputs(p) => p.is_done(),
        }
    }
}

/// A run queued by :meth:`PySimulation.save_in_background`, the members of an
/// ensemble queued by :meth:`PySimulation.save_ensemble_in_background`, or
/// inputs queued by :meth:`PySimulation.save_inputs_in_background`.
#[pyclass]
pub struct PyPendingSave {
    inner: std::sync::Mutex<Pending>,
}

impl PyPendingSave {
    fn lock(&self) -> std::sync::MutexGuard<'_, Pending> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[pymethods]
impl PyPendingSave {
    /// Path of the Zarr store.
    #[getter]
    pub fn store(&self) -> String {
        self.lock().names().0.to_string()
    }

    /// Site the run is saved to.
    #[getter]
    pub fn site(&self) -> String {
        self.lock().names().1.to_string()
    }

    /// Scenario the run is saved to.
    #[getter]
    pub fn scenario(&self) -> String {
        self.lock().names().2.to_string()
    }

    /// Whether the run is written or its save failed, without waiting.
    pub fn done(&self) -> bool {
        self.lock().is_done()
    }

    /// Wait for the save.
    ///
    /// Returns:
    ///     dict: what :meth:`PySimulation.save` returns, for an ensemble what
    ///     :meth:`PySimulation.save_ensemble` returns, or for inputs what
    ///     :meth:`PySimulation.save_inputs` returns.
    ///
    /// Raises:
    ///     RuntimeError: if the save failed; its runs are then not in the
    ///     store.
    pub fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        enum Saved {
            Run(SavedRun),
            Ensemble(SavedRuns),
            Inputs(SavedInputs),
        }
        let saved = py
            .detach(|| match &mut *self.lock() {
                Pending::Run(p) => p.wait().map(Saved::Run),
                Pending::Ensemble(p) => p.wait_runs().map(Saved::Ensemble),
                Pending::Inputs(p) => p.wait().map(Saved::Inputs),
            })
            .map_runtime_err()?;
        match saved {
            Saved::Run(saved) => saved_run_dict(py, saved),
            Saved::Ensemble(saved) => saved_runs_dict(py, saved),
            Saved::Inputs(saved) => saved_inputs_dict(py, saved),
        }
    }

    pub fn __repr__(&self) -> String {
        let mut pending = self.lock();
        let state = if pending.is_done() { "done" } else { "pending" };
        let kind = match &*pending {
            Pending::Run(_) => "PendingSave",
            Pending::Ensemble(_) => "PendingEnsembleSave",
            Pending::Inputs(_) => "PendingInputs",
        };
        let (_, site, scenario) = pending.names();
        format!("{kind}({site}/{scenario}, {state})")
    }
}

/// One member of an ensemble run, see :meth:`PySimulation.set_ensemble`.
///
/// Returned by :meth:`PySimulation.member`; reads the member's results from
/// its simulation with the getters of a single run. A member ends as the
/// single run with its friction parameters would, so its results can be
/// analyzed, evaluated and saved like one.
#[pyclass]
pub struct PyEnsembleMember {
    sim: Py<PySimulation>,
    index: u32,
}

impl PyEnsembleMember {
    /// ``(height, width)`` array of a grid of this member.
    fn grid<'py>(&self, py: Python<'py>, data: Vec<f32>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let sim = self.sim.borrow(py);
        sim.get_layer_f32(py, data)
    }
}

#[pymethods]
impl PyEnsembleMember {
    /// Index of the member in its ensemble.
    #[getter]
    pub fn index(&self) -> u32 {
        self.index
    }

    /// Friction coefficient mu of the member (the setting where it has none).
    #[getter]
    pub fn friction_coefficient(&self, py: Python<'_>) -> PyResult<f32> {
        let sim = self.sim.borrow(py);
        let settings = sim.inner.member_settings(self.index).map_runtime_err()?;
        Ok(settings.friction_coefficient)
    }

    /// Drag coefficient xi of the member in m/s² (the setting where it has
    /// none).
    #[getter]
    pub fn drag_coefficient(&self, py: Python<'_>) -> PyResult<f32> {
        let sim = self.sim.borrow(py);
        let settings = sim.inner.member_settings(self.index).map_runtime_err()?;
        Ok(settings.drag_coefficient)
    }

    /// Diagnostic state of the member's run (timestep, simulated time, stop
    /// ``flags``, center-of-mass travel, ...).
    #[getter]
    pub fn sim_info(&self, py: Python<'_>) -> PyResult<PySimInfo> {
        let sim = self.sim.borrow(py);
        let inner = &sim.inner;
        let index = self.index;
        let sim_info = py
            .detach(|| inner.fetch_member_sim_info(index).block_on())
            .map_runtime_err()?;
        Ok(PySimInfo { inner: sim_info })
    }

    /// ``(height, width)`` float32 array of the member's peak flow thickness
    /// in m.
    #[getter]
    pub fn peak_flow_thickness<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let data = {
            let sim = self.sim.borrow(py);
            let inner = &sim.inner;
            let index = self.index;
            py.detach(|| inner.fetch_member_peak_flow_thickness(index).block_on())
                .map_runtime_err()?
        };
        self.grid(py, data)
    }

    /// ``(height, width)`` float32 array of the member's peak velocity in m/s.
    #[getter]
    pub fn peak_velocity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let data = {
            let sim = self.sim.borrow(py);
            let inner = &sim.inner;
            let index = self.index;
            py.detach(|| inner.fetch_member_peak_velocity(index).block_on())
                .map_runtime_err()?
        };
        self.grid(py, data)
    }

    /// ``(n, 2)`` float32 array of the member's particle x/y positions in m.
    #[getter]
    pub fn particles_position_xy<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let positions = {
            let sim = self.sim.borrow(py);
            let inner = &sim.inner;
            let index = self.index;
            py.detach(|| inner.fetch_member_particles_position(index).block_on())
                .map_runtime_err()?
        };
        let flat: Vec<f32> = positions.iter().flatten().copied().collect();
        flat.to_pyarray(py).reshape([positions.len(), 2])
    }

    /// float32 array of the member's particle masses in kg.
    #[getter]
    pub fn particles_mass<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let sim = self.sim.borrow(py);
        let inner = &sim.inner;
        let index = self.index;
        let mass = py
            .detach(|| inner.fetch_member_particles_mass(index).block_on())
            .map_runtime_err()?;
        Ok(mass.to_pyarray(py))
    }

    /// Evaluate the member like :meth:`PySimulation.evaluate` a single run.
    #[pyo3(signature = (
        min_peak_flow_thickness=None,
        min_peak_velocity=0.0,
        min_peak_flow_pressure=0.0,
    ))]
    pub fn evaluate(
        &self,
        py: Python<'_>,
        min_peak_flow_thickness: Option<f32>,
        min_peak_velocity: f32,
        min_peak_flow_pressure: f32,
    ) -> PyResult<PyEvaluation> {
        let mut sim = self.sim.borrow_mut(py);
        let inner = &mut sim.inner;
        let min_peak_flow_thickness =
            min_peak_flow_thickness.unwrap_or(inner.settings.peak_flow_thickness_threshold);
        let min_peak_velocity = min_peak_velocity.max(pressure_threshold_velocity(
            min_peak_flow_pressure,
            inner.settings.density,
        )?);
        let index = self.index;
        let metrics = py
            .detach(|| {
                inner
                    .evaluate_member(index, min_peak_flow_thickness, min_peak_velocity)
                    .block_on()
            })
            .map_runtime_err()?;
        Ok(PyEvaluation { metrics })
    }

    /// Release volume and center-of-mass travel of the member, as
    /// :meth:`PySimulation.run_summary` of a single run.
    pub fn run_summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let summary = {
            let sim = self.sim.borrow(py);
            let inner = &sim.inner;
            let index = self.index;
            py.detach(|| inner.member_run_summary(index).block_on())
                .map_runtime_err()?
        };
        run_summary_dict(py, summary)
    }

    /// Save the member's results as a run of its scenario, with its friction
    /// parameters in the run's settings; see :meth:`PySimulation.save`.
    #[pyo3(signature = (path=None, label=None))]
    pub fn save<'py>(
        &self,
        py: Python<'py>,
        path: Option<String>,
        label: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let label = label.unwrap_or_default();
        let saved = {
            let mut sim = self.sim.borrow_mut(py);
            let inner = &mut sim.inner;
            let index = self.index;
            py.detach(|| match path {
                Some(path) => inner
                    .save_member_with_path_labeled(index, &path, &label)
                    .block_on(),
                None => inner.save_member_labeled(index, &label).block_on(),
            })
            .map_runtime_err()?
        };
        saved_run_dict(py, saved)
    }

    /// Like :meth:`save`, but written on a background thread; see
    /// :meth:`PySimulation.save_in_background`.
    #[pyo3(signature = (path=None, label=None))]
    pub fn save_in_background(
        &self,
        py: Python<'_>,
        path: Option<String>,
        label: Option<String>,
    ) -> PyResult<PyPendingSave> {
        let label = label.unwrap_or_default();
        let mut sim = self.sim.borrow_mut(py);
        let inner = &mut sim.inner;
        let index = self.index;
        let pending = py
            .detach(|| match path {
                Some(path) => inner
                    .save_member_with_path_labeled_in_background(index, &path, &label)
                    .block_on(),
                None => inner
                    .save_member_labeled_in_background(index, &label)
                    .block_on(),
            })
            .map_runtime_err()?;
        Ok(PyPendingSave {
            inner: std::sync::Mutex::new(Pending::Run(pending)),
        })
    }

    pub fn __repr__(&self, py: Python<'_>) -> String {
        match (self.friction_coefficient(py), self.drag_coefficient(py)) {
            (Ok(mu), Ok(xi)) => format!(
                "EnsembleMember(index={}, friction_coefficient={mu}, drag_coefficient={xi})",
                self.index
            ),
            _ => format!("EnsembleMember(index={})", self.index),
        }
    }
}

/// The dict :meth:`PySimulation.run_summary` returns.
fn run_summary_dict(py: Python<'_>, summary: RunSummary) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("release_volume_m3", summary.release_volume_m3)?;
    dict.set_item("travel_length_2d", summary.travel_length_2d)?;
    dict.set_item("travel_length_3d", summary.travel_length_3d)?;
    dict.set_item("travel_vertical_drop", summary.travel_vertical_drop)?;
    dict.set_item("travel_angle", summary.travel_angle)?;
    Ok(dict)
}

#[pymethods]
impl PySimulation {
    /// Create a simulation instance, optionally pinned to a GPU.
    ///
    /// Args:
    ///     gpu: Name of the GPU to use (see :func:`list_available_gpus`).
    ///         Defaults to the primary adapter.
    #[staticmethod]
    #[pyo3(signature = (gpu=None))]
    pub fn new(py: Python<'_>, gpu: Option<String>) -> PyResult<Self> {
        let inner = py
            .detach(|| Simulation::new_with_gpu(gpu).block_on())
            .map_runtime_err()?;
        Ok(PySimulation { inner })
    }

    /// Configure the simulation from a settings dictionary.
    ///
    /// The dictionary follows the avalanchers JSON settings schema (the same
    /// keys as :class:`PySettings`, all optional).
    ///
    /// Args:
    ///     settings: Dictionary of settings, e.g.
    ///         ``{"peak_flow_thickness_threshold": 0.1}``.
    pub fn create(&mut self, py: Python<'_>, settings: &Bound<'_, PyAny>) -> PyResult<()> {
        let json_value: serde_json::Value =
            depythonize(settings).map_err(|e| PyErr::new::<PyTypeError, _>(e.to_string()))?;

        // 2. Turn that Value into a JSON String
        let json_str = serde_json::to_string(&json_value).map_runtime_err()?;
        let parsed = Settings::loads(&json_str).map_runtime_err()?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_runtime_err()?;
        let inner = &mut self.inner;
        py.detach(|| runtime.block_on(inner.create(parsed)))
            .map_runtime_err()?;
        Ok(())
    }

    /// Set the maximum number of timesteps the simulation may take.
    ///
    /// Args:
    ///     max_timesteps: Upper bound on simulation steps.
    pub fn set_max_timesteps(&mut self, max_timesteps: u32) -> PyResult<()> {
        self.inner.settings.max_steps = max_timesteps;
        Ok(())
    }

    /// Initialize the simulation from a DEM image bundled with the repository.
    ///
    /// Args:
    ///     dem_path: Path to the example DEM, relative to the repository root
    ///         (e.g. ``"data/avaframe/avaParabola.png"``).
    pub fn create_example(&mut self, py: Python<'_>, dem_path: String) -> PyResult<()> {
        let inner = &mut self.inner;
        py.detach(|| inner.create_example(&dem_path).block_on())
            .map_runtime_err()
    }

    /// Set the digital elevation model from a 2D float32 array.
    ///
    /// Args:
    ///     dem_data: ``(height, width)`` array of elevations in meters. Must
    ///         be C-contiguous (call ``.copy()`` on non-contiguous input).
    ///     cell_size: Cell edge length in meters.
    pub fn set_dem(&mut self, dem_data: PyReadonlyArray2<f32>, cell_size: f32) -> PyResult<()> {
        let view = dem_data.as_array();
        let height = view.shape()[0];
        let width = view.shape()[1];

        // Ensure the data is contiguous in memory so we can treat it as a slice
        let slice = dem_data.as_slice()?;

        self.inner
            .set_dem(slice, width, height, cell_size)
            .map_runtime_err()
    }

    /// Set the DEM together with its real-world geographic bounds.
    ///
    /// Args:
    ///     dem_data: ``(height, width)`` array of elevations in meters.
    ///     cell_size: Cell edge length in meters.
    ///     bounds_xmin: Smallest x coordinate of the DEM in meters.
    ///     bounds_xmax: Largest x coordinate of the DEM in meters.
    ///     bounds_ymin: Smallest y coordinate of the DEM in meters.
    ///     bounds_ymax: Largest y coordinate of the DEM in meters.
    ///     map_factor: Scale factor between map units and world units.
    #[allow(clippy::too_many_arguments)]
    pub fn set_dem_with_bounds(
        &mut self,
        dem_data: PyReadonlyArray2<f32>, // Accepts (height, width) array
        cell_size: f32,
        bounds_xmin: f32,
        bounds_xmax: f32,
        bounds_ymin: f32,
        bounds_ymax: f32,
        map_factor: f32,
    ) -> PyResult<()> {
        // NumPy shape is usually (height, width)
        let view = dem_data.as_array();
        let height = view.shape()[0];
        let width = view.shape()[1];

        // Ensure the data is contiguous in memory so we can treat it as a slice
        let slice = dem_data.as_slice()?;

        self.inner
            .set_dem_with_bounds(
                slice,
                width,
                height,
                cell_size,
                bounds_xmin,
                bounds_xmax,
                bounds_ymin,
                bounds_ymax,
                map_factor,
            )
            .map_runtime_err()
    }

    /// Set the DEM using defaults derived from the data itself.
    ///
    /// Args:
    ///     dem_data: ``(height, width)`` array of elevations in meters.
    ///     cell_size: Cell edge length in meters.
    pub fn set_dem_default(
        &mut self,
        dem_data: PyReadonlyArray2<f32>,
        cell_size: f32,
    ) -> PyResult<()> {
        let view = dem_data.as_array();
        let height = view.shape()[0];
        let width = view.shape()[1];

        let slice = dem_data.as_slice()?;

        self.inner
            .set_dem_default(slice, width, height, cell_size)
            .map_runtime_err()
    }

    /// Set the release areas from a 2D float32 array.
    ///
    /// Non-zero cells act as release zones for the avalanche.
    ///
    /// Args:
    ///     release_areas: ``(height, width)`` array matching the DEM shape.
    ///         Must be C-contiguous (call ``.copy()`` if needed).
    pub fn set_release_areas(&mut self, release_areas: PyReadonlyArray2<f32>) -> PyResult<()> {
        self.inner
            .set_release_areas(release_areas.as_array().as_slice().expect("Failed to convert release areas to slice. In case you manipulated the numpy array, try passing it with .copy() to ensure it's contiguous in memory."))
            .map_runtime_err()
    }

    /// Set the canopy cover of the forest model from a 2D float32 array.
    ///
    /// Cover as a fraction 0..1 (or percent if any value exceeds 1). Enables
    /// the forest drag and destruction of the ``dampm-global-cartesian``
    /// model and suppresses release where the cover exceeds
    /// ``forest_release_max_cover``. Takes effect with the next ``prepare``.
    ///
    /// Args:
    ///     forest_cover: ``(height, width)`` array matching the DEM shape.
    ///         Must be C-contiguous (call ``.copy()`` if needed).
    pub fn set_forest_cover(&mut self, forest_cover: PyReadonlyArray2<f32>) -> PyResult<()> {
        let array = forest_cover.as_array();
        let slice = array.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "The forest cover must be C-contiguous; pass it with .copy()",
            )
        })?;
        self.inner.set_forest_cover(slice).map_runtime_err()
    }

    /// Set the friction coefficient mu and the Voellmy drag coefficient xi
    /// per cell of the ``dampm-global-cartesian`` model.
    ///
    /// Where a map holds a value it replaces the ``friction_coefficient`` or
    /// ``drag_coefficient`` setting; NaN cells and a map that is not given
    /// keep the setting. Calling it without maps removes the friction map.
    /// Changing the values of a map keeps a stored initial state (see
    /// :meth:`store_initial_state`) and takes effect with the next run, so an
    /// ensemble can run several parameter sets side by side on one grid.
    /// Adding or removing a map prepares the simulation again.
    ///
    /// Args:
    ///     friction_coefficient: ``(height, width)`` float32 array of mu, or
    ///         ``None``.
    ///     drag_coefficient: ``(height, width)`` float32 array of xi in
    ///         m/s², or ``None``.
    #[pyo3(signature = (friction_coefficient=None, drag_coefficient=None))]
    pub fn set_friction_map(
        &mut self,
        friction_coefficient: Option<PyReadonlyArray2<f32>>,
        drag_coefficient: Option<PyReadonlyArray2<f32>>,
    ) -> PyResult<()> {
        fn contiguous<'a>(
            array: &'a Option<PyReadonlyArray2<'_, f32>>,
            name: &str,
        ) -> PyResult<Option<&'a [f32]>> {
            array
                .as_ref()
                .map(|a| {
                    a.as_slice().map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "The {name} map must be C-contiguous; pass it with .copy()"
                        ))
                    })
                })
                .transpose()
        }
        let mu = contiguous(&friction_coefficient, "friction coefficient")?;
        let xi = contiguous(&drag_coefficient, "drag coefficient")?;
        self.inner.set_friction_map(mu, xi).map_runtime_err()
    }

    /// Set the erodible snow depth of the entrainment model from a 2D
    /// float32 array.
    ///
    /// Bed-normal depth in m per cell; 0 is not erodible. Used by the
    /// ``dampm-global-cartesian`` model with ``enable_entrainment``; without
    /// it every cell holds ``entrainment_thickness``. Takes effect with the
    /// next run.
    ///
    /// Args:
    ///     depth: ``(height, width)`` array matching the DEM shape.
    ///         Must be C-contiguous (call ``.copy()`` if needed).
    pub fn set_entrainment_area(&mut self, depth: PyReadonlyArray2<f32>) -> PyResult<()> {
        let array = depth.as_array();
        let slice = array.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "The entrainment area must be C-contiguous; pass it with .copy()",
            )
        })?;
        self.inner.set_entrainment_area(slice).map_runtime_err()
    }

    /// Run the simulation to completion (up to ``max_timesteps``).
    pub fn run(&mut self, py: Python<'_>) -> PyResult<()> {
        let inner = &mut self.inner;
        py.detach(|| inner.run().block_on()).map_runtime_err()
    }

    /// Advance the simulation by a fixed number of steps.
    ///
    /// Args:
    ///     steps: Number of timesteps to simulate. ``0`` initializes and
    ///         returns the state after preparation.
    ///
    /// Returns:
    ///     PySimInfo: Diagnostic state after the executed steps.
    pub fn run_n_steps(&mut self, py: Python<'_>, steps: u32) -> PyResult<PySimInfo> {
        let inner = &mut self.inner;
        let sim_info = py
            .detach(|| inner.run_n_steps(steps).block_on())
            .map_runtime_err()?;
        Ok(PySimInfo { inner: sim_info })
    }

    /// Evaluate the finished simulation on the GPU.
    ///
    /// Computes the overlap components, the chamfer distance in metres
    /// against the region of interest and the 3D beeline distance between
    /// the highest and lowest avalanche point. A cell counts as simulated
    /// when its peak flow thickness is at least ``min_peak_flow_thickness``
    /// (m), its peak velocity at least ``min_peak_velocity`` (m/s) and its
    /// peak flow pressure ``density * peak_velocity**2`` at least
    /// ``min_peak_flow_pressure`` (Pa), with the ``density`` setting.
    /// ``min_peak_flow_thickness`` defaults to the
    /// ``peak_flow_thickness_threshold`` setting, the other two to 0.
    ///
    /// The thresholds are applied inside the evaluation shaders; the peak
    /// fields stay unchanged (and are saved unthresholded), so the same run
    /// can be evaluated repeatedly with different thresholds.
    ///
    /// Returns:
    ///     PyEvaluation: All evaluation metrics; also indexable by name,
    ///     e.g. ``result["iou"]``.
    #[pyo3(signature = (
        min_peak_flow_thickness=None,
        min_peak_velocity=0.0,
        min_peak_flow_pressure=0.0,
    ))]
    pub fn evaluate(
        &mut self,
        py: Python<'_>,
        min_peak_flow_thickness: Option<f32>,
        min_peak_velocity: f32,
        min_peak_flow_pressure: f32,
    ) -> PyResult<PyEvaluation> {
        let inner = &mut self.inner;
        let min_peak_flow_thickness =
            min_peak_flow_thickness.unwrap_or(inner.settings.peak_flow_thickness_threshold);
        let min_peak_velocity = min_peak_velocity.max(pressure_threshold_velocity(
            min_peak_flow_pressure,
            inner.settings.density,
        )?);
        let metrics = py
            .detach(|| {
                inner
                    .evaluate(min_peak_flow_thickness, min_peak_velocity)
                    .block_on()
            })
            .map_runtime_err()?;
        Ok(PyEvaluation { metrics })
    }

    /// Prepare the simulation resources before running it.
    ///
    /// Called automatically by :meth:`run`; only needed when stepping
    /// manually via :meth:`run_n_steps`.
    pub fn prepare(&mut self, py: Python<'_>) -> PyResult<()> {
        let inner = &mut self.inner;
        py.detach(|| inner.prepare().block_on()).map_runtime_err()
    }

    /// Prepare the simulation (if needed) and keep its initial particles.
    ///
    /// Terrain analysis, release areas (including crown line estimation)
    /// and particle seeding with relaxation then run only once; every
    /// :meth:`restore_initial_state` starts the next run from the same
    /// particles. Intended for back calibration::
    ///
    ///     sim.create(settings)
    ///     sim.store_initial_state()
    ///     for params in parameter_sets:
    ///         sim.update_settings(params)
    ///         sim.restore_initial_state()
    ///         sim.run()
    ///         result = sim.evaluate()
    ///
    /// Must be called before the simulation runs. A :meth:`prepare` that seeds
    /// particles again drops the kept state; store it again afterwards.
    pub fn store_initial_state(&mut self, py: Python<'_>) -> PyResult<()> {
        let inner = &mut self.inner;
        py.detach(|| inner.store_initial_state().block_on())
            .map_runtime_err()
    }

    /// Reset the simulation to the state kept by :meth:`store_initial_state`.
    ///
    /// Settings changed with :meth:`update_settings` take effect, and only
    /// the preparation stages they affect run again:
    ///
    /// - ``sim_model``, ``reference_surface_length`` or ``integer_atomics``:
    ///   full preparation,
    /// - release thresholds (slope, elevation, roughness),
    ///   ``released_particles_per_cell``, ``release_area_fraction``, the
    ///   crown line and release fill settings, ``particle_placement`` or
    ///   ``particle_seed``: release areas and particle seeding,
    /// - ``density`` or a changed ``release_thickness`` or ``release_swe``:
    ///   particle masses are rescaled; setting either on a release with its
    ///   own thickness or switching between them seeds the particles again,
    /// - anything else (friction, drag, cfl, max_steps, flags, ...): the
    ///   stored particles are restored as they are.
    pub fn restore_initial_state(&mut self, py: Python<'_>) -> PyResult<()> {
        let inner = &mut self.inner;
        py.detach(|| inner.restore_initial_state().block_on())
            .map_runtime_err()
    }

    /// Change settings without reloading the input data.
    ///
    /// Takes the same keys as :meth:`create`; keys that are not given keep
    /// their value. The change applies to the next
    /// :meth:`restore_initial_state` (or preparation). Input data keys
    /// (``dem_path``, ``release_areas_path``, ``outlines_path``,
    /// ``outlines_padding``, ``outlines_crop_height``, ``outlines_crop_angle``,
    /// ``outlines_crop_margin``, ``output_path``) raise
    /// an error; load new data
    /// with :meth:`create`.
    ///
    /// Args:
    ///     settings: Dictionary of settings, e.g.
    ///         ``{"friction_coefficient": 0.3, "drag_coefficient": 3000.0}``.
    pub fn update_settings(&mut self, py: Python<'_>, settings: &Bound<'_, PyAny>) -> PyResult<()> {
        let json_value: serde_json::Value =
            depythonize(settings).map_err(|e| PyErr::new::<PyTypeError, _>(e.to_string()))?;
        let json_str = serde_json::to_string(&json_value).map_runtime_err()?;
        let patch = Settings::loads(&json_str).map_runtime_err()?;
        // switching integer_atomics rebuilds the shaders on worker threads
        let inner = &mut self.inner;
        py.detach(|| inner.update_settings(&patch))
            .map_runtime_err()
    }

    /// Whether :meth:`store_initial_state` holds particles to restore.
    #[getter]
    pub fn has_initial_state(&self) -> bool {
        self.inner.has_initial_state()
    }

    /// Make the following runs an ensemble: one member per value, each a
    /// run of the ``dampm-global-cartesian`` model with its own friction
    /// coefficient mu and drag coefficient xi (m/s²).
    ///
    /// The members share the DEM, the terrain analysis and the seeded
    /// release, and run in the same GPU dispatches, each with its own grid,
    /// particles, time step and stop criteria: a member ends as a single run
    /// with its parameters would (bit for bit with ``integer_atomics``; on
    /// NVIDIA GPUs with Vulkan only in the first seconds of stepping of a
    /// process, see "Repeatability" in docs/model_conventions.md). Read the
    /// results per member with :meth:`member` or all at once with the
    /// ``ensemble_*`` properties; the single-run getters (``peak_*``,
    /// :meth:`evaluate`, :meth:`save`, ...) raise for an ensemble.
    ///
    /// Takes effect with the next run; keep a stored initial state and
    /// restore it between ensembles::
    ///
    ///     sim.store_initial_state()
    ///     sim.set_ensemble(friction_coefficient=mus, drag_coefficient=xis)
    ///     sim.restore_initial_state()
    ///     sim.run()
    ///     iou = [sim.member(k).evaluate()["iou"] for k in range(sim.ensemble_size)]
    ///
    /// Not available with entrainment, the forest model, the weak-form
    /// pressure, the biggest-blob center of mass or ``enable_timestep_data``.
    ///
    /// Args:
    ///     friction_coefficient: mu per member, or ``None`` to keep the
    ///         setting. NaN keeps the setting for that member.
    ///     drag_coefficient: xi per member, or ``None``. Given both, they
    ///         need the same length. Both ``None`` returns to single runs.
    #[pyo3(signature = (friction_coefficient=None, drag_coefficient=None))]
    pub fn set_ensemble(
        &mut self,
        friction_coefficient: Option<Vec<f32>>,
        drag_coefficient: Option<Vec<f32>>,
    ) -> PyResult<()> {
        let members = match (&friction_coefficient, &drag_coefficient) {
            (None, None) => Vec::new(),
            (mu, xi) => {
                if let (Some(mu), Some(xi)) = (mu, xi)
                    && mu.len() != xi.len()
                {
                    return Err(PyValueError::new_err(format!(
                        "friction_coefficient has {} members, drag_coefficient {}",
                        mu.len(),
                        xi.len()
                    )));
                }
                let len = mu.as_ref().or(xi.as_ref()).map_or(0, Vec::len);
                if len == 0 {
                    return Err(PyValueError::new_err(
                        "An ensemble needs at least one member; pass None to return to single runs",
                    ));
                }
                let value = |values: &Option<Vec<f32>>, i: usize| {
                    values.as_ref().map_or(f32::NAN, |values| values[i])
                };
                (0..len)
                    .map(|i| MemberParameters {
                        friction_coefficient: value(mu, i),
                        drag_coefficient: value(xi, i),
                    })
                    .collect()
            }
        };
        self.inner.set_ensemble(members).map_runtime_err()
    }

    /// Number of ensemble members of the runs, 1 for a single run.
    #[getter]
    pub fn ensemble_size(&self) -> u32 {
        self.inner.ensemble_size()
    }

    /// Member ``index`` of the ensemble run (``0`` is the single run).
    ///
    /// Returns:
    ///     PyEnsembleMember: getters for the member's results.
    pub fn member(slf: Bound<'_, Self>, index: u32) -> PyResult<PyEnsembleMember> {
        let members = slf.borrow().inner.ensemble_size();
        if index >= members {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
                "Ensemble member {index} does not exist; the ensemble has {members} members"
            )));
        }
        Ok(PyEnsembleMember {
            sim: slf.unbind(),
            index,
        })
    }

    /// Diagnostic state of every ensemble member, in member order.
    #[getter]
    pub fn ensemble_sim_info(&self, py: Python<'_>) -> PyResult<Vec<PySimInfo>> {
        let inner = &self.inner;
        let members = py
            .detach(|| inner.fetch_ensemble_sim_info().block_on())
            .map_runtime_err()?;
        Ok(members
            .into_iter()
            .map(|inner| PySimInfo { inner })
            .collect())
    }

    /// ``(members, height, width)`` float32 array of the peak flow thickness
    /// of every ensemble member in m.
    #[getter]
    pub fn ensemble_peak_flow_thickness<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let inner = &self.inner;
        let data = py
            .detach(|| inner.fetch_ensemble_peak_flow_thickness().block_on())
            .map_runtime_err()?;
        self.ensemble_grids(py, data)
    }

    /// ``(members, height, width)`` float32 array of the peak velocity of
    /// every ensemble member in m/s.
    #[getter]
    pub fn ensemble_peak_velocity<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let inner = &self.inner;
        let data = py
            .detach(|| inner.fetch_ensemble_peak_velocity().block_on())
            .map_runtime_err()?;
        self.ensemble_grids(py, data)
    }

    /// Save the current results to disk.
    ///
    /// The outline (region of interest) is stored with the scenario when the
    /// simulation was created from one.
    ///
    /// Args:
    ///     path: Output zarr path. Defaults to ``avalanchers.zarr``.
    ///     label: What the run is, e.g. ``"cma_best"`` or ``"predicted"``, to
    ///         tell it apart from the other runs of its scenario. Stored in the
    ///         scenario attribute ``run_labels``, which the ``run_label``
    ///         column indexes into. Defaults to ``""``.
    ///
    /// Returns:
    ///     dict: ``store``, ``site`` and ``scenario`` names and the ``run``
    ///     index the results were stored at.
    #[pyo3(signature = (path=None, label=None))]
    pub fn save<'py>(
        &mut self,
        py: Python<'py>,
        path: Option<String>,
        label: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let label = label.unwrap_or_default();
        let saved = match path {
            Some(path) => self.inner.save_with_path_labeled(&path, &label).block_on(),
            None => self.inner.save_labeled(&label).block_on(),
        }
        .map_runtime_err()?;
        saved_run_dict(py, saved)
    }

    /// Write the site and scenario that :meth:`save` would write to (DEM,
    /// release area and outline) without a run, unless the store has them
    /// already. The runs saved later only add their own chunks, so saving the
    /// inputs ahead, e.g. while a calibration searches the run to keep, takes
    /// most files off those saves. Needs the release areas, i.e. a call after
    /// :meth:`store_initial_state` or a run.
    ///
    /// Args:
    ///     path: Output zarr path, as for :meth:`save`.
    ///
    /// Returns:
    ///     dict: ``store``, ``site`` and ``scenario`` names.
    #[pyo3(signature = (path=None))]
    pub fn save_inputs<'py>(
        &mut self,
        py: Python<'py>,
        path: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &mut self.inner;
        let saved = py
            .detach(|| match path {
                Some(path) => inner.save_inputs_with_path(&path).block_on(),
                None => inner.save_inputs().block_on(),
            })
            .map_runtime_err()?;
        saved_inputs_dict(py, saved)
    }

    /// Like :meth:`save_inputs`, but the store is written on a background
    /// thread: the release area is read from the GPU before it returns, so the
    /// simulation can run at once. The inputs are written ahead of the runs
    /// of the site saved in the background after them.
    ///
    /// Args:
    ///     path: Output zarr path, as for :meth:`save`.
    ///
    /// Returns:
    ///     PyPendingSave: ``store``, ``site`` and ``scenario`` at once;
    ///     ``result()`` waits and returns what :meth:`save_inputs` returns.
    #[pyo3(signature = (path=None))]
    pub fn save_inputs_in_background(
        &mut self,
        py: Python<'_>,
        path: Option<String>,
    ) -> PyResult<PyPendingSave> {
        let inner = &mut self.inner;
        let pending = py
            .detach(|| match path {
                Some(path) => inner.save_inputs_with_path_in_background(&path).block_on(),
                None => inner.save_inputs_in_background().block_on(),
            })
            .map_runtime_err()?;
        Ok(PyPendingSave {
            inner: std::sync::Mutex::new(Pending::Inputs(pending)),
        })
    }

    /// Like :meth:`save`, but the store is written on a background thread.
    ///
    /// The results are copied on the GPU before it returns, so the simulation
    /// can be run again at once; the writer thread reads the copies. Runs of one site are written in the order
    /// they were queued, runs of other sites side by side on a few threads,
    /// which pays off on network filesystems. While several runs per thread
    /// wait to be written, the call waits too.
    ///
    /// :meth:`wait_for_saves` waits for every queued run; so does dropping
    /// the simulation. A run whose save failed is not in the store.
    ///
    /// Args:
    ///     path: Output zarr path, as for :meth:`save`.
    ///     label: Run label, as for :meth:`save`.
    ///
    /// Returns:
    ///     PyPendingSave: ``store``, ``site`` and ``scenario`` at once;
    ///     ``result()`` waits and returns what :meth:`save` returns.
    #[pyo3(signature = (path=None, label=None))]
    pub fn save_in_background(
        &mut self,
        py: Python<'_>,
        path: Option<String>,
        label: Option<String>,
    ) -> PyResult<PyPendingSave> {
        let label = label.unwrap_or_default();
        let inner = &mut self.inner;
        let pending = py
            .detach(|| match path {
                Some(path) => inner
                    .save_with_path_labeled_in_background(&path, &label)
                    .block_on(),
                None => inner.save_labeled_in_background(&label).block_on(),
            })
            .map_runtime_err()?;
        Ok(PyPendingSave {
            inner: std::sync::Mutex::new(Pending::Run(pending)),
        })
    }

    /// Save every member of the finished ensemble as a run of its scenario,
    /// with the member's friction parameters, as one save: the members get
    /// consecutive run ids in member order, and either all of them are
    /// stored or none. Much faster than ``member(k).save()`` per member: the
    /// results are read from the GPU at once, the scenario is updated once
    /// and the members' chunks are compressed side by side on all cores. A
    /// single run is an ensemble of one.
    ///
    /// Args:
    ///     path: Output zarr path, as for :meth:`save`.
    ///     labels: One run label per member, as for :meth:`save`; defaults
    ///         to ``""`` for every member.
    ///
    /// Returns:
    ///     dict: ``store``, ``site`` and ``scenario`` names and the ``runs``
    ///     indices the members were stored at, in member order.
    #[pyo3(signature = (path=None, labels=None))]
    pub fn save_ensemble<'py>(
        &mut self,
        py: Python<'py>,
        path: Option<String>,
        labels: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let labels = self.ensemble_labels(labels);
        let inner = &mut self.inner;
        let saved = py
            .detach(|| match path {
                Some(path) => inner
                    .save_ensemble_with_path_labeled(&path, &labels)
                    .block_on(),
                None => inner.save_ensemble_labeled(&labels).block_on(),
            })
            .map_runtime_err()?;
        saved_runs_dict(py, saved)
    }

    /// Like :meth:`save_ensemble`, but the store is written on a background
    /// thread, as :meth:`save_in_background`: the results of all members are
    /// copied on the GPU before it returns, so the next ensemble can run at
    /// once.
    ///
    /// Args:
    ///     path: Output zarr path, as for :meth:`save`.
    ///     labels: One run label per member, as for :meth:`save_ensemble`.
    ///
    /// Returns:
    ///     PyPendingSave: ``store``, ``site`` and ``scenario`` at once;
    ///     ``result()`` waits and returns what :meth:`save_ensemble` returns.
    #[pyo3(signature = (path=None, labels=None))]
    pub fn save_ensemble_in_background(
        &mut self,
        py: Python<'_>,
        path: Option<String>,
        labels: Option<Vec<String>>,
    ) -> PyResult<PyPendingSave> {
        let labels = self.ensemble_labels(labels);
        let inner = &mut self.inner;
        let pending = py
            .detach(|| match path {
                Some(path) => inner
                    .save_ensemble_with_path_labeled_in_background(&path, &labels)
                    .block_on(),
                None => inner
                    .save_ensemble_labeled_in_background(&labels)
                    .block_on(),
            })
            .map_runtime_err()?;
        Ok(PyPendingSave {
            inner: std::sync::Mutex::new(Pending::Ensemble(pending)),
        })
    }

    /// Wait until every run queued by :meth:`save_in_background` is written
    /// or its save failed.
    pub fn wait_for_saves(&self, py: Python<'_>) {
        let inner = &self.inner;
        py.detach(|| inner.wait_for_saves());
    }

    /// Whether saves lock their site (default ``True``). Set it to ``False``
    /// only when this process is the only one saving to its sites, e.g. a
    /// calibration shard that owns its avalanches: it saves opening and
    /// locking a file per save, which is slow on network filesystems.
    #[getter]
    pub fn site_locks(&self) -> bool {
        self.inner.site_locks()
    }

    #[setter]
    pub fn set_site_locks(&mut self, enabled: bool) {
        self.inner.set_site_locks(enabled);
    }

    /// Total particle mass (kg). Grows with entrainment.
    #[getter]
    pub fn total_mass(&mut self) -> PyResult<f32> {
        self.inner.get_total_mass().block_on().map_runtime_err()
    }

    /// Diagnostic state of the simulation, read from the GPU (timestep,
    /// simulated time, particle count, stop ``flags``, ...).
    #[getter]
    pub fn sim_info(&mut self) -> PyResult<PySimInfo> {
        let members = self.inner.ensemble_size();
        if members > 1 {
            return Err(PyErr::new::<PyRuntimeError, _>(format!(
                "The run is an ensemble of {members} members: read ensemble_sim_info or \
                 member(k).sim_info"
            )));
        }
        let sim_info = self.inner.fetch_sim_info().block_on().map_runtime_err()?;
        Ok(PySimInfo { inner: sim_info })
    }

    /// GPU time per pass of the simulation steps, measured with the
    /// ``profile_gpu_passes`` setting since it was enabled or
    /// :meth:`reset_gpu_pass_times`.
    ///
    /// Returns:
    ///     dict: pass name -> (total milliseconds, number of timed
    ///     dispatches), slowest first; empty without profiling.
    #[getter]
    pub fn gpu_pass_times<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (label, ms, count) in self.inner.pass_times() {
            dict.set_item(label, (ms, count))?;
        }
        Ok(dict)
    }

    /// Clear the per-pass GPU times of :attr:`gpu_pass_times`.
    pub fn reset_gpu_pass_times(&mut self) {
        self.inner.reset_pass_times();
    }

    /// Whether the prepared run of the ``dampm-global-cartesian`` model runs
    /// its grid passes only on the tiles that hold particles
    /// (``enable_active_tiles``).
    #[getter]
    pub fn active_tiles_enabled(&self) -> bool {
        self.inner.active_tiles_enabled()
    }

    /// Whether the grid accumulates with float atomics: the GPU has them and
    /// ``integer_atomics`` is off.
    #[getter]
    pub fn float_atomics_enabled(&self) -> bool {
        self.inner.orchestrator().has_float32_atomic()
    }

    /// Whether the run sorts its particles (known from its first step on) and sums their grid
    /// deposits in workgroup memory (``particle_sort_interval``).
    #[getter]
    pub fn particle_sort_enabled(&self) -> bool {
        self.inner.orchestrator().particle_sort_enabled()
    }

    /// The GPU adapter the simulation runs on.
    ///
    /// Returns:
    ///     dict: ``name``, ``device_type`` (e.g. ``"DiscreteGpu"``, ``"Cpu"``),
    ///     ``backend`` (e.g. ``"Vulkan"``), ``vendor`` and ``device`` (PCI
    ///     ids), ``driver`` and ``driver_info``.
    #[getter]
    pub fn adapter_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = self.inner.adapter_info();
        let dict = PyDict::new(py);
        dict.set_item("name", info.name)?;
        dict.set_item("device_type", format!("{:?}", info.device_type))?;
        dict.set_item("backend", format!("{:?}", info.backend))?;
        dict.set_item("vendor", info.vendor)?;
        dict.set_item("device", info.device)?;
        dict.set_item("driver", info.driver)?;
        dict.set_item("driver_info", info.driver_info)?;
        Ok(dict)
    }

    /// Release volume and center-of-mass trajectory of the finished run,
    /// without the grid readbacks of :meth:`save`.
    ///
    /// Returns:
    ///     dict: ``release_volume_m3``, horizontal ``travel_length_2d`` (m),
    ///     ``travel_length_3d`` (m), ``travel_vertical_drop`` (m) and ``travel_angle``
    ///     (degrees) of the center of mass, accumulated during the simulation.
    pub fn run_summary<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let summary = self.inner.run_summary().block_on().map_runtime_err()?;
        run_summary_dict(py, summary)
    }

    /// Write a grid to an ESRI ASCII file georeferenced by the DEM.
    ///
    /// Args:
    ///     layer: ``peak_velocity``, ``peak_flow_thickness``, ``release_areas``,
    ///         or with entrainment ``entrainment_depth`` (remaining) and
    ///         ``entrained_depth``.
    ///     path: Output file path.
    pub fn write_asc(&mut self, layer: &str, path: &str) -> PyResult<()> {
        self.inner
            .write_asc(layer, path)
            .block_on()
            .map_runtime_err()
    }

    /// Current lifecycle state of the simulation (read-only).
    #[getter]
    pub fn state(&self) -> String {
        format!("{:?}", self.inner.get_state())
    }

    /// Cell edge length of the DEM grid in meters.
    #[getter]
    pub fn cell_size(&self) -> f32 {
        self.inner.dem.cell_size
    }

    /// Number of particles released per active grid cell.
    #[getter]
    pub fn released_particles_per_cell(&self) -> u32 {
        self.inner.settings.released_particles_per_cell
    }

    /// ``(height, width)`` float32 array of the DEM elevations in meters.
    #[getter]
    pub fn dem<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let dims = [self.inner.dem.height, self.inner.dem.width];
        self.inner
            .dem
            .data1d
            .to_pyarray(py)
            .reshape(dims)
            .map_err(|_| {
                PyErr::new::<PyValueError, _>("Dimension mismatch during texture conversion")
            })
    }

    /// ``(height, width)`` bool array of the reference (mapped) region of
    /// interest.
    #[getter]
    pub fn roi<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let dims = [self.inner.dem.height, self.inner.dem.width];
        self.inner.roi.to_pyarray(py).reshape(dims).map_err(|_| {
            PyErr::new::<PyValueError, _>(format!(
                "Dimension mismatch during texture conversion. Expected: {}x{}, got: {}",
                dims[0],
                dims[1],
                self.inner.roi.len()
            ))
        })
    }

    /// ``(height, width)`` bool array marking the detected crown line cells of
    /// the outline. Only available after :meth:`prepare` when the settings
    /// contained ``release_area_fraction``; useful to visually verify the
    /// release area estimation.
    #[getter]
    pub fn crown_line<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        if self.inner.crown_line.is_empty() {
            return Err(PyErr::new::<PyValueError, _>(
                "crown line not available: set 'release_area_fraction' in the settings and call prepare()",
            ));
        }
        let dims = [self.inner.dem.height, self.inner.dem.width];
        self.inner
            .crown_line
            .to_pyarray(py)
            .reshape(dims)
            .map_err(|_| {
                PyErr::new::<PyValueError, _>(format!(
                    "Dimension mismatch during texture conversion. Expected: {}x{}, got: {}",
                    dims[0],
                    dims[1],
                    self.inner.crown_line.len()
                ))
            })
    }

    /// ``(height, width)`` bool array marking the crown candidates before the
    /// component filtering (minimum size and ``crown_elevation_band``). Cells
    /// set here but not in :attr:`crown_line` were removed by those filters.
    /// Only available after :meth:`prepare` when the settings contained
    /// ``release_area_fraction``.
    #[getter]
    pub fn crown_candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        if self.inner.crown_candidates.is_empty() {
            return Err(PyErr::new::<PyValueError, _>(
                "crown candidates not available: set 'release_area_fraction' in the settings and call prepare()",
            ));
        }
        let dims = [self.inner.dem.height, self.inner.dem.width];
        self.inner
            .crown_candidates
            .to_pyarray(py)
            .reshape(dims)
            .map_err(|_| {
                PyErr::new::<PyValueError, _>(format!(
                    "Dimension mismatch during texture conversion. Expected: {}x{}, got: {}",
                    dims[0],
                    dims[1],
                    self.inner.crown_candidates.len()
                ))
            })
    }

    /// ``(height, width)`` bool array of the potential release areas inside
    /// the outline (slope, elevation and roughness thresholds) from which the
    /// release areas were selected. Only available after :meth:`prepare` when
    /// the settings contained ``release_area_fraction``.
    #[getter]
    pub fn potential_release_areas<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<bool>>> {
        if self.inner.potential_release_areas.is_empty() {
            return Err(PyErr::new::<PyValueError, _>(
                "potential release areas not available: set 'release_area_fraction' in the settings and call prepare()",
            ));
        }
        let dims = [self.inner.dem.height, self.inner.dem.width];
        self.inner
            .potential_release_areas
            .to_pyarray(py)
            .reshape(dims)
            .map_err(|_| {
                PyErr::new::<PyValueError, _>(format!(
                    "Dimension mismatch during texture conversion. Expected: {}x{}, got: {}",
                    dims[0],
                    dims[1],
                    self.inner.potential_release_areas.len()
                ))
            })
    }

    /// ``[xmin, xmax, ymin, ymax]`` real-world bounds of the DEM in meters.
    #[getter]
    pub fn dem_bounds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let bounds = [
            self.inner.dem.bounds.xmin,
            self.inner.dem.bounds.xmax,
            self.inner.dem.bounds.ymin,
            self.inner.dem.bounds.ymax,
        ];
        Ok(bounds.to_pyarray(py))
    }
    /// ``(members, height, width)`` array of the grids of every member.
    fn ensemble_grids<'py>(
        &self,
        py: Python<'py>,
        data: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let h = self.inner.dem.height;
        let w = self.inner.dem.width;
        let members = self.inner.ensemble_size() as usize;
        data.to_pyarray(py).reshape([members, h, w]).map_err(|_| {
            PyErr::new::<PyValueError, _>(format!(
                "Data size {} does not match {members} members of {h}x{w} cells",
                data.len()
            ))
        })
    }

    /// Generic helper to get a 2D array from a GPU-backed buffer
    fn get_layer_u32<'py>(
        &self,
        py: Python<'py>,
        data: Vec<u32>,
    ) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let h = self.inner.dem.height;
        let w = self.inner.dem.width;

        data.to_pyarray(py).reshape([h, w]).map_err(|_| {
            PyErr::new::<PyValueError, _>(format!(
                "Data size {} does not match DEM dimensions {}x{}",
                data.len(),
                h,
                w
            ))
        })
    }
    fn get_layer_f32<'py>(
        &self,
        py: Python<'py>,
        data: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let h = self.inner.dem.height;
        let w = self.inner.dem.width;

        data.to_pyarray(py).reshape([h, w]).map_err(|_| {
            PyErr::new::<PyValueError, _>(format!(
                "Data size {} does not match DEM dimensions {}x{}",
                data.len(),
                h,
                w
            ))
        })
    }

    /// ``(height, width)`` float32 array of the peak velocities in m/s.
    #[getter]
    pub fn get_peak_velocity<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let data = self
            .inner
            .fetch_peak_velocity()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        self.get_layer_f32(py, data)
    }

    /// ``(height, width)`` float32 array of the x terrain components.
    #[getter]
    pub fn get_terrain_geometry_x<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let terrain = self
            .inner
            .get_terrain_geometry_x()
            .block_on()
            .map_runtime_err()?;
        self.get_layer_f32(py, terrain.to_vec())
    }

    /// ``(height, width)`` float32 array of the y terrain components.
    #[getter]
    pub fn get_terrain_geometry_y<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let terrain = self
            .inner
            .get_terrain_geometry_y()
            .block_on()
            .map_runtime_err()?;
        self.get_layer_f32(py, terrain.to_vec())
    }

    /// ``(height, width)`` float32 array of the z terrain components.
    #[getter]
    pub fn get_terrain_geometry_z<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let terrain = self
            .inner
            .get_terrain_geometry_z()
            .block_on()
            .map_runtime_err()?;
        self.get_layer_f32(py, terrain.to_vec())
    }

    /// ``(height, width)`` float32 array of the x slope gravity components.
    #[getter]
    pub fn get_gravity_x<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (gravity_x, _) = self
            .inner
            .get_slope_gravity()
            .block_on()
            .map_runtime_err()?;
        self.get_layer_f32(py, gravity_x.to_vec())
    }

    /// ``(height, width)`` float32 array of the y slope gravity components.
    #[getter]
    pub fn get_gravity_y<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (_, gravity_y) = self
            .inner
            .get_slope_gravity()
            .block_on()
            .map_runtime_err()?;
        self.get_layer_f32(py, gravity_y.to_vec())
    }

    /// ``(height, width)`` float32 array of the slope angle in degrees.
    #[getter]
    pub fn slope_angle<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let data = self
            .inner
            .fetch_slope_angle()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        self.get_layer_f32(py, data)
    }

    /// ``(height, width)`` float32 array of the slope aspect: the direction
    /// the slope faces (downhill) in degrees clockwise from north, -1 on flat
    /// cells.
    #[getter]
    pub fn slope_aspect<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let data = self
            .inner
            .fetch_slope_aspect()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        self.get_layer_f32(py, data)
    }

    /// ``(height, width)`` float32 array of the terrain roughness.
    #[getter]
    pub fn roughness<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let data = self
            .inner
            .fetch_roughness()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        self.get_layer_f32(py, data)
    }

    /// ``(height, width)`` float32 array of the canopy cover fraction of
    /// the forest model, ``None`` without a forest cover.
    #[getter]
    pub fn forest_cover<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        match self.inner.forest_cover() {
            Some(cover) => {
                let data = cover.to_vec();
                Ok(Some(self.get_layer_f32(py, data)?))
            }
            None => Ok(None),
        }
    }

    /// ``(height, width)`` float32 array of the standing canopy cover: the
    /// forest cover lowered by the forest destruction of the current run.
    /// ``None`` without a forest.
    #[getter]
    pub fn forest_standing<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let data = self
            .inner
            .fetch_forest_standing()
            .block_on()
            .map_runtime_err()?;
        if data.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.get_layer_f32(py, data)?))
    }

    /// ``(height, width)`` float32 array of the remaining erodible snow depth
    /// (m) of the entrainment model in the current run. ``None`` without
    /// entrainment.
    #[getter]
    pub fn entrainment_depth<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let data = self
            .inner
            .fetch_entrainment_depth()
            .block_on()
            .map_runtime_err()?;
        if data.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.get_layer_f32(py, data)?))
    }

    /// ``(height, width)`` float32 array of the snow depth (m) entrained in
    /// the current run (initial minus remaining erodible depth). ``None``
    /// without entrainment.
    #[getter]
    pub fn entrained_depth<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let data = self
            .inner
            .fetch_entrained_depth()
            .block_on()
            .map_runtime_err()?;
        if data.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.get_layer_f32(py, data)?))
    }

    /// ``(height, width)`` float32 array of the configured release areas.
    #[getter]
    pub fn get_release_areas<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let data = self
            .inner
            .fetch_release_areas()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        self.get_layer_f32(py, data)
    }

    /// ``(height, width)`` float32 array of the peak flow thickness in meters.
    #[getter]
    pub fn get_peak_flow_thickness<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let data = self
            .inner
            .fetch_peak_flow_thickness()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        self.get_layer_f32(py, data)
    }

    /// :class:`PyTimestepData` trace of the first particle.
    ///
    /// Recorded only with the ``enable_timestep_data`` setting (default
    /// ``False``, a development aid); raises otherwise.
    #[getter]
    pub fn get_timestep_data(&mut self) -> PyResult<PyTimestepData> {
        let data = self
            .inner
            .fetch_timestep_data()
            .block_on()
            .map_runtime_err()?;
        Ok(PyTimestepData {
            inner: data.clone(),
        })
    }

    /// Mean slope angle of the release cells in degrees, NaN if there are none.
    #[getter]
    pub fn get_release_mean_slope_angle(&mut self) -> PyResult<f32> {
        Ok(self
            .inner
            .release_area_terrain()
            .block_on()
            .map_runtime_err()?
            .slope_angle)
    }

    /// Largest slope angle of a release cell in degrees, NaN if there are none.
    #[getter]
    pub fn get_release_max_slope_angle(&mut self) -> PyResult<f32> {
        Ok(self
            .inner
            .release_area_terrain()
            .block_on()
            .map_runtime_err()?
            .max_slope_angle)
    }

    /// Circular mean of the release cells' slope aspect: the direction they
    /// face (downhill) in degrees clockwise from north. NaN if there are no
    /// release cells with an aspect or their aspects cancel out.
    #[getter]
    pub fn get_release_mean_aspect(&mut self) -> PyResult<f32> {
        Ok(self
            .inner
            .release_area_terrain()
            .block_on()
            .map_runtime_err()?
            .slope_aspect)
    }

    /// Mean DEM elevation of the release cells in metres, NaN if there are none.
    #[getter]
    pub fn get_release_mean_elevation(&mut self) -> PyResult<f32> {
        Ok(self
            .inner
            .release_area_terrain()
            .block_on()
            .map_runtime_err()?
            .elevation)
    }

    /// DEM elevation threshold below which no avalanche is simulated.
    #[getter]
    pub fn get_elevation_threshold(&mut self) -> PyResult<f32> {
        Ok(self
            .inner
            .fetch_sim_info()
            .block_on()
            .map_runtime_err()?
            .elevation_threshold)
    }

    /// ``(n, 3)`` float32 array of the particle x/y/z positions (z is the
    /// elevation above the DEM).
    #[getter]
    fn get_particles_position<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let positions = self
            .inner
            .fetch_particles_position()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        let elevation = self
            .inner
            .fetch_particles_elevation()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        let mut flat_positions: Vec<f32> = Vec::with_capacity(positions.len() * 3);
        for ([x, y], z) in positions.iter().zip(elevation.iter()) {
            flat_positions.push(*x);
            flat_positions.push(*y);
            flat_positions.push(*z);
        }

        // Convert the flat Vec into an Nx3 NumPy Array
        flat_positions.to_pyarray(py).reshape([positions.len(), 3])
    }

    /// ``(n, 2)`` float32 array of the particle x/y positions.
    #[getter]
    fn get_particles_position_xy<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let positions = self
            .inner
            .fetch_particles_position()
            .block_on()
            .map_runtime_err()?;
        let mut flat_positions: Vec<f32> = Vec::with_capacity(positions.len() * 2);
        for [x, y] in positions {
            flat_positions.push(*x);
            flat_positions.push(*y);
        }

        // Convert the flat Vec into an Nx3 NumPy Array
        flat_positions.to_pyarray(py).reshape([positions.len(), 2])
    }

    /// ``(n, 3)`` float32 array of the particle x/y/z velocities. The
    /// terrain-following model has no z component: there it is ``(n, 2)``, with
    /// the velocity in the surface plane and the true speed as its norm.
    #[getter]
    fn get_particles_velocity<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if self.inner.settings.sim_model == SimModel::TerrainFollowing.as_int() {
            return self.get_particles_velocity_xy(py);
        }
        let velocities = self
            .inner
            .fetch_particles_velocity()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        let vel_z = self
            .inner
            .fetch_particles_velocity_z()
            .block_on()
            .map_runtime_err()?
            .to_vec();
        let mut flat_velocities: Vec<f32> = Vec::with_capacity(velocities.len() * 3);
        for ([x, y], z) in velocities.iter().zip(vel_z.iter()) {
            flat_velocities.push(*x);
            flat_velocities.push(*y);
            flat_velocities.push(*z);
        }

        // Convert the flat Vec into an Nx2 NumPy Array
        flat_velocities
            .to_pyarray(py)
            .reshape([velocities.len(), 3])
    }

    /// ``(n, 2)`` float32 array of the particle x/y velocities.
    #[getter]
    fn get_particles_velocity_xy<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let velocities = self
            .inner
            .fetch_particles_velocity()
            .block_on()
            .map_runtime_err()?;
        let mut flat_velocities: Vec<f32> = Vec::with_capacity(velocities.len() * 2);
        for [x, y] in velocities {
            flat_velocities.push(*x);
            flat_velocities.push(*y);
        }

        // Convert the flat Vec into an Nx2 NumPy Array
        flat_velocities
            .to_pyarray(py)
            .reshape([velocities.len(), 2])
    }

    /// float32 array of the particle elevations above the DEM.
    #[getter]
    fn get_particles_elevation<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let elevation = self
            .inner
            .fetch_particles_elevation()
            .block_on()
            .map_runtime_err()?;
        Ok(elevation.to_pyarray(py))
    }

    /// float32 array of the particle masses in kg.
    #[getter]
    fn get_particles_mass<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let mass = self
            .inner
            .fetch_particles_mass()
            .block_on()
            .map_runtime_err()?;
        Ok(mass.to_pyarray(py))
    }

    /// f32 array of the per-cell deposited mass in kg, ``height * width``.
    #[getter]
    fn get_grid_mass<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let data = self.inner.fetch_grid_mass().block_on().map_runtime_err()?;
        Ok(data.to_pyarray(py))
    }

    /// f32 array of the per-cell deposited momentum in kg m/s (``u, v``
    /// interleaved), ``height * width * 2``.
    #[getter]
    fn get_grid_momentum<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let data = self
            .inner
            .fetch_grid_momentum()
            .block_on()
            .map_runtime_err()?;
        Ok(data.to_pyarray(py))
    }

    /// f32 array of the per-cell deposited vertical momentum in kg m/s,
    /// ``height * width``. Only the DAMPM global model carries it; it is
    /// zero for the other models.
    #[getter]
    fn get_grid_momentum_z<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let data = self
            .inner
            .fetch_grid_momentum_z()
            .block_on()
            .map_runtime_err()?;
        Ok(data.to_pyarray(py))
    }

    /// bool array: whether each particle is detached from the bed and flying
    /// ballistically (DAMPM global model with curvature; always false
    /// for the other models).
    #[getter]
    fn get_particles_flying<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let states = self
            .inner
            .fetch_particles_state()
            .block_on()
            .map_runtime_err()?;
        let flying: Vec<bool> = states.iter().map(|state| state.flying).collect();
        Ok(flying.to_pyarray(py))
    }

    /// u32 array of the particle stop timesteps (0 = still moving).
    #[getter]
    fn get_stopped<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let stopped = self
            .inner
            .fetch_particles_state()
            .block_on()
            .map_runtime_err()?;
        let timesteps: Vec<u32> = stopped.iter().map(|state| state.timestep).collect();
        Ok(timesteps.to_pyarray(py))
    }

    /// float32 array of the biggest-blob center of mass x coordinate per
    /// timestep (world coordinates).
    #[getter]
    fn get_center_of_mass_x<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (x, _, _) = self
            .inner
            .get_center_of_mass()
            .block_on()
            .map_runtime_err()?;
        Ok(x.to_pyarray(py))
    }

    /// float32 array of the biggest-blob center of mass y coordinate per
    /// timestep (world coordinates).
    #[getter]
    fn get_center_of_mass_y<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (_, y, _) = self
            .inner
            .get_center_of_mass()
            .block_on()
            .map_runtime_err()?;
        Ok(y.to_pyarray(py))
    }

    /// float32 array of the biggest-blob center of mass z coordinate (DEM
    /// elevation) per timestep.
    #[getter]
    fn get_center_of_mass_z<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (_, _, z) = self
            .inner
            .get_center_of_mass()
            .block_on()
            .map_runtime_err()?;
        Ok(z.to_pyarray(py))
    }

    /// Convert four channel arrays into a ``(height, width)`` RGBA texture
    /// tuple for rendering.
    ///
    /// Args:
    ///     r: Red channel, ``height * width`` floats.
    ///     g: Green channel, ``height * width`` floats.
    ///     b: Blue channel, ``height * width`` floats.
    ///     a: Alpha channel, ``height * width`` floats.
    ///
    /// Returns:
    ///     tuple: Four ``(height, width)`` float32 numpy arrays ``(r, g, b, a)``.
    fn convert_rgba_texture<'py>(
        &self,
        py: Python<'py>,
        r: Vec<f32>,
        g: Vec<f32>,
        b: Vec<f32>,
        a: Vec<f32>,
    ) -> PyResult<PyTexture<'py>> {
        let dims = [self.inner.dem.height, self.inner.dem.width];

        let to_arr = |data: Vec<f32>| -> PyResult<Bound<'py, PyArray2<f32>>> {
            data.to_pyarray(py).reshape(dims).map_err(|_| {
                PyErr::new::<PyValueError, _>("Dimension mismatch during texture conversion")
            })
        };

        Ok((to_arr(r)?, to_arr(g)?, to_arr(b)?, to_arr(a)?))
    }
}

type PyTexture<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
);

/// Python module entry point for the avalanche simulator.
/// The build of this module, as written to result stores.
///
/// Returns:
///     dict: ``version`` (package version), ``software_version``
///     (``<version>+<short commit>``, with ``.dirty`` when the build sources
///     differed from the commit; the entry of a run in ``software_versions``),
///     ``git_commit`` (full hash, ``"unknown"`` without git) and ``git_dirty``.
#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    use data_processor::store_schema::{GIT_COMMIT, GIT_DIRTY, SOFTWARE_VERSION};
    let dict = PyDict::new(py);
    dict.set_item("version", env!("CARGO_PKG_VERSION"))?;
    dict.set_item("software_version", SOFTWARE_VERSION)?;
    dict.set_item("git_commit", GIT_COMMIT)?;
    dict.set_item("git_dirty", GIT_DIRTY)?;
    Ok(dict)
}

/// Sets the level of the log messages written to ``sys.stderr``: ``"off"``,
/// ``"error"``, ``"warn"`` (default of release builds), ``"info"``,
/// ``"debug"`` or ``"trace"``. Applies immediately, also to running
/// simulations, and overrides the ``AVALANCHERS_LOG`` environment variable.
#[pyfunction]
fn set_log_level(level: &str) -> PyResult<()> {
    let level: LogLevel = level.parse().map_err(PyValueError::new_err)?;
    simulation::set_log_level(level);
    Ok(())
}

/// Log lines of threads Python does not know (GPU and worker threads), kept
/// until a Python thread writes the next line; bounded so a silent program
/// cannot grow it without limit.
static PENDING_LOG_LINES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
const MAX_PENDING_LOG_LINES: usize = 1000;

/// Writes a log line to Python's ``sys.stderr``, so that notebooks show it in
/// the cell output (native stderr only reaches the Jupyter server console).
///
/// Only threads that have a Python thread state take the GIL here: the
/// calling thread of a binding method, also while it released the GIL for a
/// long computation. Other threads never wait for the GIL, as the caller may
/// hold it while waiting for them; their lines follow the next line of a
/// Python thread.
fn write_log_to_python(line: &str) {
    // SAFETY: plain queries of the interpreter state, valid on any thread
    let python_thread = unsafe {
        pyo3::ffi::Py_IsInitialized() != 0 && !pyo3::ffi::PyGILState_GetThisThreadState().is_null()
    };
    if !python_thread {
        if let Ok(mut pending) = PENDING_LOG_LINES.lock()
            && pending.len() < MAX_PENDING_LOG_LINES
        {
            pending.push(line.to_owned());
        }
        return;
    }
    let pending = PENDING_LOG_LINES
        .lock()
        .map(|mut pending| std::mem::take(&mut *pending))
        .unwrap_or_default();
    Python::attach(|py| {
        let stderr = py
            .import("sys")
            .and_then(|sys| sys.getattr("stderr"))
            .ok()
            .filter(|stderr| !stderr.is_none());
        let Some(stderr) = stderr else {
            // pythonw and similar: no Python stream
            for text in pending.iter().map(String::as_str).chain([line]) {
                eprint!("{text}");
            }
            return;
        };
        for text in pending.iter().map(String::as_str).chain([line]) {
            let _ = stderr.call_method1("write", (text,));
        }
        let _ = stderr.call_method0("flush");
    });
}

/// Whether to colour the log lines: in a terminal and in Jupyter, which
/// renders ANSI colours, but not in redirected output or with ``NO_COLOR``.
fn python_stderr_shows_colors(py: Python<'_>) -> bool {
    let Ok(sys) = py.import("sys") else {
        return false;
    };
    let is_tty = sys
        .getattr("stderr")
        .and_then(|stderr| stderr.call_method0("isatty"))
        .and_then(|tty| tty.extract::<bool>())
        .unwrap_or(false);
    let in_jupyter = sys
        .getattr("modules")
        .and_then(|modules| modules.contains("ipykernel"))
        .unwrap_or(false);
    is_tty || in_jupyter
}

#[pymodule]
fn _avalanchers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    simulation::set_log_output(
        Some(Box::new(write_log_to_python)),
        python_stderr_shows_colors(m.py()),
    );
    init_logging();

    m.add_class::<PySimulation>()?;
    m.add_class::<PyEnsembleMember>()?;
    m.add_class::<PyPendingSave>()?;
    m.add_class::<PySettings>()?;
    m.add_class::<PyEvaluation>()?;
    m.add_class::<PyChamferDistance>()?;
    m.add_class::<PySimInfo>()?;
    m.add_class::<PyTimestepData>()?;

    m.add_function(wrap_pyfunction!(list_available_gpus, m)?)?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(set_log_level, m)?)?;
    Ok(())
}
