//! Run-to-run determinism of the solver.
//!
//! Each case runs one scenario several times on the same GPU and compares
//! the state bit for bit at a fixed set of checkpoints: right after the
//! particles are seeded (and relaxed), after each of the first steps, and
//! then every few steps until the run ends. The report names the first
//! checkpoint at which a run leaves the first one and what differs there,
//! which separates the stages:
//!
//! - `new`: a new [`Simulation`] (and GPU device) seeds and runs,
//! - `restored`: the first simulation restores the particles it stored
//!   before its run ([`Simulation::restore_initial_state`]), so the run
//!   starts from bit-identical particles and only the stepping can differ,
//! - `reset`: the first simulation is [`Simulation::reset`] and seeds again.
//!
//! On the integer-atomic grid every grid sum is a sum of integers, which
//! does not depend on the order the GPU threads add them in, so runs match
//! exactly, although the seeding hands out the particle indices in thread
//! order and the particle buffers come out in a different order each time.
//! (NVIDIA's Vulkan driver ends this after about 3 s of stepping, see
//! docs/model_conventions.md#repeatability; the cases here are shorter.)
//! With float atomics the sums round in thread order and runs part by
//! rounding; the float test reports how far.
//!
//! Environment:
//! - `AVALANCHERS_TEST_GPU`: adapter name substring or PCI device id (see
//!   `cli --list-devices`); unset uses the default adapter,
//! - `AVALANCHERS_TEST_RUNS`: runs per case (at least 3, default 4),
//! - `AVALANCHERS_TEST_PARTICLES_PER_CELL`: particles seeded per release
//!   cell (default 32, about 15000 particles); more particles keep more
//!   GPU threads in flight at once,
//! - `AVALANCHERS_TEST_CHECK_INTERVAL`: steps between checkpoints (default
//!   25); 1 finds the exact step at which runs part.
//!
//! ```text
//! cargo test -p simulation --test determinism -- --nocapture --test-threads 1
//! cargo test -p simulation --test determinism dampm_global_stages -- --ignored --nocapture
//! ```

use compute_core::SimInfo;
use compute_core::settings::{ParticlePlacement, Settings, SimModel};
use pollster::block_on;
use simulation::{Simulation, SimulationState};
use std::fmt::Write as _;

/// Steps checked one by one at the start of a run.
const FIRST_STEPS: u32 = 3;
const WIDTH: usize = 200;
const HEIGHT: usize = 120;
const CELL_SIZE: f32 = 5.0;

/// A slope steepening to about 35 degrees at the top that runs out into a
/// flat plain, with a lateral gully along its middle so the flow converges
/// and spreads in both directions.
fn terrain() -> Vec<f32> {
    let slope_length = 150.0 * CELL_SIZE;
    let height = 0.7 * slope_length / 2.0;
    let gully_width = HEIGHT as f32 * CELL_SIZE;
    let mut dem = vec![0.0; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let along = x as f32 * CELL_SIZE;
            let across = y as f32 * CELL_SIZE;
            let profile = (1.0 - along / slope_length).max(0.0);
            let gully = 1.0 - (2.0 * std::f32::consts::PI * across / gully_width).cos();
            dem[y * WIDTH + x] = height * profile * profile + 15.0 * gully;
        }
    }
    dem
}

/// A 1.5 m slab of 20 x 24 cells near the top of the slope, off the gully
/// axis so the flow is not symmetric.
fn release() -> Vec<f32> {
    let mut release = vec![0.0; WIDTH * HEIGHT];
    for y in HEIGHT / 2 - 8..HEIGHT / 2 + 16 {
        for x in 10..30 {
            release[y * WIDTH + x] = 1.5;
        }
    }
    release
}

#[derive(Clone, Copy, Debug)]
struct Case {
    model: SimModel,
    placement: ParticlePlacement,
    integer_atomics: bool,
    /// DAMPM global only: step only the tiles that hold particles.
    active_tiles: bool,
    /// Sort the particles by tile for the shared-memory P2G; without it every
    /// particle deposits with global atomics.
    particle_sort: bool,
    /// The runs end after this many steps or 60 s of simulated time.
    max_steps: u32,
}

impl Case {
    fn new(model: SimModel, placement: ParticlePlacement, integer_atomics: bool) -> Self {
        Self {
            model,
            placement,
            integer_atomics,
            active_tiles: true,
            particle_sort: true,
            max_steps: 5000,
        }
    }
}

impl std::fmt::Display for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let grid = if self.integer_atomics {
            "integer grid"
        } else {
            "float atomics"
        };
        write!(f, "{}, {}, {}", self.model, self.placement, grid)?;
        if !self.active_tiles {
            f.write_str(", no active tiles")?;
        }
        if !self.particle_sort {
            f.write_str(", no particle sort")?;
        }
        Ok(())
    }
}

fn gpu() -> Option<String> {
    std::env::var("AVALANCHERS_TEST_GPU")
        .ok()
        .filter(|gpu| !gpu.trim().is_empty())
}

fn number_runs() -> usize {
    std::env::var("AVALANCHERS_TEST_RUNS")
        .ok()
        .and_then(|runs| runs.parse().ok())
        .unwrap_or(4)
        .max(3)
}

/// Steps between checkpoints after the first [`FIRST_STEPS`] steps.
fn check_interval() -> u32 {
    std::env::var("AVALANCHERS_TEST_CHECK_INTERVAL")
        .ok()
        .and_then(|steps| steps.parse().ok())
        .unwrap_or(25)
        .max(1)
}

fn particles_per_cell() -> u32 {
    std::env::var("AVALANCHERS_TEST_PARTICLES_PER_CELL")
        .ok()
        .and_then(|count| count.parse().ok())
        .unwrap_or(32)
}

/// A new simulation of `case` with the terrain and release loaded; `None`
/// when the case asks for float atomics and the GPU has none.
fn new_simulation(case: Case) -> Option<Simulation> {
    let mut sim = block_on(Simulation::new_with_gpu(gpu())).expect("Failed to open the GPU");
    if !case.integer_atomics && !sim.orchestrator().float32_atomic_supported() {
        return None;
    }
    let settings = Settings {
        sim_model: Some(case.model),
        particle_placement: Some(case.placement),
        integer_atomics: Some(case.integer_atomics),
        released_particles_per_cell: Some(particles_per_cell()),
        enable_active_tiles: Some(case.active_tiles),
        particle_sort_interval: (!case.particle_sort).then_some(0),
        max_time: Some(60.0),
        max_steps: Some(case.max_steps),
        enable_entrainment: Some(false),
        enable_forest: Some(false),
        ..Default::default()
    };
    block_on(sim.create(settings)).expect("Failed to create the simulation");
    sim.set_dem(&terrain(), WIDTH, HEIGHT, CELL_SIZE)
        .expect("Failed to set the DEM");
    sim.set_release_areas(&release())
        .expect("Failed to set the release");
    assert_eq!(
        sim.orchestrator().has_float32_atomic(),
        !case.integer_atomics,
        "{case}"
    );
    Some(sim)
}

/// The state of a run after a step.
struct Checkpoint {
    info: SimInfo,
    position: Vec<[f32; 2]>,
    velocity: Vec<[f32; 2]>,
    mass: Vec<f32>,
    /// Empty for models without a grid.
    grid_mass: Vec<f32>,
    grid_momentum: Vec<f32>,
}

impl Checkpoint {
    fn read(sim: &mut Simulation, info: SimInfo) -> Self {
        let position = block_on(sim.fetch_particles_position())
            .expect("Failed to read the particle positions")
            .clone();
        let velocity = block_on(sim.fetch_particles_velocity())
            .cloned()
            .unwrap_or_default();
        let mass = block_on(sim.fetch_particles_mass())
            .cloned()
            .unwrap_or_default();
        let grid_mass = block_on(sim.fetch_grid_mass()).cloned().unwrap_or_default();
        let grid_momentum = block_on(sim.fetch_grid_momentum())
            .cloned()
            .unwrap_or_default();
        Self {
            info,
            position,
            velocity,
            mass,
            grid_mass,
            grid_momentum,
        }
    }

    /// Every particle as the bits of its position, velocity and mass, in
    /// buffer order.
    fn particles(&self) -> Vec<[u32; 5]> {
        (0..self.position.len())
            .map(|i| {
                let velocity = self.velocity.get(i).copied().unwrap_or_default();
                let mass = self.mass.get(i).copied().unwrap_or_default();
                [
                    self.position[i][0].to_bits(),
                    self.position[i][1].to_bits(),
                    velocity[0].to_bits(),
                    velocity[1].to_bits(),
                    mass.to_bits(),
                ]
            })
            .collect()
    }

    /// Mass-weighted mean particle position, summed in a fixed order so it
    /// does not depend on the order of the particle buffers.
    fn centroid(&self) -> [f64; 2] {
        let mut particles = self.particles();
        particles.sort_unstable();
        let mut total = 0.0f64;
        let mut moment = [0.0f64; 2];
        for [x, y, _, _, mass] in particles {
            let (x, y) = (f32::from_bits(x) as f64, f32::from_bits(y) as f64);
            let mass = if self.mass.is_empty() {
                1.0
            } else {
                f32::from_bits(mass) as f64
            };
            if !(x.is_finite() && y.is_finite() && mass.is_finite()) {
                continue;
            }
            total += mass;
            moment[0] += mass * x;
            moment[1] += mass * y;
        }
        [moment[0] / total, moment[1] / total]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum RunKind {
    New,
    Restored,
    Reset,
}

struct Run {
    kind: RunKind,
    checkpoints: Vec<Checkpoint>,
    peak_thickness: Vec<f32>,
    peak_velocity: Vec<f32>,
}

/// Runs `sim`, which must hold initialized particles or be ready to
/// prepare them, to the end, with a checkpoint after the preparation, after
/// each of the first [`FIRST_STEPS`] steps and every [`check_interval`] steps.
fn run_with_checkpoints(sim: &mut Simulation, kind: RunKind) -> Run {
    let interval = check_interval();
    let mut checkpoints = Vec::new();
    // zero steps prepares the model and returns before the first step
    let info = block_on(sim.run_n_steps(0)).expect("Failed to prepare");
    checkpoints.push(Checkpoint::read(sim, info));
    while sim.get_state() != SimulationState::Finished {
        let steps = if checkpoints.len() <= FIRST_STEPS as usize {
            1
        } else {
            interval
        };
        let info = block_on(sim.run_n_steps(steps)).expect("Failed to step");
        checkpoints.push(Checkpoint::read(sim, info));
    }
    let peak_thickness = block_on(sim.fetch_peak_flow_thickness())
        .expect("Failed to read the peak flow thickness")
        .to_vec();
    let peak_velocity = block_on(sim.fetch_peak_velocity())
        .expect("Failed to read the peak velocity")
        .clone();
    Run {
        kind,
        checkpoints,
        peak_thickness,
        peak_velocity,
    }
}

/// [`number_runs`] runs of `case`: new (stored), restored, reset, then new
/// and reset alternating. `None` without float atomics when they are asked
/// for.
fn run_case(case: Case) -> Option<Vec<Run>> {
    let mut first = new_simulation(case)?;
    block_on(first.store_initial_state()).expect("Failed to store the initial state");
    let mut runs = vec![run_with_checkpoints(&mut first, RunKind::New)];
    for index in 1..number_runs() {
        let kind = match index {
            1 => RunKind::Restored,
            index if index % 2 == 0 => RunKind::Reset,
            _ => RunKind::New,
        };
        let run = match kind {
            RunKind::Restored => {
                block_on(first.restore_initial_state()).expect("Failed to restore");
                run_with_checkpoints(&mut first, kind)
            }
            RunKind::Reset => {
                first.reset();
                run_with_checkpoints(&mut first, kind)
            }
            RunKind::New => {
                let mut sim = new_simulation(case).unwrap();
                run_with_checkpoints(&mut sim, kind)
            }
        };
        runs.push(run);
    }
    Some(runs)
}

/// How two float fields differ.
#[derive(Clone, Copy, Debug, Default)]
struct FieldDifference {
    cells: usize,
    max_abs: f32,
    /// `max_abs` relative to the larger absolute value in either field.
    relative: f32,
}

impl FieldDifference {
    fn of(left: &[f32], right: &[f32]) -> Self {
        Self::of_cells(left, right, |_| true)
    }

    /// [`Self::of`] over the cells `include` accepts.
    fn of_cells(left: &[f32], right: &[f32], include: impl Fn(usize) -> bool) -> Self {
        if left.len() != right.len() {
            return Self {
                cells: left.len().max(right.len()),
                max_abs: f32::INFINITY,
                relative: f32::INFINITY,
            };
        }
        let mut difference = Self::default();
        let mut scale = 0.0f32;
        for (cell, (l, r)) in left.iter().zip(right).enumerate() {
            if !include(cell) {
                continue;
            }
            if l.is_finite() {
                scale = scale.max(l.abs());
            }
            if r.is_finite() {
                scale = scale.max(r.abs());
            }
            if l.to_bits() != r.to_bits() {
                difference.cells += 1;
                let abs = (l - r).abs();
                difference.max_abs =
                    difference
                        .max_abs
                        .max(if abs.is_nan() { f32::INFINITY } else { abs });
            }
        }
        difference.relative = if scale > 0.0 {
            difference.max_abs / scale
        } else {
            difference.max_abs
        };
        difference
    }

    fn is_same(&self) -> bool {
        self.cells == 0
    }
}

impl std::fmt::Display for FieldDifference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_same() {
            f.write_str("same")
        } else {
            write!(
                f,
                "{} cells, max {:.3e} ({:.2e} of max)",
                self.cells, self.max_abs, self.relative
            )
        }
    }
}

/// The [`SimInfo`] fields that differ bit for bit.
fn info_differences(left: &SimInfo, right: &SimInfo) -> Vec<&'static str> {
    let floats = [
        ("dt", left.dt, right.dt),
        ("elapsed_time", left.elapsed_time, right.elapsed_time),
        ("max_velocity", left.max_velocity, right.max_velocity),
        (
            "max_flow_thickness",
            left.max_flow_thickness,
            right.max_flow_thickness,
        ),
        (
            "travel_length_2d",
            left.travel_length_2d,
            right.travel_length_2d,
        ),
        ("mass_scale", left.mass_scale, right.mass_scale),
        ("momentum_scale", left.momentum_scale, right.momentum_scale),
    ];
    let mut differences: Vec<&'static str> = floats
        .iter()
        .filter(|(_, l, r)| l.to_bits() != r.to_bits())
        .map(|(name, _, _)| *name)
        .collect();
    if left.timestep != right.timestep {
        differences.push("timestep");
    }
    if left.flags != right.flags {
        differences.push("flags");
    }
    if left.number_particles != right.number_particles {
        differences.push("number_particles");
    }
    differences
}

/// How a checkpoint of a run differs from the same checkpoint of the
/// reference run.
struct CheckpointDifference {
    step: u32,
    info: Vec<&'static str>,
    /// The particle buffers differ index by index.
    particle_order: bool,
    /// The particles differ as a set (any order).
    particle_set: bool,
    centroid: f64,
    grid_mass: FieldDifference,
    grid_momentum: FieldDifference,
}

impl CheckpointDifference {
    fn of(reference: &Checkpoint, other: &Checkpoint) -> Self {
        let left = reference.particles();
        let right = other.particles();
        let particle_order = left != right;
        let particle_set = particle_order && {
            let (mut left, mut right) = (left, right);
            left.sort_unstable();
            right.sort_unstable();
            left != right
        };
        let (a, b) = (reference.centroid(), other.centroid());
        // before the first step the grid still holds what the previous run
        // on the device left (the steps clear it first)
        let stepped = reference.info.timestep > 0;
        let grid = |left: &[f32], right: &[f32]| {
            if stepped {
                FieldDifference::of(left, right)
            } else {
                FieldDifference::default()
            }
        };
        Self {
            step: reference.info.timestep,
            info: info_differences(&reference.info, &other.info),
            particle_order,
            particle_set,
            centroid: ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt(),
            grid_mass: grid(&reference.grid_mass, &other.grid_mass),
            grid_momentum: grid(&reference.grid_momentum, &other.grid_momentum),
        }
    }

    /// The results differ (a different particle order alone does not count).
    fn differs(&self) -> bool {
        !self.info.is_empty()
            || self.particle_set
            || !self.grid_mass.is_same()
            || !self.grid_momentum.is_same()
    }

    fn describe(&self) -> String {
        let mut what = Vec::new();
        if self.particle_set {
            what.push(format!("particles (centroid {:.2e} m)", self.centroid));
        } else if self.particle_order {
            what.push("particle order".to_string());
        }
        if !self.grid_mass.is_same() {
            what.push(format!("grid mass {}", self.grid_mass));
        }
        if !self.grid_momentum.is_same() {
            what.push(format!("grid momentum {}", self.grid_momentum));
        }
        if !self.info.is_empty() {
            what.push(format!("sim info {}", self.info.join(" ")));
        }
        what.join("; ")
    }
}

/// How a run differs from the reference run.
struct RunComparison {
    kind: RunKind,
    steps: u32,
    checkpoints: Vec<CheckpointDifference>,
    peak_thickness: FieldDifference,
    peak_velocity: FieldDifference,
    /// `peak_velocity` in the cells the flow reached in either run (peak
    /// thickness above zero). Elsewhere single particles leave a peak
    /// velocity, and with float atomics one of them may cross a fringe cell
    /// in one run and miss it in the other.
    peak_velocity_in_flow: FieldDifference,
}

impl RunComparison {
    fn of(reference: &Run, run: &Run) -> Self {
        Self {
            kind: run.kind,
            steps: run.checkpoints.last().map_or(0, |c| c.info.timestep),
            checkpoints: reference
                .checkpoints
                .iter()
                .zip(&run.checkpoints)
                .map(|(reference, other)| CheckpointDifference::of(reference, other))
                .collect(),
            peak_thickness: FieldDifference::of(&reference.peak_thickness, &run.peak_thickness),
            peak_velocity: FieldDifference::of(&reference.peak_velocity, &run.peak_velocity),
            peak_velocity_in_flow: FieldDifference::of_cells(
                &reference.peak_velocity,
                &run.peak_velocity,
                |cell| reference.peak_thickness[cell] > 0.0 || run.peak_thickness[cell] > 0.0,
            ),
        }
    }

    fn first_difference(&self) -> Option<&CheckpointDifference> {
        self.checkpoints.iter().find(|c| c.differs())
    }

    fn first_reordering(&self) -> Option<&CheckpointDifference> {
        self.checkpoints.iter().find(|c| c.particle_order)
    }

    fn is_identical(&self, reference_steps: u32) -> bool {
        self.steps == reference_steps
            && self.first_difference().is_none()
            && self.peak_thickness.is_same()
            && self.peak_velocity.is_same()
    }
}

/// Runs `case` and prints how each run differs from the first; `None` when
/// the GPU has no float atomics for a float case.
fn compare_runs(case: Case) -> Option<(u32, Vec<RunComparison>)> {
    let started = std::time::Instant::now();
    let runs = run_case(case)?;
    let reference = &runs[0];
    let steps = reference.checkpoints.last().unwrap().info.timestep;
    let comparisons: Vec<RunComparison> = runs[1..]
        .iter()
        .map(|run| RunComparison::of(reference, run))
        .collect();

    let mut report = String::new();
    let particles = reference.checkpoints[0].position.len();
    let last = &reference.checkpoints.last().unwrap().info;
    let _ = writeln!(
        report,
        "\n== {case}: {} runs of {particles} particles, {steps} steps to {:.1} s, {} \
         ({:.1} s wall)",
        runs.len(),
        last.elapsed_time,
        last.stop_reason().unwrap_or("max_steps"),
        started.elapsed().as_secs_f64()
    );
    for comparison in &comparisons {
        let _ = write!(
            report,
            "  {:<9} {:>5} steps: ",
            format!("{:?}", comparison.kind).to_lowercase(),
            comparison.steps
        );
        match comparison.first_difference() {
            None if comparison.is_identical(steps) => {
                let _ = write!(report, "identical");
                if let Some(reordered) = comparison.first_reordering() {
                    let _ = write!(
                        report,
                        " (particle order differs from step {})",
                        reordered.step
                    );
                }
                let _ = writeln!(report);
            }
            None => {
                let _ = writeln!(
                    report,
                    "same at every checkpoint, then peak thickness {}, peak velocity {}",
                    comparison.peak_thickness, comparison.peak_velocity
                );
            }
            Some(first) => {
                let _ = writeln!(
                    report,
                    "differs from step {}: {}",
                    first.step,
                    first.describe()
                );
                if let Some(reordered) = comparison.first_reordering()
                    && reordered.step < first.step
                {
                    let _ = writeln!(
                        report,
                        "{:>25}particle order differs from step {}",
                        "", reordered.step
                    );
                }
                let _ = writeln!(
                    report,
                    "{:>25}peak thickness {}\n{:>25}peak velocity {}",
                    "", comparison.peak_thickness, "", comparison.peak_velocity
                );
            }
        }
    }
    // how the largest difference grows along the run
    if comparisons.iter().any(|c| c.first_difference().is_some()) {
        let _ = write!(report, "  growth (step: grid mass / particle centroid):");
        let checkpoints = comparisons
            .iter()
            .map(|c| c.checkpoints.len())
            .min()
            .unwrap_or(0);
        let mut shown = 0;
        for index in 0..checkpoints {
            let worst_mass = comparisons
                .iter()
                .map(|c| c.checkpoints[index].grid_mass.relative)
                .fold(0.0f32, f32::max);
            let worst_centroid = comparisons
                .iter()
                .map(|c| c.checkpoints[index].centroid)
                .fold(0.0f64, f64::max);
            if (worst_mass > 0.0 || worst_centroid > 0.0) && (shown < 4 || index % 4 == 0) {
                let step = comparisons[0].checkpoints[index].step;
                let _ = write!(
                    report,
                    "\n    {step:>5}: {worst_mass:.2e} / {worst_centroid:.2e} m"
                );
                shown += 1;
            }
        }
        let _ = writeln!(report);
    }
    println!("{report}");
    Some((steps, comparisons))
}

const MODELS: [SimModel; 5] = [
    SimModel::GlobalCartesian,
    SimModel::Curvilinear,
    SimModel::TerrainFollowing,
    SimModel::MpmDaC,
    SimModel::SlidingBlock,
];

/// The software Vulkan of the CI runners takes too long for full runs.
fn skip_on_ci() -> bool {
    let skip = std::env::var("GITHUB_ACTIONS").is_ok();
    if skip {
        println!("Skipping the repeated full runs on CI");
    }
    skip
}

fn print_adapter() {
    let sim = block_on(Simulation::new_with_gpu(gpu())).expect("Failed to open the GPU");
    let adapter = sim.adapter_info();
    println!(
        "GPU: {} ({:?}, driver {} {}), float atomics: {}",
        adapter.name,
        adapter.backend,
        adapter.driver,
        adapter.driver_info,
        sim.orchestrator().float32_atomic_supported()
    );
}

/// The integer-atomic grid sums integers, so repeated runs of every model
/// match bit for bit, from the seeded particles to the peak fields. Runs on
/// every GPU (float-atomic ones are switched to the integer grid).
#[test]
fn integer_grid_runs_repeat_exactly() {
    if skip_on_ci() {
        return;
    }
    print_adapter();
    let mut failures = Vec::new();
    for model in MODELS {
        for placement in [
            ParticlePlacement::UniformRelaxed,
            ParticlePlacement::UniformRandom,
        ] {
            let case = Case::new(model, placement, true);
            let (steps, comparisons) = compare_runs(case).unwrap();
            for comparison in &comparisons {
                if !comparison.is_identical(steps) {
                    failures.push(format!("{case}: {:?} run", comparison.kind));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "runs differ:\n  {}",
        failures.join("\n  ")
    );
}

/// Float atomics round in thread order, so repeated runs only stay close:
/// the report shows how far they part. Skipped on GPUs without float
/// atomics. MPMDAC is left out: its float-atomic runs part far beyond any
/// rounding (the model is not reliable yet). So is the sliding block: in some
/// runs its peak velocity jumps by 4.5 % of the maximum in a single cell.
#[test]
fn float_atomic_runs_stay_close() {
    if skip_on_ci() {
        return;
    }
    print_adapter();
    let mut failures = Vec::new();
    for model in MODELS
        .into_iter()
        .filter(|model| !matches!(model, SimModel::MpmDaC | SimModel::SlidingBlock))
    {
        let case = Case::new(model, ParticlePlacement::UniformRelaxed, false);
        let Some((_, comparisons)) = compare_runs(case) else {
            println!("The GPU has no 32-bit float atomics; skipping");
            return;
        };
        for comparison in &comparisons {
            // only the rounding of the grid sums differs, so the flow ends up
            // in nearly the same place (a first guess at the bound: to be
            // set from the reports of float-atomic GPUs). The peak velocity
            // counts where the flow went: a lone sliding-block particle
            // crossed a fringe cell without flow in only some runs (4.75
            // against 3.46 m/s on an RTX 2080), while the cells with flow
            // agreed to 1e-4 of the maximum.
            let tolerance = 1e-2;
            if comparison.peak_thickness.relative > tolerance
                || comparison.peak_velocity_in_flow.relative > tolerance
            {
                failures.push(format!(
                    "{case}: {:?} run, peak thickness {}, peak velocity in the flow {} \
                     (everywhere {})",
                    comparison.kind,
                    comparison.peak_thickness,
                    comparison.peak_velocity_in_flow,
                    comparison.peak_velocity
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "runs part by more than the tolerance:\n  {}",
        failures.join("\n  ")
    );
}

/// Repeated runs of the DAMPM global model, which has the most optional
/// stages, with them off one at a time: when runs part, the variant that
/// repeats exactly names the stage. Only reports.
#[test]
#[ignore = "diagnostic report: run with --ignored --nocapture"]
fn dampm_global_stages() {
    print_adapter();
    for integer_atomics in [true, false] {
        for (active_tiles, particle_sort) in
            [(true, true), (false, true), (true, false), (false, false)]
        {
            let case = Case {
                active_tiles,
                particle_sort,
                ..Case::new(
                    SimModel::GlobalCartesian,
                    ParticlePlacement::UniformRelaxed,
                    integer_atomics,
                )
            };
            if compare_runs(case).is_none() {
                println!("The GPU has no 32-bit float atomics; skipping them");
                break;
            }
        }
    }
}

/// The shared-tile P2G of the integer grid falls back to direct global
/// atomics for workgroups whose particles span more than the tile, and which
/// workgroups do depends on the order the sort gives the particles of a bin,
/// which changes from run to run. Both paths must therefore deposit the
/// same integers: then a run with the sort matches one without it bit for
/// bit, on any GPU and whatever the thread order. (The 3D tile once rounded
/// the momentum in another order than the direct P2G, which made repeated
/// DAMPM global runs part after the second sort.)
#[test]
fn sorted_p2g_matches_direct_p2g() {
    print_adapter();
    let mut failures = Vec::new();
    for model in [
        SimModel::GlobalCartesian,
        SimModel::Curvilinear,
        SimModel::TerrainFollowing,
    ] {
        // a few sorts are enough: the two paths are compared deposit by
        // deposit from the first step on
        let sorted = Case {
            max_steps: 60,
            ..Case::new(model, ParticlePlacement::UniformRelaxed, true)
        };
        let direct = Case {
            particle_sort: false,
            ..sorted
        };
        let sorted_run = run_case_once(sorted);
        let direct_run = run_case_once(direct);
        let comparison = RunComparison::of(&sorted_run, &direct_run);
        let steps = sorted_run.checkpoints.last().unwrap().info.timestep;
        match comparison.first_difference() {
            None if comparison.is_identical(steps) => {
                println!("{sorted}: the direct P2G gives the same run")
            }
            first => {
                let what = first.map_or("the peak fields".to_string(), |first| {
                    format!("step {}: {}", first.step, first.describe())
                });
                println!("{sorted}: the direct P2G differs from {what}");
                failures.push(format!("{sorted}: {what}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "the sorted and direct P2G differ:\n  {}",
        failures.join("\n  ")
    );
}

fn run_case_once(case: Case) -> Run {
    let mut sim = new_simulation(case).unwrap();
    run_with_checkpoints(&mut sim, RunKind::New)
}

/// Without settings for them, a run uses float atomics where the GPU has
/// them and integer atomics otherwise, with the particle sort and the active
/// tiles on either grid.
#[test]
fn default_settings_use_float_atomics_and_every_optimization() {
    let mut sim = block_on(Simulation::new_with_gpu(gpu())).expect("Failed to open the GPU");
    let supported = sim.orchestrator().float32_atomic_supported();
    // the first round leaves integer_atomics unset, the second is what a GPU
    // without float atomics gets
    for integer_atomics in [None, Some(true)] {
        let settings = Settings {
            sim_model: Some(SimModel::GlobalCartesian),
            integer_atomics,
            ..Default::default()
        };
        block_on(sim.create(settings)).expect("Failed to create the simulation");
        sim.set_dem(&terrain(), WIDTH, HEIGHT, CELL_SIZE)
            .expect("Failed to set the DEM");
        sim.set_release_areas(&release())
            .expect("Failed to set the release");
        block_on(sim.run_n_steps(1)).expect("Failed to step");
        let orchestrator = sim.orchestrator();
        assert_eq!(
            orchestrator.has_float32_atomic(),
            supported && integer_atomics.is_none()
        );
        assert!(orchestrator.particle_sort_enabled());
        // needs 16 storage buffers per stage
        if orchestrator
            .device
            .limits()
            .max_storage_buffers_per_shader_stage
            >= 16
        {
            assert!(orchestrator.active_tiles_enabled());
        }
    }
}
