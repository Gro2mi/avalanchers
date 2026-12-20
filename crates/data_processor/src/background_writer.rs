//! Saves runs to result stores on background threads, so the caller can go on
//! (e.g. simulate the next run) while a slow filesystem is written.
//!
//! Every run of a site is written by the same thread, in the order it was
//! queued, so its run id follows that order. The inputs of a site (see
//! [`Output::add_inputs`]) can be queued the same way, ahead of its runs. Runs of other sites are written
//! side by side: [`Output::add_run`] locks only the site it writes to. On a
//! network filesystem, where every file operation waits for the server, a few
//! threads write several times as many runs per second as one.

use crate::output::{Output, OutputError};
use crate::store_schema::{Outline, RunRecord};
use compute_core::dem::Dem;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
#[allow(unused_imports)]
use tracing::{debug, error, info, trace, warn};

/// Everything a save writes, owned, so it outlives the simulation it came from.
/// Without a run only the site and scenario are written.
pub struct RunToSave {
    pub output: Arc<Output>,
    pub site: String,
    pub scenario: String,
    /// Shared: the saves of an ensemble keep one copy of the DEM and release.
    pub dem: Arc<Dem>,
    pub release_area: Arc<[f32]>,
    /// Cells and source of the outline, see [`Outline`].
    pub outline: Option<(Vec<bool>, String)>,
    /// `None` writes only the inputs, see [`Output::add_inputs`].
    pub run: Option<RunData>,
}

/// The runs of a [`RunToSave`], or how the writer thread gets them: one run,
/// or several of one scenario (e.g. the members of an ensemble) that are
/// written as one save with consecutive run ids, see [`Output::add_runs`].
pub enum RunData {
    Ready(Vec<RunRecord>),
    /// Called on the writer thread before the runs are written, e.g. to wait
    /// for the results that the GPU still copies; an error fails the save.
    Deferred(Box<dyn FnOnce() -> Result<Vec<RunRecord>, String> + Send>),
}

impl From<RunRecord> for RunData {
    fn from(run: RunRecord) -> Self {
        Self::Ready(vec![run])
    }
}

impl From<Vec<RunRecord>> for RunData {
    fn from(runs: Vec<RunRecord>) -> Self {
        Self::Ready(runs)
    }
}

impl RunToSave {
    /// Appends the runs to their scenario and returns the run id of the
    /// first, see [`Output::add_runs`]; without a run writes the inputs and
    /// returns `None`.
    pub fn save(&mut self) -> Result<Option<u64>, OutputError> {
        if let Some(RunData::Deferred(_)) = &self.run {
            let Some(RunData::Deferred(gather)) = self.run.take() else {
                unreachable!("matched above")
            };
            let runs = gather().map_err(|error| {
                OutputError::InvalidData(format!("Failed to gather the run: {error}"))
            })?;
            self.run = Some(runs.into());
        }
        let outline = self.outline.as_ref().map(|(cells, source)| Outline {
            cells: cells.as_slice(),
            source: source.as_str(),
        });
        match &self.run {
            Some(RunData::Deferred(_)) => unreachable!("gathered above"),
            Some(RunData::Ready(runs)) => self
                .output
                .add_runs(
                    &self.site,
                    &self.scenario,
                    &self.dem,
                    &self.release_area,
                    outline,
                    runs,
                )
                .map(Some),
            None => self
                .output
                .add_inputs(
                    &self.site,
                    &self.scenario,
                    &self.dem,
                    &self.release_area,
                    outline,
                )
                .map(|()| None),
        }
    }
}

/// Run id of a written run, the first of several (`None` for inputs only),
/// or why the save failed.
pub type WriteResult = Result<Option<u64>, String>;

type Job = (RunToSave, Sender<WriteResult>);

/// Runs counted from [`BackgroundWriter::submit`] until they are written.
#[derive(Default)]
struct InFlight {
    count: Mutex<usize>,
    changed: Condvar,
}

impl InFlight {
    fn add(&self) {
        *self.count.lock().unwrap_or_else(PoisonError::into_inner) += 1;
    }

    fn finish(&self) {
        let mut count = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        *count -= 1;
        if *count == 0 {
            self.changed.notify_all();
        }
    }

    fn wait(&self) {
        let mut count = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        while *count > 0 {
            count = self
                .changed
                .wait(count)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Writer threads, each with a queue of runs. Dropping it writes the queued
/// runs first.
pub struct BackgroundWriter {
    queues: Vec<SyncSender<Job>>,
    threads: Vec<JoinHandle<()>>,
    in_flight: Arc<InFlight>,
}

impl BackgroundWriter {
    /// `threads` writer threads, each holding up to `queue` runs besides the
    /// one it writes. [`Self::submit`] waits while the queue of a run's thread
    /// is full, which bounds the memory of runs that are not written yet.
    pub fn new(threads: usize, queue: usize) -> std::io::Result<Self> {
        let in_flight = Arc::new(InFlight::default());
        let mut queues = Vec::new();
        let mut handles = Vec::new();
        for index in 0..threads.max(1) {
            let (sender, receiver) = mpsc::sync_channel::<Job>(queue);
            let in_flight = in_flight.clone();
            let handle = std::thread::Builder::new()
                .name(format!("store-writer-{index}"))
                .spawn(move || write_jobs(receiver, &in_flight))?;
            queues.push(sender);
            handles.push(handle);
        }
        Ok(Self {
            queues,
            threads: handles,
            in_flight,
        })
    }

    /// Queues `run` and returns at once, unless the queue of its thread is
    /// full. The run is written after the runs of its site queued before it.
    pub fn submit(&self, run: RunToSave) -> PendingWrite {
        let mut hasher = DefaultHasher::new();
        (run.output.path(), &run.site).hash(&mut hasher);
        let queue = &self.queues[(hasher.finish() % self.queues.len() as u64) as usize];

        let (reply, receiver) = mpsc::channel();
        self.in_flight.add();
        if let Err(mpsc::SendError((_, reply))) = queue.send((run, reply)) {
            // Only if the thread is gone, which happens only on drop.
            let _ = reply.send(Err("The background writer has stopped".to_string()));
            self.in_flight.finish();
        }
        PendingWrite {
            receiver,
            result: None,
        }
    }

    /// Waits until every run submitted so far is written (or failed).
    pub fn wait(&self) {
        self.in_flight.wait();
    }
}

impl Drop for BackgroundWriter {
    fn drop(&mut self) {
        // Closing the queues ends each thread once it has written its queue.
        self.queues.clear();
        for thread in self.threads.drain(..) {
            if thread.join().is_err() {
                error!("A store writer thread panicked");
            }
        }
    }
}

fn write_jobs(receiver: Receiver<Job>, in_flight: &InFlight) {
    for (mut run, reply) in receiver {
        let result = match catch_unwind(AssertUnwindSafe(|| run.save())) {
            Ok(Ok(run_id)) => Ok(run_id),
            Ok(Err(error)) => Err(error.to_string()),
            Err(panic) => Err(format!("The save panicked: {}", panic_message(&*panic))),
        };
        if let Err(error) = &result {
            warn!(
                "Background save to {}/{} failed: {error}",
                run.site, run.scenario
            );
        }
        drop(run);
        // The caller may have dropped its PendingWrite; the run is written anyway.
        let _ = reply.send(result);
        in_flight.finish();
    }
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = panic.downcast_ref::<&str>() {
        message.to_string()
    } else if let Some(message) = panic.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// A run queued by [`BackgroundWriter::submit`].
pub struct PendingWrite {
    receiver: Receiver<WriteResult>,
    result: Option<WriteResult>,
}

impl PendingWrite {
    /// Whether the run is written or its save failed, without waiting.
    pub fn is_done(&mut self) -> bool {
        if self.result.is_none() {
            match self.receiver.try_recv() {
                Ok(result) => self.result = Some(result),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.result = Some(Err(lost())),
            }
        }
        self.result.is_some()
    }

    /// Waits for the run and returns its run id.
    pub fn wait(&mut self) -> WriteResult {
        if self.result.is_none() {
            self.result = Some(self.receiver.recv().unwrap_or_else(|_| Err(lost())));
        }
        self.result.clone().expect("set above")
    }
}

fn lost() -> String {
    "The background writer stopped without writing the run".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use compute_core::dem::Bounds;
    use compute_core::settings::SimSettings;
    use tempfile::TempDir;

    const CELLS: usize = 6;

    fn dem() -> Dem {
        Dem {
            width: 3,
            height: 2,
            bounds: Bounds {
                xmin: 0.0,
                xmax: 15.0,
                ymin: 0.0,
                ymax: 10.0,
            },
            data1d: vec![1000.0; CELLS],
            cell_size: 5.0,
            map_factor: 1.0,
            minimum_elevation: 1000.0,
            projection: "EPSG:2056".to_string(),
            ..Dem::default()
        }
    }

    fn run_to_save(output: &Arc<Output>, site: &str, value: f32) -> RunToSave {
        RunToSave {
            output: output.clone(),
            site: site.to_string(),
            scenario: "release".to_string(),
            dem: Arc::new(dem()),
            release_area: vec![1.0; CELLS].into(),
            outline: Some((vec![true; CELLS], "polygon".to_string())),
            run: Some(run_record(value).into()),
        }
    }

    fn run_record(value: f32) -> RunRecord {
        RunRecord {
            peak_flow_velocity: vec![value; CELLS],
            peak_flow_thickness: vec![value; CELLS],
            center_of_mass_x: vec![value; 4],
            center_of_mass_y: vec![value; 4],
            time: vec![value; 4],
            release_volume_m3: value,
            travel_length_2d: value,
            travel_length_3d: value,
            travel_vertical_drop: value,
            travel_angle: value,
            final_timestep: 4,
            simulated_time: value,
            number_particles: 1,
            stop_flags: 0,
            created_at: 1.0,
            label: format!("label-{value}"),
            settings: SimSettings::default(),
        }
    }

    fn output() -> (TempDir, Arc<Output>) {
        let tmp_dir = TempDir::new().unwrap();
        let path = tmp_dir.path().join("runs.zarr");
        let output = Output::new(path.to_str().unwrap()).unwrap();
        (tmp_dir, Arc::new(output))
    }

    #[test_log::test]
    fn test_runs_of_a_site_keep_their_order() {
        let (_tmp_dir, output) = output();
        let writer = BackgroundWriter::new(3, 1).unwrap();
        let mut pending: Vec<(String, f32, PendingWrite)> = Vec::new();
        for value in 0..6 {
            for site in ["a", "b", "c"] {
                let write = writer.submit(run_to_save(&output, site, value as f32));
                pending.push((site.to_string(), value as f32, write));
            }
        }
        for (_, value, write) in &mut pending {
            assert_eq!(
                write.wait(),
                Ok(Some(*value as u64)),
                "run ids follow the queue"
            );
        }
    }

    #[test_log::test]
    fn test_wait_and_drop_write_every_queued_run() {
        let (_tmp_dir, output) = output();
        let writer = BackgroundWriter::new(2, 4).unwrap();
        let mut first = writer.submit(run_to_save(&output, "a", 1.0));
        writer.wait();
        assert!(first.is_done());
        assert_eq!(first.wait(), Ok(Some(0)));

        // Dropped handles and a dropped writer still write the run.
        drop(writer.submit(run_to_save(&output, "a", 2.0)));
        drop(writer);
        let mut again = BackgroundWriter::new(1, 1)
            .unwrap()
            .submit(run_to_save(&output, "a", 3.0));
        assert_eq!(again.wait(), Ok(Some(2)));
    }

    #[test_log::test]
    fn test_a_failed_save_is_reported() {
        let (_tmp_dir, output) = output();
        let writer = BackgroundWriter::new(1, 1).unwrap();
        let mut bad = run_to_save(&output, "a", 1.0);
        bad.release_area = vec![1.0; CELLS - 1].into();
        let error = writer.submit(bad).wait().unwrap_err();
        assert!(error.contains("release_area"), "{error}");
        // The thread goes on with the next run.
        assert_eq!(
            writer.submit(run_to_save(&output, "a", 2.0)).wait(),
            Ok(Some(0))
        );
    }

    #[test_log::test]
    fn test_a_deferred_run_is_gathered_on_the_writer_thread() {
        let (_tmp_dir, output) = output();
        let writer = BackgroundWriter::new(1, 1).unwrap();
        let caller = std::thread::current().id();
        let deferred = RunToSave {
            run: Some(RunData::Deferred(Box::new(move || {
                assert_ne!(std::thread::current().id(), caller);
                Ok(vec![run_record(1.0)])
            }))),
            ..run_to_save(&output, "a", 0.0)
        };
        assert_eq!(writer.submit(deferred).wait(), Ok(Some(0)));

        let failed = RunToSave {
            run: Some(RunData::Deferred(Box::new(|| {
                Err("device lost".to_string())
            }))),
            ..run_to_save(&output, "a", 0.0)
        };
        let error = writer.submit(failed).wait().unwrap_err();
        assert!(error.contains("device lost"), "{error}");
        assert_eq!(
            writer.submit(run_to_save(&output, "a", 2.0)).wait(),
            Ok(Some(1)),
            "the failed run added none"
        );
    }

    #[test_log::test]
    fn test_inputs_are_written_ahead_of_the_runs_of_their_site() {
        let (tmp_dir, output) = output();
        let writer = BackgroundWriter::new(2, 2).unwrap();
        let inputs = RunToSave {
            run: None,
            ..run_to_save(&output, "a", 0.0)
        };
        let mut inputs = writer.submit(inputs);
        let mut run = writer.submit(run_to_save(&output, "a", 1.0));
        assert_eq!(inputs.wait(), Ok(None));
        assert_eq!(run.wait(), Ok(Some(0)), "the inputs added no run");
        let scenario = tmp_dir.path().join("runs.zarr").join("a").join("release");
        assert!(scenario.join("release_area").join("zarr.json").exists());
    }
}
