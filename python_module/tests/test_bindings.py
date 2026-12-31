import avalanchers
import numpy as np
import pytest


def test_list_available_gpus_returns_strings():
    gpus = avalanchers.list_available_gpus()

    assert isinstance(gpus, list)
    assert all(isinstance(gpu, str) for gpu in gpus)


def test_pysettings_round_trip(tmp_path):
    settings = avalanchers.PySettings()
    settings.dem_path = "example/dem.tif"

    path = tmp_path / "settings.json"
    settings.to_json(str(path))

    loaded = avalanchers.PySettings.from_json(str(path))
    assert isinstance(loaded, avalanchers.PySettings)
    assert loaded.dem_path == "example/dem.tif"


def test_restore_initial_state_repeats_run():
    sim = avalanchers.PySimulation.new()
    sim.create_example("data/avaframe/avaParabola.png")
    sim.set_max_timesteps(5)
    sim.store_initial_state()
    assert sim.has_initial_state

    sim.run()
    first = sim.peak_flow_thickness.copy()

    sim.update_settings({"cfl": 0.5})
    sim.restore_initial_state()
    sim.run()
    changed = sim.peak_flow_thickness.copy()

    # Back to the default cfl the first run used.
    sim.update_settings({"cfl": avalanchers.CALIBRATION_PARAMETER_DEFAULTS["cfl"]})
    sim.restore_initial_state()
    sim.run()
    again = sim.peak_flow_thickness.copy()

    assert not np.array_equal(first, changed)
    np.testing.assert_allclose(first, again, atol=1e-3)
    with pytest.raises(RuntimeError, match="dem_path"):
        sim.update_settings({"dem_path": "other.tif"})


def test_simulation_binding_smoke():
    sim = avalanchers.PySimulation.new()
    sim.create_example("data/avaframe/avaParabola.png")
    sim.update_settings({"enable_timestep_data": True})
    sim.set_max_timesteps(3)
    sim.run()

    assert isinstance(sim.state, str)
    assert sim.cell_size > 0.0
    assert isinstance(sim.released_particles_per_cell, int)
    assert sim.released_particles_per_cell >= 0

    dem = sim.dem
    assert isinstance(dem, np.ndarray)
    assert dem.ndim == 2
    assert dem.shape[0] > 0 and dem.shape[1] > 0

    bounds = sim.dem_bounds
    assert isinstance(bounds, np.ndarray)
    assert bounds.shape == (4,)

    peak_velocity = sim.peak_velocity
    assert peak_velocity.shape == dem.shape
    assert peak_velocity.dtype == np.float32

    terrain_x = sim.terrain_geometry_x
    terrain_y = sim.terrain_geometry_y
    terrain_z = sim.terrain_geometry_z
    assert terrain_x.shape == dem.shape
    assert terrain_y.shape == dem.shape
    assert terrain_z.shape == dem.shape

    gravity_x = sim.gravity_x
    gravity_y = sim.gravity_y
    assert gravity_x.shape == dem.shape
    assert gravity_y.shape == dem.shape

    release_areas = sim.release_areas
    peak_flow_thickness = sim.peak_flow_thickness
    assert release_areas.shape == dem.shape
    assert peak_flow_thickness.shape == dem.shape

    timestep = sim.timestep_data
    assert hasattr(timestep, "velocity")
    assert hasattr(timestep, "position")
    assert hasattr(timestep, "dt")
    np_velocity = np.asarray(timestep.velocity)
    np_position = np.asarray(timestep.position)
    np_dt = np.asarray(timestep.dt)
    assert np_velocity.ndim == 2 and np_velocity.shape[1] == 3
    assert np_position.ndim == 2 and np_position.shape[1] == 3
    assert np_dt.ndim == 1

    assert isinstance(sim.elevation_threshold, (float, np.floating))
    assert sim.elevation_threshold >= 0.0

    positions = sim.particles_position
    velocities = sim.particles_velocity
    elevations = sim.particles_elevation
    stopped = sim.stopped

    assert positions.ndim == 2 and positions.shape[1] == 3
    # (n, 2) for terrain-following, which has no z velocity, else (n, 3)
    assert velocities.ndim == 2 and velocities.shape[1] in (2, 3)
    assert elevations.ndim == 1
    assert stopped.ndim == 1

    positions_xy = sim.particles_position_xy
    velocities_xy = sim.particles_velocity_xy

    assert positions_xy.ndim == 2 and positions_xy.shape[1] == 2
    assert velocities_xy.ndim == 2 and velocities_xy.shape[1] == 2

    # The fixed-size timestep buffer can contain trailing NaN records after a
    # short run, so only the populated prefix is required to be finite.
    assert np.all(np.isfinite(dem))
    assert np.all(np.isfinite(peak_velocity))
    assert np.all(np.isfinite(terrain_x))
    assert np.all(np.isfinite(terrain_y))
    assert np.all(np.isfinite(terrain_z))
    assert np.all(np.isfinite(gravity_x))
    assert np.all(np.isfinite(gravity_y))
    assert np.all(np.isfinite(release_areas))
    assert np.all(np.isfinite(peak_flow_thickness))
    populated = np.isfinite(np_dt)
    assert np.any(populated)
    assert np.all(np.isfinite(np_velocity[populated]))
    assert np.all(np.isfinite(np_position[populated]))
    assert np.all(np.isfinite(np_dt[populated]))


def test_simulation_run_n_steps():
    sim = avalanchers.PySimulation.new()
    sim.create_example("data/avaframe/avaParabola.png")

    initial = sim.run_n_steps(0)
    assert initial["timestep"] == 0
    assert initial["number_particles"] > 0
    assert isinstance(initial.timestep, int)
    assert isinstance(initial.dt, float)
    assert isinstance(initial.elapsed_time, float)
    assert isinstance(initial.number_particles, int)
    assert isinstance(initial.elevation_threshold, float)
    assert isinstance(initial.max_velocity, float)
    assert isinstance(initial.max_flow_thickness, float)
    assert isinstance(initial.flags, int)
    assert sim.state == "Running"

    advanced = sim.run_n_steps(1)
    assert advanced["timestep"] >= initial["timestep"]
    assert isinstance(advanced["dt"], float)
    assert isinstance(advanced["elapsed_time"], float)
    assert isinstance(advanced["flags"], int)


def test_simulation_setters_and_getters():
    sim = avalanchers.PySimulation.new()
    sim.create({"max_steps": 1, "enable_timestep_data": True})
    dem = np.linspace(1000.0, 1100.0, 36, dtype=np.float32).reshape(6, 6)
    release_areas = np.zeros_like(dem)
    release_areas[0, :2] = 1.0

    # Exercise all simulation configuration methods before the run.
    sim.set_dem(dem, 3.0)
    sim.set_dem_default(dem, 3.0)
    sim.set_dem_with_bounds(dem, 3.0, 10.0, 28.0, 20.0, 38.0, 1.0)
    sim.set_release_areas(release_areas)
    sim.set_max_timesteps(1)

    sim.run()

    expected_shape = dem.shape
    assert sim.state == "Finished"
    assert sim.cell_size == 3.0
    assert sim.released_particles_per_cell >= 0
    assert sim.dem.shape == expected_shape
    assert sim.dem_bounds.shape == (4,)
    np.testing.assert_allclose(sim.dem_bounds, [10.0, 28.0, 20.0, 38.0])
    # Without an outline every cell may release, so the ROI defaults to all True.
    roi = sim.roi
    assert roi.shape == expected_shape
    assert roi.dtype == np.bool_
    assert roi.all()
    with pytest.raises(ValueError, match="crown line not available"):
        _ = sim.crown_line
    with pytest.raises(ValueError, match="crown candidates not available"):
        _ = sim.crown_candidates
    with pytest.raises(ValueError, match="potential release areas not available"):
        _ = sim.potential_release_areas

    for value in (
        sim.peak_velocity,
        sim.terrain_geometry_x,
        sim.terrain_geometry_y,
        sim.terrain_geometry_z,
        sim.gravity_x,
        sim.gravity_y,
        sim.release_areas,
        sim.peak_flow_thickness,
    ):
        assert value.shape == expected_shape
        assert value.dtype == np.float32
        assert np.all(np.isfinite(value))

    timestep = sim.timestep_data
    assert np.asarray(timestep.velocity).ndim == 2
    assert np.asarray(timestep.position).ndim == 2
    assert np.asarray(timestep.dt).ndim == 1
    assert sim.elevation_threshold >= 0.0

    positions = sim.particles_position
    positions_xy = sim.particles_position_xy
    velocities = sim.particles_velocity
    velocities_xy = sim.particles_velocity_xy
    assert positions.shape[1] == 3
    assert positions_xy.shape[1] == 2
    # (n, 2) for terrain-following, which has no z velocity, else (n, 3)
    assert velocities.shape[1] in (2, 3)
    assert velocities_xy.shape[1] == 2
    np.testing.assert_array_equal(velocities[:, :2], velocities_xy)
    assert sim.particles_elevation.ndim == 1
    assert sim.stopped.ndim == 1

    # The default configuration disables biggest-blob tracking, but the
    # getters remain available and return the allocated trajectory records.
    assert sim.center_of_mass_x.ndim == 1
    assert sim.center_of_mass_y.ndim == 1
    assert sim.center_of_mass_z.ndim == 1


def test_evaluate_peak_flow_pressure_threshold():
    sim = avalanchers.PySimulation.new()
    sim.create_example("data/avaframe/avaParabola.png")
    density = 300.0
    sim.update_settings({"density": density})
    sim.set_max_timesteps(200)
    sim.run()
    thickness = np.asarray(sim.peak_flow_thickness).copy()
    velocity = np.asarray(sim.peak_velocity).copy()

    unthresholded = sim.evaluate(min_peak_flow_thickness=0.1)
    # rho * v^2 >= p is the same mask as v >= sqrt(p / rho)
    pressure = 0.5 * density * float(velocity.max()) ** 2
    by_pressure = sim.evaluate(
        min_peak_flow_thickness=0.1, min_peak_flow_pressure=pressure
    )
    by_velocity = sim.evaluate(
        min_peak_flow_thickness=0.1, min_peak_velocity=(pressure / density) ** 0.5
    )
    assert by_pressure.peak_velocity == by_velocity.peak_velocity
    assert by_pressure.intersection == by_velocity.intersection
    assert by_pressure.overshoot == by_velocity.overshoot
    assert by_pressure.peak_velocity <= unthresholded.peak_velocity

    # evaluation leaves the peak fields untouched
    np.testing.assert_array_equal(np.asarray(sim.peak_flow_thickness), thickness)
    np.testing.assert_array_equal(np.asarray(sim.peak_velocity), velocity)
    with pytest.raises(ValueError):
        sim.evaluate(min_peak_flow_pressure=-1.0)


def friction_map_simulation():
    sim = avalanchers.PySimulation.new()
    sim.create(
        {
            "sim_model": "dampm-global-cartesian",
            "friction_model": "voellmy",
            "friction_coefficient": 0.6,
            "drag_coefficient": 300.0,
            "velocity_threshold": 0.0,
            "no_new_cells_travel": 0.0,
            "max_time": 3.0,
            "max_steps": 100_000,
        }
    )
    n = 48
    _y, x = np.mgrid[:n, :n] * 5.0
    dem = np.ascontiguousarray(
        (1000.0 - np.tan(np.radians(30.0)) * x).astype(np.float32)
    )
    release = np.zeros((n, n), dtype=np.float32)
    release[20:28, 6:14] = 2.0
    sim.set_dem_with_bounds(dem, 5.0, 0.0, n * 5.0, 0.0, n * 5.0, 1.0)
    sim.set_release_areas(release)
    return sim, (n, n)


def test_friction_map_replaces_the_settings_per_cell():
    sim, shape = friction_map_simulation()
    sim.store_initial_state()
    sim.run()
    settings_run = sim.peak_flow_thickness.copy()

    # a uniform low-friction map reaches further than the settings
    sim, shape = friction_map_simulation()
    sim.set_friction_map(
        np.full(shape, 0.1, np.float32), np.full(shape, 4000.0, np.float32)
    )
    sim.store_initial_state()
    sim.run()
    low = sim.peak_flow_thickness.copy()
    assert (low > 0.01).sum() > (settings_run > 0.01).sum()

    # changing the map values keeps the stored state; NaN keeps the settings
    sim.set_friction_map(np.full(shape, np.nan, np.float32), None)
    assert sim.has_initial_state
    sim.restore_initial_state()
    sim.run()
    np.testing.assert_allclose(sim.peak_flow_thickness, settings_run, atol=1e-3)

    with pytest.raises(RuntimeError, match="does not match|cells"):
        sim.set_friction_map(np.zeros((3, 3), np.float32))
    with pytest.raises(RuntimeError, match="positive"):
        sim.set_friction_map(None, np.zeros(shape, np.float32))


def test_friction_map_needs_the_global_model():
    sim, shape = friction_map_simulation()
    sim.update_settings({"sim_model": "dampm-terrain-following"})
    sim.set_friction_map(np.full(shape, 0.3, np.float32))
    with pytest.raises(RuntimeError, match="friction map"):
        sim.prepare()


@pytest.mark.parametrize("integer_atomics", [True, False])
def test_active_tiles_match_the_whole_grid(integer_atomics):
    """The fixed-point grid sums in any order to the same bits, so the active
    tiles give exactly the whole grid's results. With float atomics the sums
    round in thread order, so they agree only within a tolerance (as in the
    Rust tests; GPUs without float atomics run the fixed-point grid)."""
    results = []
    for active_tiles in (True, False):
        sim, _ = friction_map_simulation()
        sim.update_settings(
            {"enable_active_tiles": active_tiles, "integer_atomics": integer_atomics}
        )
        sim.run()
        assert sim.active_tiles_enabled == active_tiles
        results.append((sim.peak_flow_thickness.copy(), sim.peak_velocity.copy()))
    (tiled_h, tiled_v), (whole_h, whole_v) = results
    assert (whole_h > 0.0).sum() > 20
    if integer_atomics:
        np.testing.assert_array_equal(tiled_h, whole_h)
        np.testing.assert_array_equal(tiled_v, whole_v)
    else:
        for tiled, whole in ((tiled_h, whole_h), (tiled_v, whole_v)):
            tolerance = 1e-3 * max(np.abs(whole).max(), np.abs(tiled).max(), 1.0)
            np.testing.assert_allclose(tiled, whole, rtol=0.0, atol=tolerance)


def test_gpu_pass_times():
    sim, _ = friction_map_simulation()
    assert sim.gpu_pass_times == {}
    try:
        sim.update_settings({"profile_gpu_passes": True})
    except RuntimeError as error:
        pytest.skip(f"no timestamp queries: {error}")
    sim.run()
    times = sim.gpu_pass_times
    assert {"mark_active_tiles", "reset_grid", "p2g", "grid_physics", "g2p"} <= set(
        times
    )
    assert all(ms >= 0.0 and count > 0 for ms, count in times.values())
    sim.reset_gpu_pass_times()
    assert sim.gpu_pass_times == {}


def test_ensemble_members_match_single_runs():
    mus = [0.6, 0.3, 0.15]
    xis = [300.0, 1000.0, float("nan")]
    sim, shape = friction_map_simulation()
    # only the integer grid repeats bit for bit
    sim.update_settings({"integer_atomics": True, "enable_center_of_mass": True})
    sim.store_initial_state()
    singles = []
    for mu, xi in zip(mus, xis):
        drag = 300.0 if np.isnan(xi) else xi
        sim.update_settings({"friction_coefficient": mu, "drag_coefficient": drag})
        sim.restore_initial_state()
        sim.run()
        singles.append(
            (
                sim.peak_flow_thickness.copy(),
                sim.peak_velocity.copy(),
                sim.sim_info["timestep"],
                sim.run_summary(),
                len(sim.particles_mass),
            )
        )

    # the NaN drag of the last member keeps the setting
    sim.update_settings({"friction_coefficient": 0.6, "drag_coefficient": 300.0})
    sim.set_ensemble(friction_coefficient=mus, drag_coefficient=xis)
    assert sim.ensemble_size == 3
    sim.restore_initial_state()
    sim.run()
    thickness = sim.ensemble_peak_flow_thickness
    velocity = sim.ensemble_peak_velocity
    assert thickness.shape == (3, *shape)
    assert [info["timestep"] for info in sim.ensemble_sim_info] == [
        steps for _, _, steps, _, _ in singles
    ]
    for k, (h, v, steps, summary, particles) in enumerate(singles):
        member = sim.member(k)
        assert member.index == k
        assert member.friction_coefficient == pytest.approx(mus[k])
        np.testing.assert_array_equal(member.peak_flow_thickness, h)
        np.testing.assert_array_equal(member.peak_velocity, v)
        np.testing.assert_array_equal(thickness[k], h)
        np.testing.assert_array_equal(velocity[k], v)
        assert member.sim_info["timestep"] == steps
        assert member.run_summary() == summary
        assert member.particles_position_xy.shape == (particles, 2)
        assert member.particles_mass.shape == (particles,)
    assert sim.member(2).drag_coefficient == 300.0
    assert (thickness[2] > 0.01).sum() > (thickness[0] > 0.01).sum()

    # the single-run getters refuse an ensemble
    for getter in ("peak_flow_thickness", "sim_info", "particles_mass"):
        with pytest.raises(RuntimeError, match="ensemble"):
            getattr(sim, getter)
    with pytest.raises(RuntimeError, match="ensemble"):
        sim.run_summary()
    with pytest.raises(IndexError):
        sim.member(3)

    # another ensemble size reuses the stored state, then single runs again
    sim.set_ensemble(friction_coefficient=[mus[0]])
    sim.restore_initial_state()
    sim.run()
    np.testing.assert_array_equal(sim.member(0).peak_flow_thickness, singles[0][0])
    sim.set_ensemble()
    assert sim.ensemble_size == 1
    sim.restore_initial_state()
    sim.run()
    np.testing.assert_array_equal(sim.peak_flow_thickness, singles[0][0])


def test_ensemble_save_stores_every_member(tmp_path):
    """save_ensemble stores each member as a run, in member order and with its
    friction parameters, the same as a save per member; in the background
    too."""
    mus = [0.6, 0.3, 0.15]
    sim, _shape = friction_map_simulation()
    sim.store_initial_state()
    sim.set_ensemble(friction_coefficient=mus)
    sim.restore_initial_state()
    sim.run()
    thickness = sim.ensemble_peak_flow_thickness
    velocity = sim.ensemble_peak_velocity
    store = str(tmp_path / "ensemble.zarr")

    with pytest.raises(RuntimeError, match="labels"):
        sim.save_ensemble(store, labels=["a"])
    saved = sim.save_ensemble(store, labels=["a", "b", "a"])
    assert saved["runs"] == [0, 1, 2]
    pending = sim.save_ensemble_in_background(store)
    assert repr(pending).startswith("PendingEnsembleSave")
    assert pending.result()["runs"] == [3, 4, 5]
    member = sim.member(1).save(str(tmp_path / "member.zarr"), label="b")

    scenario = avalanchers.AvalanchersOutput(store).scenario(
        saved["site"], saved["scenario"]
    )
    assert (saved["site"], saved["scenario"]) == (member["site"], member["scenario"])
    assert scenario.number_of_runs == 6
    assert scenario.labels == ["a", "b", "a", "", "", ""]
    np.testing.assert_allclose(scenario.run_value("friction_coefficient"), mus * 2)
    ds = scenario.dataset
    north_first = ds["y"].values[0] > ds["y"].values[-1]
    for run in range(6):
        for name, fields in (
            ("peak_flow_thickness", thickness),
            ("peak_flow_velocity", velocity),
        ):
            stored = ds[name].isel(run=run).values
            if north_first:
                stored = stored[::-1]
            # the store keeps float16
            np.testing.assert_array_equal(
                stored, fields[run % 3].astype(np.float16), f"{name} of run {run}"
            )
    single = avalanchers.AvalanchersOutput(str(tmp_path / "member.zarr")).scenario(
        member["site"], member["scenario"]
    )
    np.testing.assert_array_equal(
        single.dataset["peak_flow_thickness"].isel(run=0).values,
        ds["peak_flow_thickness"].isel(run=1).values,
    )


def test_ensemble_rejects_what_it_does_not_support():
    sim, _ = friction_map_simulation()
    with pytest.raises(ValueError, match="members"):
        sim.set_ensemble(friction_coefficient=[0.2, 0.3], drag_coefficient=[500.0])
    with pytest.raises(RuntimeError, match="positive"):
        sim.set_ensemble(drag_coefficient=[0.0, 500.0])
    with pytest.raises(RuntimeError, match="entrainment"):
        sim.update_settings({"enable_entrainment": True})
        sim.set_ensemble(friction_coefficient=[0.2, 0.3])
    sim.update_settings({"enable_entrainment": False})
    # a member's friction parameters only apply to the global model
    sim.set_ensemble(friction_coefficient=[0.2])
    sim.update_settings({"sim_model": "dampm-terrain-following"})
    with pytest.raises(RuntimeError, match="DAMPM global"):
        sim.prepare()
        sim.run()
    with pytest.raises(RuntimeError, match="DAMPM global"):
        sim.set_ensemble(friction_coefficient=[0.2])
    sim.set_ensemble()
    sim.run()
