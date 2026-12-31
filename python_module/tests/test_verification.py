import math
import pathlib
import sys
from types import SimpleNamespace

import avalanchers
import numpy as np
import pytest

VERIFICATION = pathlib.Path(__file__).resolve().parents[2] / "verification"
sys.path.insert(0, str(VERIFICATION))


GRID_FLOW_MODELS = ["curvilinear", "terrain-following", "dampm-global-cartesian"]


def gather_grid(values, positions):
    q = positions / 5.0 - 0.5
    base = np.floor(q - 0.5).astype(int)
    gathered = np.zeros_like(positions)
    for i in range(3):
        for j in range(3):
            node = base + [i, j]
            distance = np.abs(q - node)
            weights = np.where(
                distance < 0.5, 0.75 - distance**2, 0.5 * (1.5 - distance) ** 2
            )
            gathered += (
                np.prod(weights, axis=1)[:, None] * values[node[:, 1], node[:, 0]]
            )
    return gathered


def first_step_dt(sim):
    """The time step the next run_n_steps(1) applies. The first step is not a
    fixed sqrt(2 cfl dx / (g cos 30)) any more: it is also limited by the
    gravity-wave speed of the release thickness (compute_core initial_dt),
    0.072 s instead of 0.243 s for the plane below. run_n_steps(0) prepares
    without stepping and reports it; the dt of a finished step is already the
    next one's."""
    return sim.run_n_steps(0).dt


def plane_simulation(angle, friction=0.0, **overrides):
    n = 64
    cell_size = 5.0
    y, x = np.mgrid[:n, :n]
    x = (x + 0.5) * cell_size
    y = (y + 0.5) * cell_size
    direction = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    slope = -math.tan(math.radians(35.0)) * direction
    dem = np.ascontiguousarray(
        (1000.0 + slope[0] * x + slope[1] * y).astype(np.float32)
    )
    release = np.zeros((n, n), dtype=np.float32)
    release[12:52, 12:52] = 1.0
    sim = avalanchers.PySimulation.new()
    sim.create(
        {
            "sim_model": "curvilinear",
            "friction_model": "coulomb",
            "friction_coefficient": friction,
            "density": 200.0,
            "released_particles_per_cell": 16,
            "max_steps": 200,
            "cfl": 0.05,
            "velocity_threshold": 0.0,
            "enable_curvature": False,
            "enable_particle_interaction": True,
            "particle_placement": "uniform-relaxed",
            **overrides,
        }
    )
    sim.set_dem_with_bounds(dem, cell_size, 0.0, n * cell_size, 0.0, n * cell_size, 1.0)
    sim.set_release_areas(release)
    sim.prepare()
    return sim, slope, direction


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0, 60.0, 90.0, 135.0, 225.0])
@pytest.mark.parametrize("friction", [0.0, 0.3])
def test_terrain_following_velocity_magnitude_is_the_true_speed(angle, friction):
    sim, _, direction = plane_simulation(angle, friction, sim_model="terrain-following")
    before = np.asarray(sim.particles_position_xy, dtype=np.float64)
    central = ((before > 100.0) & (before < 220.0)).all(axis=1)
    dt = first_step_dt(sim)
    sim.run_n_steps(1)
    velocity = np.asarray(sim.particles_velocity, dtype=np.float64)
    assert velocity.shape[1] == 2
    acceleration = 9.81 * (
        math.sin(math.radians(35.0)) - friction * math.cos(math.radians(35.0))
    )
    # no cos(35 deg) as in the horizontal projection of the curvilinear test below
    np.testing.assert_allclose(
        velocity[central].mean(axis=0), dt * acceleration * direction, atol=0.004
    )


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0, 60.0, 90.0, 135.0, 225.0])
@pytest.mark.parametrize("friction", [0.0, 0.3])
def test_curvilinear_plane_acceleration_is_rotation_invariant(angle, friction):
    sim, slope, direction = plane_simulation(angle, friction)
    before = np.asarray(sim.particles_position_xy, dtype=np.float64)
    central = ((before > 100.0) & (before < 220.0)).all(axis=1)
    dt = first_step_dt(sim)
    sim.run_n_steps(1)
    velocity = np.asarray(sim.particles_velocity, dtype=np.float64)
    after = np.asarray(sim.particles_position_xy, dtype=np.float64)
    np.testing.assert_allclose(after - before, velocity[:, :2] * dt, atol=2e-5)
    np.testing.assert_allclose(
        velocity[central, 2], velocity[central, :2] @ slope, rtol=0.002, atol=3e-5
    )
    acceleration = 9.81 * (
        math.sin(math.radians(35.0)) - friction * math.cos(math.radians(35.0))
    )
    expected = dt * acceleration * math.cos(math.radians(35.0)) * direction
    np.testing.assert_allclose(velocity[central, :2].mean(axis=0), expected, atol=0.003)
    physical_speed = np.linalg.norm(velocity[central], axis=1).mean()
    assert physical_speed == pytest.approx(dt * acceleration, abs=0.004)


def k_epsilon_plane_run(sim_model, friction_model, steps=40, **overrides):
    sim, _, _ = plane_simulation(
        0.0,
        sim_model=sim_model,
        friction_model=friction_model,
        friction_coefficient=0.2,
        drag_coefficient=500.0,
        velocity_threshold=0.1,
        **overrides,
    )
    sim.run_n_steps(steps)
    return np.asarray(sim.particles_velocity, dtype=np.float64)


@pytest.mark.parametrize("sim_model", GRID_FLOW_MODELS)
def test_k_epsilon_without_contact_production_is_voellmy(sim_model):
    """With alpha_c = 0 the equilibrium k-epsilon friction is exactly Voellmy
    (the mixing length is l = h sqrt(g / xi)) whatever c_mu, so whole runs
    agree to float rounding; with alpha_c = 1 the Coulomb work agitates the
    flow and the extra fluctuation stress slows it down. Single particles
    differ between two identical runs (the order of the GPU atomic sums is not
    fixed), so the runs are compared by their mean velocity and speed."""

    def speed(velocity):
        return np.linalg.norm(velocity, axis=1).mean()

    voellmy = k_epsilon_plane_run(sim_model, "voellmy")
    for c_mu in (0.09, 0.05):
        k_epsilon = k_epsilon_plane_run(
            sim_model,
            "k-epsilon",
            k_epsilon_c_mu=c_mu,
            k_epsilon_contact_production=0.0,
        )
        np.testing.assert_allclose(
            k_epsilon.mean(axis=0), voellmy.mean(axis=0), rtol=1e-4, atol=1e-5
        )
        assert speed(k_epsilon) == pytest.approx(speed(voellmy), rel=1e-5)
    agitated = k_epsilon_plane_run(
        sim_model, "k-epsilon", k_epsilon_contact_production=1.0
    )
    assert speed(agitated) < 0.99 * speed(voellmy)


def test_k_epsilon_calibration_parameters():
    for name in ("K-Eps", "k-epsilon", 6):
        params = avalanchers.calibration_parameters({"friction_model": name})
        assert params["friction_model"] == "k-epsilon"
    assert params["k_epsilon_c_mu"] == 0.09
    assert params["k_epsilon_contact_production"] == 0.0


@pytest.mark.parametrize("angle", [0.0, 45.0, 135.0])
def test_curvilinear_pressure_uses_normal_thickness_and_full_metric(angle):
    sim, slope, _ = plane_simulation(angle)
    before = np.asarray(sim.particles_position_xy, dtype=np.float64)
    dt = first_step_dt(sim)
    sim.run_n_steps(1)
    mass = np.asarray(sim.grid_mass, dtype=np.float64).reshape((64, 64))
    jac = np.asarray(sim.terrain_geometry_z, dtype=np.float64)
    # The terrain kernel leaves the excluded outermost cells uninitialized.
    jac = np.pad(jac[1:-1, 1:-1], 1, mode="edge")
    h = mass / (200.0 * 5.0**2 * jac)
    grad = np.zeros((64, 64, 2))
    grad[:, 1:-1, 0] = (h[:, 2:] - h[:, :-2]) / 10.0
    grad[1:-1, :, 1] = (h[2:, :] - h[:-2, :]) / 10.0
    inverse_grad = grad - slope * np.sum(grad * slope, axis=2, keepdims=True) / (
        1.0 + slope @ slope
    )
    acceleration = (
        -9.81 * slope / (1.0 + slope @ slope) - 9.81 / jac[:, :, None] * inverse_grad
    )
    expected = gather_grid(acceleration, before)
    expected *= dt
    central = ((before > 100.0) & (before < 220.0)).all(axis=1)
    actual = np.asarray(sim.particles_velocity_xy, dtype=np.float64)
    np.testing.assert_allclose(actual[central], expected[central], atol=3e-5)


@pytest.mark.parametrize("normal_load_correction", [False, True])
def test_geometric_transport_is_independent_of_curvature_load_flag(
    normal_load_correction,
):
    sim, _, _ = plane_simulation(
        0.0, enable_particle_interaction=False, enable_curvature=normal_load_correction
    )
    _, x = np.mgrid[:64, :64]
    x = (x + 0.5) * 5.0
    dem = np.ascontiguousarray(
        (1000.0 - math.tan(math.radians(35.0)) * x + 0.005 * (x - 160.0) ** 2).astype(
            np.float32
        )
    )
    release = np.zeros((64, 64), dtype=np.float32)
    release[12:52, 12:52] = 1.0
    sim.set_dem_with_bounds(dem, 5.0, 0.0, 320.0, 0.0, 320.0, 1.0)
    sim.set_release_areas(release)
    sim.prepare()
    info = sim.run_n_steps(1)
    used_dt = info.dt
    before = np.asarray(sim.particles_position_xy, dtype=np.float64)
    sim.run_n_steps(1)
    mass = np.asarray(sim.grid_mass, dtype=np.float64).reshape((64, 64))
    momentum = np.asarray(sim.grid_momentum, dtype=np.float64).reshape((64, 64, 2))
    node_velocity = momentum / (mass[:, :, None] + 1e-6)
    node_velocity[mass < 0.01] = 0.0
    dem = dem.astype(np.float64)
    slope = np.stack(np.gradient(dem, 5.0)[::-1], axis=2)
    hessian_xx = np.zeros((64, 64))
    hessian_xx[:, 1:-1] = (dem[:, 2:] - 2.0 * dem[:, 1:-1] + dem[:, :-2]) / 25.0
    jac_squared = 1.0 + np.sum(slope**2, axis=2)
    normal_acceleration = hessian_xx * node_velocity[:, :, 0] ** 2
    acceleration = -slope * ((9.81 + normal_acceleration) / jac_squared)[:, :, None]
    expected = gather_grid(node_velocity + used_dt * acceleration, before)
    central = ((before > 100.0) & (before < 220.0)).all(axis=1)
    actual = np.asarray(sim.particles_velocity_xy, dtype=np.float64)
    np.testing.assert_allclose(actual[central], expected[central], atol=3e-5)


def test_curvilinear_elapsed_time_uses_executed_timestep():
    sim, _, _ = plane_simulation(45.0)
    info = sim.run_n_steps(0)
    for _ in range(3):
        before = np.asarray(sim.particles_position_xy, dtype=np.float64)
        start_time, used_dt = info.elapsed_time, info.dt
        info = sim.run_n_steps(1)
        assert info.grid_elapsed_time == pytest.approx(start_time)
        assert info["grid_elapsed_time"] == info.grid_elapsed_time
        assert info.elapsed_time - start_time == pytest.approx(used_dt, abs=1e-7)
        after = np.asarray(sim.particles_position_xy, dtype=np.float64)
        velocity = np.asarray(sim.particles_velocity_xy, dtype=np.float64)
        np.testing.assert_allclose(after - before, velocity * used_dt, atol=2e-5)


@pytest.mark.slow
@pytest.mark.parametrize("angle", [0.0, 45.0, 135.0, 270.0])
def test_release_mean_terrain_on_a_plane(angle):
    sim, slope, direction = plane_simulation(angle)
    # the release covers cells 12..52, centred at 160 m in x and y
    assert sim.release_mean_elevation == pytest.approx(
        1000.0 + 160.0 * slope.sum(), abs=0.01
    )
    assert sim.release_mean_slope_angle == pytest.approx(35.0, abs=0.01)
    assert sim.release_max_slope_angle == pytest.approx(35.0, abs=0.01)
    # the plane falls along direction, which is the way it faces
    facing = (90.0 - math.degrees(math.atan2(direction[1], direction[0]))) % 360.0
    difference = (sim.release_mean_aspect - facing + 180.0) % 360.0 - 180.0
    assert difference == pytest.approx(0.0, abs=0.01)


def test_stopped_batch_preserves_last_grid_snapshot():
    # a 2-cell no-new-cells travel gives a 40-step window at CFL 0.05
    sim, _, _ = plane_simulation(0.0, friction=10.0, no_new_cells_travel=2.0)
    info = sim.run_n_steps(100)
    assert info.flags & (1 << 31)
    mass = np.asarray(sim.grid_mass, dtype=np.float64).sum()
    assert mass == pytest.approx(np.asarray(sim.particles_mass).sum(), rel=0.01)
    final_time = info.elapsed_time
    assert sim.run_n_steps(1).elapsed_time == final_time


SIM_STOPPED = 1 << 31
SIM_NO_NEW_CELLS = 1 << 29
SIM_AT_REST = 1 << 28


def test_no_new_cells_stops_after_one_window():
    # a 2-cell travel gives a 40-step window at CFL 0.05; the release cannot
    # move, so the run stops once the initial slots have left the window
    sim, _, _ = plane_simulation(0.0, friction=10.0, no_new_cells_travel=2.0)
    info = sim.run_n_steps(200)
    assert info.flags & SIM_STOPPED
    assert info.flags & SIM_NO_NEW_CELLS
    assert 40 <= info.timestep <= 41


SIM_MAX_TIME = 1 << 26


def test_max_time_ends_the_run_on_time():
    sim, _, _ = plane_simulation(
        45.0, max_time=2.5, max_steps=100_000, no_new_cells_travel=0.0
    )
    sim.run()
    info = sim.sim_info
    assert info.flags & SIM_STOPPED
    assert info.flags & SIM_MAX_TIME
    assert info.elapsed_time == pytest.approx(2.5, abs=1e-4)
    # the peak fields of a run ended by max_time can be read back
    assert sim.peak_flow_thickness.max() > 0.0


@pytest.mark.parametrize("travel", [0.0, -1.0])
def test_no_new_cells_disabled_by_non_positive_travel(travel):
    sim, _, _ = plane_simulation(0.0, friction=10.0, no_new_cells_travel=travel)
    info = sim.run_n_steps(200)
    assert not info.flags & SIM_NO_NEW_CELLS
    assert info.timestep == 200


# Tests that follow particles by index need a fixed particle order: on the
# integer-atomic grid the global model sorts its particles and physically
# reorders them every few sorts, so an index names another particle after it.
# The timestep data keeps the order (it tracks a fixed particle index) and
# still runs the sorted P2G.
FIXED_PARTICLE_ORDER = {"enable_timestep_data": True}


def rest_simulation(dem, release, **overrides):
    sim = avalanchers.PySimulation.new()
    sim.create(
        {
            "sim_model": "curvilinear",
            "friction_model": "coulomb",
            "friction_coefficient": 0.4,
            "density": 200.0,
            "released_particles_per_cell": 16,
            "max_steps": 3000,
            "cfl": 0.05,
            "velocity_threshold": 0.1,
            "enable_curvature": False,
            "enable_particle_interaction": True,
            "particle_placement": "uniform-relaxed",
            **overrides,
        }
    )
    sim.set_dem_with_bounds(
        np.ascontiguousarray(dem.astype(np.float32)), 5.0, 0.0, 320.0, 0.0, 320.0, 1.0
    )
    sim.set_release_areas(np.ascontiguousarray(release.astype(np.float32)))
    sim.prepare()
    return sim


def run_until_stopped(sim, max_batches=30):
    for _ in range(max_batches):
        info = sim.run_n_steps(100)
        if info.flags & SIM_STOPPED:
            break
    return info


@pytest.mark.slow
@pytest.mark.parametrize("sim_model", GRID_FLOW_MODELS)
@pytest.mark.parametrize("threshold", [0.0, 0.1])
def test_frictionless_flat_heap_keeps_spreading_with_resting(threshold, sim_model):
    sim, _, _ = plane_simulation(0.0, velocity_threshold=threshold, sim_model=sim_model)
    y, x = np.mgrid[:64, :64]
    x, y = (x + 0.5) * 5.0, (y + 0.5) * 5.0
    release = np.ascontiguousarray(
        np.maximum(
            1.0 - ((x - 160.0) / 50.0) ** 2 - ((y - 160.0) / 50.0) ** 2, 0.0
        ).astype(np.float32)
    )
    sim.set_dem_with_bounds(
        np.zeros((64, 64), dtype=np.float32), 5.0, 0.0, 320.0, 0.0, 320.0, 1.0
    )
    sim.set_release_areas(release)
    sim.prepare()
    before = np.asarray(sim.particles_position_xy, dtype=np.float64)
    initial_radius = np.sqrt(np.mean(np.sum((before - 160.0) ** 2, axis=1)))
    info = sim.run_n_steps(100)
    after = np.asarray(sim.particles_position_xy, dtype=np.float64)
    final_radius = np.sqrt(np.mean(np.sum((after - 160.0) ** 2, axis=1)))
    # without friction, slow pressure-driven spreading must not freeze
    assert not info.flags & SIM_STOPPED
    assert final_radius > initial_radius + 1.0


@pytest.mark.slow
@pytest.mark.parametrize("cfl", [0.05, 0.2])
@pytest.mark.parametrize("angle, slides", [(15.0, False), (30.0, True)])
@pytest.mark.parametrize("sim_model", GRID_FLOW_MODELS)
def test_coulomb_static_friction_holds_block_below_yield(angle, slides, cfl, sim_model):
    x = (np.mgrid[:64, :64][1] + 0.5) * 5.0
    release = np.zeros((64, 64))
    release[24:40, 24:40] = 1.0
    sim = rest_simulation(
        1000.0 - math.tan(math.radians(angle)) * x,
        release,
        cfl=cfl,
        enable_particle_interaction=False,
        sim_model=sim_model,
        **FIXED_PARTICLE_ORDER,
    )
    before = np.asarray(sim.particles_position_xy, dtype=np.float64)
    info = sim.run_n_steps(50)
    displacement = np.linalg.norm(
        np.asarray(sim.particles_position_xy) - before, axis=1
    )
    if slides:
        assert displacement.min() > 1.0
        assert not info.flags & SIM_STOPPED
    else:
        # tan(15 deg) < mu: no creep at any timestep, rest after REST_STEPS
        assert displacement.max() == 0.0
        assert info.flags & SIM_AT_REST
        assert info.timestep >= 19


@pytest.mark.slow
@pytest.mark.parametrize("sim_model", GRID_FLOW_MODELS)
def test_coulomb_heap_comes_to_rest(sim_model):
    y, x = np.mgrid[:64, :64]
    x, y = (x + 0.5) * 5.0, (y + 0.5) * 5.0
    release = np.maximum(
        20.0 * (1.0 - ((x - 160.0) / 30.0) ** 2 - ((y - 160.0) / 30.0) ** 2), 0.0
    )
    sim = rest_simulation(np.zeros((64, 64)), release, cfl=0.3, sim_model=sim_model)
    before = np.asarray(sim.particles_position_xy, dtype=np.float64)
    initial_radius = np.sqrt(np.mean(np.sum((before - 160.0) ** 2, axis=1)))
    info = run_until_stopped(sim)
    after = np.asarray(sim.particles_position_xy, dtype=np.float64)
    final_radius = np.sqrt(np.mean(np.sum((after - 160.0) ** 2, axis=1)))
    speed = np.linalg.norm(np.asarray(sim.particles_velocity_xy), axis=1)
    assert info.flags & SIM_AT_REST
    assert final_radius > initial_radius + 5.0
    assert np.mean(speed > 0.1) <= 0.01


@pytest.mark.slow
@pytest.mark.parametrize("sim_model", GRID_FLOW_MODELS)
def test_resting_deposit_is_remobilised_by_incoming_flow(sim_model):
    x = (np.mgrid[:64, :64][1] + 0.5) * 5.0
    dem = np.where(x < 150.0, (150.0 - x) * math.tan(math.radians(35.0)), 0.0)
    release = np.zeros((64, 64))
    release[24:40, 4:14] = 3.0
    release[24:40, 36:44] = 0.5
    sim = rest_simulation(
        dem, release, cfl=0.2, sim_model=sim_model, **FIXED_PARTICLE_ORDER
    )
    before = np.asarray(sim.particles_position_xy, dtype=np.float64)
    deposit = before[:, 0] > 175.0
    sim.run_n_steps(100)
    displacement = np.linalg.norm(
        np.asarray(sim.particles_position_xy) - before, axis=1
    )
    assert displacement[deposit].max() == 0.0
    run_until_stopped(sim)
    displacement = np.linalg.norm(
        np.asarray(sim.particles_position_xy) - before, axis=1
    )
    assert displacement[deposit].mean() > 5.0


@pytest.mark.slow
@pytest.mark.parametrize("sim_model", GRID_FLOW_MODELS)
def test_gully_walls_add_confinement_friction(sim_model):
    import run_gully_test as gully
    from similarity_solution_test import SURFACE_VELOCITY_MODELS

    cfg = gully.GULLY_TEST_CFG
    slope = cfg["slide_slope"]
    dem, release, bounds = gully.v_channel(cfg, slope)
    speed = {}
    for length in (0.0, 16.0):
        settings = dict(
            gully.SETTINGS, sim_model=sim_model, reference_surface_length=length
        )
        series = gully.run(dem, release, bounds, cfg, settings, t_end=3.0)
        speed[length] = gully.along_slope(
            series, slope, sim_model in SURFACE_VELOCITY_MODELS
        )[-1]
    _, a_wedge, _ = gully.wedge_limits(
        cfg, slope, gully.SETTINGS["friction_coefficient"]
    )
    # walls inclined against the reference surface press with the snow beside them
    assert speed[16.0] < speed[0.0]
    # but cannot hold the flow back more than an ideal K = 1 wedge
    assert speed[16.0] > 0.9 * a_wedge * 3.0


@pytest.mark.parametrize(
    "error, final_time, expected",
    [
        (0.15, 20.0, "passed"),
        (0.1501, 20.0, "failed"),
        (float("nan"), 20.0, "failed"),
        (0.10, 19.9, "failed"),
    ],
)
def test_verification_guardrails_check_errors_and_end_time(error, final_time, expected):
    import run_all_tests

    args = SimpleNamespace(sim_model="curvilinear", friction_model=None, quick=False)
    ret = (
        {"t": np.array([5.0, final_time])},
        {"h_l2rel": np.array([0.08, error]), "vh_l2rel": np.array([0.1, 0.2])},
    )
    assert run_all_tests._assessment("similarity_solution", ret, args)[0] == expected


def test_curvature_reference_reduces_to_alpha_line_without_normal_load():
    from curvature_test import ParabolicBed, analytical_runout, kinetic_height

    bed = ParabolicBed(1000.0, 0.0, 0.001, 2000.0)
    x = np.array([0.0, 100.0, 300.0, 600.0])
    mu = 0.6
    w = kinetic_height(bed, 0.0, x, mu, False)
    np.testing.assert_allclose(
        bed.elevation(x) + w, bed.elevation(0.0) - mu * x, atol=1e-12
    )
    assert analytical_runout(bed, 0.0, mu, False)["horizontal_runout"] == pytest.approx(
        800.0
    )
    # On the flat continuation, no-curvature runout follows the same alpha line.
    assert analytical_runout(bed, 0.0, 0.4, False)[
        "horizontal_runout"
    ] == pytest.approx(1250.0)


@pytest.mark.parametrize("mu", [0.2, 0.4, 0.6])
def test_curvature_integrating_factor_matches_independent_ode(mu):
    from curvature_test import ParabolicBed, analytical_runout, kinetic_height
    from scipy.integrate import solve_ivp

    bed = ParabolicBed(1000.0, 0.0, 0.001, 3000.0)
    solution = analytical_runout(bed, 0.0, mu, True)
    end = solution["stop_x"]
    x = np.linspace(0.0, end, 101)

    def derivative(position, height):
        slope = float(bed.slope(position))
        return [
            -slope
            - mu
            - 2.0 * mu * bed.second_derivative / (1.0 + slope * slope) * height[0]
        ]

    curved_end = min(end, bed.vertex_x)
    numerical = solve_ivp(
        derivative,
        (0.0, curved_end),
        [0.0],
        dense_output=True,
        rtol=1e-10,
        atol=1e-10,
        max_step=5.0,
    )
    assert numerical.success
    independent = numerical.sol(np.minimum(x, curved_end))[0]
    if end > curved_end:
        flat = solve_ivp(
            lambda position, height: [-mu],
            (curved_end, end),
            numerical.y[:, -1],
            dense_output=True,
            rtol=1e-10,
            atol=1e-10,
        )
        assert flat.success
        independent[x > curved_end] = flat.sol(x[x > curved_end])[0]
    reference = kinetic_height(bed, 0.0, x, mu, True)
    np.testing.assert_allclose(reference, independent, atol=2e-7)
    assert reference[-1] == pytest.approx(0.0, abs=1e-8)
    assert np.all(reference[1:-1] > 0.0)
    assert solution["surface_runout"] > solution["horizontal_runout"]
    uncorrected = analytical_runout(bed, 0.0, mu, False)
    assert solution["horizontal_runout"] < uncorrected["horizontal_runout"]


def test_curvature_reference_rejects_non_sliding_release():
    from curvature_test import ParabolicBed, analytical_runout

    with pytest.raises(ValueError, match="initial slope"):
        analytical_runout(ParabolicBed(1000.0, 0.0, 0.001, 2000.0), 800.0, 0.4)


@pytest.mark.slow
def test_curvature_gpu_runout_and_energy_match_analytical_solution():
    import run_all_tests
    import run_curvature_test

    result = run_curvature_test.run_simulation(dict(run_curvature_test.SETTINGS))
    args = SimpleNamespace(
        sim_model="curvilinear", friction_model="coulomb", quick=False
    )
    status, failures = run_all_tests._assessment("curvature", result, args)
    assert status == "passed", failures
    # An omitted load correction cannot pass by matching the ordinary alpha line.
    result["uncorrected_energy_rmse"] = result["cases"][True]["result"]["energy_rmse"]
    status, failures = run_all_tests._assessment("curvature", result, args)
    assert status == "failed"
    assert any("halve the energy error" in failure for failure in failures)


@pytest.mark.parametrize(
    "model, friction", [("mpmdac", None), ("curvilinear", "voellmy")]
)
def test_curvature_benchmark_explicitly_skips_other_comparison_models(
    tmp_path, model, friction
):
    import run_all_tests

    args = SimpleNamespace(sim_model=model, friction_model=friction, quick=False)
    result, output, error = run_all_tests.run_curvature_test(tmp_path, args)
    assert result is None
    assert error is None
    assert "skipped" in output
    assert run_all_tests._assessment("curvature", result, args)[0] == "comparison"
    assert "skipped" in run_all_tests._headline("curvature", result)


def forest_plane_run(cover_value, **overrides):
    """3D model on a 35 degree plane running out onto a flat; a forest band
    of cover_value (None: no forest) covers the foot of the slope."""
    nx, ny, cell_size = 120, 40, 5.0
    x = (np.arange(nx) + 0.5) * cell_size
    xx = np.tile(x, (ny, 1))
    slope_end = 300.0
    dem = (
        np.where(xx < slope_end, (slope_end - xx) * math.tan(math.radians(35.0)), 0.0)
        + 1000.0
    )
    release = np.zeros((ny, nx), dtype=np.float32)
    release[12:28, 4:20] = 1.5
    sim = avalanchers.PySimulation.new()
    sim.create(
        {
            "sim_model": "dampm-global-cartesian",
            "friction_model": "voellmy",
            "friction_coefficient": 0.3,
            "drag_coefficient": 2000.0,
            "density": 200.0,
            "released_particles_per_cell": 8,
            "max_steps": 4000,
            "momentum_stop_fraction": 0.01,
            **overrides,
        }
    )
    sim.set_dem_with_bounds(
        np.ascontiguousarray(dem.astype(np.float32)),
        cell_size,
        0.0,
        nx * cell_size,
        0.0,
        ny * cell_size,
        1.0,
    )
    sim.set_release_areas(release)
    cover = None
    if cover_value is not None:
        cover = np.where((xx >= 200.0) & (xx < 450.0), cover_value, 0.0).astype(
            np.float32
        )
        sim.set_forest_cover(np.ascontiguousarray(cover))
    sim.prepare()
    info = sim.run_n_steps(1)
    while not (info.flags & (1 << 31)) and sim.state != "Finished":
        info = sim.run_n_steps(200)
    peak_h = np.asarray(sim.peak_flow_thickness)
    columns = np.where((peak_h > 0.1).any(axis=0))[0]
    return float(x[columns.max()]), sim, cover


def test_forest_shortens_runout_and_zero_cover_is_inert():
    runout, sim, _ = forest_plane_run(None)
    assert sim.forest_cover is None and sim.forest_standing is None
    zero_runout, _, _ = forest_plane_run(0.0)
    forest_runout, forest_sim, cover = forest_plane_run(
        0.9, forest_modulus_of_rupture=1e12
    )
    assert zero_runout == runout
    assert forest_runout < runout - 20.0
    # the unbreakable forest keeps its cover; percent input is normalized
    np.testing.assert_allclose(forest_sim.forest_standing, cover)
    np.testing.assert_allclose(forest_sim.forest_cover, cover)


def test_forest_cover_in_percent_and_disabled_forest():
    runout, _, _ = forest_plane_run(None)
    disabled_runout, sim, _ = forest_plane_run(90.0, enable_forest=False)
    assert disabled_runout == runout
    assert sim.forest_standing is None
    _, sim, cover = forest_plane_run(90.0, forest_modulus_of_rupture=1e12)
    np.testing.assert_allclose(sim.forest_cover, cover / 100.0)
