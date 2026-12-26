from types import SimpleNamespace

import avalanchers
import numpy as np
import pytest

CELL_SIZE = 5.0
DENSITY = 200.0


def fake_sim(thickness, dem=None):
    """Object with the attributes main_deposit reads; vertical thickness in m."""
    thickness = np.asarray(thickness, dtype=float)
    dem = np.full(thickness.shape, 1000.0) if dem is None else dem
    ny, nx = thickness.shape
    return SimpleNamespace(
        dem=dem,
        grid_mass=(thickness * DENSITY * CELL_SIZE**2).ravel(),
        cell_size=CELL_SIZE,
        dem_bounds=[100.0, 100.0 + nx * CELL_SIZE, 200.0, 200.0 + ny * CELL_SIZE],
    )


def test_main_deposit_ignores_patches_and_thin_layers():
    h = np.zeros((8, 10))
    h[1, 1] = 1.0  # diagonal neighbors belong to one area
    h[2, 2] = 3.0
    h[6, 5:9] = 0.5  # more cells, less mass
    h[3:6, 3] = 0.1  # thin layer connecting the two
    deposit = avalanchers.main_deposit(fake_sim(h))
    assert sorted(zip(*np.nonzero(deposit["mask"]))) == [(1, 1), (2, 2)]
    # weighted mean of the cell centers (7.5, 7.5) and (12.5, 12.5)
    assert deposit["x"] == pytest.approx(100.0 + 11.25)
    assert deposit["y"] == pytest.approx(200.0 + 11.25)
    assert deposit["z"] == pytest.approx(1000.0)
    assert deposit["mass_fraction"] == pytest.approx(4.0 / h.sum())


def test_main_deposit_thickness_is_normal_to_the_bed():
    # 45 degrees: 0.3 m vertical are 0.21 m normal to the bed
    dem = np.arange(6) * CELL_SIZE + np.zeros((5, 1))
    sim = fake_sim(np.full((5, 6), 0.3), dem)
    assert avalanchers.main_deposit(sim, min_thickness=0.21)["mask"].all()
    with pytest.raises(ValueError, match="No cell"):
        avalanchers.main_deposit(sim, min_thickness=0.25)
