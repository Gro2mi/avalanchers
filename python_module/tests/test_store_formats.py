"""Readers see the same scenario whatever the store format.

``data/store_v<format>.zarr`` hold the same two runs written by the native
writer of that format (``write_reader_fixture`` in
``crates/data_processor/src/output.rs``): format 0.2.0 as one array per run
value, series and grid, 0.3.0 packs the run values into ``run_values`` and
0.4.0 also packs the series into ``trajectory`` and the grids into
``peak_flow``, with one file per chunk.
"""

import re
from pathlib import Path

import numpy as np
import pytest
import zarr
from avalanchers.output import (
    PEAK_FLOW,
    READABLE_FORMATS,
    RUN_VALUES,
    STORE_FORMAT,
    TRAJECTORY,
    AvalanchersOutput,
    AvalanchersScenario,
)

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).parents[2]


def scenario(format_version):
    path = str(DATA / f"store_v{format_version.replace('.', '_')}.zarr")
    output = AvalanchersOutput(path)
    assert output.avalanchers_format == format_version
    return AvalanchersScenario(path, "Chamonix", "Valley_A")


def comparable_attrs(attrs):
    # `_zarrs` is metadata the zarrs crate adds to every array it writes.
    return {key: value for key, value in attrs.items() if key != "_zarrs"}


def flags(attrs):
    """Stop flag name to bit, removed from ``attrs``."""
    return dict(zip(attrs.pop("flag_meanings").split(), attrs.pop("flag_masks")))


def test_formats_match_the_rust_writer():
    schema = (REPO / "crates/data_processor/src/store_schema.rs").read_text(
        encoding="utf-8"
    )
    written = re.search(r'pub const FORMAT_VERSION: &str = "([^"]+)"', schema).group(1)
    assert STORE_FORMAT == written
    assert set(READABLE_FORMATS) == {
        f.name[len("store_v") : -len(".zarr")].replace("_", ".")
        for f in DATA.glob("store_v*.zarr")
    }


def arrays(format_version):
    path = str(DATA / f"store_v{format_version.replace('.', '_')}.zarr")
    group = zarr.open_group(path, mode="r")["Chamonix/Valley_A"]
    return set(group.array_keys())


def test_new_stores_pack_the_run_values_and_series():
    old, packed_values, new = arrays("0.2.0"), arrays("0.3.0"), arrays(STORE_FORMAT)
    assert "friction_coefficient" in old and RUN_VALUES not in old
    assert RUN_VALUES in packed_values and "friction_coefficient" not in packed_values
    assert "center_of_mass_x" in packed_values and TRAJECTORY not in packed_values
    assert {RUN_VALUES, TRAJECTORY, PEAK_FLOW} <= new
    assert not {"friction_coefficient", "center_of_mass_x", "time", "peak_flow_velocity"} & new
    assert len(new) == 8 < len(packed_values) < 15 < len(old)


def test_new_stores_keep_a_chunk_in_one_file():
    scenario_dir = DATA / "store_v0_4_0.zarr" / "Chamonix" / "Valley_A"
    files = sorted(p.name for p in (scenario_dir / PEAK_FLOW).iterdir())
    assert files == ["c.0.0.0.0", "c.1.0.0.0", "zarr.json"]
    assert not any(p.is_dir() for p in (DATA / "store_v0_4_0.zarr").rglob("c"))


@pytest.mark.parametrize("older", ["0.2.0", "0.3.0"])
def test_every_format_reads_as_the_same_dataset(older):
    old = scenario(older).dataset
    new = scenario(STORE_FORMAT).dataset

    assert RUN_VALUES not in new and "value" not in new.dims
    assert TRAJECTORY not in new and "quantity" not in new.dims
    assert PEAK_FLOW not in new and "field" not in new.dims
    # Settings added after an older fixture was written are new run values.
    added = set(new.data_vars) - set(old.data_vars)
    assert set(old.data_vars) <= set(new.data_vars)
    assert all(new[name].dims == ("run",) for name in added), added
    assert set(new.coords) == set(old.coords)
    # Formats round the timestep dimension up to different chunk sizes; past
    # the last step every series is NaN.
    steps = min(old.sizes["timestep"], new.sizes["timestep"])
    for dataset in (old, new):
        assert np.isnan(dataset["time"].isel(timestep=slice(steps, None))).all()
    for name in old.variables:
        a, b = old[name], new[name]
        if "timestep" in a.dims:
            a, b = a.isel(timestep=slice(0, steps)), b.isel(timestep=slice(0, steps))
        assert a.dims == b.dims, name
        assert a.dtype == b.dtype, name
        np.testing.assert_array_equal(a.values, b.values, err_msg=name)
        a_attrs, b_attrs = comparable_attrs(a.attrs), comparable_attrs(b.attrs)
        if name == "stop_flags":
            # Flags added since keep the bits of the older ones.
            assert flags(a_attrs).items() <= flags(b_attrs).items()
        assert a_attrs == b_attrs, name

    assert new["created_at"].dtype.kind == "M"
    assert new["released_particles_per_cell"].dtype == np.uint32
    assert new["friction_coefficient"].values.tolist() == [0.25, 0.5]
    assert new["center_of_mass_x"].isel(timestep=slice(0, 5)).values.tolist() == [
        [0.25] * 5,
        [0.5] * 5,
    ]
    assert new["time"].attrs["units"] == "s"
    assert new["peak_flow_thickness"].isel(run=1).values.max() == 0.25
    assert new["peak_flow_velocity"].encoding["grid_mapping"] == "spatial_ref"
    assert "spatial_ref" in new.coords


@pytest.mark.parametrize("format_version", READABLE_FORMATS)
def test_labels_and_run_values_read_in_every_format(format_version):
    s = scenario(format_version)
    assert s.labels == ["cma_best", "predicted"]
    assert s.runs_labeled("predicted") == [1]
    friction = s.run_value("friction_coefficient")
    assert friction.dtype == np.float32 and friction.tolist() == [0.25, 0.5]
    assert s.run_value("final_timestep").dtype == np.uint32
    assert s.run_value("no_such_value") is None


def test_unknown_formats_are_rejected(tmp_path):
    root = zarr.open_group(str(tmp_path / "old.zarr"), mode="w")
    root.attrs["avalanchers_format"] = "0.1.0"
    with pytest.raises(ValueError, match="0.1.0"):
        AvalanchersOutput(str(tmp_path / "old.zarr"))
