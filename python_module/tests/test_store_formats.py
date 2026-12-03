"""Readers see the same scenario whatever the store format.

``data/store_v<format>.zarr`` hold the same two runs written by the native
writer of that format (``write_reader_fixture`` in
``crates/data_processor/src/output.rs``): format 0.2.0 as one array per run
value, 0.3.0 as the single ``run_values`` array.
"""

import re
from pathlib import Path

import numpy as np
import pytest
import zarr
from avalanchers.output import (
    READABLE_FORMATS,
    RUN_VALUES,
    STORE_FORMAT,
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


def test_new_stores_pack_the_run_values():
    old = zarr.open_group(str(DATA / "store_v0_2_0.zarr"), mode="r")[
        "Chamonix/Valley_A"
    ]
    new = zarr.open_group(str(DATA / "store_v0_3_0.zarr"), mode="r")[
        "Chamonix/Valley_A"
    ]
    assert "friction_coefficient" in old and RUN_VALUES not in old
    assert RUN_VALUES in new and "friction_coefficient" not in new
    assert len(list(new.array_keys())) < 15 < len(list(old.array_keys()))


def test_every_format_reads_as_the_same_dataset():
    old = scenario("0.2.0").dataset
    new = scenario(STORE_FORMAT).dataset

    assert RUN_VALUES not in new and "value" not in new.dims
    assert set(new.data_vars) == set(old.data_vars)
    assert set(new.coords) == set(old.coords)
    for name in old.variables:
        a, b = old[name], new[name]
        assert a.dims == b.dims, name
        assert a.dtype == b.dtype, name
        np.testing.assert_array_equal(a.values, b.values, err_msg=name)
        assert comparable_attrs(a.attrs) == comparable_attrs(b.attrs), name

    assert new["created_at"].dtype.kind == "M"
    assert new["released_particles_per_cell"].dtype == np.uint32
    assert new["friction_coefficient"].values.tolist() == [0.25, 0.5]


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
