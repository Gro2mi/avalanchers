import numpy as np
import xarray as xr
import zarr

# Keep in sync with FORMAT_VERSION and READABLE_FORMATS in
# crates/data_processor/src/store_schema.rs. New stores are written as
# STORE_FORMAT; READABLE_FORMATS are read.
STORE_FORMAT = "0.4.0"
READABLE_FORMATS = ("0.2.0", "0.3.0", STORE_FORMAT)

# The (run, value) array of the per-run scalars (format 0.3.0); its attribute
# "values" describes column i: name, data_type and the variable attributes.
RUN_VALUES = "run_values"
# A uint32 run value without data (NaN in run_values).
NO_DATA_U32 = np.iinfo(np.uint32).max
# The (run, quantity, timestep) array of the center-of-mass track (format
# 0.4.0); its attribute "quantities" describes row i: name and the variable
# attributes.
TRAJECTORY = "trajectory"
# The (run, field, y, x) array of the peak grids (format 0.4.0); its attribute
# "fields" describes field i like "quantities" does.
PEAK_FLOW = "peak_flow"


def unpack_run_values(dataset):
    """Replaces ``run_values`` of a scenario dataset by one ``(run)`` variable
    per column, as format 0.2.0 stored them: same names, data types and
    attributes, with CF times (``created_at``) decoded. Datasets without
    ``run_values`` are returned unchanged."""
    if RUN_VALUES not in dataset:
        return dataset
    table = dataset[RUN_VALUES]
    values = table.transpose("run", "value").values
    variables = {}
    for index, entry in enumerate(table.attrs.get("values", [])):
        attrs = dict(entry)
        name = attrs.pop("name")
        data_type = np.dtype(attrs.pop("data_type"))
        column = values[:, index]
        if np.issubdtype(data_type, np.integer):
            column = np.where(np.isnan(column), NO_DATA_U32, column)
        variables[name] = xr.Variable(("run",), column.astype(data_type), attrs=attrs)
    unpacked = xr.decode_cf(xr.Dataset(variables), decode_coords=False)
    return dataset.drop_vars(RUN_VALUES).assign(unpacked.data_vars)


def unpack_rows(dataset, name, dimension, described_by):
    """Replaces the packed array ``name`` of a scenario dataset by one variable
    per entry along ``dimension``, named and with the attributes the entry of
    its attribute ``described_by`` gives, still loaded lazily. Datasets
    without ``name`` are returned unchanged."""
    if name not in dataset:
        return dataset
    packed = dataset[name]
    variables = {}
    for index, entry in enumerate(packed.attrs.get(described_by, [])):
        attrs = dict(entry)
        variable_name = attrs.pop("name")
        variable = packed.variable[{dimension: index}].copy(deep=False)
        variable.encoding = {}
        # decode_coords="all" keeps the grid mapping in the encoding.
        if "grid_mapping" in attrs:
            variable.encoding["grid_mapping"] = attrs.pop("grid_mapping")
        variable.attrs = attrs
        variables[variable_name] = variable
    return dataset.drop_vars(name).assign(variables)


def unpack_trajectory(dataset):
    """Replaces ``trajectory`` by one ``(run, timestep)`` variable per quantity
    (``center_of_mass_x``, ``center_of_mass_y`` and ``time``), as format 0.3.0
    stored them."""
    return unpack_rows(dataset, TRAJECTORY, "quantity", "quantities")


def unpack_peak_flow(dataset):
    """Replaces ``peak_flow`` by one ``(run, y, x)`` variable per field
    (``peak_flow_velocity`` and ``peak_flow_thickness``), as format 0.3.0
    stored them."""
    return unpack_rows(dataset, PEAK_FLOW, "field", "fields")


class AvalanchersOutput:
    def __init__(self, path):
        self.path = path
        found = self.attrs.get("avalanchers_format")
        if found not in READABLE_FORMATS:
            raise ValueError(
                f"Store {path} has format {found}, expected one of {READABLE_FORMATS}. "
                "Older stores are not supported."
            )

    @property
    def attrs(self):
        root = zarr.open_group(self.path, mode="r")
        return dict(root.attrs)

    @property
    def title(self):
        return self.attrs["title"]

    @property
    def conventions(self):
        return self.attrs["Conventions"]

    @property
    def source(self):
        return self.attrs["source"]

    @property
    def avalanchers_version(self):
        return self.attrs["avalanchers_version"]

    @property
    def avalanchers_repo(self):
        return self.attrs["avalanchers_repo"]

    @property
    def avalanchers_format(self):
        return self.attrs["avalanchers_format"]

    @property
    def sites(self):
        root = zarr.open_group(self.path, mode="r")
        return list(root.group_keys())

    def list_all_scenarios(self):
        root = zarr.open_group(self.path, mode="r")
        all_scenarios = []
        for site in self.sites:
            all_scenarios.extend(list(root[site].group_keys()))
        return all_scenarios

    def site(self, name):
        return AvalancherSite(self.path, name)

    def scenario(self, site, name):
        return AvalanchersScenario(self.path, site, name)

    def get_site(self, name_or_hash):
        matches = []
        for site in self.sites:
            if (
                site == name_or_hash
                or site.split("_")[0] == name_or_hash
                or site.split("_")[1] == name_or_hash
            ):
                matches.append(site)
        if len(matches) == 0:
            raise ValueError(f"Site {name_or_hash} not found")
        elif len(matches) == 1:
            return AvalancherSite(self.path, matches[0])
        else:
            raise ValueError(f"Multiple sites found for {name_or_hash}: {matches}")

    def __str__(self):
        return (
            f"{self.title}\n"
            f"  Path: {self.path}\n"
            f"  Avalanchers: {self.avalanchers_version}\n"
            f"  Format: {self.avalanchers_format}\n"
            f"  {len(self.sites)} sites and {len(self.list_all_scenarios())} scenarios:\n"
            + "\n".join(
                [
                    f"    - {site.split('_')[0]}: {', '.join(self.site(site).scenario_names)}"
                    for site in self.sites
                ]
            )
        )

    def __repr__(self):
        return (
            f"AvalanchersOutput("
            f"path={self.path!r}, "
            f"version={self.avalanchers_version!r}, "
            f"format={self.avalanchers_format!r})"
        )


class AvalancherSite:
    def __init__(self, path, name):
        self.path = path
        self.name = name
        self.name_no_hash = name.split("_")[0]
        self.hash = name.split("_")[1]

    def list_scenarios(self):
        root = zarr.open_group(self.path + "/" + self.name, mode="r")
        return list(root.group_keys())

    @property
    def dem(self):
        return xr.open_dataset(
            self.path,
            engine="zarr",
            group=self.name,
            consolidated=False,
            decode_coords="all",
        )["dem"]

    def get_scenario(self, name):
        return AvalanchersScenario(self.path, self.name, name)

    @property
    def scenario_names(self):
        return [s.split("_")[0] for s in self.list_scenarios()]

    @property
    def scenarios(self):
        return self.list_scenarios()

    def __str__(self):
        return (
            f"Site: {self.name}\n"
            f"  Name: {self.name_no_hash}\n"
            f"  Hash: {self.hash}\n"
            f"  Scenarios: {', '.join(self.scenario_names)}"
        )

    def __repr__(self):
        return f"AvalancherSite(path={self.path!r}, name={self.name!r})"


class AvalanchersScenario:
    def __init__(self, path, site, name):
        self.path = path
        self.site = site
        self.name = name
        self.name_no_hash = name.split("_")[0]
        self.hash = name.split("_")[1]

    @property
    def attrs(self):
        group = zarr.open_group(self.path, mode="r")[self.site][self.name]
        return dict(group.attrs)

    @property
    def aspect_release_degrees(self):
        return self.attrs["aspect_release_degrees"]

    @property
    def number_of_runs(self):
        return self.attrs["number_of_runs"]

    @property
    def software_versions(self):
        """Builds that wrote to this scenario, indexed by ``software_version``."""
        return self.attrs["software_versions"]

    @property
    def run_labels(self):
        """Labels of the runs of this scenario, indexed by ``run_label``
        (``""`` for a run saved without one)."""
        return self.attrs.get("run_labels", [])

    @property
    def labels(self):
        """The label of every run, in run order (``""`` where none was given,
        also for runs of stores written before labels existed)."""
        names = self.run_labels
        indices = self.run_value("run_label")
        if indices is None:
            return [""] * self.number_of_runs
        return [names[int(i)] if 0 <= int(i) < len(names) else "" for i in indices]

    def runs_labeled(self, label):
        """Run indices with ``label``, e.g. ``ds.isel(run=s.runs_labeled("predicted"))``."""
        return [run for run, name in enumerate(self.labels) if name == label]

    def run_value(self, name):
        """The run value ``name`` of every run as a numpy array in its data type,
        without opening the whole dataset; ``None`` if the scenario has none."""
        group = zarr.open_group(self.path, mode="r")[self.site][self.name]
        runs = slice(0, self.number_of_runs)
        if RUN_VALUES in group:
            table = group[RUN_VALUES]
            for index, entry in enumerate(table.attrs.get("values", [])):
                if entry["name"] == name:
                    column = table[runs, index]
                    data_type = np.dtype(entry["data_type"])
                    if np.issubdtype(data_type, np.integer):
                        column = np.where(np.isnan(column), NO_DATA_U32, column)
                    return column.astype(data_type)
            return None
        if name in group:
            return group[name][runs]
        return None

    @property
    def dataset(self):
        """The scenario with one ``(run)`` variable per run value, one
        ``(run, timestep)`` variable per series and one ``(run, y, x)``
        variable per grid, whatever the store format."""
        dataset = xr.open_dataset(
            self.path,
            engine="zarr",
            group=self.site + "/" + self.name,
            consolidated=False,
            decode_coords="all",
        ).isel(run=slice(0, self.number_of_runs))
        return unpack_peak_flow(unpack_trajectory(unpack_run_values(dataset)))

    def plot(self, parameter="peak_flow_thickness", **kwargs):
        """Plots ``parameter`` of one run over the DEM; see ``avalanchers.plot_scenario``."""
        from . import plot_scenario

        return plot_scenario(self, parameter, **kwargs)

    def __str__(self):
        return (
            f"Scenario: {self.name}\n"
            f"  Aspect: {self.aspect_release_degrees}°\n"
            f"  Runs: {self.number_of_runs}"
        )

    def __repr__(self):
        return (
            f"AvalanchersScenario("
            f"name={self.name!r}, "
            f"aspect={self.aspect_release_degrees!r}, "
            f"number_of_runs={self.number_of_runs!r})"
        )
