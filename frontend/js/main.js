import init, { WasmSimulation, decode_blosc_chunk, decode_zstd_chunk, onLogMessage, setLogLevel } from "./pkg/avalanchers.js";
import { LiveViewer } from "./viewer.js";
import { showToast } from "./toasts.js";

window.dem = new Dem();
window.sim = null;
window.wasm = null;
// sources.js is a classic script and cannot import the module directly.
window.wasmDecoders = null;

// ---------------------------------------------------------------------------
// Element references
// ---------------------------------------------------------------------------

const statusEl = document.getElementById('status');
const loadingScreen = document.getElementById('loadingScreen');
const loadingStatus = document.getElementById('loadingStatus');
const loadingDetail = document.getElementById('loadingDetail');

const demDropdown = document.getElementById('demDropdown');
const runShortcutButton = document.getElementById('runShortcut');
const demReleaseGroup = document.getElementById('demReleaseGroup');

const demDirButton = document.getElementById('demDirButton');
const demFileInput = document.getElementById('demFileInput');
const demDirInput = document.getElementById('demDirInput');
const demDropZone = document.getElementById('demDropZone');
const demStatus = document.getElementById('demStatus');
const zarrSiteRow = document.getElementById('zarrSiteRow');
const zarrSiteDropdown = document.getElementById('zarrSiteDropdown');
const zoomLevelRow = document.getElementById('zoomLevelRow');
const zoomLevelSlider = document.getElementById('zoomLevelSlider');

const releaseCard = document.getElementById('releaseCard');
const calculateReleaseButton = document.getElementById('calculateReleaseButton');
const releaseDirButton = document.getElementById('releaseDirButton');
const releaseFileInput = document.getElementById('releaseFileInput');
const releaseDirInput = document.getElementById('releaseDirInput');
const releaseDropZone = document.getElementById('releaseDropZone');
const releaseStatus = document.getElementById('releaseStatus');
const zarrScenarioRow = document.getElementById('zarrScenarioRow');
const zarrScenarioDropdown = document.getElementById('zarrScenarioDropdown');

const simModelDropdown = document.getElementById('simModelDropdown');
const frictionModelDropdown = document.getElementById('frictionModelDropdown');
const densitySlider = document.getElementById('densitySlider');
const releaseThicknessOverride = document.getElementById('releaseThicknessOverride');
const releaseThicknessSlider = document.getElementById('releaseThicknessSlider');
const minSlopeAngleSlider = document.getElementById('minSlopeAngleSlider');
const maxSlopeAngleSlider = document.getElementById('maxSlopeAngleSlider');
const releaseMinElevationSlider = document.getElementById('releaseMinElevationSlider');
const releaseMaxElevationSlider = document.getElementById('releaseMaxElevationSlider');
const roughnessThresholdSlider = document.getElementById('roughnessThresholdSlider');
const stepSlider = document.getElementById('stepSlider');
const cflSlider = document.getElementById('cflSlider');
const frictionCoefficientSlider = document.getElementById('frictionCoefficientSlider');
const dragCoefficientSlider = document.getElementById('dragCoefficientSlider');
const releasedParticlesPerCellSlider = document.getElementById('releasedParticlesPerCellSlider');
const internalFrictionAngleSlider = document.getElementById('internalFrictionAngleSlider');
const referenceSurfaceLengthSlider = document.getElementById('referenceSurfaceLengthSlider');

const runButton = document.getElementById('runSimulation');
const runButtonLabel = document.getElementById('runButtonLabel');
const runSpinner = document.getElementById('runSpinner');
const prepareButton = document.getElementById('prepareSimulation');
const runStatus = document.getElementById('runStatus');
const runStatusDot = document.getElementById('runStatusDot');
const saveResultsButton = document.getElementById('saveResults');
const saveStatus = document.getElementById('saveStatus');
const loadedDemLabel = document.getElementById('loadedDemLabel');
const loadedReleaseLabel = document.getElementById('loadedReleaseLabel');

const viewerOverlay = document.getElementById('viewerOverlay');
const viewerColumn = document.getElementById('viewerColumn');
const viewerFlowHost = document.getElementById('viewerFlowHost');
const desktopLayout = window.matchMedia('(min-width: 1200px)');
const resultPlots = document.getElementById('resultPlots');

// ---------------------------------------------------------------------------
// Workflow state
// ---------------------------------------------------------------------------

/**
 * demSource:     { kind: 'example', name }
 *              | { kind: 'gpx', name, gpx }
 *              | { kind: 'raster', name, bytes, ext }
 *              | { kind: 'zarr', name, store, site, dem }
 * releaseSource: null (engine derives them)
 *              | { kind: 'example' }
 *              | { kind: 'calculated' }
 *              | { kind: 'raster', name, bytes, ext }
 *              | { kind: 'zarr', name, scenario, data }
 */
const state = {
    engineReady: false,
    demSource: null,
    releaseSource: null,
    hasResults: false,
    busy: false,
    // Engine-touching background work (result fetching) that runs outside the
    // busy lock; the viewer must not borrow the engine while it is active.
    fetchingResults: 0,
    // What the last successful `applySources` left in the engine: when
    // `lastAppliedKey` matches the next request, the engine is reused as it
    // is; when only the settings differ, they are applied with
    // `update_settings` instead of a rebuild — unless a key of
    // `lastAppliedSettings` dropped out, see `applySources`.
    lastAppliedKey: null,
    lastAppliedDataKey: null,
    lastAppliedSettings: null,
};

const isMobileDevice = /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);

// ---------------------------------------------------------------------------
// Status helpers
// ---------------------------------------------------------------------------

function setRunStatus(message, kind = 'idle') {
    runStatus.textContent = message;
    runStatusDot.className = 'status-dot';
    if (kind === 'ready') runStatusDot.classList.add('is-ready');
    if (kind === 'running') runStatusDot.classList.add('is-running');
    if (kind === 'error') runStatusDot.classList.add('is-error');
}

function setLoadingScreenStatus(engineMessage, detailMessage) {
    if (loadingStatus && typeof engineMessage === 'string') {
        loadingStatus.textContent = engineMessage;
    }
    if (loadingDetail && typeof detailMessage === 'string') {
        loadingDetail.textContent = detailMessage;
    }
}

function hideLoadingScreen() {
    if (!loadingScreen) return;
    loadingScreen.classList.add('is-hidden');
    loadingScreen.setAttribute('aria-busy', 'false');
}

function setCardStatus(element, message, kind = 'info') {
    element.textContent = message;
    element.className = 'source-summary ' +
        (kind === 'error' ? 'text-danger' : kind === 'ok' ? 'text-success' : 'text-secondary');
}

function resizePlotIfRendered(plotId) {
    const element = document.getElementById(plotId);
    if (element?.classList.contains('js-plotly-plot')) {
        Plotly.Plots.resize(element);
    }
}

function resizeVisibleResultPlots() {
    ['histogramPlot', 'outputPlot', 'timerPlot']
        .forEach(resizePlotIfRendered);
}

function updateResultPlotsVisibility() {
    if (!resultPlots) return;
    const wasHidden = resultPlots.classList.contains('d-none');
    resultPlots.classList.toggle('d-none', !state.hasResults);

    if (wasHidden && state.hasResults) {
        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                resizeVisibleResultPlots();
            });
        });
    }
    // Results appearing (or vanishing) may relocate the 3D view.
    scheduleViewerPlacement();
}

function describeDemSource(source) {
    switch (source?.kind) {
        case 'example': return `Example case "${source.name}" (DEM and release areas).`;
        case 'gpx': return `GPX track "${source.name}" — elevation tiles at zoom ${zoomLevelSlider.value}.`;
        case 'raster': return `Raster "${source.name}".`;
        case 'zarr': return source.site
            ? `Zarr store "${source.name}", site "${source.site}".`
            : `Zarr store "${source.name}" — select a site.`;
        default: return 'No DEM selected.';
    }
}

function describeReleaseSource(source) {
    switch (source?.kind) {
        case 'example': return 'Release areas from the selected example case.';
        case 'calculated': return 'Release areas derived from the terrain.';
        case 'raster': return `Release areas from "${source.name}".`;
        case 'zarr': return `Release areas from scenario "${source.scenario}".`;
        default: return 'No release areas selected — the engine will derive them.';
    }
}

/** True once a DEM is loaded and usable by the engine. */
function hasUsableDem() {
    const source = state.demSource;
    if (!source) return false;
    if (source.kind === 'zarr') return !!source.dem;
    return true;
}

/** Enables or disables interactive controls based on engine and workflow state. */
function setBusy(busy) {
    state.busy = busy;
    const ready = state.engineReady;
    const hasDem = hasUsableDem();

    runShortcutButton.disabled = busy || !ready;
    demDropdown.disabled = busy || !ready;
    demDirButton.disabled = busy || !ready;
    zarrSiteDropdown.disabled = busy || !ready;
    zoomLevelSlider.disabled = busy || !ready;

    calculateReleaseButton.disabled = busy || !ready || !hasDem;
    releaseDirButton.disabled = busy || !ready || !hasDem;
    zarrScenarioDropdown.disabled = busy || !ready || !hasDem;
    releaseCard.classList.toggle('is-locked', !hasDem);

    document.querySelectorAll('#simSettingsDiv input, #simSettingsDiv select')
        .forEach(el => { el.disabled = busy; });

    runButton.disabled = busy || !ready || !hasDem;
    prepareButton.disabled = busy || !ready || !hasDem;
    viewerOverlay.disabled = busy || !ready;
    saveResultsButton.disabled = busy || !ready || !state.hasResults;

    runSpinner.classList.toggle('d-none', !busy);
    runButtonLabel.textContent = busy ? 'Running…' : 'Run simulation';

    if (!busy) updateFrictionControlsFromModel();
}

function refreshWorkflowState() {
    const demDescription = describeDemSource(state.demSource);
    const releaseDescription = describeReleaseSource(state.releaseSource);

    setCardStatus(demStatus, demDescription, state.demSource ? 'ok' : 'info');
    setCardStatus(releaseStatus, releaseDescription,
        state.releaseSource ? 'ok' : 'info');
    loadedDemLabel.textContent = demDescription;
    loadedReleaseLabel.textContent = releaseDescription;
    updateResultPlotsVisibility();
    setBusy(state.busy);
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

function bindSlider(slider, valueId, format) {
    const valueField = document.getElementById(valueId);
    const update = () => {
        const formatted = format ? format(slider.value) : slider.value;
        if (valueField instanceof HTMLInputElement) {
            valueField.value = formatted;
            valueField.min = slider.min;
            valueField.max = slider.max;
            valueField.step = slider.step || 'any';
            return;
        }
        valueField.textContent = formatted;
    };
    slider.addEventListener('input', update);
    valueField.addEventListener('change', () => {
        if (!(valueField instanceof HTMLInputElement)) return;
        const value = Number(valueField.value);
        if (!Number.isFinite(value)) return;
        const min = Number(slider.min);
        const max = Number(slider.max);
        const clamped = Math.min(Math.max(value, min), max);
        slider.value = String(clamped);
        update();
    });
    update();
}

bindSlider(densitySlider, 'densitySliderValue');
bindSlider(releaseThicknessSlider, 'releaseThicknessSliderValue', v => parseFloat(v).toFixed(2));
const updateReleaseThicknessControls = () => {
    releaseThicknessSlider.disabled = !releaseThicknessOverride.checked;
    document.getElementById('releaseThicknessSliderValue').disabled = !releaseThicknessOverride.checked;
};
releaseThicknessOverride.addEventListener('change', updateReleaseThicknessControls);
updateReleaseThicknessControls();
bindSlider(minSlopeAngleSlider, 'minSlopeAngleSliderValue', v => parseFloat(v).toFixed(1));
bindSlider(maxSlopeAngleSlider, 'maxSlopeAngleSliderValue', v => parseFloat(v).toFixed(1));
bindSlider(releaseMinElevationSlider, 'releaseMinElevationSliderValue');
bindSlider(releaseMaxElevationSlider, 'releaseMaxElevationSliderValue');
bindSlider(roughnessThresholdSlider, 'roughnessThresholdSliderValue', v => parseFloat(v).toFixed(3));
bindSlider(stepSlider, 'stepSliderValue');
bindSlider(cflSlider, 'cflSliderValue', v => parseFloat(v).toFixed(2));
bindSlider(frictionCoefficientSlider, 'frictionCoefficientValue', v => parseFloat(v).toFixed(4));
bindSlider(dragCoefficientSlider, 'dragCoefficientValue');
bindSlider(releasedParticlesPerCellSlider, 'releasedParticlesPerCellValue');
bindSlider(internalFrictionAngleSlider, 'internalFrictionAngleValue', v => parseFloat(v).toFixed(1));
bindSlider(referenceSurfaceLengthSlider, 'referenceSurfaceLengthValue', v => parseFloat(v).toFixed(0));
bindSlider(zoomLevelSlider, 'zoomLevelValue');

function updateFrictionControlsFromModel() {
    const selectedModel = frictionModelDropdown.selectedOptions[0].text;
    dragCoefficientSlider.disabled = selectedModel === 'Coulomb' || selectedModel === 'samosAT';
}

function changeFrictionModel() {
    const selectedModel = frictionModelDropdown.selectedOptions[0].text;
    frictionCoefficientSlider.value = selectedModel === 'Coulomb' ? 0.4663 : 0.2;
    const frictionValueInput = document.getElementById('frictionCoefficientValue');
    if (frictionValueInput instanceof HTMLInputElement) {
        frictionValueInput.value = frictionCoefficientSlider.value;
    } else {
        frictionValueInput.textContent = frictionCoefficientSlider.value;
    }
    updateFrictionControlsFromModel();
}

function getSettings() {
    const base = window.location.pathname.replace(/\/[^/]+\.[^/]+$/, "/") + "data/avaframe/";
    const simSettings = {
        dem_path: base + demDropdown.value + ".png",
        release_areas_path: base + demDropdown.value + "releaseTexture.png",
        max_steps: parseInt(stepSlider.value),
        sim_model: simModelDropdown.value,
        friction_model: frictionModelDropdown.selectedIndex,
        density: parseFloat(densitySlider.value),
        min_slope_angle: parseFloat(minSlopeAngleSlider.value),
        max_slope_angle: parseFloat(maxSlopeAngleSlider.value),
        release_min_elevation: parseFloat(releaseMinElevationSlider.value),
        release_max_elevation: parseFloat(releaseMaxElevationSlider.value),
        roughness_threshold: parseFloat(roughnessThresholdSlider.value),
        friction_coefficient: parseFloat(frictionCoefficientSlider.value),
        drag_coefficient: parseInt(dragCoefficientSlider.value),
        cfl: parseFloat(cflSlider.value),
        released_particles_per_cell: parseInt(releasedParticlesPerCellSlider.value),
        enable_curvature: document.getElementById('enable_curvature').checked,
        enable_particle_interaction: document.getElementById('enable_particle_interaction').checked,
        particle_placement: document.getElementById('particlePlacementDropdown').value,
        enable_earth_pressure_coefficient: document.getElementById('enable_earth_pressure_coefficient').checked,
        internal_friction_angle: parseFloat(internalFrictionAngleSlider.value),
        reference_surface_length: parseFloat(referenceSurfaceLengthSlider.value),
    };
    if (releaseThicknessOverride.checked) {
        simSettings.release_thickness = parseFloat(releaseThicknessSlider.value);
    }
    return simSettings;
}

// ---------------------------------------------------------------------------
// Applying the selected sources to the simulation
// ---------------------------------------------------------------------------

/** Stable identity of a source, ignoring bulky payload bytes. */
function sourceIdentity(source) {
    if (!source) return null;
    return {
        kind: source.kind,
        name: source.name ?? null,
        site: source.site ?? null,
        scenario: source.scenario ?? null,
        zoom: source.kind === 'gpx' ? zoomLevelSlider.value : null,
        size: source.bytes?.byteLength
            ?? (source.kind === 'gpx' ? source.gpx.length : null),
    };
}

/**
 * Applies the current settings and selected sources to the engine — unless
 * nothing changed since the last build. Other settings for the same data only
 * need `update_settings`; anything else rebuilds the engine. Keeping it keeps
 * the loaded data and the renderer attached, so re-running the same DEM does
 * not blank the 3D view or reload the data. The caller still has to prepare
 * the engine for the run (`prepareEngine`).
 */
async function applySources() {
    const settings = getSettings();
    // An example is loaded from the files its settings name; every other
    // source is applied from memory, so the paths are not part of its data.
    const dataKey = JSON.stringify(state.demSource?.kind === 'example'
        ? [settings.dem_path, settings.release_areas_path]
        : [sourceIdentity(state.demSource), sourceIdentity(state.releaseSource)]);
    const key = JSON.stringify([settings, dataKey]);
    // Rebuilding the engine would discard any results from a previous run and
    // any background plotting still reading them.
    state.hasResults = false;
    resultsTaskId++;
    // Let an in-flight background job abort (it sees the bumped task id) before
    // the engine is touched again; overlapping borrows panic in wasm-bindgen.
    await engineJob;

    if (key === state.lastAppliedKey && sim) return;

    const patch = { ...settings };
    delete patch.dem_path;
    delete patch.release_areas_path;
    // `update_settings` only overwrites the keys it is given, so a key that
    // dropped out since the last build (the optional release thickness) needs
    // the rebuild to fall back to its default.
    const updatable = !!sim && dataKey === state.lastAppliedDataKey
        && Object.keys(state.lastAppliedSettings).every(name => name in patch);
    if (updatable) {
        sim.update_settings(patch);
    } else if (state.demSource?.kind === 'example') {
        await sim.create(settings);
    } else {
        await sim.create(patch);
        await applyDem();
        await applyReleaseAreas();
    }

    // Show the freshly loaded DEM in the 3D view. Grid overlays and particles
    // bind once `prepare` runs; until then the terrain renders bare.
    if (!updatable || !sim.renderer_attached) await refreshViewer();

    // Only a build that succeeded leaves the engine holding these; after a
    // failed one the next attempt has to build it again.
    state.lastAppliedKey = key;
    state.lastAppliedDataKey = dataKey;
    state.lastAppliedSettings = patch;
}

/**
 * Prepares the engine for a fresh run and keeps the prepared particles, so
 * that every further run restores them instead of preparing again. A restore
 * repeats only the preparation stages that changed settings affect: other
 * friction parameters neither reload the release areas nor seed particles
 * again.
 */
async function prepareEngine() {
    if (sim.has_initial_state) {
        await sim.restore_initial_state();
        return;
    }
    await sim.prepare();
    await sim.store_initial_state();
}

async function applyDem() {
    const source = state.demSource;
    if (!source) throw new Error('No DEM selected.');

    if (source.kind === 'gpx') {
        await sim.set_dem(
            dem.data1d, dem.width, dem.height, dem.cellSize,
            dem.bounds.xmin, dem.bounds.xmax, dem.bounds.ymin, dem.bounds.ymax,
            dem.mapFactor);
        return;
    }

    if (source.kind === 'raster') {
        await sim.load_dem_bytes(source.bytes, source.ext, source.name);
        return;
    }

    if (source.kind === 'zarr') {
        const { data, width, height, cellSize, bounds } = source.dem;
        await sim.set_dem(
            data, width, height, cellSize,
            bounds.xmin, bounds.xmax, bounds.ymin, bounds.ymax, 1.0);
    }
}

async function applyReleaseAreas() {
    const source = state.releaseSource;
    // 'calculated', 'example' and null all let the engine derive release areas.
    if (!source || source.kind === 'calculated' || source.kind === 'example') return;

    if (source.kind === 'raster') {
        await sim.load_release_areas_bytes(source.bytes, source.ext);
        return;
    }

    if (source.kind === 'zarr') {
        await sim.set_release_areas(source.data);
    }
}

// ---------------------------------------------------------------------------
// Step 1: DEM selection
// ---------------------------------------------------------------------------

/** Clears everything that depends on the current DEM. */
function resetDependentState() {
    state.releaseSource = null;
    // force an engine rebuild for the new DEM
    state.lastAppliedKey = null;
    state.lastAppliedDataKey = null;
    state.lastAppliedSettings = null;
    zarrSiteRow.classList.add('d-none');
    zarrScenarioDropdown.innerHTML = '';
    resetPlots();
    // A new DEM frames the 3D view afresh; re-runs keep the current camera.
    window.viewer?.forgetView();
}

function setZoomRowVisible(visible) {
    zoomLevelRow.classList.toggle('d-none', !visible);
    zoomLevelRow.classList.toggle('d-flex', visible);
}

async function loadDemFromEntries(entries) {
    if (looksLikeZarr(entries)) {
        await loadDemFromZarr(entries);
        return;
    }

    const supported = entries.filter(e => DEM_FILE_EXTENSIONS.includes(fileExtension(e.path)));
    if (!supported.length) {
        setCardStatus(demStatus,
            `Unsupported file. Use ${DEM_FILE_EXTENSIONS.map(e => '.' + e).join(', ')} or a Zarr folder.`,
            'error');
        return;
    }

    const file = supported[0].file;
    const ext = fileExtension(file.name);
    if (ext === 'gpx') {
        await loadDemFromGpx(file);
    } else {
        await loadDemFromRaster(file, ext);
    }
}

async function loadDemFromGpx(file) {
    await withBusy(async () => {
        setCardStatus(demStatus, `Loading elevation tiles for "${file.name}"…`);
        const gpx = parseGPX(await file.text());
        await dem.loadTiles(gpx, zoomLevelSlider.value);

        resetDependentState();
        state.demSource = { kind: 'gpx', name: file.name, gpx };
        zarrSiteRow.classList.add('d-none');
        setZoomRowVisible(true);

        await applySources();
        setRunStatus('DEM ready.', 'ready');
    }, demStatus);
}

async function loadDemFromRaster(file, ext) {
    await withBusy(async () => {
        setCardStatus(demStatus, `Reading "${file.name}"…`);
        const bytes = new Uint8Array(await file.arrayBuffer());

        resetDependentState();
        state.demSource = { kind: 'raster', name: file.name, bytes, ext };
        zarrSiteRow.classList.add('d-none');
        setZoomRowVisible(false);

        await applySources();
        setRunStatus('DEM ready.', 'ready');
    }, demStatus);
}

async function loadDemFromZarr(entries) {
    await withBusy(async () => {
        setCardStatus(demStatus, 'Reading Zarr store…');
        const store = await ZarrStore.fromEntries(entries);
        const sites = store.sites;
        if (!sites.length) throw new Error('This Zarr store contains no sites.');

        resetDependentState();
        state.demSource = { kind: 'zarr', name: store.rootName, store, site: null, dem: null };

        zarrSiteDropdown.innerHTML = sites
            .map(site => `<option value="${site}">${site}</option>`).join('');
        zarrSiteRow.classList.remove('d-none');
        setZoomRowVisible(false);
    }, demStatus);

    if (state.demSource?.kind === 'zarr') {
        await selectZarrSite(zarrSiteDropdown.value);
    }
}

async function selectZarrSite(site) {
    const source = state.demSource;
    if (source?.kind !== 'zarr' || !site) return;

    await withBusy(async () => {
        // Record the structure first so the scenario dropdown stays usable even
        // if the DEM array itself cannot be decoded.
        source.site = site;
        source.dem = null;
        state.releaseSource = null;
        populateScenarioDropdown(source.store, site);
        window.viewer?.forgetView();

        setCardStatus(demStatus, `Loading DEM for site "${site}"…`);
        const raw = await source.store.readSiteDem(site);
        source.dem = { ...raw, ...deriveGeoreference(raw) };

        await applySources();
        setRunStatus('DEM ready.', 'ready');
    }, demStatus);
}

/** Derives cell size and bounds from the Zarr coordinate arrays, which hold cell centers. */
function deriveGeoreference({ width, height, x, y }) {
    const spacing = coords => (coords && coords.length > 1)
        ? Math.abs(coords[1] - coords[0])
        : null;
    const cellSize = spacing(x) ?? spacing(y) ?? 1.0;

    const half = cellSize / 2;
    const xmin = x ? Math.min(x[0], x[x.length - 1]) - half : 0;
    const xmax = x ? Math.max(x[0], x[x.length - 1]) + half : width * cellSize;
    const ymin = y ? Math.min(y[0], y[y.length - 1]) - half : 0;
    const ymax = y ? Math.max(y[0], y[y.length - 1]) + half : height * cellSize;

    return { cellSize, bounds: { xmin, xmax, ymin, ymax } };
}

function populateScenarioDropdown(store, site) {
    const scenarios = store.scenariosOf(site);
    if (!scenarios.length) {
        zarrScenarioRow.classList.add('d-none');
        return;
    }
    zarrScenarioDropdown.innerHTML =
        '<option value="">— none (calculate instead) —</option>' +
        scenarios.map(s => `<option value="${s}">${s}</option>`).join('');
    zarrScenarioRow.classList.remove('d-none');
}

// ---------------------------------------------------------------------------
// Step 2: Release areas
// ---------------------------------------------------------------------------

async function loadReleaseFromEntries(entries) {
    if (!hasUsableDem()) {
        setCardStatus(releaseStatus, 'Select a DEM in step 1 first.', 'error');
        return;
    }

    if (looksLikeZarr(entries)) {
        setCardStatus(releaseStatus,
            'Zarr release areas are chosen with the scenario dropdown after selecting a site in step 1.',
            'error');
        return;
    }

    const supported = entries.filter(e => RELEASE_FILE_EXTENSIONS.includes(fileExtension(e.path)));
    if (!supported.length) {
        setCardStatus(releaseStatus,
            `Unsupported file. Use ${RELEASE_FILE_EXTENSIONS.map(e => '.' + e).join(', ')}.`,
            'error');
        return;
    }

    const file = supported[0].file;
    const ext = fileExtension(file.name);
    if (ext === 'gpx') {
        setCardStatus(releaseStatus,
            'GPX files define the DEM extent, not release areas. Use "Calculate release areas" instead.',
            'error');
        return;
    }

    await withBusy(async () => {
        setCardStatus(releaseStatus, `Reading "${file.name}"…`);
        const bytes = new Uint8Array(await file.arrayBuffer());
        state.releaseSource = { kind: 'raster', name: file.name, bytes, ext };
        zarrScenarioDropdown.value = '';

        await applySources();
        await prepareEngine();
        showReleaseAreas();
        setRunStatus('Release areas loaded. Ready to run.', 'ready');
    }, releaseStatus);
}

async function selectZarrScenario(scenario) {
    const source = state.demSource;
    if (source?.kind !== 'zarr') return;

    if (!scenario) {
        state.releaseSource = null;
        refreshWorkflowState();
        return;
    }

    await withBusy(async () => {
        setCardStatus(releaseStatus, `Loading scenario "${scenario}"…`);
        const { data, width, height } =
            await source.store.readScenarioReleaseAreas(source.site, scenario);

        if (width !== source.dem.width || height !== source.dem.height) {
            throw new Error(
                `Scenario grid ${width}x${height} does not match the DEM ` +
                `${source.dem.width}x${source.dem.height}.`);
        }

        state.releaseSource = { kind: 'zarr', name: source.name, scenario, data };
        await applySources();
        await prepareEngine();
        showReleaseAreas();
        setRunStatus('Release areas loaded. Ready to run.', 'ready');
    }, releaseStatus);
}

async function calculateReleaseAreas() {
    if (!hasUsableDem()) return;
    await withBusy(async () => {
        setCardStatus(releaseStatus, 'Calculating release areas…');
        state.releaseSource = { kind: 'calculated' };
        zarrScenarioDropdown.value = '';

        await applySources();
        await prepareEngine();
        showReleaseAreas();
        setRunStatus('Release areas calculated. Ready to run.', 'ready');
    }, releaseStatus);
}

function showReleaseAreas() {
    return showVariable('release_areas');
}

/**
 * Fetches a variable and refreshes the histogram. The engine rejects
 * overlapping calls, so plot refreshes must never run concurrently with other
 * WASM work.
 */
async function showVariable(name) {
    if (!sim || !hasUsableDem()) return;
    await updatePlots(sim, name);
}

// ---------------------------------------------------------------------------
// Step 4: Running, and the shortcut card
// ---------------------------------------------------------------------------

/** Runs an async action with the UI locked and failures surfaced in a card. */
async function withBusy(action, statusElement) {
    if (state.busy) return;
    setBusy(true);
    try {
        await action();
    } catch (error) {
        console.error(error);
        const message = error?.message ?? String(error);
        if (statusElement) setCardStatus(statusElement, message, 'error');
        setRunStatus(message, 'error');
    } finally {
        setBusy(false);
        refreshWorkflowState();
    }
}

/** Re-attaches the 3D viewer after the engine was rebuilt and prepared. */
async function refreshViewer() {
    if (!window.viewer) return;
    await window.viewer.attach();
}

/**
 * Latest background result-rendering task. Bumped whenever the engine is
 * rebuilt so an in-flight plot refresh stops touching the simulation it was
 * started for.
 */
let resultsTaskId = 0;

/**
 * Serializes engine access from background jobs. The engine rejects overlapping
 * calls, and on Firefox an overlapping borrow panics with "recursive use of an
 * object" instead of failing cleanly, so never touch the sim from two jobs.
 */
let engineJob = Promise.resolve();
function runExclusiveEngineJob(job) {
    const run = engineJob.then(job);
    engineJob = run.catch(() => {});
    return run;
}

const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));

/**
 * Fetches the results and renders the remaining plots step by step in the
 * background, yielding to the browser between plots so the UI never blocks
 * while data is fetched or Plotly builds a chart. Runs inside
 * `runExclusiveEngineJob`; `fetchingResults` keeps the viewer's frame loop from
 * borrowing the engine meanwhile.
 */
async function renderResults(taskId) {
    const isCurrent = () => taskId === resultsTaskId;
    if (!isCurrent()) return;
    state.fetchingResults++;
    try {
        setRunStatus('Fetching results…', 'running');

        await sim.fetch_results();
        if (!isCurrent()) return;
        simTimer.checkpoint('fetching data');

        // Make containers visible before plotting so Plotly computes full widths.
        state.hasResults = true;
        // The run's busy block already released the lock, so re-evaluate the
        // controls here — otherwise "Save results" never leaves its disabled
        // pre-run state.
        refreshWorkflowState();

        // the trajectory plot needs the enable_timestep_data setting (a
        // development aid, off by default); without it there is nothing to plot
        let timestepData = null;
        try {
            timestepData = await sim.get_timestep_data();
        } catch (error) {
            if (!String(error).includes('enable_timestep_data')) throw error;
        }
        if (!isCurrent()) return;
        if (timestepData) {
            await plotTimestepData(timestepData);
            await nextFrame();
            if (!isCurrent()) return;
        }

        plotTimer();
        await nextFrame();
        if (!isCurrent()) return;

        await showVariable('peak_velocity');
        if (!isCurrent()) return;
        resizeVisibleResultPlots();
        setRunStatus('Simulation finished.', 'ready');
    } catch (error) {
        console.error(error);
        setRunStatus(error?.message ?? String(error), 'error');
    } finally {
        state.fetchingResults--;
    }
}

async function runSimulation() {
    if (!hasUsableDem()) {
        setRunStatus('Select a DEM in step 1 first.', 'error');
        return;
    }
    if (state.busy) return;

    state.busy = true;
    setBusy(true);
    try {
        setRunStatus('Running simulation…', 'running');
        await applySources();
        await prepareEngine();

        // Live path: step the engine from the viewer's frame loop and watch the
        // 3D view; fall back to the headless full-speed run when attaching fails.
        simTimer = new Timer('AvalancheSimulation');
        if (window.viewer && sim.renderer_attached) {
            window.viewer.reveal();
            await window.viewer.runToCompletion();
        } else {
            await sim.run();
        }
        simTimer.checkpoint('simulation');
    } catch (error) {
        console.error(error);
        setRunStatus(error?.message ?? String(error), 'error');
        return;
    } finally {
        state.busy = false;
        setBusy(false);
        refreshWorkflowState();
    }

    // Result fetching and plotting continue in the background with the lock
    // released, so the page and the 3D view stay interactive throughout.
    // Serialized on the engine queue so it cannot overlap other sim jobs.
    runExclusiveEngineJob(() => renderResults(++resultsTaskId));
}

/**
 * Writes the results as a Zarr store into a folder chosen by the user. The
 * picker has to run inside the click handler to keep the user activation.
 */
async function saveResults() {
    if (!state.hasResults || state.busy) return;

    if (typeof window.showDirectoryPicker !== 'function') {
        setCardStatus(saveStatus,
            'This browser cannot write folders. Use Chrome or Edge over HTTPS or localhost.', 'error');
        return;
    }

    let target;
    try {
        target = await window.showDirectoryPicker({ mode: 'readwrite' });
    } catch (error) {
        if (error?.name !== 'AbortError') {
            setCardStatus(saveStatus, error?.message ?? String(error), 'error');
        }
        return;
    }

    await withBusy(async () => {
        setCardStatus(saveStatus, 'Writing Zarr store…');
        const files = await sim.save_results_zarr();

        for (const file of files) {
            await writeStoreFile(target, file.path, file.bytes);
        }
        const targetName = target?.name ?? 'selected folder';
        setCardStatus(saveStatus, `Saved ${files.length} files to "${targetName}".`, 'ok');
    }, saveStatus);
}

async function writeStoreFile(root, path, bytes) {
    const parts = path.split('/');
    let directory = root;
    for (const part of parts.slice(0, -1)) {
        directory = await directory.getDirectoryHandle(part, { create: true });
    }
    const handle = await directory.getFileHandle(parts[parts.length - 1], { create: true });
    const writable = await handle.createWritable();
    await writable.write(bytes);
    await writable.close();
}

async function prepareSimulation() {
    if (!hasUsableDem()) return;
    await withBusy(async () => {
        setRunStatus('Preparing simulation…', 'running');
        await applySources();
        await prepareEngine();
        await showVariable('slope_aspect');
        setRunStatus('Prepared. Ready to run.', 'ready');
    }, null);
}

function collapseDemReleaseGroup() {
    if (demReleaseGroup instanceof HTMLDetailsElement) {
        demReleaseGroup.open = false;
    }
}

function moveViewerCardTo(host) {
    const card = document.getElementById('viewerCard');
    if (!host || !card || card.parentElement === host) return;

    const first = card.getBoundingClientRect();
    // Reparenting keeps the same canvas node, so the attached WebGPU surface
    // survives; its ResizeObserver reconfigures the frame after the move.
    host.appendChild(card);
    const last = card.getBoundingClientRect();

    // FLIP animation: a DOM move cannot be transitioned directly, so start the
    // card at its old geometry via an inverse transform and let the transition
    // settle it into the new one.
    if (first.width <= 0 || last.width <= 0
        || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        return;
    }
    const dx = first.left - last.left;
    const dy = first.top - last.top;
    const sx = first.width / last.width;
    const sy = first.height / last.height;
    card.style.transformOrigin = 'top left';
    card.style.transition = 'none';
    card.style.transform = `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})`;
    requestAnimationFrame(() => {
        card.style.transition = 'transform 0.35s ease';
        card.style.transform = '';
        const settle = () => {
            card.style.transition = '';
            card.style.transformOrigin = '';
        };
        card.addEventListener('transitionend', settle, { once: true });
        setTimeout(settle, 400); // transitionend can be swallowed when hidden
    });
}

/** Scroll distance, as a fraction of the viewport height, over which the
 * docked viewer widens from the side column to the full layout width. */
const VIEWER_EXPAND_FRACTION = 0.3;
/** Scroll travel, as a fraction of the viewport height, needed after starting
 * or reversing direction before the viewer starts widening or shrinking. */
const VIEWER_EXPAND_THRESHOLD_FRACTION = 0.15;
/** Hysteresis state of the expansion; null while expansion is disabled. */
let viewerExpandAnchor = null;

/**
 * Scrubs the docked viewer's width with the scroll position: once the end of
 * the workflow cards approaches, its left edge slides over the settings until
 * it spans the whole layout, after which it scrolls away with the page and the
 * result plots follow. Scrolling back up reverses it.
 */
function updateViewerExpansion(enabled) {
    const card = document.getElementById('viewerCard');
    const layout = viewerColumn.parentElement;
    if (!card || !layout) return;

    enabled = enabled && card.parentElement === viewerColumn;
    layout.classList.toggle('viewer-expandable', enabled);
    if (!enabled) {
        viewerExpandAnchor = null;
        layout.style.removeProperty('--viewer-expand-distance');
        card.style.marginLeft = '';
        card.style.width = '';
        card.classList.remove('is-expanding');
        return;
    }

    const distance = Math.round(window.innerHeight * VIEWER_EXPAND_FRACTION);
    const threshold = Math.round(window.innerHeight * VIEWER_EXPAND_THRESHOLD_FRACTION);
    const halfBand = threshold / 2;
    // The controls get bottom padding covering the expansion plus the dead
    // band, so the sticky card stays pinned throughout and the run card is
    // fully visible before anything moves.
    layout.style.setProperty('--viewer-expand-distance', `${distance + threshold}px`);

    const layoutRect = layout.getBoundingClientRect();
    const stickyTop = parseFloat(getComputedStyle(card).top) || 0;
    // Distance left until the sticky card hits the bottom of its column.
    const remaining = layoutRect.bottom - (stickyTop + card.offsetHeight);

    // Hysteresis (backlash): the anchor trails `remaining` by up to half the
    // band, so after starting or reversing direction the edge only moves once
    // the scroll has travelled `threshold`. Scrolling down the anchor sits
    // above `remaining`, which guarantees full width by the time the card
    // unpins (remaining = 0); scrolling up it keeps full width until
    // `remaining` reaches `threshold`.
    if (viewerExpandAnchor === null) viewerExpandAnchor = remaining + halfBand;
    viewerExpandAnchor = Math.min(remaining + halfBand,
        Math.max(remaining - halfBand, viewerExpandAnchor));
    const progress = Math.min(1, Math.max(0, 1 - (viewerExpandAnchor - halfBand) / distance));
    const maxShift = viewerColumn.getBoundingClientRect().left - layoutRect.left;
    const shift = Math.round(maxShift * progress);

    card.style.marginLeft = shift > 0 ? `-${shift}px` : '';
    card.style.width = shift > 0 ? `calc(100% + ${shift}px)` : '';
    card.classList.toggle('is-expanding', shift > 0);
}

/**
 * Keeps the 3D view within reach, like the plotly terrain preview before it:
 * on wide screens it stays sticky in the side column and, once results exist,
 * widens over the settings on scroll; on narrow screens it moves full width
 * below the run card once results exist.
 */
function updateViewerPlacement() {
    if (!viewerColumn || !viewerFlowHost) return;

    const docked = !state.hasResults || desktopLayout.matches;
    moveViewerCardTo(docked ? viewerColumn : viewerFlowHost);
    updateViewerExpansion(state.hasResults && desktopLayout.matches);
}

let viewerPlacementFrame = null;
function scheduleViewerPlacement() {
    if (viewerPlacementFrame !== null) return;
    viewerPlacementFrame = requestAnimationFrame(() => {
        viewerPlacementFrame = null;
        updateViewerPlacement();
    });
}

window.addEventListener('scroll', scheduleViewerPlacement, { passive: true });
window.addEventListener('resize', scheduleViewerPlacement);
desktopLayout.addEventListener('change', updateViewerPlacement);
// Collapsing or expanding workflow cards changes where the expansion starts.
if (viewerColumn?.parentElement) {
    new ResizeObserver(scheduleViewerPlacement).observe(viewerColumn.parentElement);
}
updateViewerPlacement();

/** True when `name` is the example case the workflow currently holds. */
function isExampleLoaded(name) {
    return state.demSource?.kind === 'example' && state.demSource.name === name;
}

async function loadExampleCase(run) {
    const name = demDropdown.value;
    localStorage.setItem('demDropdown', name);

    // Already loaded: the run prepares the engine afresh, so there is nothing
    // to load and the button only runs the example.
    if (run && isExampleLoaded(name)) {
        await runSimulation();
        return;
    }

    let loaded = false;
    await withBusy(async () => {
        if (!run) {
            setLoadingScreenStatus('Engine ready.', `Loading example "${name}"…`);
        }

        resetDependentState();
        state.demSource = { kind: 'example', name };
        state.releaseSource = { kind: 'example' };
        zarrSiteRow.classList.add('d-none');
        setZoomRowVisible(false);

        await applySources();
        setRunStatus('Example loaded.', 'ready');
        loaded = true;

        if (!run) {
            setLoadingScreenStatus('Engine ready.', `Example "${name}" loaded.`);
            hideLoadingScreen();
        }
    }, demStatus);

    // Never run on the engine a failed load left behind.
    if (run && loaded) {
        await runSimulation();
    }
}

// ---------------------------------------------------------------------------
// Event wiring
// ---------------------------------------------------------------------------

runShortcutButton.addEventListener('click', async () => {
    collapseDemReleaseGroup();
    await loadExampleCase(true);
});
// demDropdown.addEventListener('change', () => loadExampleCase(!isMobileDevice));
frictionModelDropdown.addEventListener('change', changeFrictionModel);

demDirButton.addEventListener('click', () => demDirInput.click());
demFileInput.addEventListener('change', async event => {
    const entries = entriesFromFileList(event.target.files);
    event.target.value = '';
    if (entries.length) await loadDemFromEntries(entries);
});
demDirInput.addEventListener('change', async event => {
    const entries = entriesFromFileList(event.target.files);
    event.target.value = '';
    if (entries.length) await loadDemFromEntries(entries);
});
setupDropZone(demDropZone, loadDemFromEntries, () => state.engineReady && !state.busy);
demDropZone.addEventListener('click', () => demFileInput.click());

zarrSiteDropdown.addEventListener('change', event => selectZarrSite(event.target.value));

releaseDirButton.addEventListener('click', () => releaseDirInput.click());
releaseFileInput.addEventListener('change', async event => {
    const entries = entriesFromFileList(event.target.files);
    event.target.value = '';
    if (entries.length) await loadReleaseFromEntries(entries);
});
releaseDirInput.addEventListener('change', async event => {
    const entries = entriesFromFileList(event.target.files);
    event.target.value = '';
    if (entries.length) await loadReleaseFromEntries(entries);
});
setupDropZone(releaseDropZone, loadReleaseFromEntries,
    () => state.engineReady && !state.busy && hasUsableDem());
releaseDropZone.addEventListener('click', () => {
    if (hasUsableDem()) releaseFileInput.click();
});

zarrScenarioDropdown.addEventListener('change', event => selectZarrScenario(event.target.value));
calculateReleaseButton.addEventListener('click', calculateReleaseAreas);

runButton.addEventListener('click', runSimulation);
prepareButton.addEventListener('click', prepareSimulation);
saveResultsButton.addEventListener('click', saveResults);

zoomLevelSlider.addEventListener('change', async () => {
    if (state.demSource?.kind !== 'gpx') return;
    const gpx = state.demSource.gpx;
    await withBusy(async () => {
        window.viewer?.forgetView(); // different zoom means a different terrain
        await dem.loadTiles(gpx, zoomLevelSlider.value);
        await applySources();
    }, demStatus);
});

// The 3D overlay select doubles as the histogram variable picker now that the
// plotly terrain plot is gone; histogram-capable variables update both views.
const HISTOGRAM_VARIABLE_BY_OVERLAY = {
    peak_velocity: 'peak_velocity',
    peak_flow_thickness: 'peak_flow_thickness',
    release_areas: 'release_areas',
    slope_angle: 'slope_angle',
    slope_aspect: 'slope_aspect',
    roughness: 'roughness',
};

/** Updates the histogram for an overlay variable, serialized on the engine queue. */
function updateHistogramForOverlay(overlay) {
    const variable = HISTOGRAM_VARIABLE_BY_OVERLAY[overlay];
    // 'none' (and 'grid_mass', which the engine does not expose) have no histogram.
    if (!variable) return;
    if (state.busy || state.fetchingResults > 0) return;
    if (!sim || !hasUsableDem()) return;
    runExclusiveEngineJob(() => updatePlots(sim, variable)).catch(console.error);
}

viewerOverlay.addEventListener('change', () => {
    updateHistogramForOverlay(viewerOverlay.value);
});

// Overlay presets on the number keys, matching the native winit viewer.
const SHORTCUT_OVERLAYS = {
    '0': 'none',
    '1': 'peak_velocity',
    '2': 'peak_flow_thickness',
    '3': 'grid_mass',
    '4': 'release_areas',
    '5': 'slope_angle',
    '6': 'slope_aspect',
    '7': 'roughness',
    '9': 'forest_standing',
};

function isTypingTarget(target) {
    return target instanceof HTMLInputElement
        || target instanceof HTMLSelectElement
        || target instanceof HTMLTextAreaElement;
}

document.addEventListener('keydown', async event => {
    // Skip shortcuts typed into form controls and chords like Ctrl+R (reload).
    if (isTypingTarget(event.target) || event.ctrlKey || event.metaKey || event.altKey) return;

    if ((event.key === 'r' || event.key === 'R') && !state.busy) {
        await runSimulation();
        return;
    }
    const viewer = window.viewer;
    if (!viewer) return;
    if (event.key in SHORTCUT_OVERLAYS) {
        const overlay = SHORTCUT_OVERLAYS[event.key];
        viewer.setOverlay(overlay);
        // Keep the histogram on the same variable as the 3D overlay, matching
        // what changing the dropdown does.
        updateHistogramForOverlay(overlay);
    } else if (event.key === 'p' || event.key === 'P') {
        viewer.toggleParticles();
    } else if (event.key === '+' || event.key === '=') {
        viewer.doubleSteps();
    } else if (event.key === '-' || event.key === '_') {
        viewer.halveSteps();
    } else if (event.key === 'v' || event.key === 'V') {
        viewer.resetView();
    }
});

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------

function withTimeout(promise, ms, label = "operation") {
    let timer;
    const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(`${label} timed out after ${ms}ms`)), ms);
    });
    return Promise.race([promise.finally(() => clearTimeout(timer)), timeout]);
}

// Points the user to the README requirements and Chrome when no GPU can be
// obtained through WebGPU.
function showGpuHint() {
    const hint = document.getElementById('loadingGpuHint');
    if (hint) hint.hidden = false;
}

function checkWebGPU() {
    if (!navigator.gpu) {
        const msg = "WebGPU is not supported in this browser.";
        setLoadingScreenStatus('WebGPU not available.', msg);
        setRunStatus(msg, 'error');
        showGpuHint();
        throw new Error("WebGPU not supported");
    }
}

// Level of the engine messages in the browser console: the `log` URL
// parameter (off, error, warn, info, debug or trace), e.g. ?log=debug, or
// setLogLevel("debug") in the console. Release builds default to warn.
function setUpEngineLogging() {
    // engine warnings and errors also appear on the page
    onLogMessage(showToast);
    window.showToast = showToast;
    window.setLogLevel = setLogLevel;
    const level = new URLSearchParams(window.location.search).get('log');
    if (!level) return;
    try {
        setLogLevel(level);
    } catch (error) {
        console.warn(`Ignoring the URL parameter log=${level}:`, error);
    }
}

async function loadEngine() {
    let requestingGpu = false;
    try {
        setLoadingScreenStatus('Loading engine…', 'Waiting for WASM runtime.');
        statusEl.textContent = "Loading Engine...";
        window.wasm = await init();
        setUpEngineLogging();
        window.wasmDecoders = { blosc: decode_blosc_chunk, zstd: decode_zstd_chunk };

        setLoadingScreenStatus('Creating simulation…', 'Allocating engine resources.');
        statusEl.textContent = "Creating Simulation...";
        // creating the simulation requests the GPU adapter and device
        requestingGpu = true;
        window.sim = await withTimeout(WasmSimulation.new(), 5000, "WasmSimulation.new");
        requestingGpu = false;
        window.viewer = new LiveViewer(window.sim, {
            isBusy: () => state.busy || state.fetchingResults > 0,
        });

        setLoadingScreenStatus('Engine ready.', 'Loading example…');
        statusEl.textContent = "Engine ready.";
        state.engineReady = true;
    } catch (err) {
        console.error("Could not load the simulation engine:", err);
        const msg = err instanceof Error ? err.message : String(err);
        statusEl.textContent = `Engine load failed: ${msg}, check console for details.`;
        statusEl.style.backgroundColor = "rgba(255, 0, 0, 0.8)";
        setLoadingScreenStatus('Engine failed to load.', msg);
        setRunStatus('Engine failed to load.', 'error');
        if (requestingGpu) showGpuHint();
        throw err;
    }
}

async function main() {
    const savedCase = localStorage.getItem('demDropdown');
    if (savedCase) demDropdown.value = savedCase;

    changeFrictionModel();
    refreshWorkflowState();

    checkWebGPU();
    await loadEngine();

    setRunStatus('Engine ready. Load an example or select a DEM.', 'ready');
    await loadExampleCase(false);
}

main().catch(console.error);
