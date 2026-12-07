use js_sys::{Object, Reflect};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

use avalanchers::WasmSimulation;
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

/// A settings object as the frontend passes it, without the data keys.
fn settings(entries: &[(&str, JsValue)]) -> JsValue {
    let settings = Object::new();
    for (key, value) in entries {
        Reflect::set(&settings, &JsValue::from_str(key), value).expect("key should be set");
    }
    settings.into()
}

#[wasm_bindgen_test]
async fn simulation_can_be_constructed_and_basic_geometry_is_available() {
    if std::env::var("GITHUB_ACTIONS").is_ok() {
        println!("Skipping heavy GPU test on CI (macOS/Windows)");
        return;
    }
    let sim = WasmSimulation::new()
        .await
        .expect("simulation should construct");

    let dem = sim.dem();
    assert_eq!(dem.length(), 0);

    assert_eq!(sim.width(), 0);
    assert_eq!(sim.height(), 0);
    assert_eq!(sim.cell_size(), 1.0);

    let bounds = sim.bounds();
    assert_eq!(bounds.length(), 4);

    let x = sim.x();
    let y = sim.y();
    assert_eq!(x.length(), 0);
    assert_eq!(y.length(), 0);
}

#[wasm_bindgen_test]
async fn simulation_getters_and_timestep_data_are_available_after_run() {
    if std::env::var("GITHUB_ACTIONS").is_ok() {
        println!("Skipping heavy GPU test on CI (macOS/Windows)");
        return;
    }
    let mut sim = WasmSimulation::new()
        .await
        .expect("simulation should construct");
    let width = 4;
    let height = 4;
    let dem = [
        100.0, 99.0, 98.0, 97.0, 99.0, 98.0, 97.0, 96.0, 98.0, 97.0, 96.0, 95.0, 97.0, 96.0, 95.0,
        94.0,
    ];
    let release_areas = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];

    sim.set_dem_default(&dem, width, height, 1.0)
        .await
        .expect("DEM should be set");
    sim.set_release_areas(&release_areas)
        .await
        .expect("release areas should be set");
    sim.update_settings(settings(&[("enable_timestep_data", JsValue::TRUE)]))
        .expect("the trajectory record should be enabled");
    sim.run().await.expect("simulation should run");
    sim.fetch_results()
        .await
        .expect("simulation results should be fetched");
    sim.fetch_roughness()
        .await
        .expect("roughness should be fetched");
    sim.fetch_release_areas()
        .await
        .expect("release areas should be fetched");
    sim.fetch_peak_velocity()
        .await
        .expect("peak velocity should be fetched");
    sim.fetch_peak_flow_thickness()
        .await
        .expect("peak flow thickness should be fetched");

    let grid_size = width * height;
    assert_eq!(sim.dem().length(), grid_size);
    assert_eq!(sim.width(), width);
    assert_eq!(sim.height(), height);
    assert_eq!(sim.x().length(), width);
    assert_eq!(sim.y().length(), height);
    assert_eq!(sim.bounds().length(), 4);
    assert_eq!(sim.dem_trajectory_info().length(), 3);
    assert_eq!(sim.peak_velocity().length(), grid_size);
    assert_eq!(sim.slope_aspect().length(), grid_size);
    assert_eq!(sim.slope_angle().length(), grid_size);
    assert_eq!(sim.roughness().length(), grid_size);
    assert_eq!(sim.release_areas().length(), grid_size);
    assert_eq!(sim.peak_flow_thickness().length(), grid_size);
    #[cfg(target_arch = "wasm32")]
    assert!(sim.result_store_name().ends_with(".zarr"));

    let timestep = sim
        .get_timestep_data()
        .await
        .expect("timestep data should be fetched");
    assert_eq!(timestep.position().length() % 3, 0);
    assert!(timestep.dt().length() <= timestep.time().length());
    assert!(timestep.velocity_magnitude().length() <= timestep.time().length());
    assert!(timestep.step_distance().length() <= timestep.time().length());
    assert!(timestep.travel_distance().length() <= timestep.time().length());
    assert!(timestep.cfl().length() <= timestep.time().length());
}

#[wasm_bindgen_test]
async fn update_settings_keeps_the_data_and_takes_effect_on_prepare() {
    if std::env::var("GITHUB_ACTIONS").is_ok() {
        println!("Skipping heavy GPU test on CI (macOS/Windows)");
        return;
    }
    let mut sim = WasmSimulation::new()
        .await
        .expect("simulation should construct");
    let width = 4;
    let height = 4;
    let grid_size = width * height;
    let dem = [
        100.0, 99.0, 98.0, 97.0, 99.0, 98.0, 97.0, 96.0, 98.0, 97.0, 96.0, 95.0, 97.0, 96.0, 95.0,
        94.0,
    ];
    let release_areas = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    sim.set_dem_default(&dem, width, height, 1.0)
        .await
        .expect("DEM should be set");
    sim.set_release_areas(&release_areas)
        .await
        .expect("release areas should be set");
    sim.run().await.expect("simulation should run");

    // a changed setting replaces the thickness of the release cells that are
    // still loaded, so the data was not read again
    sim.update_settings(settings(&[("release_thickness", JsValue::from_f64(2.0))]))
        .expect("settings should be applied");
    assert_eq!(sim.dem().length(), grid_size);
    sim.prepare()
        .await
        .expect("simulation should prepare again");
    sim.fetch_release_areas()
        .await
        .expect("release areas should be fetched");
    assert_eq!(sim.release_areas().to_vec()[0], 2.0);

    // input data can only be loaded again
    assert!(
        sim.update_settings(settings(&[("dem_path", JsValue::from_str("other.png"))]))
            .is_err()
    );
}

#[wasm_bindgen_test]
async fn restore_initial_state_prepares_for_another_run() {
    if std::env::var("GITHUB_ACTIONS").is_ok() {
        println!("Skipping heavy GPU test on CI (macOS/Windows)");
        return;
    }
    let mut sim = WasmSimulation::new()
        .await
        .expect("simulation should construct");
    let dem = [
        100.0, 99.0, 98.0, 97.0, 99.0, 98.0, 97.0, 96.0, 98.0, 97.0, 96.0, 95.0, 97.0, 96.0, 95.0,
        94.0,
    ];
    let release_areas = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    sim.set_dem_default(&dem, 4, 4, 1.0)
        .await
        .expect("DEM should be set");
    sim.set_release_areas(&release_areas)
        .await
        .expect("release areas should be set");
    sim.prepare().await.expect("simulation should prepare");
    assert!(!sim.has_initial_state());

    // the prepared particles are kept for the next runs
    sim.store_initial_state()
        .await
        .expect("the initial state should be kept");
    assert!(sim.has_initial_state());
    sim.run().await.expect("simulation should run");
    sim.fetch_results().await.expect("the first run finished");

    // a loop parameter changed: the kept particles start the next run without
    // preparing again
    sim.update_settings(settings(&[(
        "friction_coefficient",
        JsValue::from_f64(0.5),
    )]))
    .expect("settings should be applied");
    sim.restore_initial_state()
        .await
        .expect("the simulation should restore");
    assert!(
        sim.fetch_results().await.is_err(),
        "the results of the previous run are gone"
    );
    assert_eq!(sim.dem().length(), dem.len() as u32);
    sim.run().await.expect("simulation should run again");
    sim.fetch_results().await.expect("the second run finished");
}
