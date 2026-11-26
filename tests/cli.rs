use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;
use universe_sim::Universe;

static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let sequence = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "universe-sim-cli-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_universe-sim"))
        .args(arguments)
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn lists_and_inspects_rogue_planets_in_saved_state() {
    let directory = TestDirectory::new();
    let state = directory.path().join("rogues.state");
    let state_text = state.to_str().unwrap();
    let mut config = universe_sim::SimulationConfig::new(42, "1 kyr".parse().unwrap());
    config.generation.star_systems = 64;
    config.generation.star_mass_solar_min = 10.0;
    config.generation.star_mass_solar_max = 10.0;
    config.generation.planets_per_system_min = 1;
    config.generation.planets_per_system_max = 1;
    config.generation.orbit_au_min = 80.0;
    config.generation.orbit_au_max = 80.0;
    Universe::new(config).unwrap().save(&state).unwrap();

    let advanced = run(&["simulate", "--state", state_text, "--ticks", "20000"]);
    assert!(advanced.status.success(), "{}", text(&advanced.stderr));
    let saved = fs::read(&state).unwrap();
    let listed = run(&["rogue-planets", "--state", state_text, "--region", "0,0,0"]);
    assert!(listed.status.success(), "{}", text(&listed.stderr));
    let output = text(&listed.stdout);
    assert!(output.contains("birth system SYS-"));
    assert!(output.contains("ejected at"));
    let planet_id = output.split_whitespace().next().unwrap();
    assert!(planet_id.starts_with("P-"));
    let inspected = run(&["inspect", "--state", state_text, planet_id]);
    assert!(inspected.status.success(), "{}", text(&inspected.stderr));
    let inspection = text(&inspected.stdout);
    assert!(inspection.contains("Unbound (rogue planet)"));
    assert!(inspection.contains("Birth star: S-"));
    assert!(inspection.contains("Launch position:"));
    let filtered = run(&["rogue-planets", "--state", state_text, "--region", "-1,0,0"]);
    assert!(filtered.status.success(), "{}", text(&filtered.stderr));
    assert!(text(&filtered.stdout).contains("No rogue planets"));
    assert_eq!(fs::read(&state).unwrap(), saved);
}

#[test]
fn creates_advances_and_inspects_generated_objects() {
    let directory = TestDirectory::new();
    let state = directory.path().join("universe.state");
    let state_text = state.to_str().unwrap();

    let created = run(&[
        "--verbose",
        "--threads",
        "2",
        "new",
        "--seed",
        "42",
        "--tick-length",
        "1 kyr",
        "--star-systems",
        "7",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));
    assert!(text(&created.stdout).contains("Star systems: 7"));
    assert!(text(&created.stdout).contains("Gas clouds:"));
    assert!(text(&created.stdout).contains("Star clusters: 7"));
    assert!(text(&created.stdout).contains("Gas composition: H"));
    assert!(text(&created.stdout).contains("Total bodies:"));
    assert!(text(&created.stdout).contains("Moons:"));
    assert!(text(&created.stderr).contains("event=state_saved"));
    assert!(text(&created.stderr).contains("threads=2"));

    let advanced = run(&[
        "simulate",
        "--state",
        state_text,
        "--ticks",
        "100",
        "--checkpoint-every",
        "25",
    ]);
    assert!(advanced.status.success(), "{}", text(&advanced.stderr));
    assert!(text(&advanced.stdout).trim().is_empty());

    let universe_inspection = run(&["inspect", "--state", state_text]);
    assert!(universe_inspection.status.success());
    assert!(text(&universe_inspection.stdout).contains("Elapsed time: 100 kyr"));

    let contents = fs::read_to_string(&state).unwrap();
    let star_record = contents
        .lines()
        .find(|line| line.starts_with("S|"))
        .unwrap();
    let star_id = format!("S-{}", star_record.split('|').nth(1).unwrap());
    let inspected = run(&["inspect", "--state", state_text, &star_id]);
    assert!(inspected.status.success(), "{}", text(&inspected.stderr));
    assert!(text(&inspected.stdout).contains(&format!("STAR {star_id}")));
    assert!(text(&inspected.stdout).contains("Age at epoch:"));
    assert!(text(&inspected.stdout).contains("Current mass:"));
    assert!(text(&inspected.stdout).contains("Modeled XUV luminosity:"));
    assert!(text(&inspected.stdout).contains("Birth composition: H"));
    assert!(text(&inspected.stdout).contains("Source cluster: CL-"));
    assert!(text(&inspected.stdout).contains("Source cloud: GC-"));
    let planet_record = contents
        .lines()
        .find(|line| line.starts_with("P|"))
        .unwrap();
    let planet_id = format!("P-{}", planet_record.split('|').nth(1).unwrap());
    let inspected_planet = run(&["inspect", "--state", state_text, &planet_id]);
    assert!(inspected_planet.status.success());
    assert!(text(&inspected_planet.stdout).contains("Modeled habitable-zone residence:"));
    assert!(text(&inspected_planet.stdout).contains("In modeled habitable zone:"));
    assert!(text(&inspected_planet.stdout).contains("Birth atmosphere:"));
    assert!(text(&inspected_planet.stdout).contains("Modeled atmosphere loss:"));
    assert!(text(&inspected_planet.stdout).contains("Modeled XUV flux:"));
    let cloud_record = contents
        .lines()
        .find(|line| line.starts_with("H|"))
        .unwrap();
    let cloud_id = format!("GC-{}", cloud_record.split('|').nth(1).unwrap());
    let inspected_cloud = run(&["inspect", "--state", state_text, &cloud_id]);
    assert!(
        inspected_cloud.status.success(),
        "{}",
        text(&inspected_cloud.stderr)
    );
    assert!(text(&inspected_cloud.stdout).contains(&format!("GAS CLOUD {cloud_id}")));
    let cluster_record = contents
        .lines()
        .find(|line| line.starts_with("L|"))
        .unwrap();
    let cluster_id = format!("CL-{}", cluster_record.split('|').nth(1).unwrap());
    let inspected_cluster = run(&["inspect", "--state", state_text, &cluster_id]);
    assert!(
        inspected_cluster.status.success(),
        "{}",
        text(&inspected_cluster.stderr)
    );
    assert!(text(&inspected_cluster.stdout).contains(&format!("STAR CLUSTER {cluster_id}")));
    assert!(text(&inspected_cluster.stdout).contains("Phase: embedded"));
    assert!(text(&inspected_cluster.stdout).contains("Characteristic radius: "));
    assert!(text(&inspected_cluster.stdout).contains("Estimated bound systems: 1/1"));

    let materialized = run(&["materialize", "--state", state_text, "--region", "18,-4,91"]);
    assert!(
        materialized.status.success(),
        "{}",
        text(&materialized.stderr)
    );
    let materialized_output = text(&materialized.stdout);
    assert!(materialized_output.contains("Region 18,-4,91 materialized"));
    let region_star = materialized_output
        .lines()
        .find_map(|line| line.trim().strip_prefix("Example star: "))
        .unwrap();

    let region_inspection = run(&[
        "inspect",
        "--state",
        state_text,
        "--region",
        "18,-4,91",
        region_star,
    ]);
    assert!(
        region_inspection.status.success(),
        "{}",
        text(&region_inspection.stderr)
    );
    assert!(text(&region_inspection.stdout).contains(region_star));

    let unloaded = run(&["unload", "--state", state_text, "--region", "18,-4,91"]);
    assert!(unloaded.status.success(), "{}", text(&unloaded.stderr));
    let regions = run(&["regions", "--state", state_text]);
    assert!(regions.status.success(), "{}", text(&regions.stderr));
    assert!(text(&regions.stdout).contains("18,-4,91: unloaded"));

    let temporary_files: Vec<_> = fs::read_dir(directory.path())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(temporary_files.is_empty());
}

#[test]
fn creates_and_materializes_a_secondary_galaxy() {
    let directory = TestDirectory::new();
    let state = directory.path().join("multi-galaxy.state");
    let state_text = state.to_str().unwrap();
    let created = run(&[
        "new",
        "--seed",
        "42",
        "--galaxies",
        "3",
        "--star-systems",
        "2",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));

    let listed = run(&["galaxies", "--state", state_text]);
    assert!(listed.status.success(), "{}", text(&listed.stderr));
    let listed_text = text(&listed.stdout);
    let galaxy_ids: Vec<_> = listed_text
        .lines()
        .filter_map(|line| line.trim().split(':').next())
        .filter(|value| value.starts_with("G-"))
        .collect();
    assert_eq!(galaxy_ids.len(), 3);

    let materialized = run(&[
        "materialize",
        "--state",
        state_text,
        "--galaxy",
        galaxy_ids[1],
        "--region",
        "0,0,0",
    ]);
    assert!(
        materialized.status.success(),
        "{}",
        text(&materialized.stderr)
    );
    assert!(text(&materialized.stdout).contains(galaxy_ids[1]));

    let regions = run(&["regions", "--state", state_text, "--galaxy", galaxy_ids[1]]);
    assert!(regions.status.success(), "{}", text(&regions.stderr));
    assert!(text(&regions.stdout).contains(&format!("{}@0,0,0", galaxy_ids[1])));
}

#[test]
fn stats_summarizes_all_materialized_regions_without_changing_state() {
    let directory = TestDirectory::new();
    let state = directory.path().join("stats.state");
    let state_text = state.to_str().unwrap();
    let created = run(&[
        "new",
        "--seed",
        "42",
        "--galaxies",
        "2",
        "--star-systems",
        "2",
        "--detail-all-galaxies",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));
    let saved_before = fs::read(&state).unwrap();
    let universe = Universe::load(&state).unwrap();
    let expected_gas: f64 = universe
        .matter_inventories()
        .map(|(_, inventory)| inventory.gas_solar_masses)
        .sum();

    let stats = run(&["stats", "--state", state_text]);
    assert!(stats.status.success(), "{}", text(&stats.stderr));
    let output = text(&stats.stdout);
    assert!(output.contains("Regions: 2 materialized / 2 known"));
    assert!(output.contains("Star systems: 4"));
    assert!(output.contains("Planets in modeled habitable zone:"));
    assert!(output.contains("Star formation events: 0"));
    assert!(output.contains("Stellar endpoint transitions: 0"));
    assert!(output.contains("Planetary impacts: 0"));
    assert!(output.contains(&format!("Gas: {expected_gas:.6e}")));
    assert!(output.contains("Tracked total:"));
    assert_eq!(fs::read(&state).unwrap(), saved_before);

    let materialized = run(&["materialize", "--state", state_text, "--region", "1,0,0"]);
    assert!(
        materialized.status.success(),
        "{}",
        text(&materialized.stderr)
    );
    let unloaded = run(&["unload", "--state", state_text, "--region", "1,0,0"]);
    assert!(unloaded.status.success(), "{}", text(&unloaded.stderr));
    let stats_after_unload = run(&["stats", "--state", state_text]);
    assert!(stats_after_unload.status.success());
    let output = text(&stats_after_unload.stdout);
    assert!(output.contains("Regions: 2 materialized / 3 known"));
    assert!(output.contains("Star systems: 4"));
}

#[test]
fn stats_filters_disk_flows_to_an_inclusive_tick_window() {
    let directory = TestDirectory::new();
    let state = directory.path().join("disk-matter.state");
    let state_text = state.to_str().unwrap();
    let mut config = universe_sim::SimulationConfig::new(42, "1 kyr".parse().unwrap());
    config.generation.star_systems = 8;
    config.generation.star_mass_solar_min = 0.2;
    config.generation.star_mass_solar_max = 1.0;
    config.generation.planets_per_system_min = 1;
    config.generation.planets_per_system_max = 1;
    let mut universe = Universe::new(config).unwrap();
    universe.advance_ticks(20_000).unwrap();
    universe.save(&state).unwrap();
    let checkpoint = fs::read(&state).unwrap();

    let stats = run(&[
        "stats",
        "--state",
        state_text,
        "--from-tick",
        "15000",
        "--through-tick",
        "15000",
    ]);
    assert!(stats.status.success(), "{}", text(&stats.stderr));
    let output = text(&stats.stdout);
    let window = universe.disk_matter_window(15_000, 15_000).unwrap();
    assert!(window.transferred_to_planets_solar_masses > 0.0);
    assert!(output.contains("ticks 15000..=15000"));
    assert!(output.contains(&format!(
        "Transferred to planets: {:.6e}",
        window.transferred_to_planets_solar_masses
    )));
    assert!(output.contains(&format!(
        "Closing disk mass: {:.6e}",
        window.closing_solar_masses
    )));
    assert!(output.contains("Dispersed: 0.000000e0"));

    let disk = universe
        .objects()
        .protoplanetary_disks()
        .find(|disk| disk.mass_transferred_to_planets().kilograms() > 0.0)
        .unwrap();
    let inspection = run(&["inspect", "--state", state_text, &disk.id().to_string()]);
    assert!(inspection.status.success(), "{}", text(&inspection.stderr));
    assert!(text(&inspection.stdout).contains(&format!(
        "Dispersed mass: {:.6e} solar masses",
        disk.dispersed_mass().solar_masses()
    )));
    let invalid = run(&[
        "stats",
        "--state",
        state_text,
        "--from-tick",
        "2",
        "--through-tick",
        "1",
    ]);
    assert!(!invalid.status.success());
    assert!(text(&invalid.stderr).contains("--from-tick"));
    assert_eq!(fs::read(&state).unwrap(), checkpoint);
}

#[test]
fn detailed_mode_populates_every_galaxy_and_advances_the_saved_state() {
    let directory = TestDirectory::new();
    let state = directory.path().join("detailed.state");
    let state_text = state.to_str().unwrap();
    let created = run(&[
        "new",
        "--seed",
        "42",
        "--galaxies",
        "3",
        "--star-systems",
        "4",
        "--detail-all-galaxies",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));
    assert!(text(&created.stdout).contains("Star systems: 12"));

    let regions = run(&["regions", "--state", state_text]);
    assert!(regions.status.success(), "{}", text(&regions.stderr));
    assert_eq!(
        text(&regions.stdout).matches("0,0,0: materialized").count(),
        3
    );

    let advanced = run(&["simulate", "--state", state_text, "--ticks", "10"]);
    assert!(advanced.status.success(), "{}", text(&advanced.stderr));
    let inspected = run(&["inspect", "--state", state_text]);
    assert!(inspected.status.success(), "{}", text(&inspected.stderr));
    assert!(text(&inspected.stdout).contains("Star systems: 12"));
}

#[test]
fn sparse_state_can_materialize_every_galaxy() {
    let directory = TestDirectory::new();
    let state = directory.path().join("sparse.state");
    let state_text = state.to_str().unwrap();
    let created = run(&[
        "new",
        "--seed",
        "42",
        "--galaxies",
        "3",
        "--star-systems",
        "4",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));
    let materialized = run(&["materialize", "--state", state_text, "--all-galaxies"]);
    assert!(
        materialized.status.success(),
        "{}",
        text(&materialized.stderr)
    );
    assert!(text(&materialized.stdout).contains("Newly materialized galaxies: 2"));
    assert!(text(&materialized.stdout).contains("Star systems: 12"));
}

#[test]
fn lists_persisted_galaxy_encounters_and_mergers() {
    let directory = TestDirectory::new();
    let state = directory.path().join("encounters.state");
    let state_text = state.to_str().unwrap();
    let created = run(&[
        "new",
        "--seed",
        "42",
        "--galaxies",
        "8",
        "--star-systems",
        "1",
        "--tick-length",
        "1 Myr",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));

    let advanced = run(&["simulate", "--state", state_text, "--ticks", "10000"]);
    assert!(advanced.status.success(), "{}", text(&advanced.stderr));
    assert!(text(&advanced.stdout).contains("merger"));

    let encounters = run(&["encounters", "--state", state_text]);
    assert!(encounters.status.success(), "{}", text(&encounters.stderr));
    let listed = text(&encounters.stdout);
    assert!(listed.contains("close passage"));
    assert!(listed.contains("merger"));

    let galaxies = run(&["galaxies", "--state", state_text]);
    assert!(galaxies.status.success(), "{}", text(&galaxies.stderr));
    assert!(text(&galaxies.stdout).contains("merged into"));
}

#[test]
fn filters_events_by_location_object_and_tick_range() {
    let directory = TestDirectory::new();
    let state = directory.path().join("universe.state");
    let state_text = state.to_str().unwrap();
    let created = run(&[
        "new",
        "--seed",
        "42",
        "--star-systems",
        "64",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));
    let advanced = run(&["simulate", "--state", state_text, "--ticks", "13000000000"]);
    assert!(advanced.status.success(), "{}", text(&advanced.stderr));

    let all = run(&["events", "--state", state_text, "--limit", "1000"]);
    assert!(all.status.success(), "{}", text(&all.stderr));
    let all_text = text(&all.stdout);
    let event = all_text
        .lines()
        .find(|line| line.starts_with("  Tick "))
        .expect("long simulation should record stellar events");
    let fields: Vec<_> = event.split_whitespace().collect();
    let tick = fields[1].trim_end_matches(':');
    let star = fields[2];
    let (galaxy, region) = event
        .split_once(" in ")
        .and_then(|(_, location)| location.split_once(" region "))
        .expect("event line includes galaxy and region");

    let filtered = run(&[
        "events",
        "--state",
        state_text,
        "--galaxy",
        galaxy,
        "--region",
        region,
        "--object",
        star,
        "--from-tick",
        tick,
        "--through-tick",
        tick,
        "--limit",
        "1000",
    ]);
    assert!(filtered.status.success(), "{}", text(&filtered.stderr));
    let filtered_text = text(&filtered.stdout);
    assert!(filtered_text.contains("(1 matching of "), "{filtered_text}");
    assert_eq!(
        filtered_text
            .lines()
            .filter(|line| line.starts_with("  Tick "))
            .count(),
        1,
        "{filtered_text}"
    );

    let invalid_range = run(&[
        "events",
        "--state",
        state_text,
        "--from-tick",
        "2",
        "--through-tick",
        "1",
    ]);
    assert!(!invalid_range.status.success());
    assert!(text(&invalid_range.stderr).contains("must be less than or equal"));

    let csv_path = directory.path().join("export.csv");
    let exported = run(&[
        "export",
        "--state",
        state_text,
        "--output",
        csv_path.to_str().unwrap(),
        "--dataset",
        "all",
        "--from-tick",
        tick,
        "--through-tick",
        tick,
    ]);
    assert!(exported.status.success(), "{}", text(&exported.stderr));
    let csv = fs::read_to_string(csv_path).unwrap();
    assert!(csv.starts_with("record,id,tick,galaxy_id,region,kind,"));
    assert!(csv.lines().any(|line| line.starts_with("event,")), "{csv}");
    assert!(csv.contains("summary,"));
    assert!(csv.contains("star_systems"));
    assert!(csv.contains("tracked_solar_masses"));
    assert!(csv.contains("disk_transferred_to_planets_solar_masses"));
    assert!(csv.contains("dispersed_disk_solar_masses"));
}

#[cfg(feature = "gpu")]
#[test]
fn wgpu_simulation_uses_an_adapter_or_leaves_the_checkpoint_untouched() {
    let directory = TestDirectory::new();
    let state = directory.path().join("universe.state");
    let state_text = state.to_str().unwrap();
    let created = run(&[
        "new",
        "--seed",
        "42",
        "--star-systems",
        "8",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));
    let before = fs::read(&state).unwrap();

    let simulated = run(&[
        "simulate",
        "--state",
        state_text,
        "--ticks",
        "1",
        "--backend",
        "wgpu",
    ]);
    if simulated.status.success() {
        assert!(
            text(&simulated.stdout).contains("wgpu propagated"),
            "{}",
            text(&simulated.stdout)
        );
        let checkpoint = fs::read_to_string(&state).unwrap();
        assert!(checkpoint.lines().any(|line| line == "tick=1"));
    } else {
        assert!(
            text(&simulated.stderr).contains("no compatible GPU adapter is available"),
            "{}",
            text(&simulated.stderr)
        );
        assert_eq!(fs::read(&state).unwrap(), before);
    }
}

#[test]
fn rejects_corrupted_or_incompatible_state_through_the_cli() {
    let directory = TestDirectory::new();
    let state = directory.path().join("universe.state");
    let state_text = state.to_str().unwrap();
    let created = run(&["new", "--seed", "7", "--output", state_text]);
    assert!(created.status.success(), "{}", text(&created.stderr));

    let contents = fs::read_to_string(&state).unwrap().replace(
        &format!(
            "state_format_version={}",
            universe_sim::simulation::STATE_FORMAT_VERSION
        ),
        "state_format_version=99",
    );
    fs::write(&state, contents).unwrap();
    let inspected = run(&["inspect", "--state", state_text]);
    assert!(!inspected.status.success());
    assert!(text(&inspected.stderr).contains("incompatible state"));
}

#[test]
fn continuous_mode_leaves_a_valid_completed_checkpoint_when_stopped() {
    let directory = TestDirectory::new();
    let state = directory.path().join("universe.state");
    let state_text = state.to_str().unwrap();
    let created = run(&[
        "new",
        "--seed",
        "99",
        "--tick-length",
        "1 year",
        "--output",
        state_text,
    ]);
    assert!(created.status.success(), "{}", text(&created.stderr));

    let mut child = Command::new(env!("CARGO_BIN_EXE_universe-sim"))
        .args([
            "--verbose",
            "simulate",
            "--state",
            state_text,
            "--continuous",
            "--checkpoint-every",
            "10",
            "--pace-ms",
            "10",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let mut advanced = false;
    for _ in 0..100 {
        thread::sleep(Duration::from_millis(20));
        let contents = fs::read_to_string(&state).unwrap();
        advanced = contents
            .lines()
            .find_map(|line| line.strip_prefix("tick="))
            .and_then(|tick| tick.parse::<u64>().ok())
            .is_some_and(|tick| tick > 0);
        if advanced {
            break;
        }
    }
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(advanced, "continuous mode did not complete a checkpoint");

    let inspected = run(&["inspect", "--state", state_text]);
    assert!(inspected.status.success(), "{}", text(&inspected.stderr));
}
