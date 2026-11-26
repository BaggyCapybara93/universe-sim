use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::io::{self, Write as _};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
#[cfg(feature = "gpu")]
use universe_sim::gpu::GpuKeplerBackend;
use universe_sim::{
    AstroEvent, AstroEventKind, GalaxyEncounterKind, GalaxyId, GasComposition,
    MAX_CONCURRENT_GALAXIES, ObjectId, ObjectRef, ObjectRegistry, PlanetStatus, RegionCoord,
    SimDuration, SimulationConfig, StellarStage, TickDuration, Universe,
};

#[derive(Debug, Parser)]
#[command(
    name = "universe-sim",
    version,
    about = "Deterministic astrophysical simulation foundation",
    after_help = "Durations use integer values such as 1s, '1 hour', 1000y, '10 kyr', or '1 Myr'."
)]
struct Cli {
    /// Emit structured diagnostic records to standard error.
    #[arg(short, long, action = ArgAction::Count, global = true)]
    verbose: u8,

    /// Worker threads to use; defaults to the CPUs available to this process.
    #[arg(long, value_name = "COUNT", global = true)]
    threads: Option<NonZeroUsize>,

    #[command(subcommand)]
    command: CliCommand,
}

#[derive(Debug, Subcommand)]
enum CliCommand {
    /// Create and save a new seeded universe.
    New(NewArgs),
    /// Advance a saved universe by a number of universal ticks.
    Simulate(SimulateArgs),
    /// Print the metadata in a saved universe.
    Inspect(InspectArgs),
    /// Generate a procedural region and keep it active in the saved state.
    Materialize(MaterializeArgs),
    /// Unload a non-origin region while retaining its sparse history.
    Unload(UnloadArgs),
    /// List known regions and their materialization state.
    Regions(RegionsArgs),
    /// List the deterministic galaxy catalog.
    Galaxies(GalaxiesArgs),
    /// List recorded stellar lifecycle events.
    Events(EventsArgs),
    /// List recorded galaxy close passages and mergers.
    Encounters(EncountersArgs),
    /// List unbound planets in materialized regions.
    RoguePlanets(RoguePlanetsArgs),
    /// Summarize materialized populations, recorded events, and matter.
    Stats(StatsArgs),
    /// Export recorded history and materialized summary data as CSV.
    Export(ExportArgs),
}

#[derive(Debug, Args)]
struct NewArgs {
    /// Seed used to generate the universe.
    #[arg(long, required_unless_present = "config", conflicts_with = "config")]
    seed: Option<u64>,

    /// Duration represented by one universal tick; defaults to one year.
    #[arg(
        long,
        value_name = "DURATION",
        value_parser = parse_tick_duration,
        conflicts_with = "config"
    )]
    tick_length: Option<TickDuration>,

    /// Number of star systems to generate initially; stars and planets vary procedurally.
    #[arg(long, value_name = "COUNT")]
    star_systems: Option<u32>,

    /// Number of deterministic galaxies in the sparse universe catalog.
    #[arg(long, value_name = "COUNT")]
    galaxies: Option<u16>,

    /// Generate explicit star systems and planets in every configured galaxy.
    #[arg(long)]
    detail_all_galaxies: bool,

    /// Read the seed and tick duration from a configuration file.
    #[arg(long, value_name = "PATH", conflicts_with_all = ["seed", "tick_length"])]
    config: Option<PathBuf>,

    /// Destination for the initial universe state.
    #[arg(long, value_name = "PATH", default_value = "universe.state")]
    output: PathBuf,
}

#[derive(Debug, Args)]
struct SimulateArgs {
    /// Existing universe state to advance.
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Number of universal ticks to advance.
    #[arg(
        long,
        required_unless_present = "continuous",
        conflicts_with = "continuous"
    )]
    ticks: Option<u64>,

    /// Continue advancing and checkpointing until interrupted.
    #[arg(long, conflicts_with = "ticks")]
    continuous: bool,

    /// Save after each batch of this many ticks.
    #[arg(long)]
    checkpoint_every: Option<NonZeroU64>,

    /// Pause after each continuous checkpoint; defaults to 1000 milliseconds.
    #[arg(long, requires = "continuous")]
    pace_ms: Option<u64>,

    /// Destination state; defaults to updating --state in place.
    #[arg(long, value_name = "PATH")]
    output: Option<PathBuf>,

    /// Maximum galaxies processed concurrently; all materialized galaxies still advance.
    #[arg(
        long,
        value_name = "COUNT",
        default_value = "4",
        value_parser = parse_galaxies_at_once
    )]
    galaxies_at_once: NonZeroUsize,

    /// Compute independent Kepler orbit batches with the optional wgpu backend.
    #[cfg(feature = "gpu")]
    #[arg(long, value_enum, default_value_t = ComputeBackend::Cpu)]
    backend: ComputeBackend,
}

#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Copy, ValueEnum, Default, PartialEq, Eq)]
enum ComputeBackend {
    #[default]
    Cpu,
    Wgpu,
}

#[derive(Debug, Args)]
struct InspectArgs {
    /// Universe state to inspect.
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Galaxy containing the region; defaults to the primary galaxy.
    #[arg(long, value_name = "G-ID")]
    galaxy: Option<GalaxyId>,

    /// Region containing the object.
    #[arg(long, default_value = "0,0,0", allow_hyphen_values = true)]
    region: RegionCoord,

    /// Optional object to inspect (G-, GC-, CL-, SYS-, S-, P-, and other body IDs).
    object: Option<ObjectId>,
}

#[derive(Debug, Args)]
struct MaterializeArgs {
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Galaxy to materialize within; defaults to the primary galaxy.
    #[arg(long, value_name = "G-ID", conflicts_with = "all_galaxies")]
    galaxy: Option<GalaxyId>,

    /// Procedural region coordinate in x,y,z form.
    #[arg(
        long,
        allow_hyphen_values = true,
        required_unless_present = "all_galaxies",
        conflicts_with = "all_galaxies"
    )]
    region: Option<RegionCoord>,

    /// Materialize the origin population in every configured galaxy.
    #[arg(long)]
    all_galaxies: bool,

    #[arg(long, value_name = "PATH")]
    output: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct UnloadArgs {
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Galaxy containing the region; defaults to the primary galaxy.
    #[arg(long, value_name = "G-ID")]
    galaxy: Option<GalaxyId>,

    /// Region coordinate in x,y,z form.
    #[arg(long, allow_hyphen_values = true)]
    region: RegionCoord,

    #[arg(long, value_name = "PATH")]
    output: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct RegionsArgs {
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Show only regions in this galaxy.
    #[arg(long, value_name = "G-ID")]
    galaxy: Option<GalaxyId>,
}

#[derive(Debug, Args)]
struct GalaxiesArgs {
    #[arg(long, value_name = "PATH")]
    state: PathBuf,
}

#[derive(Debug, Args)]
struct RoguePlanetsArgs {
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Show only planets born in this galaxy.
    #[arg(long, value_name = "G-ID")]
    galaxy: Option<GalaxyId>,

    /// Show only planets born in this region coordinate.
    #[arg(long, allow_hyphen_values = true)]
    region: Option<RegionCoord>,
}

#[derive(Debug, Args)]
struct EventsArgs {
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Maximum number of most-recent events to display.
    #[arg(long, default_value_t = 50)]
    limit: usize,

    /// Keep events in this galaxy.
    #[arg(long, value_name = "G-ID")]
    galaxy: Option<GalaxyId>,

    /// Keep events in this region (x,y,z).
    #[arg(long, allow_hyphen_values = true)]
    region: Option<RegionCoord>,

    /// Keep events of this kind (for example, core-collapse-supernova).
    #[arg(long, value_name = "KIND", value_parser = parse_event_kind)]
    kind: Option<AstroEventKind>,

    /// Keep events involving this star, companion star, or impacted planet.
    #[arg(long, value_name = "OBJECT-ID")]
    object: Option<ObjectId>,

    /// Include events at or after this universal tick.
    #[arg(long, value_name = "TICK")]
    from_tick: Option<u64>,

    /// Include events at or before this universal tick.
    #[arg(long, value_name = "TICK")]
    through_tick: Option<u64>,
}

#[derive(Debug, Args)]
struct EncountersArgs {
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Maximum number of most-recent encounters to display.
    #[arg(long, default_value_t = 50)]
    limit: usize,
}

#[derive(Debug, Args)]
struct StatsArgs {
    /// Universe state to summarize.
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Include disk transfers at or after this universal tick.
    #[arg(long, value_name = "TICK", default_value_t = 0)]
    from_tick: u64,

    /// Include disk transfers through this tick; defaults to the saved clock.
    #[arg(long, value_name = "TICK")]
    through_tick: Option<u64>,
}

#[derive(Debug, Args)]
struct ExportArgs {
    /// Universe state to export.
    #[arg(long, value_name = "PATH")]
    state: PathBuf,

    /// Destination CSV file.
    #[arg(long, value_name = "PATH")]
    output: PathBuf,

    /// Select history records, population summary, or both.
    #[arg(long, value_enum, default_value_t = ExportDataset::All)]
    dataset: ExportDataset,

    /// Include history records at or after this universal tick.
    #[arg(long, value_name = "TICK")]
    from_tick: Option<u64>,

    /// Include history records at or before this universal tick.
    #[arg(long, value_name = "TICK")]
    through_tick: Option<u64>,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum ExportDataset {
    All,
    History,
    Summary,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Some(threads) = cli.threads
        && let Err(error) = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .thread_name(|index| format!("universe-worker-{index}"))
            .build_global()
    {
        eprintln!("error: could not configure worker threads: {error}");
        return ExitCode::FAILURE;
    }
    let diagnostics = Diagnostics::new(cli.verbose > 0);
    match run(cli.command, &diagnostics) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(command: CliCommand, diagnostics: &Diagnostics) -> Result<(), CliError> {
    match command {
        CliCommand::New(args) => new_universe(args, diagnostics),
        CliCommand::Simulate(args) => simulate(args, diagnostics),
        CliCommand::Inspect(args) => inspect(args, diagnostics),
        CliCommand::Materialize(args) => materialize(args, diagnostics),
        CliCommand::Unload(args) => unload(args, diagnostics),
        CliCommand::Regions(args) => list_regions(args, diagnostics),
        CliCommand::Galaxies(args) => list_galaxies(args, diagnostics),
        CliCommand::Events(args) => list_events(args, diagnostics),
        CliCommand::Encounters(args) => list_encounters(args, diagnostics),
        CliCommand::RoguePlanets(args) => list_rogue_planets(args, diagnostics),
        CliCommand::Stats(args) => show_stats(args, diagnostics),
        CliCommand::Export(args) => export_csv(args, diagnostics),
    }
}

fn new_universe(args: NewArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let mut config = if let Some(path) = args.config {
        SimulationConfig::from_file(path)?
    } else {
        SimulationConfig::new(
            args.seed
                .expect("clap requires --seed when --config is absent"),
            args.tick_length.unwrap_or(default_tick_duration()),
        )
    };
    if let Some(star_systems) = args.star_systems {
        config.generation.star_systems = star_systems;
    }
    if let Some(galaxies) = args.galaxies {
        config.generation.galaxies = galaxies;
    }

    let mut universe = Universe::new(config)?;
    if args.detail_all_galaxies {
        universe.materialize_all_galaxy_origins()?;
    }
    diagnostics.emit("universe_generated", &universe, None);
    universe.save(&args.output)?;
    diagnostics.emit("state_saved", &universe, Some(&args.output));
    let counts = universe.materialized_counts();
    println!("Universe created.");
    println!("  ID: {}", universe.id());
    println!("  Seed: {}", universe.seed());
    println!("  Tick length: {}", universe.clock().tick_duration());
    println!("  Galaxies: {}", universe.galaxies().count());
    println!("  Gas clouds: {}", counts.gas_clouds);
    println!("  Star clusters: {}", counts.star_clusters);
    println!("  Star systems: {}", counts.star_systems);
    println!("  Stars: {}", counts.stars);
    println!("  Planets: {}", counts.planets);
    println!("  Moons: {}", counts.moons);
    println!("  Individual asteroids: {}", counts.asteroids);
    println!("  Individual comets: {}", counts.comets);
    println!("  Asteroid belts: {}", counts.asteroid_belts);
    println!("  Comet clouds: {}", counts.comet_clouds);
    println!("  Debris disks: {}", counts.debris_disks);
    println!("  Protoplanetary disks: {}", counts.protoplanetary_disks);
    println!(
        "  Star-forming gas: {:.3} solar masses",
        universe.objects().gas_reservoir_solar_masses()
    );
    print_gas_composition(universe.objects().gas_composition());
    println!(
        "  Total bodies: {}",
        counts.stars + counts.planets + counts.moons + counts.asteroids + counts.comets
    );
    println!(
        "  Total objects: {}",
        universe.galaxies().count()
            + counts.gas_clouds
            + counts.star_clusters
            + counts.star_systems
            + counts.stars
            + counts.planets
            + counts.moons
            + counts.asteroids
            + counts.comets
            + counts.asteroid_belts
            + counts.comet_clouds
            + counts.debris_disks
            + counts.protoplanetary_disks
    );
    println!("  State: {}", args.output.display());
    Ok(())
}

fn simulate(args: SimulateArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    #[cfg(feature = "gpu")]
    let gpu_backend = if args.backend == ComputeBackend::Wgpu {
        let backend =
            GpuKeplerBackend::new().map_err(|error| CliError::message(error.to_string()))?;
        let adapter = backend.adapter_info();
        println!(
            "Using wgpu adapter: {} ({:?})",
            adapter.name, adapter.backend
        );
        Some(backend)
    } else {
        None
    };
    let output = args.output.unwrap_or_else(|| args.state.clone());
    let mut universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    if args.continuous {
        let batch_size = args.checkpoint_every.map(NonZeroU64::get).unwrap_or(1_000);
        let pace = Duration::from_millis(args.pace_ms.unwrap_or(1_000));
        if diagnostics.enabled {
            println!("Continuous simulation started.");
            println!("  Checkpoint every: {batch_size} ticks");
            println!("  Pace: {} ms per checkpoint", pace.as_millis());
            println!("  Stop with Ctrl+C; the last completed checkpoint remains valid.");
            io::stdout().flush().map_err(CliError::from)?;
        }
        loop {
            let first_new_encounter = universe.galaxy_encounters().len();
            let new_events = advance_for_cli(
                &mut universe,
                batch_size,
                args.galaxies_at_once,
                #[cfg(feature = "gpu")]
                gpu_backend.as_ref(),
            )?;
            let new_encounters = universe.galaxy_encounters()[first_new_encounter..].to_vec();
            diagnostics.emit("simulation_advanced", &universe, None);
            universe.save(&output)?;
            diagnostics.emit("checkpoint_saved", &universe, Some(&output));
            if diagnostics.enabled {
                println!(
                    "Checkpoint: tick {}, elapsed {}, new events {}",
                    universe.clock().tick(),
                    universe.clock().elapsed(),
                    new_events.len()
                );
            }
            for event in &new_events {
                print_event(event, "  ", diagnostics.enabled);
            }
            for encounter in &new_encounters {
                print_encounter(*encounter, "  ");
            }
            io::stdout().flush().map_err(CliError::from)?;
            if !pace.is_zero() {
                thread::sleep(pace);
            }
        }
    }

    let ticks = args
        .ticks
        .expect("clap requires --ticks when --continuous is absent");
    let starting_tick = universe.clock().tick();
    let starting_encounter = universe.galaxy_encounters().len();
    let batch_size = args
        .checkpoint_every
        .map(NonZeroU64::get)
        .unwrap_or(ticks.max(1));
    let mut remaining = ticks;
    while remaining > 0 {
        let batch = remaining.min(batch_size);
        let _ = advance_for_cli(
            &mut universe,
            batch,
            args.galaxies_at_once,
            #[cfg(feature = "gpu")]
            gpu_backend.as_ref(),
        )?;
        remaining -= batch;
        diagnostics.emit("simulation_advanced", &universe, None);
        universe.save(&output)?;
        diagnostics.emit("checkpoint_saved", &universe, Some(&output));
    }
    if ticks == 0 {
        universe.save(&output)?;
        diagnostics.emit("checkpoint_saved", &universe, Some(&output));
    }

    let new_events = events_since(&universe, starting_tick);
    if diagnostics.enabled {
        println!("Simulation complete.");
        println!("  Universal tick: {}", universe.clock().tick());
        println!("  Elapsed time: {}", universe.clock().elapsed());
        println!("  New events: {}", new_events.len());
    }
    for event in &new_events {
        print_event(
            event,
            if diagnostics.enabled { "    " } else { "" },
            diagnostics.enabled,
        );
    }
    for encounter in &universe.galaxy_encounters()[starting_encounter..] {
        print_encounter(*encounter, if diagnostics.enabled { "    " } else { "" });
    }
    if diagnostics.enabled {
        println!("  State: {}", output.display());
    }
    Ok(())
}

fn advance_for_cli(
    universe: &mut Universe,
    ticks: u64,
    galaxies_at_once: NonZeroUsize,
    #[cfg(feature = "gpu")] gpu_backend: Option<&GpuKeplerBackend>,
) -> Result<Vec<AstroEvent>, CliError> {
    let first_new_event = universe.events().len();
    #[cfg(feature = "gpu")]
    if let Some(backend) = gpu_backend {
        let gpu_orbits_before = backend.dispatched_orbits();
        universe.advance_ticks_bounded_with_gpu(ticks, galaxies_at_once, backend)?;
        let gpu_orbits = backend.dispatched_orbits() - gpu_orbits_before;
        if gpu_orbits == 0 {
            println!("wgpu dispatched no independent Kepler orbits in this batch");
        } else {
            println!("wgpu propagated {gpu_orbits} independent Kepler orbits");
        }
    } else {
        universe.advance_ticks_bounded(ticks, galaxies_at_once)?;
    }
    #[cfg(not(feature = "gpu"))]
    universe.advance_ticks_bounded(ticks, galaxies_at_once)?;
    Ok(universe.events()[first_new_event..].to_vec())
}

fn events_since(universe: &Universe, starting_tick: u64) -> Vec<&universe_sim::AstroEvent> {
    universe
        .events()
        .iter()
        .filter(|event| event.tick() > starting_tick)
        .collect()
}

fn print_event(event: &universe_sim::AstroEvent, indentation: &str, detailed: bool) {
    if event.from() == event.to() {
        println!(
            "{indentation}Tick {}: {} ({}) occurred in {} region {}",
            event.tick(),
            event.star_id(),
            event.kind(),
            event.galaxy_id(),
            event.region()
        );
    } else {
        println!(
            "{indentation}Tick {}: {} ({}) changed from {} to {} in {} region {}",
            event.tick(),
            event.star_id(),
            event.kind(),
            event.from(),
            event.to(),
            event.galaxy_id(),
            event.region()
        );
    }
    if detailed {
        if event.natal_kick_meters_per_second() > 0 {
            println!(
                "{indentation}  Natal kick: {:.1} km/s",
                f64::from(event.natal_kick_meters_per_second()) / 1_000.0
            );
        }
        for impact in event.impacts() {
            println!(
                "{indentation}  Impact: {} was {}",
                impact.planet_id, impact.kind
            );
        }
        if let Some(related_star_id) = event.related_star_id() {
            println!("{indentation}  Related star: {related_star_id}");
        }
    } else if !event.impacts().is_empty() {
        println!(
            "{indentation}  Planetary impacts: {} (use --verbose for details)",
            event.impacts().len()
        );
    }
}

fn inspect(args: InspectArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    let galaxy_id = args.galaxy.unwrap_or_else(|| universe.primary_galaxy_id());
    if let Some(id) = args.object {
        let objects = universe
            .region_objects_in(galaxy_id, args.region)
            .ok_or_else(|| {
                CliError::message(format!(
                    "region {} in {} is not materialized; run the materialize command first",
                    args.region, galaxy_id
                ))
            })?;
        let dynamics = match id {
            ObjectId::StarSystem(system_id) => objects.dynamics_mode(system_id),
            _ => None,
        };
        let object = objects
            .find(id)
            .ok_or_else(|| CliError::message(format!("object {id} was not found")))?;
        print_object(object, objects, &universe);
        if let Some(dynamics) = dynamics {
            println!("  Dynamics: {dynamics}");
        }
        return Ok(());
    }

    let counts = universe.materialized_counts();
    println!("UNIVERSE {}", universe.id());
    println!("  Seed: {}", universe.seed());
    println!("  Universal tick: {}", universe.clock().tick());
    println!("  Tick length: {}", universe.clock().tick_duration());
    println!("  Elapsed time: {}", universe.clock().elapsed());
    println!("  Galaxies: {}", universe.galaxies().count());
    println!("  Active galaxies: {}", universe.active_galaxy_count());
    println!("  Gas clouds: {}", counts.gas_clouds);
    println!("  Star clusters: {}", counts.star_clusters);
    println!("  Star systems: {}", counts.star_systems);
    println!("  Stars: {}", counts.stars);
    println!("  Planets: {}", counts.planets);
    println!("  Moons: {}", counts.moons);
    println!("  Individual asteroids: {}", counts.asteroids);
    println!("  Individual comets: {}", counts.comets);
    println!("  Asteroid belts: {}", counts.asteroid_belts);
    println!("  Comet clouds: {}", counts.comet_clouds);
    println!("  Debris disks: {}", counts.debris_disks);
    println!("  Protoplanetary disks: {}", counts.protoplanetary_disks);
    println!(
        "  Star-forming gas: {:.3} solar masses",
        universe.objects().gas_reservoir_solar_masses()
    );
    print_gas_composition(universe.objects().gas_composition());
    println!("  Recorded events: {}", universe.events().len());
    println!(
        "  Galaxy encounters: {}",
        universe.galaxy_encounters().len()
    );
    println!("  Known regions: {}", universe.galaxy_regions().count());
    Ok(())
}

fn list_rogue_planets(args: RoguePlanetsArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    let mut found = false;
    for (region, planet) in universe.rogue_planets().filter(|(region, _)| {
        args.galaxy.is_none_or(|id| region.galaxy_id() == id)
            && args
                .region
                .is_none_or(|coordinate| region.coordinate() == coordinate)
    }) {
        found = true;
        let [x, y, z] = planet.position().meters();
        let ejection = planet.rogue_trajectory().map_or_else(
            || "ejection time unavailable".to_owned(),
            |trajectory| format!("ejected at {}", format_cosmic_time(trajectory.ejected_at())),
        );
        println!(
            "{}  {}  birth region {}  birth system {}  {ejection}  [{x:.3e}, {y:.3e}, {z:.3e}] m",
            planet.id(),
            region.galaxy_id(),
            region.coordinate(),
            planet.system_id(),
        );
    }
    if !found {
        println!("No rogue planets in the selected materialized regions.");
    }
    Ok(())
}

fn materialize(args: MaterializeArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let output = args.output.unwrap_or_else(|| args.state.clone());
    let mut universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    if args.all_galaxies {
        let created = universe.materialize_all_galaxy_origins()?;
        universe.save(&output)?;
        diagnostics.emit("state_saved", &universe, Some(&output));
        let counts = universe.materialized_counts();
        println!("Detailed origin populations are available in every galaxy.");
        println!("  Newly materialized galaxies: {created}");
        println!("  Star systems: {}", counts.star_systems);
        println!("  Stars: {}", counts.stars);
        println!("  Planets: {}", counts.planets);
        println!("  State: {}", output.display());
        return Ok(());
    }
    let region = args
        .region
        .expect("clap requires --region or --all-galaxies");
    let galaxy_id = args.galaxy.unwrap_or_else(|| universe.primary_galaxy_id());
    let created = universe.materialize_region_in(galaxy_id, region)?;
    universe.save(&output)?;
    diagnostics.emit("state_saved", &universe, Some(&output));
    let objects = universe
        .region_objects_in(galaxy_id, region)
        .expect("materialized region is available");
    let counts = objects.counts();
    println!(
        "Region {} {} in {}.",
        region,
        if created {
            "materialized"
        } else {
            "was already materialized"
        },
        galaxy_id
    );
    println!("  Star systems: {}", counts.star_systems);
    println!("  Gas clouds: {}", counts.gas_clouds);
    println!("  Star clusters: {}", counts.star_clusters);
    println!("  Stars: {}", counts.stars);
    println!("  Planets: {}", counts.planets);
    println!("  Moons: {}", counts.moons);
    println!("  Individual asteroids: {}", counts.asteroids);
    println!("  Individual comets: {}", counts.comets);
    println!(
        "  Star-forming gas: {:.3} solar masses",
        objects.gas_reservoir_solar_masses()
    );
    print_gas_composition(objects.gas_composition());
    if let Some(star) = objects.stars().next() {
        println!("  Example star: {}", star.id());
    }
    println!("  State: {}", output.display());
    Ok(())
}

fn unload(args: UnloadArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let output = args.output.unwrap_or_else(|| args.state.clone());
    let mut universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    let galaxy_id = args.galaxy.unwrap_or_else(|| universe.primary_galaxy_id());
    let removed = universe.unload_region_in(galaxy_id, args.region)?;
    universe.save(&output)?;
    diagnostics.emit("state_saved", &universe, Some(&output));
    println!(
        "Region {} {} in {}.",
        args.region,
        if removed {
            "unloaded"
        } else {
            "was already unloaded"
        },
        galaxy_id
    );
    println!("  Sparse history retained: yes");
    println!("  State: {}", output.display());
    Ok(())
}

fn list_regions(args: RegionsArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    println!("KNOWN REGIONS");
    for (key, last_updated_tick, materialized) in universe.galaxy_regions() {
        if args.galaxy.is_some_and(|galaxy| galaxy != key.galaxy_id()) {
            continue;
        }
        println!(
            "  {}: {}, last updated at tick {}",
            key,
            if materialized {
                "materialized"
            } else {
                "unloaded"
            },
            last_updated_tick
        );
    }
    Ok(())
}

fn list_galaxies(args: GalaxiesArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    println!("GALAXIES");
    for galaxy in universe.galaxies() {
        let [x, y, z] = galaxy.position().meters();
        let [vx, vy, vz] = galaxy.velocity().meters_per_second();
        println!(
            "  {}: {}, radius {:.0} pc, position [{:.3e}, {:.3e}, {:.3e}] m, velocity [{:.0}, {:.0}, {:.0}] m/s{}",
            galaxy.id(),
            galaxy.morphology(),
            galaxy.radius_parsecs(),
            x,
            y,
            z,
            vx,
            vy,
            vz,
            galaxy
                .merged_into()
                .map_or_else(String::new, |id| format!(", merged into {id}")),
        );
        if let Some(black_hole) = universe.central_black_hole(galaxy.id()) {
            print_central_black_hole(black_hole, "    ");
        }
    }
    Ok(())
}

fn list_events(args: EventsArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    if let (Some(from), Some(through)) = (args.from_tick, args.through_tick)
        && from > through
    {
        return Err(CliError::message(
            "--from-tick must be less than or equal to --through-tick",
        ));
    }
    let filtered: Vec<_> = universe
        .events()
        .iter()
        .filter(|event| args.galaxy.is_none_or(|value| event.galaxy_id() == value))
        .filter(|event| args.region.is_none_or(|value| event.region() == value))
        .filter(|event| args.kind.is_none_or(|value| event.kind() == value))
        .filter(|event| {
            args.object.is_none_or(|object| match object {
                ObjectId::Star(id) => event.star_id() == id || event.related_star_id() == Some(id),
                ObjectId::Planet(id) => event.impacts().iter().any(|impact| impact.planet_id == id),
                _ => false,
            })
        })
        .filter(|event| args.from_tick.is_none_or(|tick| event.tick() >= tick))
        .filter(|event| args.through_tick.is_none_or(|tick| event.tick() <= tick))
        .collect();
    println!(
        "STELLAR EVENTS ({} matching of {} total)",
        filtered.len(),
        universe.events().len()
    );
    let skip = filtered.len().saturating_sub(args.limit);
    for event in filtered.into_iter().skip(skip) {
        print_event(event, "  ", true);
    }
    Ok(())
}

fn list_encounters(args: EncountersArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    println!("GALAXY ENCOUNTERS ({})", universe.galaxy_encounters().len());
    let skip = universe
        .galaxy_encounters()
        .len()
        .saturating_sub(args.limit);
    for encounter in universe.galaxy_encounters().iter().skip(skip) {
        print_encounter(*encounter, "  ");
    }
    Ok(())
}

fn export_csv(args: ExportArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    if args.state == args.output {
        return Err(CliError::message(
            "--output must not refer to the input --state file",
        ));
    }
    if let (Some(from), Some(through)) = (args.from_tick, args.through_tick)
        && from > through
    {
        return Err(CliError::message(
            "--from-tick must be less than or equal to --through-tick",
        ));
    }
    let universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    let include_history = matches!(args.dataset, ExportDataset::All | ExportDataset::History);
    let include_summary = matches!(args.dataset, ExportDataset::All | ExportDataset::Summary);
    let mut csv = String::from(
        "record,id,tick,galaxy_id,region,kind,object_id,related_object_id,from,to,detail,key,value\n",
    );

    if include_history {
        for event in universe.events().iter().filter(|event| {
            args.from_tick.is_none_or(|tick| event.tick() >= tick)
                && args.through_tick.is_none_or(|tick| event.tick() <= tick)
        }) {
            append_csv_row(
                &mut csv,
                [
                    "event".to_owned(),
                    event.id().to_string(),
                    event.tick().to_string(),
                    event.galaxy_id().to_string(),
                    event.region().to_string(),
                    event.kind().to_string(),
                    event.star_id().to_string(),
                    event
                        .related_star_id()
                        .map_or_else(String::new, |id| id.to_string()),
                    event.from().to_string(),
                    event.to().to_string(),
                    String::new(),
                    String::new(),
                    String::new(),
                ],
            );
            for impact in event.impacts() {
                append_csv_row(
                    &mut csv,
                    [
                        "impact".to_owned(),
                        event.id().to_string(),
                        event.tick().to_string(),
                        event.galaxy_id().to_string(),
                        event.region().to_string(),
                        event.kind().to_string(),
                        event.star_id().to_string(),
                        impact.planet_id.to_string(),
                        String::new(),
                        String::new(),
                        impact.kind.to_string(),
                        String::new(),
                        String::new(),
                    ],
                );
            }
        }
        for encounter in universe.galaxy_encounters().iter().filter(|encounter| {
            args.from_tick.is_none_or(|tick| encounter.tick() >= tick)
                && args
                    .through_tick
                    .is_none_or(|tick| encounter.tick() <= tick)
        }) {
            append_csv_row(
                &mut csv,
                [
                    "encounter".to_owned(),
                    format!("GE-{}", encounter.id()),
                    encounter.tick().to_string(),
                    encounter.first().to_string(),
                    String::new(),
                    encounter.kind().to_string(),
                    encounter.first().to_string(),
                    encounter.second().to_string(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                ],
            );
        }
    }

    if include_summary {
        let counts = universe.materialized_counts();
        let matter = universe.materialized_matter_inventory();
        let disk = universe
            .disk_matter_window(0, universe.clock().tick())
            .expect("valid disk window");
        let known_regions = universe.galaxy_regions().count();
        let materialized_regions = universe
            .galaxy_regions()
            .filter(|(_, _, materialized)| *materialized)
            .count();
        let summaries = [
            ("tick", universe.clock().tick().to_string()),
            ("elapsed", universe.clock().elapsed().to_string()),
            ("galaxies", counts.galaxies.to_string()),
            ("known_regions", known_regions.to_string()),
            ("materialized_regions", materialized_regions.to_string()),
            ("gas_clouds", counts.gas_clouds.to_string()),
            ("star_clusters", counts.star_clusters.to_string()),
            ("star_systems", counts.star_systems.to_string()),
            ("stars", counts.stars.to_string()),
            ("planets", counts.planets.to_string()),
            ("moons", counts.moons.to_string()),
            ("asteroids", counts.asteroids.to_string()),
            ("comets", counts.comets.to_string()),
            ("asteroid_belts", counts.asteroid_belts.to_string()),
            ("comet_clouds", counts.comet_clouds.to_string()),
            ("debris_disks", counts.debris_disks.to_string()),
            (
                "protoplanetary_disks",
                counts.protoplanetary_disks.to_string(),
            ),
            ("gas_reservoirs", counts.gas_reservoirs.to_string()),
            ("gas_solar_masses", matter.gas_solar_masses.to_string()),
            (
                "stellar_solar_masses",
                matter.stellar_solar_masses.to_string(),
            ),
            (
                "protoplanetary_disk_solar_masses",
                matter.protoplanetary_disk_solar_masses.to_string(),
            ),
            (
                "dispersed_disk_solar_masses",
                matter.dispersed_disk_solar_masses.to_string(),
            ),
            (
                "disk_funded_solar_masses",
                disk.funded_solar_masses.to_string(),
            ),
            (
                "disk_transferred_to_planets_solar_masses",
                disk.transferred_to_planets_solar_masses.to_string(),
            ),
            (
                "disk_transferred_to_moons_solar_masses",
                disk.transferred_to_moons_solar_masses.to_string(),
            ),
            (
                "disk_unrecorded_solar_masses",
                disk.unrecorded_solar_masses.to_string(),
            ),
            (
                "planet_solar_masses",
                matter.planet_solar_masses.to_string(),
            ),
            ("moon_solar_masses", matter.moon_solar_masses.to_string()),
            (
                "asteroid_solar_masses",
                matter.asteroid_solar_masses.to_string(),
            ),
            ("comet_solar_masses", matter.comet_solar_masses.to_string()),
            (
                "aggregate_solar_masses",
                matter.aggregate_solar_masses.to_string(),
            ),
            (
                "tracked_solar_masses",
                matter.tracked_solar_masses().to_string(),
            ),
            (
                "gas_metal_solar_masses",
                matter.gas_metal_solar_masses.to_string(),
            ),
            (
                "stellar_birth_metal_proxy_solar_masses",
                matter.stellar_birth_metal_proxy_solar_masses.to_string(),
            ),
            (
                "disk_birth_metal_proxy_solar_masses",
                matter.disk_birth_metal_proxy_solar_masses.to_string(),
            ),
            (
                "disk_products_metal_proxy_solar_masses",
                matter.disk_products_metal_proxy_solar_masses.to_string(),
            ),
            (
                "tracked_metal_proxy_solar_masses",
                matter.tracked_metal_proxy_solar_masses().to_string(),
            ),
            ("recorded_events", universe.events().len().to_string()),
            (
                "recorded_encounters",
                universe.galaxy_encounters().len().to_string(),
            ),
        ];
        for (key, value) in summaries {
            append_csv_row(
                &mut csv,
                [
                    "summary".to_owned(),
                    String::new(),
                    universe.clock().tick().to_string(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    key.to_owned(),
                    value,
                ],
            );
        }
    }

    std::fs::write(&args.output, csv)?;
    diagnostics.emit("csv_export_written", &universe, Some(&args.output));
    Ok(())
}

fn append_csv_row<const N: usize>(output: &mut String, fields: [String; N]) {
    for (index, field) in fields.iter().enumerate() {
        if index != 0 {
            output.push(',');
        }
        if field.contains([',', '"', '\n', '\r']) {
            output.push('"');
            for character in field.chars() {
                if character == '"' {
                    output.push('"');
                }
                output.push(character);
            }
            output.push('"');
        } else {
            output.push_str(field);
        }
    }
    output.push('\n');
}

fn show_stats(args: StatsArgs, diagnostics: &Diagnostics) -> Result<(), CliError> {
    let universe = Universe::load(&args.state)?;
    diagnostics.emit("state_loaded", &universe, Some(&args.state));
    let saved_tick = universe.clock().tick();
    let through = args.through_tick.unwrap_or(saved_tick);
    let disk = universe
        .disk_matter_window(args.from_tick, through)
        .ok_or_else(|| {
            CliError::message(
                "--from-tick must be less than or equal to the end of the disk window",
            )
        })?;
    let counts = universe.materialized_counts();
    let mut known_regions = 0;
    let mut materialized_regions = 0;
    let mut white_dwarfs = 0;
    let mut neutron_stars = 0;
    let mut black_holes = 0;
    let mut stable_planets = 0;
    let mut irradiated_planets = 0;
    let mut unbound_planets = 0;
    let mut destroyed_planets = 0;
    let mut planets_in_habitable_zone = 0;
    for (key, _, materialized) in universe.galaxy_regions() {
        known_regions += 1;
        if !materialized {
            continue;
        }
        materialized_regions += 1;
        let objects = universe
            .region_objects_in(key.galaxy_id(), key.coordinate())
            .expect("materialized region has an object registry");
        for star in objects.stars() {
            match star.stage() {
                StellarStage::WhiteDwarf => white_dwarfs += 1,
                StellarStage::NeutronStar => neutron_stars += 1,
                StellarStage::BlackHole => black_holes += 1,
                _ => {}
            }
        }
        for planet in objects.planets() {
            if planet.is_in_habitable_zone()
                && matches!(
                    planet.status(),
                    PlanetStatus::Stable | PlanetStatus::Irradiated
                )
            {
                planets_in_habitable_zone += 1;
            }
            match planet.status() {
                PlanetStatus::Stable => stable_planets += 1,
                PlanetStatus::Irradiated => irradiated_planets += 1,
                PlanetStatus::Unbound => unbound_planets += 1,
                PlanetStatus::Destroyed => destroyed_planets += 1,
            }
        }
    }

    let mut event_kinds = BTreeMap::<String, usize>::new();
    let mut births = 0;
    let mut stellar_endpoints = 0;
    let mut impacts = 0;
    for event in universe.events() {
        *event_kinds.entry(event.kind().to_string()).or_default() += 1;
        if event.kind() == AstroEventKind::StarFormation {
            births += 1;
        }
        if event.from() != event.to()
            && matches!(
                event.to(),
                StellarStage::WhiteDwarf
                    | StellarStage::NeutronStar
                    | StellarStage::BlackHole
                    | StellarStage::Disrupted
            )
        {
            stellar_endpoints += 1;
        }
        impacts += event.impacts().len();
    }
    let close_passages = universe
        .galaxy_encounters()
        .iter()
        .filter(|encounter| encounter.kind() == GalaxyEncounterKind::ClosePass)
        .count();
    let mergers = universe.galaxy_encounters().len() - close_passages;

    let matter = universe.materialized_matter_inventory();

    println!("STATS {}", universe.id());
    println!(
        "  Tick: {} ({})",
        universe.clock().tick(),
        universe.clock().elapsed()
    );
    println!(
        "  Galaxies: {} active / {} cataloged",
        universe.active_galaxy_count(),
        counts.galaxies
    );
    println!("  Regions: {materialized_regions} materialized / {known_regions} known");
    println!("CURRENT MATERIALIZED POPULATION");
    println!("  Star systems: {}", counts.star_systems);
    println!("  Stars: {}", counts.stars);
    println!("  Planets: {}", counts.planets);
    println!("  Planets in modeled habitable zone: {planets_in_habitable_zone}");
    println!("  Moons: {}", counts.moons);
    println!(
        "  Stellar remnants: {white_dwarfs} white dwarfs, {neutron_stars} neutron stars, {black_holes} black holes"
    );
    println!(
        "  Planet status: {stable_planets} stable, {irradiated_planets} irradiated, {unbound_planets} unbound, {destroyed_planets} destroyed"
    );
    println!("RECORDED HISTORY");
    println!("  Stellar events: {}", universe.events().len());
    println!("  Star formation events: {births}");
    println!("  Stellar endpoint transitions: {stellar_endpoints}");
    println!("  Planetary impacts: {impacts}");
    println!("  Galaxy encounters: {close_passages} close passages, {mergers} mergers");
    if !event_kinds.is_empty() {
        println!("  Event kinds:");
        for (kind, count) in event_kinds {
            println!("    {kind}: {count}");
        }
    }
    println!("MATTER IN MATERIALIZED REGIONS (solar masses)");
    println!("  Gas: {:.6e}", matter.gas_solar_masses);
    println!("  Stars: {:.6e}", matter.stellar_solar_masses);
    println!(
        "  Protoplanetary disks: {:.6e}",
        matter.protoplanetary_disk_solar_masses
    );
    println!(
        "  Dispersed disk material: {:.6e}",
        matter.dispersed_disk_solar_masses
    );
    println!("  Planets: {:.6e}", matter.planet_solar_masses);
    println!("  Moons: {:.6e}", matter.moon_solar_masses);
    println!(
        "  Individual asteroids: {:.6e}",
        matter.asteroid_solar_masses
    );
    println!("  Individual comets: {:.6e}", matter.comet_solar_masses);
    println!("  Tracked total: {:.6e}", matter.tracked_solar_masses());
    println!(
        "  Aggregate small-body populations (may overlap sampled bodies): {:.6e}",
        matter.aggregate_solar_masses
    );
    println!(
        "  Tracked metal proxy: {:.6e}",
        matter.tracked_metal_proxy_solar_masses()
    );
    println!(
        "DISK MATTER IN MATERIALIZED REGIONS (solar masses, ticks {}..={through})",
        args.from_tick
    );
    println!("  Opening disk mass: {:.6e}", disk.opening_solar_masses);
    println!(
        "  Added to disk accounting: {:.6e}",
        disk.funded_solar_masses
    );
    println!(
        "  Transferred to planets: {:.6e}",
        disk.transferred_to_planets_solar_masses
    );
    println!(
        "  Transferred to moons: {:.6e}",
        disk.transferred_to_moons_solar_masses
    );
    println!("  Dispersed: {:.6e}", disk.dispersed_solar_masses);
    println!("  Closing disk mass: {:.6e}", disk.closing_solar_masses);
    println!(
        "  Disk mass with unrecorded history: {:.6e}",
        disk.unrecorded_solar_masses
    );
    Ok(())
}

fn print_encounter(encounter: universe_sim::GalaxyEncounter, indentation: &str) {
    println!(
        "{indentation}Tick {}: {} and {} — {}",
        encounter.tick(),
        encounter.first(),
        encounter.second(),
        encounter.kind()
    );
}

fn print_central_black_hole(black_hole: universe_sim::CentralBlackHole, indentation: &str) {
    println!(
        "{indentation}Central black hole: {:.3e} solar masses",
        black_hole.mass_solar()
    );
    println!("{indentation}  Spin: {:.3}", black_hole.spin());
    println!("{indentation}  AGN phase: {}", black_hole.phase());
    println!(
        "{indentation}  Eddington ratio: {:.3e}",
        black_hole.eddington_ratio()
    );
    println!(
        "{indentation}  Accretion rate: {:.3e} solar masses/year",
        black_hole.accretion_rate_solar_per_year()
    );
    println!(
        "{indentation}  Bolometric luminosity: {:.3e} W",
        black_hole.luminosity_watts()
    );
}

fn print_system_ancestry(objects: &ObjectRegistry, system_id: universe_sim::StarSystemId) {
    if let Some(cluster_id) = objects
        .star_system(system_id)
        .and_then(|system| system.cluster_id())
    {
        println!("  Source cluster: {cluster_id}");
        if let Some(cluster) = objects.star_cluster(cluster_id) {
            println!("  Source cloud: {}", cluster.cloud_id());
        }
    }
}

fn print_object(object: ObjectRef<'_>, objects: &ObjectRegistry, universe: &Universe) {
    match object {
        ObjectRef::Galaxy(galaxy) => {
            let [x, y, z] = galaxy.position().meters();
            println!("GALAXY {}", galaxy.id());
            println!("  Position: [{x:.3e}, {y:.3e}, {z:.3e}] m");
            println!("  Star systems: {}", galaxy.star_system_ids().len());
            if let Some(black_hole) = universe.central_black_hole(galaxy.id()) {
                print_central_black_hole(black_hole, "  ");
            }
        }
        ObjectRef::GasCloud(cloud) => {
            let [x, y, z] = cloud.position().meters();
            println!("GAS CLOUD {}", cloud.id());
            println!("  Galaxy: {}", cloud.galaxy_id());
            println!("  Kind: {:?}", cloud.kind());
            println!("  Mass: {:.6} solar masses", cloud.mass_solar());
            println!("  Metallicity: {:.6}", cloud.composition().metallicity());
            println!("  Clusters: {}", cloud.cluster_ids().len());
            if let Some(shock) = cloud.pending_shock() {
                println!(
                    "  Pending supernova shock: source {}, strength {:.3}, arrived at {}",
                    shock.source_star_id(),
                    shock.strength(),
                    shock.arrived_at()
                );
            }
            println!("  Position: [{x:.3e}, {y:.3e}, {z:.3e}] m");
        }
        ObjectRef::StarCluster(cluster) => {
            let evolution = cluster.evolution_at(universe.clock().elapsed());
            println!("STAR CLUSTER {}", cluster.id());
            println!("  Source cloud: {}", cluster.cloud_id());
            println!("  Formed at: {}", cluster.formed_at());
            println!("  Phase: {}", evolution.phase());
            println!(
                "  Characteristic radius: {:.3} pc",
                evolution.characteristic_radius_parsecs()
            );
            println!(
                "  Estimated bound systems: {}/{}",
                evolution.bound_system_count(),
                cluster.system_ids().len()
            );
            if let Some(source) = cluster.triggering_star_id() {
                println!("  Triggered by supernova: {source}");
            }
            println!(
                "  Systems: {}",
                cluster
                    .system_ids()
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        ObjectRef::StarSystem(system) => {
            let [x, y, z] = system.position().meters();
            let [vx, vy, vz] = system.velocity().meters_per_second();
            println!("STAR SYSTEM {}", system.id());
            println!("  Galaxy: {}", system.galaxy_id());
            print_system_ancestry(objects, system.id());
            println!("  Galactic component: {}", system.component());
            println!("  Star: {}", system.star_id());
            if !system.companion_star_ids().is_empty() {
                println!(
                    "  Companion stars: {}",
                    system
                        .companion_star_ids()
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            println!("  Planets: {}", system.planet_ids().len());
            println!("  Position: [{x:.3e}, {y:.3e}, {z:.3e}] m");
            println!("  Velocity: [{vx:.3e}, {vy:.3e}, {vz:.3e}] m/s");
        }
        ObjectRef::Star(star) => {
            let [x, y, z] = star.position().meters();
            let [vx, vy, vz] = star.velocity().meters_per_second();
            println!("STAR {}", star.id());
            println!("  System: {}", star.system_id());
            print_system_ancestry(objects, star.system_id());
            println!(
                "  Initial mass: {:.6} solar masses",
                star.initial_mass().solar_masses()
            );
            println!(
                "  Current mass: {:.6} solar masses",
                star.current_mass().solar_masses()
            );
            println!("  Age at epoch: {}", star.epoch_age());
            println!("  Age: {}", star.age());
            println!("  Stage: {}", star.stage());
            println!("  Metallicity: {:.6}", star.metallicity());
            print_composition("Birth composition", star.birth_composition());
            println!(
                "  Luminosity: {:.6} solar luminosities",
                star.luminosity().solar_luminosities()
            );
            println!(
                "  Modeled XUV luminosity: {:.3e} W",
                star.modeled_xuv_luminosity().watts()
            );
            println!("  Temperature: {:.2} K", star.temperature().kelvin());
            println!("  Position: [{x:.3e}, {y:.3e}, {z:.3e}] m");
            println!("  Velocity: [{vx:.3e}, {vy:.3e}, {vz:.3e}] m/s");
            if let Some(orbit) = star.orbital_elements() {
                println!(
                    "  Companion orbit: {:.6} AU, e={:.4}",
                    orbit.semi_major_axis().astronomical_units(),
                    orbit.eccentricity()
                );
            }
        }
        ObjectRef::Planet(planet) => {
            let [x, y, z] = planet.position().meters();
            let [vx, vy, vz] = planet.velocity().meters_per_second();
            println!("PLANET {}", planet.id());
            if planet.status() == PlanetStatus::Unbound {
                println!("  Birth system: {}", planet.system_id());
                println!("  Birth star: {}", planet.star_id());
            } else {
                println!("  System: {}", planet.system_id());
                println!("  Star: {}", planet.star_id());
            }
            print_system_ancestry(objects, planet.system_id());
            println!("  Mass: {:.6} Earth masses", planet.mass().earth_masses());
            println!("  Radius: {:.3} km", planet.radius().meters() / 1_000.0);
            println!("  Atmosphere: {}", planet.atmosphere());
            println!("  Birth atmosphere: {}", planet.birth_atmosphere());
            println!(
                "  Modeled atmosphere loss: {:.1}%",
                planet.atmosphere_loss_fraction() * 100.0
            );
            if planet.status() == PlanetStatus::Unbound {
                println!("  Status: Unbound (rogue planet)");
                if let Some(trajectory) = planet.rogue_trajectory() {
                    let at = trajectory.ejected_at();
                    let [lx, ly, lz] = trajectory.launch_position().meters();
                    println!(
                        "  Ejected at: {} ({} s)",
                        format_cosmic_time(at),
                        at.seconds()
                    );
                    println!("  Trajectory: ballistic drift in the birth galaxy frame");
                    println!("  Launch position: [{lx:.3e}, {ly:.3e}, {lz:.3e}] m");
                } else {
                    println!("  Trajectory: unavailable in this checkpoint");
                }
                println!("  Position: [{x:.3e}, {y:.3e}, {z:.3e}] m");
                println!("  Velocity: [{vx:.3e}, {vy:.3e}, {vz:.3e}] m/s");
                return;
            }
            println!(
                "  Equilibrium temperature: {:.2} K",
                planet.equilibrium_temperature().kelvin()
            );
            println!(
                "  Potentially habitable: {}",
                planet.is_potentially_habitable()
            );
            println!(
                "  In modeled habitable zone: {}",
                planet.is_in_habitable_zone()
            );
            if let Some(star) = objects.star(planet.star_id()) {
                let radius_m = planet.orbital_radius().meters();
                println!(
                    "  Modeled XUV flux: {:.3e} W/m^2",
                    star.modeled_xuv_luminosity().watts()
                        / (4.0 * std::f64::consts::PI * radius_m.powi(2))
                );
                match planet.modeled_habitable_zone_history(star, universe.clock().elapsed()) {
                    Ok(history) => {
                        println!(
                            "  Modeled habitable-zone residence: {}",
                            format_cosmic_time(history.total_duration())
                        );
                        for window in history.windows() {
                            if let Some(exit) = window.exited_at() {
                                println!(
                                    "    Entered at {}, exited at {}",
                                    format_cosmic_time(window.entered_at()),
                                    format_cosmic_time(exit)
                                );
                            } else {
                                println!(
                                    "    Entered at {}, ongoing",
                                    format_cosmic_time(window.entered_at())
                                );
                            }
                        }
                    }
                    Err(error) => println!("  Modeled habitable-zone history: {error}"),
                }
            }
            println!("  Status: {}", planet.status());
            println!(
                "  Orbital radius: {:.6} AU",
                planet.orbital_radius().astronomical_units()
            );
            println!(
                "  Eccentricity: {:.6}",
                planet.orbital_elements().eccentricity()
            );
            println!(
                "  Inclination: {:.3} degrees",
                planet
                    .orbital_elements()
                    .inclination()
                    .radians()
                    .to_degrees()
            );
            println!("  Position: [{x:.3e}, {y:.3e}, {z:.3e}] m");
            println!("  Velocity: [{vx:.3e}, {vy:.3e}, {vz:.3e}] m/s");
        }
        ObjectRef::Moon(moon) => {
            let [x, y, z] = moon.position().meters();
            let [vx, vy, vz] = moon.velocity().meters_per_second();
            println!("MOON {}", moon.id());
            println!("  System: {}", moon.system_id());
            println!("  Planet: {}", moon.planet_id());
            println!("  Mass: {:.6} Earth masses", moon.mass().earth_masses());
            println!("  Radius: {:.3} km", moon.radius().meters() / 1_000.0);
            println!(
                "  Orbital radius: {:.6} km",
                moon.orbital_radius().meters() / 1_000.0
            );
            println!(
                "  Eccentricity: {:.6}",
                moon.orbital_elements().eccentricity()
            );
            println!("  Position: [{x:.3e}, {y:.3e}, {z:.3e}] m");
            println!("  Velocity: [{vx:.3e}, {vy:.3e}, {vz:.3e}] m/s");
        }
        ObjectRef::Asteroid(asteroid) => {
            println!("ASTEROID {}", asteroid.id());
            println!("  Belt: {}", asteroid.belt_id());
            println!("  System: {}", asteroid.system_id());
            println!("  Mass: {:.3e} kg", asteroid.mass().kilograms());
            println!("  Radius: {:.3} km", asteroid.radius().meters() / 1_000.0);
            println!(
                "  Orbital radius: {:.6} AU",
                asteroid
                    .orbital_elements()
                    .semi_major_axis()
                    .astronomical_units()
            );
        }
        ObjectRef::Comet(comet) => {
            println!("COMET {}", comet.id());
            println!("  Cloud: {}", comet.cloud_id());
            println!("  System: {}", comet.system_id());
            println!("  Mass: {:.3e} kg", comet.mass().kilograms());
            println!("  Radius: {:.3} km", comet.radius().meters() / 1_000.0);
            println!("  Volatile fraction: {:.3}", comet.volatile_fraction());
            println!(
                "  Orbital radius: {:.6} AU",
                comet
                    .orbital_elements()
                    .semi_major_axis()
                    .astronomical_units()
            );
        }
        ObjectRef::AsteroidBelt(belt) => {
            println!("ASTEROID BELT {}", belt.id());
            println!("  System: {}", belt.system_id());
            println!(
                "  Radial range: {:.3} to {:.3} AU",
                belt.inner_radius().astronomical_units(),
                belt.outer_radius().astronomical_units()
            );
            println!("  Estimated bodies: {}", belt.estimated_body_count());
            println!(
                "  Total mass: {:.6} Earth masses",
                belt.total_mass().earth_masses()
            );
        }
        ObjectRef::CometCloud(cloud) => {
            println!("COMET CLOUD {}", cloud.id());
            println!("  System: {}", cloud.system_id());
            println!(
                "  Radial range: {:.3} to {:.3} AU",
                cloud.inner_radius().astronomical_units(),
                cloud.outer_radius().astronomical_units()
            );
            println!("  Estimated bodies: {}", cloud.estimated_body_count());
            println!(
                "  Total mass: {:.6} Earth masses",
                cloud.total_mass().earth_masses()
            );
        }
        ObjectRef::DebrisDisk(disk) => {
            println!("DEBRIS DISK {}", disk.id());
            println!("  System: {}", disk.system_id());
            println!(
                "  Radial range: {:.3} to {:.3} AU",
                disk.inner_radius().astronomical_units(),
                disk.outer_radius().astronomical_units()
            );
            println!("  Estimated bodies: {}", disk.estimated_body_count());
            println!(
                "  Total mass: {:.6} Earth masses",
                disk.total_mass().earth_masses()
            );
        }
        ObjectRef::ProtoplanetaryDisk(disk) => {
            println!("PROTOPLANETARY DISK {}", disk.id());
            println!("  System: {}", disk.system_id());
            println!(
                "  Radial range: {:.3} to {:.3} AU",
                disk.inner_radius().astronomical_units(),
                disk.outer_radius().astronomical_units()
            );
            println!(
                "  Initial mass: {:.6} solar masses",
                disk.initial_mass().solar_masses()
            );
            println!(
                "  Remaining mass: {:.6} solar masses",
                disk.remaining_mass().solar_masses()
            );
            println!(
                "  Transferred to planets: {:.6e} solar masses",
                disk.mass_transferred_to_planets().solar_masses()
            );
            println!(
                "  Transferred to moons: {:.6e} solar masses",
                disk.mass_transferred_to_moons().solar_masses()
            );
            println!(
                "  Dispersed mass: {:.6e} solar masses",
                disk.dispersed_mass().solar_masses()
            );
            println!(
                "  Mass with unrecorded history: {:.6e} solar masses",
                disk.unrecorded_mass().solar_masses()
            );
            println!("  Dissipates at: {}", disk.dissipates_at());
        }
    }
}

fn format_cosmic_time(duration: SimDuration) -> String {
    let years = duration.seconds() as f64 / universe_sim::time::SECONDS_PER_YEAR as f64;
    if years >= 1_000_000_000.0 {
        format!("{:.3} Gyr", years / 1_000_000_000.0)
    } else if years >= 1_000_000.0 {
        format!("{:.3} Myr", years / 1_000_000.0)
    } else if years >= 1_000.0 {
        format!("{:.3} kyr", years / 1_000.0)
    } else {
        format!("{years:.3} years")
    }
}

fn parse_tick_duration(value: &str) -> Result<TickDuration, String> {
    value
        .parse::<TickDuration>()
        .map_err(|error| error.to_string())
}

fn print_gas_composition(composition: GasComposition) {
    print_composition("Gas composition", composition);
}

fn print_composition(label: &str, composition: GasComposition) {
    println!(
        "  {label}: H {:.3}%, He {:.3}%, C {:.4}%, O {:.4}%, Fe {:.4}%, other metals {:.4}%",
        composition.hydrogen_fraction() * 100.0,
        composition.helium_fraction() * 100.0,
        composition.carbon_fraction() * 100.0,
        composition.oxygen_fraction() * 100.0,
        composition.iron_fraction() * 100.0,
        composition.other_metals_fraction() * 100.0,
    );
}

fn parse_galaxies_at_once(value: &str) -> Result<NonZeroUsize, String> {
    let value = value
        .parse::<usize>()
        .map_err(|_| "galaxies-at-once must be an integer from 1 through 4".to_owned())?;
    if !(1..=MAX_CONCURRENT_GALAXIES).contains(&value) {
        return Err(format!(
            "galaxies-at-once must be between 1 and {MAX_CONCURRENT_GALAXIES}"
        ));
    }
    Ok(NonZeroUsize::new(value).expect("validated as non-zero"))
}

fn parse_event_kind(value: &str) -> Result<AstroEventKind, String> {
    match value {
        "stellar-stage-changed" => Ok(AstroEventKind::StellarStageChanged),
        "stellar-ignition" => Ok(AstroEventKind::StellarIgnition),
        "planetary-nebula-formation" => Ok(AstroEventKind::PlanetaryNebulaFormation),
        "core-collapse-supernova" => Ok(AstroEventKind::CoreCollapseSupernova),
        "neutron-star-formation" => Ok(AstroEventKind::NeutronStarFormation),
        "pulsational-pair-instability" => Ok(AstroEventKind::PulsationalPairInstability),
        "pair-instability-supernova" => Ok(AstroEventKind::PairInstabilitySupernova),
        "black-hole-formation" => Ok(AstroEventKind::BlackHoleFormation),
        "direct-collapse" => Ok(AstroEventKind::DirectCollapse),
        "star-formation" => Ok(AstroEventKind::StarFormation),
        "binary-mass-transfer" => Ok(AstroEventKind::BinaryMassTransfer),
        "stellar-merger" => Ok(AstroEventKind::StellarMerger),
        "planetary-collision" => Ok(AstroEventKind::PlanetaryCollision),
        "type-ia-supernova" => Ok(AstroEventKind::TypeIaSupernova),
        "kilonova" => Ok(AstroEventKind::Kilonova),
        "black-hole-merger" => Ok(AstroEventKind::BlackHoleMerger),
        "compact-object-merger" => Ok(AstroEventKind::CompactObjectMerger),
        _ => Err(format!(
            "unknown event kind '{value}'; use --help to see the accepted event kind format"
        )),
    }
}

fn default_tick_duration() -> TickDuration {
    TickDuration::new(SimDuration::from_years(1).expect("one year is representable"))
        .expect("one year is nonzero")
}

#[derive(Debug)]
struct CliError {
    message: String,
    source: Option<Box<dyn Error>>,
}

impl CliError {
    fn message(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for CliError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.source.as_deref()
    }
}

macro_rules! cli_error_from {
    ($error:ty) => {
        impl From<$error> for CliError {
            fn from(error: $error) -> Self {
                Self {
                    message: error.to_string(),
                    source: Some(Box::new(error)),
                }
            }
        }
    };
}

cli_error_from!(universe_sim::config::ConfigLoadError);
cli_error_from!(universe_sim::simulation::StateError);
cli_error_from!(universe_sim::simulation::SimulationAdvanceError);
cli_error_from!(universe_sim::time::TimeError);
cli_error_from!(universe_sim::simulation::UniverseCreateError);
cli_error_from!(universe_sim::simulation::RegionError);
cli_error_from!(std::io::Error);

#[derive(Debug, Clone, Copy)]
struct Diagnostics {
    enabled: bool,
}

impl Diagnostics {
    const fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    fn emit(&self, event: &str, universe: &Universe, path: Option<&std::path::Path>) {
        if !self.enabled {
            return;
        }
        eprint!(
            "level=info event={event} universe_id={} tick={} threads={}",
            universe.id(),
            universe.clock().tick(),
            rayon::current_num_threads(),
        );
        if let Some(path) = path {
            eprint!(" path={}", path.display());
        }
        eprintln!();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_event_filters() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "events",
            "--state",
            "universe.state",
            "--galaxy",
            "G-7",
            "--region",
            "-2,3,4",
            "--kind",
            "core-collapse-supernova",
            "--object",
            "S-12",
            "--from-tick",
            "100",
            "--through-tick",
            "200",
        ])
        .unwrap();
        let CliCommand::Events(args) = cli.command else {
            panic!("expected events command");
        };
        assert_eq!(args.galaxy, Some(GalaxyId::new(7)));
        assert_eq!(args.region, Some(RegionCoord::new(-2, 3, 4)));
        assert_eq!(args.kind, Some(AstroEventKind::CoreCollapseSupernova));
        assert!(matches!(args.object, Some(ObjectId::Star(id)) if id.value() == 12));
        assert_eq!(args.from_tick, Some(100));
        assert_eq!(args.through_tick, Some(200));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn parses_wgpu_simulation_backend() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "simulate",
            "--state",
            "universe.state",
            "--ticks",
            "1",
            "--backend",
            "wgpu",
        ])
        .unwrap();
        let CliCommand::Simulate(args) = cli.command else {
            panic!("expected simulate command");
        };
        assert_eq!(args.backend, ComputeBackend::Wgpu);
    }

    #[test]
    fn parses_csv_export_selection_and_tick_range() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "export",
            "--state",
            "universe.state",
            "--output",
            "history.csv",
            "--dataset",
            "history",
            "--from-tick",
            "10",
            "--through-tick",
            "20",
        ])
        .unwrap();
        let CliCommand::Export(args) = cli.command else {
            panic!("expected export command");
        };
        assert_eq!(args.dataset, ExportDataset::History);
        assert_eq!(args.from_tick, Some(10));
        assert_eq!(args.through_tick, Some(20));
    }

    #[test]
    fn csv_rows_escape_delimiters_and_quotes() {
        let mut csv = String::new();
        append_csv_row(
            &mut csv,
            [
                "a,b".to_owned(),
                "say \"hi\"".to_owned(),
                "plain".to_owned(),
            ],
        );
        assert_eq!(csv, "\"a,b\",\"say \"\"hi\"\"\",plain\n");
    }

    #[test]
    fn rejects_unknown_event_kind() {
        assert!(
            Cli::try_parse_from([
                "universe-sim",
                "events",
                "--state",
                "universe.state",
                "--kind",
                "supernova-ish",
            ])
            .is_err()
        );
    }

    #[test]
    fn parses_seeded_new_command() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "new",
            "--seed",
            "42",
            "--tick-length",
            "10 kyr",
        ])
        .unwrap();

        let CliCommand::New(args) = cli.command else {
            panic!("expected new command");
        };
        assert_eq!(args.seed, Some(42));
        assert_eq!(args.tick_length.unwrap().to_string(), "10 kyr");
        assert_eq!(args.star_systems, None);
        assert_eq!(args.galaxies, None);
        assert_eq!(args.output, PathBuf::from("universe.state"));
    }

    #[test]
    fn parses_a_global_worker_count() {
        let cli =
            Cli::try_parse_from(["universe-sim", "--threads", "4", "new", "--seed", "42"]).unwrap();
        assert_eq!(cli.threads.map(NonZeroUsize::get), Some(4));
    }

    #[test]
    fn accepts_configuration_as_the_generation_source() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "new",
            "--config",
            "cosmos.toml",
            "--output",
            "test.state",
        ])
        .unwrap();

        let CliCommand::New(args) = cli.command else {
            panic!("expected new command");
        };
        assert_eq!(args.config, Some(PathBuf::from("cosmos.toml")));
        assert_eq!(args.output, PathBuf::from("test.state"));
    }

    #[test]
    fn parses_an_initial_star_system_count() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "new",
            "--seed",
            "42",
            "--star-systems",
            "250",
        ])
        .unwrap();

        let CliCommand::New(args) = cli.command else {
            panic!("expected new command");
        };
        assert_eq!(args.star_systems, Some(250));
    }

    #[test]
    fn parses_a_sparse_galaxy_count() {
        let cli = Cli::try_parse_from(["universe-sim", "new", "--seed", "42", "--galaxies", "12"])
            .unwrap();
        let CliCommand::New(args) = cli.command else {
            panic!("expected new command");
        };
        assert_eq!(args.galaxies, Some(12));
    }

    #[test]
    fn rejects_conflicting_generation_sources() {
        let result = Cli::try_parse_from([
            "universe-sim",
            "new",
            "--seed",
            "42",
            "--config",
            "cosmos.toml",
        ]);
        assert!(result.is_err());
    }

    #[test]
    fn requires_a_generation_source() {
        assert!(Cli::try_parse_from(["universe-sim", "new"]).is_err());
    }

    #[test]
    fn parses_negative_region_coordinates() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "materialize",
            "--state",
            "universe.state",
            "--region",
            "-18,4,-91",
        ])
        .unwrap();
        let CliCommand::Materialize(args) = cli.command else {
            panic!("expected materialize command");
        };
        assert_eq!(args.region, Some(RegionCoord::new(-18, 4, -91)));
    }

    #[test]
    fn parses_continuous_simulation_mode() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "simulate",
            "--state",
            "universe.state",
            "--continuous",
            "--checkpoint-every",
            "500",
            "--pace-ms",
            "10",
        ])
        .unwrap();
        let CliCommand::Simulate(args) = cli.command else {
            panic!("expected simulate command");
        };
        assert!(args.continuous);
        assert_eq!(args.ticks, None);
        assert_eq!(args.checkpoint_every.unwrap().get(), 500);
        assert_eq!(args.pace_ms, Some(10));
        assert_eq!(args.galaxies_at_once.get(), 4);
    }

    #[test]
    fn parses_bounded_galaxy_parallelism() {
        let cli = Cli::try_parse_from([
            "universe-sim",
            "simulate",
            "--state",
            "universe.state",
            "--ticks",
            "10",
            "--galaxies-at-once",
            "2",
        ])
        .unwrap();
        let CliCommand::Simulate(args) = cli.command else {
            panic!("expected simulate command");
        };
        assert_eq!(args.galaxies_at_once.get(), 2);
        assert!(
            Cli::try_parse_from([
                "universe-sim",
                "simulate",
                "--state",
                "universe.state",
                "--ticks",
                "10",
                "--galaxies-at-once",
                "5",
            ])
            .is_err()
        );
    }

    #[test]
    fn rejects_ticks_with_continuous_mode() {
        assert!(
            Cli::try_parse_from([
                "universe-sim",
                "simulate",
                "--state",
                "universe.state",
                "--ticks",
                "10",
                "--continuous",
            ])
            .is_err()
        );
    }
}
