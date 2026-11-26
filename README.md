# Universe Sim

Universe Sim is an early, deterministic astrophysical simulation engine written
in Rust. It creates a sparse catalog of galaxies containing deterministic
regions, star systems, stars, and planets from a seed, advances one canonical
simulation clock, and atomically saves or restores the resulting state.

The simulation core uses Rayon for deterministic data parallelism. The
command-line executable uses Clap for typed argument parsing, validation, and
generated help.

## Try it

Create a universe from the tracked configuration:

```console
cargo run -- new --config cosmos.toml --output universe.state
```

Override the initial number of star systems from either the defaults or the
configuration file:

```console
cargo run -- new --seed 42 --star-systems 1000 --output universe.state
```

Create a larger sparse universe without materializing every galaxy immediately:

```console
cargo run -- new --seed 42 --galaxies 64 --star-systems 1000 --output universe.state
cargo run -- galaxies --state universe.state
```

For a finite universe with detailed star and planet objects in every configured
galaxy, materialize one origin population per galaxy at creation:

```console
cargo run --release -- new --seed 42 --galaxies 10 --star-systems 1000 \
  --detail-all-galaxies --output universe.state
cargo run --release -- simulate --state universe.state --ticks 10000
```

This generates 10,000 initial star systems across the ten galaxies, plus their
procedurally determined companion stars and planets. All materialized systems
advance on the same clock and are stored in the checkpoint. To add detailed
origin populations to an existing sparse state, run
`cargo run --release -- materialize --state universe.state --all-galaxies`.
The size of this finite model is set by the configured galaxy and system counts;
it does not claim to enumerate all stars in the physical universe. The system
count is per galaxy in this mode, so memory and checkpoint size grow with the
product of the two counts.

`--star-systems` controls the population batch in each materialized region, not
a universe-wide ceiling. By default, only the primary galaxy's origin is
generated during `new`; other galaxy regions are generated when requested. The per-region safety
limit remains 100,000 systems, while aggregate potential population grows with
the number of materialized galaxy regions.

The generated star, planet, and moon totals are reported separately because
binary or triple companions, planet occurrence, and moon occurrence are
procedural. Asteroid belts, comet clouds, and young-system debris disks are
stored as aggregate populations with estimated body counts and total mass, so
they do not require materializing billions of individual small bodies. The CLI
also reports the resulting total number of physical bodies and all stored
objects.
Initial stellar masses may extend to 300 solar masses, the simulator's enforced
upper physical limit. The mass function strongly favors smaller stars, so very
massive stars remain rare unless a large population is generated.

Advance it by 10,000 universal ticks:

```console
cargo run -- simulate --state universe.state --ticks 10000 --checkpoint-every 1000
```

The simulator reports stellar stage changes that occur during the interval.
Inspect the retained history with:

```console
cargo run -- events --state universe.state
```

Filter retained events by galaxy, region, kind, involved object, or inclusive
tick range. `--object` matches the event's star, a related companion star, or a
planet listed in its impacts. The default still shows the 50 most recent matches;
use `--limit` to change that count.

```console
cargo run -- events --state universe.state \
  --galaxy G-123 --region 18,-4,91 \
  --kind core-collapse-supernova --from-tick 1000 --through-tick 5000
cargo run -- events --state universe.state --object S-123456789 --limit 10
```

Run continuously in visible checkpoint batches until Ctrl+C:

```console
cargo run -- simulate \
  --state universe.state \
  --continuous \
  --checkpoint-every 1000 \
  --pace-ms 1000
```

Continuous mode defaults to 1,000 ticks and a one-second pause per checkpoint.
Ctrl+C does not perform an extra shutdown save, but every completed checkpoint is
written atomically and remains valid. Events are evaluated for each simulated
interval and printed immediately after the checkpoint in which they occur.
Normal simulation output contains only events triggered during that run. Tick,
elapsed-time, checkpoint, completion, and state-path messages are shown only
with `--verbose`, which also expands planetary impact details. The explicit
`events` command displays saved history.

Large finite jumps such as `--ticks 9999999999` intentionally use analytical
catch-up rather than executing billions of empty loop iterations. Runtime scales
with materialized objects and events, not merely with the numeric tick count.

Inspect the saved state:

```console
cargo run -- inspect --state universe.state
```

Summarize the current materialized population, recorded events and encounters,
and matter inventory:

```console
cargo run -- stats --state universe.state
```

Export event and galaxy encounter history together with a machine-readable
snapshot of materialized object counts and matter totals:

```console
cargo run -- export --state universe.state --output universe.csv
cargo run -- export --state universe.state --output events.csv \
  --dataset history --from-tick 1000 --through-tick 5000
cargo run -- export --state universe.state --output summary.csv --dataset summary
```

CSV history ranges are inclusive. The summary describes materialized regions at
the saved clock; it does not reconstruct unloaded populations. Aggregate
small-body masses are separate from tracked matter because they can overlap
sampled individual bodies.

Current population and matter totals cover materialized regions only. Recorded
history includes events retained from unloaded regions. The tracked matter total
excludes aggregate small-body populations because they may overlap sampled
individual bodies. See [protoplanetary disk matter](#protoplanetary-disk-matter)
for disk transfers and the inclusive tick window available in `stats`.

Inspect a particular generated object using an ID shown in the state or another
inspection result:

```console
cargo run -- inspect --state universe.state S-123456789
```

Add `--verbose` to any command to emit structured diagnostic records to standard
error.

CPU-heavy generation and advancement use Rayon when the workload is large
enough. The default worker count follows the CPUs available to the process and
can be overridden without changing deterministic state:

```console
cargo run -- --threads 8 new --seed 42 --star-systems 10000
cargo run -- --threads 8 simulate --state universe.state --ticks 1000000
```

Small workloads remain serial to avoid thread-pool overhead. Use `--threads 1`
as a deterministic performance baseline.

Simulation advances every materialized galaxy in deterministic batches of at
most four galaxies. Select a smaller batch when individual galaxies are large:

```console
cargo run -- --threads 8 simulate --state universe.state --ticks 1000000 --galaxies-at-once 2
```

`--galaxies-at-once` accepts 1 through 4 and defaults to 4. It limits how many
galaxies are processed concurrently; it does not skip or freeze the remaining
materialized galaxies.

## Procedural regions

The coordinate space is unbounded. Regions are generated deterministically only
when requested, so the saved state remains finite:

```console
cargo run -- materialize --state universe.state --region 18,-4,91
cargo run -- regions --state universe.state
cargo run -- inspect --state universe.state --region 18,-4,91 S-123456789
cargo run -- unload --state universe.state --region 18,-4,91
```

Regions are scoped by galaxy, so the same coordinate may be independently
materialized in multiple galaxies:

```console
cargo run -- galaxies --state universe.state
cargo run -- materialize --state universe.state --galaxy G-123 --region 18,-4,91
cargo run -- inspect --state universe.state --galaxy G-123 --region 18,-4,91
cargo run -- regions --state universe.state --galaxy G-123
```

Unloading removes the detailed object graph while retaining the region's sparse
history. Materializing it again regenerates the same baseline and catches its
stars and planetary orbits up to the universal clock.

Run the validation suite:

```console
cargo test
```

## Stellar feedback and chemical evolution

Stellar mass lost during lifecycle transitions returns immediately to its source
cloud, including winds, envelope shedding, and explosive
disruption. For core-collapse supernovae, the ejected mass is deposited at the
transition to the neutron-star or black-hole remnant, where the stellar mass
prescription applies the loss. Binary mergers and non-retained mass transfer
also return their lost mass. Gas mixes by mass within each cloud across hydrogen,
helium, carbon, oxygen, iron, and other metals. Stellar stage changes cannot recreate mass
previously lost or transferred.

New stars inherit all six gas fractions at their formation time, with metallicity
derived from those fractions. Their birth composition is saved and shown by
`inspect --state universe.state S-…`; later planets use that stored composition.
Star formation retains unused gas and subtracts the mass placed in the star and
its disk. Feedback is processed chronologically before each formation interval,
so a large time jump can recycle ejecta into subsequent generations. Empty
formation intervals are skipped until stellar evolution can replenish the gas.

Enrichment uses an intentionally simple, uncalibrated population prescription:
giant/envelope ejecta convert 10% of their initial hydrogen to helium, then 5%
of the resulting helium to metals; massive-star winds use 20% and 8%; explosive
remnant/disruption ejecta use 35% and 20%. Added metals follow a fixed C/O/Fe/other
split of 18/44/10/28%. Other losses retain the birth composition. These conversions
preserve the modeled ejecta mass; nuclear binding-energy losses are omitted.
The model mixes ejecta into the source cloud instantaneously.

State format 13 stores stellar birth compositions. Older states reconstruct
birth compositions from stored metallicity; historical mass loss is not
deposited again.

## Protoplanetary disk matter

Planets and moons formed during simulation draw their actual mass from their
protoplanetary disk. A disk evaluates candidates at its accretion time in
deterministic orbit order. A candidate must fit the available balance, so a
mass-limited disk can form fewer bodies than the configured population target.
Unspent mass stays in the disk until dispersal, then moves into a separate
tracked reservoir outside the star-forming clouds.

```console
cargo run -- stats --state universe.state
cargo run -- stats --state universe.state --from-tick 15000 --through-tick 20000
cargo run -- inspect --state universe.state PD-123
```

The disk window covers the listed ticks in materialized regions. Opening mass
is the balance at the preceding tick. Opening balance plus mass added during
the window equals transfers to planets and moons, dispersal, and the closing
balance. The main inventory and population counts describe the saved tick.
CSV summary exports include cumulative disk flows through the saved tick.

State format 22 saves disk transfers and the disk's birth metallicity. Older
states start disk accounting at their saved clock using their remaining disk
mass. Previously removed disk mass and disks that had already expired at
generation appear as unrecorded history. Pre-existing bodies generated at the
start of a region are part of its initial matter inventory. Non-origin regions
reconstruct disk balances through the usual deterministic region replay.

## Compact-binary outcomes

White-dwarf, neutron-star, and black-hole companions now receive a deterministic
gravitational-wave coalescence time once both stars are compact. The model uses
the quadrupole circular-orbit inspiral time with an approximate eccentricity
factor. It schedules the merger chronologically alongside stellar transitions,
including during large time jumps, and records the companion ID in the event.
`simulate` prints new events and `events` displays them from saved history.

- White-dwarf pairs above 1.44 solar masses produce a Type Ia supernova;
  lighter pairs leave a white dwarf. A white dwarf also detonates if binary
  mass transfer takes it above that threshold.
- Neutron-star pairs and neutron-star/black-hole pairs produce a kilonova and
  leave a neutron star or black hole according to the retained mass.
- Black-hole pairs leave a black hole and produce a black-hole merger event.
  Other mixed compact pairs produce a compact-object merger event.

These are population prescriptions. Type Ia ejecta return to the source cloud
with a fixed iron-rich mixture and can trigger a cloud shock; kilonova ejecta
use a fixed heavy-element mixture. Black-hole pairs lose 5% of their mass as
gravitational-wave energy. The model schedules the merger from stored orbital
elements but does not continuously shrink the displayed orbit or resolve the
transient light curve. Generated binaries are usually wider than the compact
orbits needed for a merger within a typical run.

State format 16 versions the compact-binary rules. Version 15 states load and
continue with those outcomes enabled.

## Galaxy encounters

Galaxy catalog entries now move on deterministic straight-line trajectories.
When two active galaxies enter a close-passage distance of three times their
combined radii, the simulator records an encounter. A later approach within
half their combined radii merges them. The primary galaxy survives a merger
involving it; otherwise the lower-ID galaxy survives. The remnant gains a
volume-combined radius, a weighted velocity, and an elliptical morphology.

Close passages temporarily raise the share of available cloud gas eligible for
star formation by 50%; mergers raise it by 100%. The boost lasts 200 million
years, works across large time jumps, and is replayed when a previously known
region is materialized. It draws from stored gas rather than creating mass.

Each galaxy also has a deterministic central black hole whose seed mass depends
on galaxy size and morphology. Black holes accrete steadily at a low rate and
enter brighter, fading AGN episodes after close passages and mergers. The
`galaxies` command and galaxy inspection report black-hole mass and spin,
accretion rate, Eddington ratio, luminosity, and AGN phase. Active AGN reduce
cloud star-formation efficiency. Accretion and feedback use population-level
prescriptions; accreted mass is not drawn from a spatial gas reservoir.

```console
cargo run -- galaxies --state universe.state
cargo run -- encounters --state universe.state
```

`simulate` also prints new encounters. Absorbed galaxies remain in the catalog
as historical progenitors; their existing regions and objects retain their
original IDs and remain inspectable. Previously known regions can be unloaded
and rematerialized; new regions must use the surviving galaxy's ID. Galaxy
trajectories describe catalog-scale motion; the
stored coordinates of individual systems remain in their original local
galaxy frames. The straight-line encounter thresholds and starburst factors are
population prescriptions, not a gravitational N-body model.

State format 18 stores galaxy motion, merger status, and encounter history.
It also introduces cluster member motion; older saved positions are updated to
the new prescription when loaded. Older states start galaxy motion at their
saved clock time.

## Stellar brightening and habitable-zone windows

Main-sequence stars now brighten gradually with age. The population prescription
scales their reference main-sequence luminosity from 70% at ignition to 130% at
the end of hydrogen burning; it is not a calibrated stellar-evolution track.
Planet temperatures and current habitable-zone flags follow the updated
luminosity. Inspect a planet to see when its modeled orbit enters and leaves the
habitable zone and its total residence time through the current universal clock.

The window calculation uses the existing 0.95–1.37 AU solar-equivalent zone
heuristic and each planet's deterministic secular migration path. It starts when
the planet first appears in the simulated state, or at the host's current stellar
epoch after a merger. It is a zone-residence estimate, not a claim of surface
habitability: scattering, binary interactions, and atmospheric evolution are
not reconstructed in the historical windows. Unbound and destroyed planets
have no reported zone history. Because windows
are derived from absolute time, a large jump and smaller checkpoint batches
produce the same window boundaries for the same modeled star and orbit.

State format 19 versions the new luminosity rule. Older states load with their
main-sequence luminosities and current planet temperatures refreshed to the new
prescription; their previous detailed orbital histories cannot be recovered.

## Stellar activity and atmospheric loss

Low-mass stars (up to 1.5 solar masses) now have a modeled X-ray and extreme
ultraviolet (XUV) luminosity. The population proxy holds XUV at 0.1% of stellar
luminosity during a young saturation interval, then decreases it as age^-1.3.
The saturation interval is 100 million years for a solar-mass star and lasts
longer for lower-mass stars. This captures the broad young-star activity trend
described by [Tu et al.](https://arxiv.org/abs/1504.04546); it does not track
stellar rotation, flares, or stellar wind. The proxy is zero for hotter stars
and after the main sequence, where this prescription does not apply.

Planet atmosphere loss now uses accumulated modeled XUV exposure along the
planet's secular migration path, scaled by planetary radius cubed divided by
mass squared and by a factor for its birth atmosphere. This is an atmospheric
**erosion indicator**, motivated by energy-limited escape scaling
([Salz et al.](https://arxiv.org/abs/1511.09348)), rather than a measured gas
mass loss or a climate model. The atmosphere changes to Thin at 45% modeled
loss and None at 90%. Planetary mass, radius, and the matter inventory do not
change. The estimate does not reconstruct scattering, binary irradiation, or
individual flares. Inspect a star for current modeled XUV luminosity; inspect a
planet for its birth/current atmosphere, accumulated loss, and current XUV flux.

State format 20 stores birth atmospheres and versions this new escape rule.
Older states use their saved current atmosphere as the birth classification
and retain any larger previously recorded loss, because an earlier atmosphere
cannot be recovered.

## Rogue planets

Planets that become unbound during stellar mass loss or disruption drift at
constant velocity in their birth galaxy's coordinate frame. The launch state
uses the stellar event's exact time, the modeled system position and velocity,
and the planet's secular reference orbit around its pre-event host mass.
Stellar impact thresholds use that same reference orbit. A disk that matures
before an ejection can form planets during the same advancement batch.

```console
cargo run -- rogue-planets --state universe.state
cargo run -- rogue-planets --state universe.state --galaxy G-123 --region 0,0,0
cargo run -- inspect --state universe.state --galaxy G-123 --region 0,0,0 P-456
```

The list covers materialized birth regions. Inspection shows the original star
and system, ejection time, launch position, and current position and velocity.
Moons continue orbiting their rogue planet in this model. The former star stops
driving the planet's migration, scattering, heating, and atmospheric erosion
after ejection.

State format 21 stores launch states for the primary origin. Other materialized
regions reconstruct them through the existing deterministic replay. Previously
unbound planets stored in older checkpoints retain their saved position and
appear with an unavailable trajectory. For still-bound planets from those
checkpoints, the last saved eccentricity seeds the ejection reference orbit.

## Current boundaries

- The configuration reader supports the settings demonstrated in
  `cosmos.toml`. It is deliberately not a complete TOML implementation.
- State files carry explicit format, simulation, generation, and RNG versions.
  The earlier clock-only version 1 and object versions 2 through 21 are migrated;
  unknown versions are rejected rather than silently misinterpreted.
- Galactic populations use disk, bulge, and halo spatial/velocity profiles,
  correlated age and metallicity, a broken-power-law stellar mass function,
  mass-dependent binary and occasional triple occurrence, metallicity-weighted planet occurrence,
  and geometrically stable planetary spacing.
- Galaxy catalogs are deterministic and sparse. Spiral, elliptical, irregular,
  and dwarf entries have independent IDs, positions, sizes, population mixes,
  gas budgets, and region seeds. Morphology biases stellar ages, metallicities,
  and ongoing star formation without materializing the full galaxy.
- Planets store full orbital elements and move through analytical Kepler
  propagation, making even enormous time jumps proportional to object count
  rather than tick count. Companion stars have persisted hierarchical orbital
  elements. Systems whose companion orbits intrude on planetary stability zones
  use the symplectic leapfrog N-body path for short resolvable windows; stable
  systems and very long catch-up intervals remain analytical.
- Stars now follow a complete single-star lifecycle from protostar and
  pre-main-sequence contraction through hydrogen burning and mass-dependent
  post-main-sequence phases. Lower-mass stars pass through subgiant, giant,
  core-helium-burning, asymptotic-giant-branch, planetary-nebula, and white-dwarf
  stages. Massive stars become supergiants and, where winds strip the envelope,
  Wolf-Rayet stars before core-collapse supernovae, neutron stars, black holes,
  pulsational pair instability, complete pair-instability disruption, or direct
  collapse. Lifetimes, winds, temperatures, natal kicks, and remnant masses are
  deterministic population prescriptions rather than a stellar-interior or
  hydrodynamics solver.
- Stellar expansion, explosive collapse, and rapid mass loss dynamically
  irradiate, destroy, or unbind planets. Those outcomes are attached to the
  triggering event and persisted as planet status. Newly unbound planets switch
  to ballistic drift.
- Every generated region contains persistent diffuse and molecular gas clouds
  with independent mass and six-component composition. The initial mixture
  varies with galaxy morphology. At deterministic collapse intervals, a fixed
  efficiency limits how much gas from one molecular cloud becomes stars and
  disks. Up to four coeval systems form in a compact, persistent cluster;
  their age-zero protostars inherit that cloud's composition. Stellar ejecta
  replenish and enrich the source cloud. Existing generated systems receive
  individual historical clusters so their ancestry remains inspectable.
  Follow a planet's system to its cluster and source cloud with `inspect`.
  `inspect` also reports a cluster's modeled phase, characteristic radius,
  and estimated number of bound systems at the current simulation time. The
  association stays embedded for its first 3 Myr, then expands and gradually
  loses bound members on a 50 Myr evaporation timescale. Member systems move
  outward from the birth center and drift faster after escaping. Their planets
  and companions follow the updated system center during orbital propagation;
  birth-cluster ancestry remains inspectable. This is a deterministic
  population prescription rather than an N-body cluster simulation.
  Core-collapse and pair-instability supernova ejecta can compress the source
  cloud and nearby clouds. A pending shock increases the next collapse's gas
  budget and sibling-system limit; the resulting cluster records its triggering
  star. Shock state and its causal link survive save/load cycles.
- Evolved stars in binaries are checked against their periastron Roche lobes.
  Stable overflow transfers mass with partial retention; contact systems and
  sufficiently unstable mass ratios merge, remove the consumed companion, and
  rejuvenate the merger product.
- Physical radii are stage- and mass-dependent. A planet whose periapsis enters
  its host's radius is destroyed as a collision, while binary components whose
  radii overlap at periastron merge. These are population prescriptions rather
  than hydrodynamic collision calculations.
- Planets can have deterministic individual moons with persisted parent
  relationships and planet-centered Keplerian orbits. Systems may also contain
  aggregate asteroid belts, comet clouds, and debris disks with radial ranges,
  estimated populations, and total masses. Small-body aggregates are currently
  descriptive populations rather than individually integrated bodies.
- Planets include deterministic radius, broad atmosphere classification,
  equilibrium temperature, and a deliberately conservative potential-
  habitability heuristic. Planet temperatures are refreshed when stellar
  luminosity changes; the XUV erosion indicator is not a climate or
  hydrodynamic atmospheric-escape solver.

## Validation and performance baselines

`ObjectRegistry::matter_inventory()` reports gas, stars, active and dispersed
protoplanetary disk material, planets, moons, individual asteroids and comets,
and aggregate small-body mass for a materialized region.
`Universe::matter_inventories()` covers every materialized region, including
the primary origin. Aggregate populations are
listed separately because their masses can overlap the sampled individual
bodies. Gas metal mass is exact within the stored six-component reservoir.
Stars and disk material use birth-metallicity proxies, including modeled
transfers to planets and moons and dispersed material. Planetary impact debris,
binary-accreted chemistry, and stellar interiors require separate models.

The validation suite checks that stellar feedback conserves stellar-plus-gas
mass over 12 billion years, that a new star and its disk are funded by gas,
that disk matter balances through accretion and dispersal, and that the modeled
metal proxy grows when ejecta are enriched. It also
checks orbital energy and angular momentum over a billion-year analytical
Kepler orbit and a thousand-year leapfrog integration. A fixed-seed sampling
test checks the two *conditional* stellar mass-function slopes against the
approximate low-mass and high-mass indices summarized in
[Kroupa, *The Local Stellar Initial Mass Function*](https://arxiv.org/abs/astro-ph/0011328).
It does not establish normalization across the mass-function break or validate
supernova rates, remnant ratios, and chemical distributions against observations.

Run the reproducible workload suite with:

```console
cargo run --release --locked --example benchmark
```

It emits CSV with generation and advancement times and a full-state fingerprint.
Each fixed workload runs with one and four Rayon threads; a fingerprint mismatch
fails the run. A shorter `--smoke` case is available for a quick local check.
The reference below was measured on macOS 27.0.1, arm64, Rust 1.98.0 in release mode. Millisecond
values are local observations, not pass/fail thresholds; compare runs on the
same machine and toolchain.

| Case | Seed | Systems | Ticks | Threads | Generation ms | Advancement ms | Fingerprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| small | 42 | 64 | 10,000 | 1 | 1.151 | 3.045 | `1a53b8c812d1ca83` |
| small | 42 | 64 | 10,000 | 4 | 0.639 | 2.699 | `1a53b8c812d1ca83` |
| large | 918273645 | 512 | 1,000,000 | 1 | 5.123 | 63.188 | `94b1a3795f9c05e2` |
| large | 918273645 | 512 | 1,000,000 | 4 | 3.059 | 56.230 | `94b1a3795f9c05e2` |

## `f32` precision prototype

`orbital::propagate_kepler_f32_local` is an opt-in CPU prototype for the staged
GPU precision work. It returns host-relative positions in AU and velocities in
AU/year so `f32` does not need to represent galaxy-scale SI coordinates. It
keeps epoch subtraction and long-time phase calculation in `f64`, then runs the
Kepler solve, rotation, and local state calculation in `f32`. The existing
simulation and saved state remain `f64`.

The comparison test covers stellar masses from 0.08 to 300 solar masses, axes
from 0.1 to 100 AU, eccentricities through 0.9, and elapsed times through 13.7
billion years. Its error bounds are position error below `3e-5` times the
semi-major axis and velocity error below `3e-5` times the circular speed at that
axis. These bounds cover this test matrix only and do not establish full-run
compatibility, save/load equivalence, cross-device determinism, or a performance
gain.

`leapfrog_step_f32_local` is a separate normalized CPU N-body prototype. In the
current two-body stability test, a one-Earth-mass body orbits a one-solar-mass
body at 1 AU for 1,000 years with 128 steps per year. The test bounds relative
energy drift below `2e-3`, angular-momentum drift below `2e-4`, and radius to
0.99–1.01 AU. This checks one resolved orbit and does not validate close
encounters, wide mass ranges, full simulation events, or save/load continuation.

A three-body comparison with `f64` was also added for a Sun–Earth–Jupiter system
over 100 years at 128 steps per year. In that case, the final maximum body
position difference is below `2e-3` AU and the velocity difference is below
`1.1e-2` AU/year. Those bounds are for this stable, circular test only; they
are not sufficient to establish GPU N-body behavior or event consistency.

An optional `gpu` Cargo feature adds a `wgpu` compute kernel for batches of
independent orbits. It uses the same prepared `f32` parameters and output units;
the reusable `GpuKeplerBackend` avoids recreating its device and pipeline for
each batch, and the CPU batch API remains available when no adapter exists.
Build and validate that feature with `cargo test --features gpu`. Compare the
CPU and GPU batches, including input preparation and transfers, with:

```console
cargo run --release --features gpu --example gpu_benchmark
```

To run the universe simulation with this backend, build with the optional
feature and pass `--backend wgpu`:

```console
cargo run --release --features gpu -- simulate \
  --state universe.state --ticks 10000 --backend wgpu
```

The default backend remains `cpu`. The GPU path batches independent Kepler
orbits for non-integrated planets, moons, individual asteroids, and comets
through `wgpu`. Binary companions, interacting N-body systems, stellar events,
and other simulation work still use the CPU. Each completed batch reports how
many orbit records were dispatched to the GPU. Simulation state and checkpoints
remain in the existing SI `f64` format. A compatible GPU adapter is
required. If adapter initialization fails, the command reports the error
without advancing or overwriting the checkpoint. Validate this path on a
machine with an adapter and compare full workloads with the CPU before relying
on GPU numerical or performance characteristics.
