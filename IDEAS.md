# Future Ideas

This file collects possible additions rather than promises or a fixed release
schedule. Features should continue to preserve deterministic generation and the
single universal simulation clock.

## Matter and stellar feedback

- [x] Return stellar-wind and supernova ejecta to the local gas reservoir
  with instantaneous local mixing and simplified enrichment yields.
- Track ejecta mass, kinetic energy, expansion velocity, composition, and
  progenitor identity.
- Persist supernova remnants until they dissipate into the interstellar medium.
- [x] Let newly formed stars inherit the composition of their local gas.
- [x] Test stellar/gas mass conservation, formation mass accounting including
  disks, component conservation during mixing, and checkpoint-independent feedback.
- [x] Account for disk matter transferred to planets and moons, retained in
  active disks, and moved to dispersed material.
- Track planetary impact debris and total nucleosynthetic metal production
  through formation, evolution, and death.

## Galactic structure and star formation

- [x] Replace each region-wide reservoir with individual gas and molecular clouds.
- [x] Form related stars together in persistent star clusters.
- [x] Preserve ancestry from cloud to cluster, system, star, and planet.
- [x] Allow supernova shocks to compress clouds and trigger additional star formation.
- Add central supermassive black holes and active galactic nuclei.
- Model galaxy interactions, tidal disruption, and mergers.

## Additional stellar events

- Type Ia, Ib, and Ic supernova classifications.
- Electron-capture supernovae and hypernovae.
- Magnetar formation and evolution.
- White-dwarf mergers, neutron-star mergers, and kilonovae.
- Compact-object accretion and X-ray binaries.

## Planetary systems

Implemented in the current deterministic planetary-system model:

- [x] Generate protoplanetary disks and form planets over simulated time.
- [x] Add individually simulated asteroids and comets inside the existing
  aggregate populations.
- [x] Extend moons with radii, atmospheres, tidal evolution, and moon formation
  or capture histories.
- [x] Track equilibrium temperature, habitable zones, and atmospheric loss.
- [x] Model tidal evolution, orbital migration, and planet-planet scattering.
- [x] Derive planetary bulk composition from the host system's formation
  material.
- [x] Track planets unbound by stellar events as rogues with persistent
  ballistic trajectories, original system ancestry, and CLI discovery.

## Scale and simulation fidelity

- Make holistic simulation the default direction: evolve the universe's
  constituent populations and their interactions together, increasing the
  amount represented and simulated as performance permits.
- Expand the materialized simulation beyond the current region-based limits,
  with explicit objects and interactions where feasible. Develop CPU and GPU
  scaling without silently omitting parts of the simulated universe.
- Offer statistical populations, on-demand object materialization, and
  coarse-grained fidelity as an optional reduced-detail run mode.
- Add load-aware region activation and eviction policies for that optional
  mode, with clearly defined effects on simulation and history.
- Define fidelity, resource requirements, and reproducibility guarantees for
  each run mode; validate the holistic and reduced-detail models against each
  other where they overlap.

## History and exploration

- [x] Add event filters for galaxy, region, type, object, and time range.
- [x] Add a `stats` command for births, deaths, remnants, impacts, and matter
  budgets.
- [x] Record object ancestry from clouds through clusters, systems, stars, and
  planets.
- Record causal links between events.
- Support checkpoint branching and deterministic replay comparisons.
- [x] Export selected histories and materialized population summaries as CSV.

## Visualization

- Add an interactive view of the simulated universe, starting with galaxy and
  region exploration and extending to star systems, orbits, and events.
- Provide zoom, navigation, object selection, and inspection using the same
  simulation state and clock as the existing query interfaces.
- Explore `wgpu` rendering and shared GPU infrastructure with the planned
  compute backend, while keeping visualization optional and supporting
  headless simulation.
- Design snapshots and update rates for large and distributed simulations so
  visualization does not require transferring the entire universe every frame.

## Validation and performance

- [x] Add fixed benchmark seeds and reproducible performance baselines.
- [x] Check the two stellar mass-function branch slopes against published
  reference ranges. Continue validating the break normalization, supernova
  rates, remnant ratios, and metallicity distributions against observations.
- [x] Add long-duration stellar/gas conservation and orbital-stability tests.
- Close the remaining planetary impact and binary chemistry matter budgets.
- Profile large materialized regions before increasing safety limits.

## GPU backend

- Before adding GPU execution, migrate simulation calculations from `f64` to
  `f32` in stages. Audit value ranges and precision, using normalized units or
  local coordinate frames where necessary to avoid overflow and precision loss.
- [x] Prototype local-frame `f32` Kepler propagation in AU and AU/year, with
  long-time phase reduction checked against the existing `f64` kernel.
- [x] Prototype local-frame `f32` leapfrog integration in AU, solar masses,
  and AU/year, with a 1,000-year orbital-stability test.
- Compare the `f32` implementation against the existing `f64` behavior with
  documented error bounds for orbital stability, matter budgets, events, and
  save/load continuation. Define state-format migration and determinism rules.
- [x] Add an optional `wgpu` compute backend for batched independent orbit
  propagation, with a local-frame `f32` kernel and CPU batch fallback.
- [x] Wire `simulate --backend wgpu` to batch independent Kepler orbits for
  planets, moons, asteroids, and comets, with visible dispatch counts, while
  retaining CPU advancement for other simulation work.
- Benchmark complete CPU and GPU workloads, including data transfers, across
  representative population sizes. Establish numerical and reproducibility
  expectations across backends and devices before relying on GPU results as
  authoritative simulation state. Device execution and full-workload comparison
  still require validation on hardware with a compatible adapter.

## Longer-term systems

- Make the simulation cluster-aware so a holistic universe can run across
  multiple worker processes or computers, while still supporting one machine.
- Coordinate region ownership, cross-region interactions, and a shared
  simulation clock across workers; define deterministic event ordering and
  results independently of worker placement where feasible.
- Add worker discovery, load balancing, checkpointing, and recovery when a
  worker or connection fails. Measure communication and synchronization costs.
