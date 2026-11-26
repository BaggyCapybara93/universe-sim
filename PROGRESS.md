# Progress

- Added a protoplanetary disk ledger. Newly formed planets and moons debit
  their disk, and left-over matter moves into a tracked dispersed reservoir at
  disk expiry. `stats` accepts an inclusive tick window for opening and
  closing balances, funding, accretion, and dispersal. Disk inspection and CSV
  summaries show the same recorded transfers. State format 22 tracks flows
  with the disk's birth-metallicity proxy and starts migrated disk histories
  at their saved balances.
- Verified disk mass and metal-proxy conservation, budget limits, inclusive
  tick windows, and checkpoint and region replay. Default and all-feature
  tests, all-feature Clippy, the release build, and the benchmark smoke test
  passed. An existing format-20 checkpoint loaded with its past disk balances
  identified as unrecorded where applicable.

- Added rogue planets with deterministic ballistic drift from the stellar
  ejection time, birth-system ancestry, and `rogue-planets` and `inspect`
  output. Existing moons follow the drifting planet. State format 21 records
  launch states in the primary origin, and materialized regions reconstruct
  them by replay. Legacy unbound planet records retain their saved positions.
- Ordered planetary disk maturation before later stellar transitions so a
  planet can be formed and ejected in one large advance. Added regression
  coverage for ballistic motion, checkpoint continuation, region replay,
  moon propagation, older checkpoints, and CLI discovery. Default and
  all-feature tests, all-feature Clippy, the release build, and the
  benchmark smoke test passed. A hardware comparison remains unverified
  because the validation shell could not acquire a GPU adapter.

- Added the optional `gpu` feature with a `wgpu` compute kernel for batches of
  independent local-frame Kepler orbits and a CPU `f32` batch fallback. WGSL
  syntax/validation and CPU batch equivalence pass. The current environment has
  no compatible GPU adapter, so device execution and numerical GPU comparison
  could not be verified here.
- Added a reusable backend that holds its device and pipeline, plus a release
  benchmark example covering 256 through 65,536 requests, transfers, readback,
  and CPU/GPU error comparison. The benchmark cannot run here without an adapter.
- Enabled the backend through optional `wgpu` 27.0.1 and `pollster`
  dependencies. Offline lock resolution selected cached compatible transitive
  versions because network access is unavailable. Default tests passed (97
  library, 15 CLI unit, 9 CLI integration); GPU-feature tests passed (99, 15,
  and 9), with hardware comparison skipped because no adapter is available.
  All-feature Clippy passed with warnings denied.
- Retained the selected adapter's details on the reusable backend for
  diagnostics and benchmark attribution. GPU-feature tests and all-feature
  Clippy pass after this change.
- Connected the reusable backend to universe advancement and the CLI. The GPU
  now batches independent Kepler orbits for non-integrated planets, moons,
  individual asteroids, and comets; the rest of simulation advancement stays
  on CPU. The CLI reports per-batch GPU dispatch counts so adapter selection
  can be distinguished from actual kernel work. The user observed an Apple M1
  Metal adapter in their terminal; the current validation shell cannot acquire
  an adapter, and a direct run there reported `no compatible GPU adapter is
  available`. Run with:

  ```console
  cargo run --release --features gpu -- simulate --state universe.state \
    --ticks 10000 --backend wgpu
  ```

  Checkpoints retain the SI `f64` format.
  CLI integration coverage verifies either a successful advance on adapter
  hosts or a clean initialization error without checkpoint modification. An
  adapter-conditional simulation test compares CPU and GPU planet position and
  velocity after advancement; its no-adapter skip path was observed here.
  Default tests pass (97 library, 15 CLI unit, 9 integration); GPU-feature tests
  pass (100 library, 16 CLI unit, 10 integration). Full hardware execution and
  numerical equivalence remain unverified because no adapter is available. An
  optimized `cargo build --release --features gpu` succeeds, and the release
  binary's help output confirms the CPU and wgpu backend options.
- Split large orbit batches to respect adapter storage-buffer, buffer-size, and
  dispatch-workgroup limits while preserving result order. The limit arithmetic
  is covered independently of hardware; actual multi-chunk device execution
  still requires an adapter.
- Added a boundary conversion test for mapping the local-frame `f32` GPU result
  back into the existing global SI position and velocity. The test permits
  only a tight `1e-12` AU/AU-year round-trip tolerance.
- Extended the CPU `f32` N-body prototype comparison to a stable Sun–Earth–Jupiter
  case for 100 years at 128 steps/year. Final position differences stay below
  `2e-3` AU and velocity differences below `1.1e-2` AU/year; close encounters,
  event outcomes, and save/load continuation remain unvalidated for `f32`.
- Added a normalized CPU `f32` leapfrog stepper for local N-body systems. Its
  two-body stability check runs 1,000 years at 128 steps per year; energy,
  angular momentum, and orbital radius remain within documented bounds.
- Fixed a missing `[f32; 3]` type annotation found by compiling the new gravity
  path; `cargo check --features gpu --locked --offline` now succeeds.
- Added an opt-in local-frame `f32` Kepler propagator returning AU and AU/year.
  It retains `f64` epoch/phase handling and does not alter simulation state.
  Comparison tests span 0.08–300 solar masses, 0.1–100 AU, eccentricity through
  0.9, and 13.7 Gyr; normalized position and velocity errors stay below 3e-5.
- This is a precision prototype only: full simulation migration, persistence
  compatibility, performance comparison, cross-device determinism, and `wgpu`
  execution remain open.
- Added `export` CSV output for selected history records and materialized
  population/matter summaries. Inclusive tick filters apply to events and
  encounters; CSV field escaping and input/output path protection are covered.
- Confirmed the existing stats command and cloud-to-planet ancestry against the
  implementation and checked them off in the roadmap. Event causal links remain
  unfinished.
- Validation for CSV export: all 94 library tests, 15 CLI unit tests, 9 CLI
  integration tests, and Clippy with warnings denied passed using the offline
  Cargo cache in `/tmp`.
- Added galaxy, region, event-kind, object, and inclusive tick-range filters to
  the `events` command. Object matching covers event stars, related companions,
  and impacted planets; CLI parsing and combined-filter behavior pass tests.
- Validation for event filtering: all 94 library tests, 13 CLI unit tests, 9 CLI
  integration tests, and Clippy with warnings denied passed using the offline
  Cargo cache copied to `/tmp` because the default Cargo cache is not writable.
- Documented the planned staged `f32` migration and optional `wgpu` backend,
  including precision validation, compatibility, and performance comparisons.
- Clarified the fidelity roadmap: holistic simulation is the default direction,
  while selective and statistical simulation remain optional run modes.
- Expanded the distributed simulation roadmap to cover cluster-aware execution,
  coordination, recovery, and scaling for holistic simulation.
- Added a visualization roadmap for interactive exploration, optional `wgpu`
  rendering, and efficient updates for large or distributed simulations.
