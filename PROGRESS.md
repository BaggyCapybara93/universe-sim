# Progress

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
