# Changes

## 0.6.0.dev4 (development)

- Reduce FP64 phase-search work on smoothly graded solid stacks on CPU. Use
  the SH phase count to isolate Love modes before signed secular refinement.
- Let compact FP64 CUDA continuity review reclaim the completed primary
  workspace when it would otherwise require many small launches.
- Known limitation on graded CPU profiles. In a higher-mode Rayleigh case,
  `accuracy="auto"` missed two adjacent roots and shifted a later mode. The
  `high` preset recovered both roots in that case.

## 0.6.0.dev3 (development)

- Default to `frequency_strategy="auto"` on adaptive grids. Choose independent search or two-anchor continuation using the model, period spacing, resident batch and device throughput. Both explicit strategies remain available.
- Confirm isolated fundamental roots on sparse CUDA FP32 Rayleigh traces when automatic dispatch switches an eligible grid to independent search.

## 0.6.0.dev2 (development)

- CUDA high-precision continuity review batches suspect rows with individual velocity bounds. A second full search runs only for rejected short windows. Profiling attributes mixed batches to a dedicated timer.
- Share CPU anchor coefficients across roots and CUDA Rayleigh density coordinates across eligible periods. Reuse eigenfunction interface states on CPU and SM120, with the original SM80 assembly. Cache forward normalization data for phase kernels.

## 0.6.0.dev1 (development)

- Keep continuation as the default on eligible grids. Optimize anchor derivatives, signed-window verification and Love-wave guard counting. CPU and CUDA development distributions use private ABI 11.

## 0.6.0.dev0 (development)

- Enable two-anchor continuation by default for eligible adaptive grids and independently review extrapolation outliers at endpoints.
- Add FP64 layerwise phase kernels, displacement and traction eigenfunctions, absolute mode orders and overlap-based branch tracking on CPU and CUDA.
- Bump both packages to private ABI 10.

## 0.5.0 — 2026-11-26

- Default to adaptive `auto` accuracy with FP64 phase arithmetic. Use
  local evidence to adjust sampling in the shape-adaptive search.
- Add a default phase-continuity review with targeted FP64 rechecks and
  flags for repaired or unresolved results. Reuse work across repeated
  periods and optimize CPU and CUDA phase searches.
- Add opt-in FP64 implicit group velocities on CPU and CUDA, with private
  root polishing, derivative consistency checks, per-mode flags and a
  separate validity mask. FP32 phase output can also request FP64 groups.
- Add opt-in CPU and CUDA anchor continuation for auto, balanced and fast
  adaptive solves on at least eight unique periods. Local brackets and a
  coarse domain audit precede acceptance. Unsafe attempts use the global
  search. Locally accepted traces carry `TRACE_CONTINUATION_APPROXIMATE`.
- Distinguish conservative source sampling hints from observed close-root
  pairs; keep actual close-root fallback and record source hints separately.
- Preserve original period order and duplicates. Report the requested and
  used frequency strategy, bypass reasons and prediction flags.
- Extend CLI NPZ output, stats and kernel metadata; keep absent optional
  arrays out of NPZ files. Bump matching packages to 0.5.0 and private ABI 9.
- Add analytic group checks and continuation regression/benchmark coverage.
  See [methods and usage](docs/GROUP_CONTINUATION_0_5_0.md).

## 0.4.0 — 2026-11-10

- Add opt-in CUDA FP32 for adaptive Rayleigh and Love via
  `Solver(precision="float32")` or `modisp forward --precision float32`.
  Velocity arrays use `float32`; FP64 remains the default.
- Factor the low-velocity Rayleigh recurrence to reduce cancellation in
  FP32. Reuse automatic lower bounds and per-trace coefficients on CUDA.
- Improve FP32 shape search with a bounded interval stack and
  precision-aware narrow-interval checks. Balanced retries a full local
  queue in FP32. High can recheck a bounded set of sign-ambiguous traces
  in FP64, recorded by `TRACE_FP64_REPAIR` and `fp64_repair_traces`.
- Skip layers that cannot lower the automatic dry Rayleigh bound, avoid
  preparing empty CPU traces, and remove unused CUDA sort values.
- Advance the private native ABI to 8 and require matching 0.4.0 CPU and
  CUDA packages. CUDA builds include native `sm_120` when supported by
  the toolkit.
- On the RTX 5050, the 96-trace FP32 high batch reduced dense-scan entries
  from 60 to 0. All 49 requested roots across 11 independent difficult
  cases matched the reference, including six traces that used the capped
  FP64 recheck. See [measurements and limits](docs/PERFORMANCE.md).

## 0.3.3 — 2026-10-31

- Add per-Solver FP64 Brent (adaptive default), Chandrupatla and retained legacy refinement on CPU/CUDA. No global algorithm selector.
- Add default Love SH phase-count search, original-function bracket validation, tighter phase-root tolerance and explicit scan fallback diagnostics. Retain `love_strategy="scan"` for comparisons.
- Add separate `check_mode_reliability` / `DispersionBatch.check_modes()` and CLI `check-modes`. Preserve unsorted/repeated periods and expose unassessed edges; never relabel or repair roots automatically. These are heuristic consistency checks, not mode-identity/completeness proofs.
- Record options in results, stats, kernel reports, doctor and CLI NPZ. Include refinement/strategy choices in streaming checkpoint identities.
- Retain frozen bitwise regression through explicit legacy/scan selections and add analytic Love spectra, cropped windows, concurrent independent algorithms and diagnostic tests.
- Bump private CPU/CUDA ABI to 7. See `docs/ROOTS_0_3_3.md` for measured results and limitations.

## 0.3.2 — 2026-10-29

- Default CUDA adaptive solvers to `secular="fast"`, while CPU and legacy
  uniform default to `dunkin`. `secular=None` resolves after backend selection;
  explicit overrides remain available. Add the optimized fast evaluator. It is the same FP64
  Dunkin compound-matrix algebra with precomputed density reciprocals, one
  reciprocal normalization per layer, a fused 5-vector contraction, explicit
  FMA and `exp2` for evanescent factors. The explicit `secular="dunkin"` path is
  unchanged and passes the retained bitwise frozen-fixture checks.
- Measure the function and the solver separately. On the 70-layer CPU
  workloads the fixed-node secular evaluation improved 1.03–1.19x with zero
  sign mismatches and identical zero-crossing grid intervals;
  the full 32-model/100-period/5-mode high-preset solver improved 1.07–1.10x
  with zero wrong/missing/extra cells. A 1,024-model A800 run improved from 6.128 s
  to 4.602 s (1.33x); a generic x86-64 Linux build improved 1.06x. See
  `docs/SECULAR_FAST_0_3_2.md`.
- Keep `secular` out of `search_strategy="uniform"` (legacy CUDA path) and
  reject unknown values. `wave="love"` continues to use the SH recurrence.
- Record the resolved `secular` in `DispersionBatch`, `stats()`,
  `kernel_report()` and CLI NPZs; `modisp doctor` lists supported evaluators.
  Stats and kernel reports identify the actual `sh` kernel for Love waves.
- Reject unsupported fast precision probes instead of silently using Dunkin;
  include `secular` in streaming benchmark resume identities. Fixed-node
  benchmarks warm up and alternate evaluators, reject nonfinite/crossing
  mismatches and consume model density constants without requiring frequency
  constants.
- Consolidate pytest into four modules and extended validation into
  `tools/validate.py paper|external|stress`. Remove version-specific benchmark,
  sampling, stress and installed-smoke scripts; retain generic benchmarks and
  frozen/independent witnesses. See `docs/DEVELOPMENT.md`.
- Bump the private extension ABI to 6; CPU and CUDA wheels must match.
- Document the Buchen–Ben-Hador fast-delta and Xi et al. five-scalar
  formulations. A naive component transcription is not used: those vectors
  need a different Plücker/minor normalization. The paper kernels remain a
  research track and are not presented as validated replacements.


## 0.3.1 — 2026-10-29

- Default to local shape-adaptive sampling: density/critical/interface seeds,
  five-point integral consistency, sample reuse and bounded local refinement.
  Independently adapt Zhu et al. (2026) to the existing Dunkin/SH functions.
- Keep the original signed FP64 function for bracketing, refinement and
  acceptance. Extremum searches propose samples; amplitudes never accept roots.
- Expose `sampling_rtol` separately from refinement and close-root tolerances;
  retain the 0.5% balanced/fast ambiguity scale and quality markers.
- Preserve `qe_adaptive` as the 0.3.0 comparison path and legacy `uniform`.
- Use persistent CUDA blocks with compact local activity queues and shared
  model constants; account for the CPU stack and device queues in workspace.
- Add subdivision/reuse/limit/fallback counters and `TRACE_ADAPTIVE_FALLBACK`.
  Persist strategy and sampling configuration in CLI outputs.
- Upgrade the matching CPU/CUDA distributions to private ABI 5. See the
  [0.3.1 validation report](docs/SHAPE_ADAPTIVE_0_3_1.md) for independent-reference
  results, performance comparisons and retained numerical limitations.

## 0.3.0 — 2026-10-28

- Use a configurable `close_root_rtol=0.005`: balanced/fast logarithmic velocity
  steps are at most 0.25%/0.5%; high retains the full 0.2.1 schedule.
- Keep FP64 evaluation/refinement, with default refinement tolerances
  1e-6/1e-5/1e-4 for high/balanced/fast. Explicit c_tol_rel overrides the preset.
- Flag every approximate search and expose recovered-rank uncertainty, observed
  close-root masks and sampled cluster-risk hints; persist them in CLI NPZs.
- Separate ordinary errors, close-cluster omissions, ordinal shifts and unjudged
  reference-prefix/baseline-unresolved results in validation reports.
- Bump the private ABI to 4 for the configurable observation-scale interface.
- Measured balanced/fast gains versus same-build high: CPU 3.15x/5.41x
  (32 threads, 128 models); CUDA 3.63x/4.92x (A800, 1024 models).
  Both workloads use 70 layers, 100 periods and five modes. Keep isolated-root
  failures, close clusters, ordinal shifts and unjudged results separate.
- Validate 140 CPU tests and 143 CUDA tests; all four CUDA sanitizer checks
  pass. Standalone source distributions reproduce the tested native binaries.

## Historical strict-fix experiment (superseded for balanced/fast)

- Remove spacing-based early acceptance and skipped independent verification:
  existing witness cases could silently lose a close pair and shift mode labels.
- Restore all high density levels and the 32,768/65,536 dense pair in every
  preset; coarse-grid agreement must not bypass unresolved failure signaling.
- Retain exact FP64 arithmetic and accelerate CPU exact-bracket, sampling-union
  and nested-dense reuse, with smaller CPU prefix tiles and workspace accounting.
  Reject larger CUDA caches and smaller GPU tiles after matched experiments
  showed negligible speed-up and substantially higher memory use.
- Run witness regressions in all presets and both automatic/explicit ranges;
  add complete-diagnostic equivalence checks and a strict independent-reference
  plus interleaved-performance driver.
- Keep `adaptive_period_threshold` accepted for compatibility, with early
  acceptance disabled. Original 0.3.0 speed claims describe the unsafe heuristic
  and do not apply to this corrected implementation.

## Original 0.3.0 candidate (superseded, not the release implementation)

- Add `Solver(accuracy=...)` presets `"high"`, `"balanced"` (new default) and
  `"fast"`. `high` reproduces the 0.2.1 schedule and outputs bit for bit.
- Accept sparse root sets after a density level once adjacent roots are safely
  separated from the local bracket width and no low-|F| hidden-pair trough is
  present. Skip the independent guarded family only for those safe traces.
- Use an 8,192/32,768 point dense floor in `balanced` (4,096/16,384 in `fast`),
  accept a coarse dense result only when its spacing is safe, and fall back to
  the exact high dense schedule for traces that cannot prove it. This prevents
  newly unresolved extreme close-root traces.
- Add `adaptive_period_threshold`, `numerical_flags`, `accuracy` on
  `DispersionBatch`, new `search_level` values 1/2/4, and accuracy/early/dense
  counters in `stats()`. Document that `workspace_bytes` is not the per-trace
  sampling capacity (`sampling_capacity=2048`).
- Bump the private extension ABI to 3; install matching 0.3.0 CPU/CUDA wheels.
- Recorded 1,024-model steady gains of 2.39x CUDA and 2.73x CPU against 0.2.1,
  with zero wrong/missing/extra/newly-unresolved results, maximum common error
  2.15e-7 km/s. The complete Base workload (29,379 models) improved 2.44x in
  solver time and 2.38x end to end; the Aug 10,000 stress set improved 2.48x.
  Both retained zero wrong/missing/extra/newly-unresolved cells. `fast`
  measured 2.45x on 1,024 models CUDA, 2.74x on 1,024 models CPU, 2.53x
  solver/2.47x end-to-end on complete Base and 2.55x on Aug 10,000, also with
  zero wrong/missing/extra/newly-unresolved cells. The 11 independent FP64 suites remain
  0 wrong/missing/extra/unresolved for high, balanced and fast; `high` remains
  byte-identical to 0.2.1.

## 0.2.1 — 2026-10-28

- Precompute exact model/period constants in the FP64 CPU and CUDA recurrences;
  retain every search density, guarded verification and dense fallback.
- Reuse CPU model/sort buffers and native capacity across short tail batches.
- Isolate CUDA work in a solver-owned stream with persistent pinned staging;
  aggregate sampling counters per warp and opt into shared memory for 256 layers.
- Add optional `Solver(profile=True)` stage timings and cache/activity counters.
- Add streaming FP64 ModePhys preparation, full-diagnostic output, checked resume
  and interleaved installation benchmarks that reject observed GPU contention.
- Bump the private extension ABI to 2; install matching 0.2.1 CPU/CUDA wheels.
- Record matched ModePhys throughput gains of 4.56% CPU and 5.34% CUDA; retain
  byte-identical full Base outputs and document four legacy unresolved fixtures.

## 0.2.0 — 2026-10-28

- Remove `PhaseDispersion`, `DispersionCurve` and `DispersionError`. Use
  `dispersion`, `dispersion_batch` or `Solver` for both single and batch models.
- Return complete `DispersionBatch` arrays at every entry point. Preserve NaN,
  status and trace diagnostics instead of filtering curves or raising a
  curve-specific numerical exception.
- Use `Yuan Yusong` as the formal author and copyright holder, with AI-assisted
  development acknowledged separately in the README.
- Add a reproducible same-host solid-Rayleigh accuracy and performance driver
  for modisp, disba and the pinned external QEDispInv reference.
- Publish full 6083-trace accuracy results and B=1/8/64 steady-state timings,
  including external wrong/missing/extra counts and first-call costs.

## 0.1.0 — 2026-10-27

Initial modisp release.

- Provide FP64 multimodal Rayleigh/P–SV and Love phase-dispersion forward
  modeling for layered elastic media, including a surface acoustic water layer
  and Scholte-type roots.
- Provide a persistent-thread CPU backend and an optional version-matched CUDA
  12 plugin behind one Python API.
- Add disba-style single curves, complete batch arrays, reusable solvers,
  automatic backend selection and explicit numerical diagnostics.
- Include the `modisp doctor` and `modisp forward` command-line tools, examples,
  numerical regression fixtures and source/distribution release auditing.
- Retain the legacy uniform CUDA solid-Rayleigh search as an explicit option.
