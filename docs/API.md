# Python API

Speeds use km/s, thicknesses km, densities g/cm³ and periods seconds. The final
layer is an elastic half-space; its thickness is ignored by the array API.
`LayeredModel` uses zero final thickness. See
[Scope and numerical diagnostics](../README.md#scope-and-numerical-diagnostics)
for supported media and mode-numbering conventions.

## Unified solving interfaces

`dispersion`, `dispersion_batch` and `Solver` return `DispersionBatch` for both
single and batch models. There is no separate single-curve return type.

```python
import numpy as np
from modisp import dispersion

model = np.array([[0.3, 2.0, 0.8, 2.0], [0.0, 5.0, 2.8, 2.6]])
periods = np.logspace(-1, 1, 30)
result = dispersion(model, periods, nmodes=3, wave="rayleigh",
                    backend="cpu", threads=4)
velocity = result.phase_velocity[0, 0]
```

`dispersion(model, periods, nmodes=5, wave="rayleigh", **solver_options)` accepts
`LayeredModel`, an `[L,4]` array ordered h/Vp/Vs/rho, or a model dictionary.
`dispersion_batch(thickness, vp, vs, rho, periods, nmodes=5, wave="rayleigh",
solver=None, **solver_options)` accepts the four arrays directly.

Periods must be finite, positive and one-dimensional; batch interfaces preserve
unsorted and repeated values. Modes are zero-based. Undetected modes and
numerical failures stay in the output as NaNs with explicit status rather than
being filtered or raising a curve-specific exception. `release()` closes the
cached default solver.

## Reusable Solver

```python
from modisp import Solver

with Solver(backend="auto", device=0, threads=4) as solver:
    result = solver(thickness, vp, vs, rho, periods, nmodes=3, wave="love")
    print(result.phase_velocity.shape)  # [B, 3, T]
    print(solver.stats(), solver.kernel_report())
```

Each model array has shape `[B,L]`; `[L]` is promoted to one model. All four
shapes must agree. Models may mix dry and wet first layers. Layer and mode
counts are limited to 256. `names` is accepted for batch compatibility and does
not affect physics.

Use one solver per concurrent caller. Instances reject simultaneous calls and
reuse their native thread pool or device allocation across compatible calls.
`close()` releases resources; a later call may allocate them again.
`solver.last_result` refers to the most recent complete `DispersionBatch`.

| Option | Default | Meaning |
|---|---:|---|
| `backend` | `"auto"` | CUDA when a compatible plugin/device is available, otherwise CPU |
| `precision` | `"float64"` | `"float32"` selects CUDA adaptive single-precision evaluation and velocity output |
| `device` | `0` | CUDA ordinal after `CUDA_VISIBLE_DEVICES` mapping |
| `threads` | up to 8 available CPUs | Persistent CPU worker count, 1–256 |
| `cmin`, `cmax` | `None` | Automatic range; explicit values define a cropped search window |
| `c_tol_rel` | preset | Relative refinement target: high `1e-6`, auto/balanced `1e-5`, fast `1e-4`; an explicit value overrides it, subject to the evaluator's roundoff floor |
| `f_accept` | `1.0` | Optional normalized-function acceptance bound |
| `search_strategy` | `"shape_adaptive"` | Local shape consistency; `"qe_adaptive"` retains 0.3.0; `"uniform"` is legacy CUDA solid Rayleigh only |
| `sampling_rtol` | preset | Shape-integral consistency tolerance: high `1e-3`, balanced `1e-2`, fast `5e-2`, auto `1e-2` to `5e-2`; explicit values apply only to shape search |
| `accuracy` | `"auto"` | Options include `"auto"`, `"high"`, `"balanced"` and `"fast"` (see below) |
| `secular` | `None` | Actual backend default: CUDA `"fast"`, CPU `"dunkin"`; legacy uniform `"dunkin"`. Explicit values override this policy. |
| `refinement` | `"brent"` (adaptive) | `"brent"`, `"chandrupatla"`, `"legacy"`; uniform defaults to and requires legacy |
| `love_strategy` | `"phase"` | SH phase counting with validated original-function brackets and scan fallback; `"scan"` retains the original search |
| `close_root_rtol` | `0.005` | Relative close-root scale; permits flagged balanced/fast close-cluster ambiguity |
| `adaptive_period_threshold` | preset | Compatibility metadata only; shape decisions do not depend on this threshold |
| `workspace_bytes` | `256*1024**2` | Native work-buffer budget, excluding inputs/results and CUDA context |
| `chunk_size` | `None` | Optional model-count cap per chunk |
| `profile` | `False` | Collect stage timings and cache/queue analysis in `stats()` |
| `group_velocity` | `False` | Additional FP64 group velocities with independent per-root flags |
| `continuity_check` | `True` | Check neighboring phases and CUDA FP32 near-duplicates in adaptive auto/balanced/fast solves |
| `group_rtol` | `1e-3` | Relative group-derivative consistency target, strictly between zero and one |
| `frequency_strategy` | adaptive `"auto"`, uniform `"independent"` | `"auto"` selects a route for this solve. Explicit `"independent"` and `"anchor_continuation"` select the corresponding CPU or CUDA search |
| `anchor_stride` | `4` | Continuation anchor spacing; integer of at least two |
| `nc`, `block` | `512`, `256` | Legacy uniform settings |

An explicit unavailable CUDA request raises `BackendUnavailableError`.
Automatic selection records its choice and reason. Version/ABI mismatches raise
an installation error. Numerical failures never trigger a backend change.

### Precision

`precision="float32"` uses a CUDA plugin built with FP32 support. It works with
`backend="cuda"` or `backend="auto"`, and both adaptive search strategies.
If a compatible plugin or device is unavailable, either backend setting raises
`BackendUnavailableError`. The CPU and legacy uniform solvers accept
`precision="float64"`.

The FP32 path uses single-precision model coefficients, Dunkin/SH secular
recurrences and the Love phase evaluator. Search bounds, density sampling and
bracket coordinates use FP64. Rayleigh samples below one sixteenth of the
model's maximum Vs use a factored FP32 compound matrix for deeply evanescent
layers. Factoring the small differences before multiplication reduces the
low-velocity cancellation seen with the direct matrix. The FP32 path reports
nonfinite samples through the search diagnostics. Refinement has a roundoff
floor and the reported velocity array is `float32`. Rounding can move, merge or conceal
roots in close clusters and near cutoffs. Compare against FP64 when mode
counts or individual ranks matter.

The FP32 `high` shape search accounts for single-precision roundoff in
narrow intervals and checks individual representable velocities at its
resolution limit. Inconsistent signs or multiple roots separated by at most
eight relative FP32 epsilons can trigger a per-trace FP64 shape recheck.
Each native chunk permits up to `min(32, max(1, traces // 32))` rechecks.
When more traces qualify, the chunk uses the existing FP32 search ladder.
The output stays `float32`; `TRACE_FP64_REPAIR` and
`stats()["fp64_repair_traces"]` identify attempted rechecks.
`balanced` processes the initial frontier in parallel. If it fills the
frontier, that trace retries with a bounded stack in FP32 before the
observation-grid fallback.

### Accuracy presets

| Preset | Shape consistency `sampling_rtol` | Default refinement `c_tol_rel` |
|---|---:|---:|
| `high` | `1e-3` | `1e-6` |
| `balanced` | `1e-2` | `1e-5` |
| `auto` | `1e-2` to `5e-2` | `1e-5` |
| `fast` | `5e-2` | `1e-4` |

With `accuracy="auto"`, shape search starts each interval at the balanced tolerance.
It can accept a wider tolerance of `5e-2` when the five secular samples are finite,
nonzero and share a sign, the normalized shape values are monotone with magnitude
above 0.125, and the upper endpoint is below 99% of the half-space shear speed.
A caller-supplied `sampling_rtol` fixes the tolerance on every interval. Auto uses
balanced refinement and observation-grid spacing, including on `qe_adaptive`.
The arithmetic precision remains the requested CPU FP64 or CUDA FP64/FP32.
The same policy is available from the CLI with `--accuracy auto`. With an
explicit `search_strategy="uniform"`, auto selects the legacy uniform configuration.

Density and model-anchored critical/interface
seeds initialize intervals; five-point integral comparisons drive local
subdivision. High verifies density coordinates directly and does not stop or
merge based on the observation threshold. Balanced/fast use a coarser density
schedule and may stop an inconsistent interval at `0.5*close_root_rtol` /
`close_root_rtol`, retaining uncertainty markers. This is a local stopping
scale, not a promised maximum grid step in already smooth intervals. Shape
sampling does not change the original signed secular function used for root
brackets, refinement and `f_accept`. Searches collect two extra guard roots
and return the requested ascending recovered prefix.

Auto, balanced and fast allow unresolved close pairs or clusters within the
configured scale. Their returned integer ranks may shift after an omitted pair;
they are **not certified physical mode indices**. A trace accepted by shape or observation-grid search with these presets
has `TRACE_APPROXIMATE_SEARCH`, `approximate_search=True`, and
`mode_index_uncertain=True`, even when no close pair was detected. This is a
conservative warning about reduced verification, not a claim that every value
is erroneous. `close_root_mask` and `close_root_risk` give additional local
hints; a false hint cannot exclude an unseen close pair.

Use `high` when exact individual-root ordering matters. `close_root_rtol=.005`
is an algorithmic observation-scale choice, not a measured resolution estimate
for a particular survey. `adaptive_period_threshold` remains accepted for
compatibility but does not affect shape search. `uniform` is unchanged.

See [0.3.1 validation](SHAPE_ADAPTIVE_0_3_1.md) for ordinary-root,
close-cluster, ordinal-shift and explicitly unjudged counts.

## Results and diagnostics

`DispersionBatch` contains:

- `phase_velocity`, `mode_mask`, `status`: `[B,nmodes,T]` arrays.
- `precision`: the dtype of `phase_velocity`, also recorded by `stats()` and
  the CLI output. Adaptive kernel reports record the selected precision.
- `period`: a copy of the input periods; `mode`: ascending integers.
- `trace_flags`, `numerical_flags`, `search_level`, `root_count`: `[B,T]`
  search diagnostics. `numerical_flags` omits the user-cropping bit
  `TRACE_RANGE_TRUNCATED` and the sampling diagnostic `TRACE_AUTO_RELAXED`.
- `search_bounds`: `[B,2]`, determined before chunking.
- `accuracy`: the preset used (`"auto"`, `"high"`, `"balanced"`, `"fast"` or `"uniform"`).
- `secular`: the resolved `"dunkin"` or `"fast"` evaluator; `Solver.secular` retains the requested setting (`None` means backend default).
- `approximate_search`, `mode_index_uncertain`, `close_root_risk`,
  `potentially_ambiguous`: `[B,T]` quality arrays.
- `auto_relaxed` is a `[B,T]` boolean array on auto solves and `None` on other
  presets. A true entry records use of the wider tolerance in the retained shape
  result. The CLI saves it in the solve NPZ. The auto statistics include
  `auto_relaxed_leaves` across attempted searches, `auto_relaxed_traces` across
  retained traces before duplicate-period restoration, and `sampling_rtol_max`.
- `close_root_mask`: `[B,nmodes,T]`, observed adjacent recovered roots within
  `close_root_rtol`. It cannot locate pairs missed by both samples.
- `close_root_rtol`: the configured relative observation scale.
- `search_strategy`, `sampling_rtol`: search configuration (sampling tolerance is `None` for legacy strategies).
- `secular` is also reported in `stats()` and `kernel_report()`; the legacy
  `uniform` path rejects `secular="fast"`. Love waves use the SH recurrence and
  are unaffected by this selector; their actual `secular_kernel` is `"sh"`.
- `backend_used`, `backend_reason`, `wave`, `mode_convention`.

`SolveStatus` values are `VALID=0`, `NOT_FOUND=1`, `UNRESOLVED=2` and
`REJECTED=3`. `NOT_FOUND` means the completed search did not detect that root in
its window. On an approximate trace this is not evidence of physical absence.
`VALID` means the active search accepted a finite value; it does not certify a
mode index on an approximate trace. An unresolved trace has all modes NaN. `root_count` is capped at
`nmodes+2`, including two guard roots; an unresolved count is -1.

`search_level=8/9/10` denotes high, balanced/auto and fast shape acceptance, respectively.
`search_level=12` denotes local frequency-continuation acceptance after the
coarse domain audit; the corresponding trace is marked approximate.
`3/5` denotes retained high adaptive/dense acceptance; `6` is the balanced
observation grid and `7` the fast grid. Values 1/2/4 belong to historical 0.3.0 results. -1 denotes an unresolved
search, -2 legacy uniform, -3 an analytically empty SH family, and -4 an empty
intersection between the requested and trapped domains.
Flags are cumulative: a later successful fallback can coexist with an earlier
workspace or root-conflict flag.

| Bit | Exported constant | Meaning |
|---:|---|---|
| 1 | `TRACE_UNRESOLVED_BRACKET` | Legacy unresolved bracket |
| 2 | `TRACE_RELOCATED` | Legacy recovered bracket |
| 4 | `TRACE_SEARCH_UNCONVERGED` | Final search failed; all modes NaN |
| 8 | `TRACE_WORKSPACE_LIMIT` | Sampling/workload capacity was reached |
| 16 | `TRACE_NEAR_CUTOFF` | A requested root lies within 1% of half-space Vs |
| 32 | `TRACE_NONFINITE` | Nonfinite or collapsed secular samples |
| 64 | `TRACE_REFINEMENT_FAILED` | Bracket refinement failed |
| 128 | `TRACE_F_REJECTED` | A root failed the optional acceptance threshold |
| 256 | `TRACE_RANGE_TRUNCATED` | User supplied at least one search bound |
| 512 | `TRACE_SAMPLING_UNCERTAIN` | Density re-evaluation failed its spacing constraint |
| 1024 | `TRACE_ROOT_CONFLICT` | Sampling families disagreed; inspect final status |
| 2048 | `TRACE_APPROXIMATE_SEARCH` | Observation-grid search; close clusters and ordinal ranks may be unresolved |
| 4096 | `TRACE_CLOSE_ROOT_RISK` | Observed close roots or a sampled hidden-pair trough hint |
| 8192 | `TRACE_ADAPTIVE_FALLBACK` | Local shape search required the retained 0.3.0 search |
| 32768 | `TRACE_FP64_REPAIR` | An ambiguous FP32 high trace entered the FP64 shape recheck |
| 65536 | `TRACE_CONTINUATION_APPROXIMATE` | A local frequency proposal was accepted; completeness is approximate |
| 131072 | `TRACE_AUTO_RELAXED` | The retained auto shape search used wider sampling on at least one interval |

A budget too small for one model raises `MemoryError` before allocation.
Hardware allocation and driver failures raise explicitly. `stats()` reports
algorithm counters and estimated native work-buffer bytes.

`workspace_bytes` controls allocation/chunking, not the observation threshold.
The bounded CPU interval stack and CUDA compact activity queues are included
in that budget, as are shared model seeds and the retained fallback buffers.
CUDA conservatively reserves 5,632 queue bytes for every trace in the allocated
model capacity (`shape_queue_reserved_bytes`), although only resident blocks
use shared queues simultaneously. `device_workspace_bytes` separately reports
actual global device allocations; `kernel_report()` reports shared resources.
Depth, queue capacity, representability and workload failures trigger a local
review or the corresponding retained 0.3.0 path. A successful fallback keeps
`TRACE_ADAPTIVE_FALLBACK` and any earlier diagnostic bits. An unresolved final
search keeps NaNs and its failure status. No fallback certifies completeness.

`stats()` reports actual/requested strategy, `sampling_rtol`, refinement and
close-root tolerances, `shape_accepted`, `shape_subdivisions`, `shape_reused`,
`shape_depth_limit`, `shape_work_limit` (including CUDA queue capacity),
`legacy_fallbacks`, evaluations,
workspace and timings. `verification_skipped` includes completed approximate
shape traces. `velocity_step_rtol` is `None` for shape search; its local close
leaf stopping scale is `close_cluster_leaf_rtol`. Legacy counters remain.

Version 0.3.0 retains an existing compatible allocation for smaller tail calls;
`capacity_models` reports this high-water capacity and `engine_allocations`
reports new allocations during the latest call. A reduced budget/chunk cap or
changed geometry still replaces the workspace. Input values are refreshed on
every call, including arrays modified in place. With profiling enabled,
`timings_s` contains stage durations; summed CPU worker times overlap wall time.
See [performance measurement](PERFORMANCE.md) for interpretation and the
streaming ModePhys benchmark tools.

## Model helpers

`to_batch` and `pad_batch` provide zero-thickness solid padding for models with
different layer counts. CUDA uses standard FP64 fused multiply-add; CPU
contraction is disabled. Root tolerances and acceptance checks are shared, but
bitwise CPU/GPU identity is not part of the API contract.


## Independent cross-period reliability checks (0.3.3)

`check_mode_reliability(result)` or `result.check_modes()` returns a
`ModeReliability`. Alternatively pass `velocity[B,K,T], periods`, optionally
`trace_flags[B,T]` and `root_count[B,T]`. It never changes velocities, solve
status or modal ranks and does not run a new solver.

Options: `close_root_rtol=.005`, `max_relative_step=.1`,
`prediction_rtol=.05`, `max_log_period_gap=.25`, all finite positive.
Periods are sorted stably internally; arrays are returned in original order.
`previous_index[T]` maps each incoming edge to its predecessor's original
index, with -1 for the first period. Duplicates are compared with their first
representative; large log-period gaps and the first sample are unassessed.

`flags[B,K,T]` uses `ModeReliabilityFlag`: UNASSESSED=1,
NUMERICAL_FAILURE=2, ROOT_COUNT_CHANGE=4, CLOSE_ROOT=8,
RANK_AMBIGUOUS=16, STEP_JUMP=32, PREDICTION_MISMATCH=64,
DUPLICATE_MISMATCH=128, NONFINITE=256, PERIOD_GAP=512,
SEARCH_UNCERTAIN=1024. `assessed` means a finite, sufficiently sampled incoming
edge was available; `passes_checks` additionally requires zero flags. First
samples, missing modes and large gaps cannot pass by absence of evidence.

Nearest-rank consistency is a heuristic, not eigenfunction matching. Physical
cutoffs/births and rapid valid dispersion may legitimately be flagged. A smooth
wrong branch or persistent omission can pass. No field certifies physical mode
identity, and the separate check is excluded from default solver timings.

CLI: `modisp forward ... --refinement chandrupatla --love-strategy phase
--check-continuity` stores per-mode heuristic flags under `mode_reliability_flags[B,K,T]` in the solve NPZ. The standalone checker retains its historical `continuity_flags[B,K,T]` key. Or run
`modisp check-modes solved.npz --output checked.npz` without solving again.
The check command returns zero on successful execution; inspect its flags and
summary to interpret the numerical observations.

Successful Love phase traces have `search_level=11`, without approximate-search
flags even under balanced/fast. A lost/ambiguous phase state falls back to the
configured scan and retains `TRACE_LOVE_PHASE_FALLBACK=16384`. Inspect
`love_phase_accepted` and `love_phase_fallbacks` in stats. The default phase root
tolerance is `min(c_tol_rel,1e-8)` before original-function refinement. General
Rayleigh root discovery, preset budgets and close-cluster limitations remain
as documented above. CPU and CUDA package versions and private ABI 10 must match.

## Phase continuity review

Auto, balanced and fast compare each interior period with its neighbors on the sorted,
distinct FP64 input grid. A mode is eligible when both neighbors are finite and
their log-period separation is at most 0.25. A missing center or a speed below
0.95 times the lower neighbor speed or above 1.05 times the higher speed
triggers review. CUDA FP32 also checks adjacent positive phase roots separated
by at most 16 representable FP32 values, including at the endpoints.

Review uses FP64 independent adaptive searches on the selected model–period
pairs. Where possible a shorter velocity interval starts at the original lower
bound to preserve mode order. A successful shortened search must recover the
requested prefix and two guard roots. A failed or inconclusive prefix uses the
original full bounds. Confirmed changes replace the whole requested sequence,
trace diagnostics, root count and any requested group results together.

The solver and forward NPZ expose `continuity_flags[B,T]` (uint8), restored to
input order including repeats. `--no-continuity-check` disables the neighbor
and FP32-duplicate checks. Independent high, uniform and disabled independent
balanced/fast solves have no review array. Auto also sends traces with unresolved
brackets, unconverged search or conflicting root families for independent FP64
review, including endpoints and single-period calls. These checks run with either
setting of `continuity_check`.
Explicit continuation still verifies spectral evidence found during its own audit.

| `ContinuityFlag` | Value | Interpretation |
|---|---:|---|
| `REVIEWED` | 1 | The trace was sent for an independent FP64 review |
| `REPAIRED` | 2 | The review replaced this trace |
| `UNRESOLVED` | 4 | The review could not confirm an ordered prefix. Original results are retained |
| `NO_BILATERAL` | 8 | Endpoint, wide gap, or no mode with two finite neighbors |
| `ENVELOPE` | 16 | A supported interior mode is missing or outside its envelope, or an endpoint jumps away from its one-sided projection |
| `CLOSE_FP32` | 32 | Two adjacent FP32 output roots are within 16 ULP |
| `PREDICTION` | 64 | Continuation found evidence requiring independent verification |
| `SEARCH` | 128 | Auto received an unresolved bracket, an unconverged trace or conflicting root families |

Build the core and CUDA wheels from this branch together. The core Python package
uses its bundled native CPU extension for screening results from both backends.

The endpoint check extrapolates the nearest two finite interior values in log period when the three-point span is at most 0.25 and the extrapolated step is at most twice the interior interval. A deviation above 3% that also exceeds the predicted step magnitude by a factor of 1.2 triggers independent review. The endpoint retains `NO_BILATERAL`.

A zero flag records a completed screen with no trigger on a supported trace.
Endpoint omissions and a consistently missing branch across several periods can
escape this test. High verification is a numerical search. Continuity alone
cannot establish physical mode identity. `stats()` counts suspected traces,
shortened and full searches, repaired and unresolved traces once per computed
period using the `continuity_` prefix.

## Group velocity and frequency continuation

`Solver(group_velocity=True)` adds FP64 `group_velocity[B,K,T]`, uint32
`group_velocity_flags` and boolean `group_velocity_valid` (also named
`group_velocity_mask`). These are `None` when disabled. Group failures do not
change accepted phase values or their status. `GroupVelocityFlag` reports
missing roots, polish failure, unstable derivatives, ill conditioning, close
roots and nonfinite evaluations; valid means finite with zero group flags.

With the default `frequency_strategy="auto"`, the solver chooses once per call.
On CPU it uses period spacing, wave family and layer count. On CUDA it also uses
the selected device’s FP32/FP64 throughput ratio, the number of SMs and the number
of model-period traces that fit in one resident chunk. The decision uses a common
capacity estimate with room for group output so enabling group velocities keeps
the phase search route at memory thresholds. Only requested arrays are allocated. `stats()`, `kernel_report()`
and the result expose the request, `frequency_strategy_used` and
`frequency_strategy_reason`. The CLI accepts the same three strategy names.

Continuation requires eight unique periods and a pair of independent anchors with an
interior target within the log-gap limit. High accuracy and ineligible grids use
independent search. Eligible `accuracy="fast"` retains continuation when the
workspace permits because its relaxed refinement can return different roots at the
strict tolerance. Eligible CUDA FP32 Rayleigh `qe_adaptive` also retains the anchor
confirmation on multi-root traces. An explicit strategy bypasses the cost comparison. When automatic
dispatch selects independent CUDA FP32 Rayleigh search on an eligible grid, the solver
checks isolated fundamental roots on sparse traces against the original FP64 model.
With `profile=True`, the counters `sparse_fp64_checked_roots`, `sparse_fp64_polished_roots` and
`sparse_fp64_unconfirmed_roots` report the outcomes.
All output arrays retain input order and duplicates. Adaptive independent
search solves each exactly equal FP64 input period once. CUDA high-accuracy
FP32 keeps all requested traces because its repair budget depends on batch
size. In `stats()`, `periods_requested` is the length of the input and
`periods_computed` is the number sent to the native solver per model.
Native evaluation counters count the work actually performed.

For adaptive searches, `auto` and `anchor_continuation` provide
`prediction_flags[B,T]`, with `BYPASSED` for independent solves. Explicit
`independent` returns `None`.
`PredictionFlag.SOURCE_SEARCH_UNCERTAIN=64` retains a bounding anchor's
sampling-risk hint. Actual close source roots still force global fallback.
Both anchors must report the same positive root count `NR <= nmodes+2`,
with isolated roots and usable slopes. Local solving corrects those `NR`
roots and leaves any remaining requested modes NaN. When `NR < nmodes+2`,
the coarse audit includes the entire remaining original search interval;
otherwise it checks the guarded prefix. Zero or unequal source counts and
unsafe predictions use global fallback. These audits remain approximate.
Fallback reasons use one of `PredictionFlag.ROOT_COUNT_UNSAFE=128`,
`ANCHOR_UNSAFE=256`, `WINDOW_UNSAFE=512`, `BRACKET_FAILED=1024`,
`CORRECTION_FAILED=2048`, or `AUDIT_FAILED=32`, alongside `FALLBACK=4`.
`stats()` exposes matching `continuation_fallback_<reason>` counts with
lowercase reason names. They count computed traces before duplicate-period
restoration. `continuation_local_success_rate` divides accepted targets by
accepted plus fallback targets, excluding anchors and bypasses; it is
`None` when that denominator is zero.
`frequency_strategy`, `anchor_stride` and `group_rtol` appear in metadata.
Legacy uniform rejects both features. See [algorithms, flags and examples](GROUP_CONTINUATION_0_5_0.md).

### Continuation performance diagnostics

A Love-wave short-window review first counts SH phase levels in FP64. When the
window cannot contain the requested prefix and its two guards, the solver goes
directly to full-window independent review. `continuity_love_short_skipped`
counts these skipped short searches. `continuity_local_searches` and
`continuity_full_searches` count independent searches actually performed.
An instance can reuse its verifier workspace across compatible calls.
`review_workspace_bytes` reports its reserved size and
`resident_workspace_bytes` includes the primary engine and the retained reviewer.
`close()` releases both.

With `profile=True`, `stats()["timings_s"]` reports the following stage times in seconds.

| Operation | Timing fields | Counts in `stats()` |
|---|---|---|
| Independent anchors and their slopes | `continuation_anchor_search`, `continuation_derivatives`. CUDA also reports `continuation_anchor_compact`, `continuation_anchor_polish`, `continuation_anchor_stencils` | `continuation_derivative_roots`, `continuation_derivative_evaluations`, `continuation_prescreen_skipped_roots` |
| Predicted windows and signed inter-root gaps | CPU `continuation_windows_worker`, `continuation_gaps_worker`. CUDA `continuation_windows`, `continuation_gap_audit` | `continuation_window_refinements`, `continuation_gap_intervals`, `continuation_window_evaluations`, `continuation_gap_evaluations` |
| CUDA FP32 Rayleigh confirmation | `continuation_confirm_prepare`, `continuation_confirm_and_commit` | `continuation_fp64_checked_roots`, `continuation_fp64_polished_roots`, `continuation_fp64_local_polished_roots`, `continuation_fp64_confirmation_evaluations`, `continuation_confirm_output_evaluations` |
| Independent continuity review | `continuity_love_short_count`, `continuity_local_review`, `continuity_full_review`, `continuity_mixed_review` | `continuity_love_short_checks`, `continuity_love_short_skipped`, `continuity_local_searches`, `continuity_full_searches` |

CPU worker times sum the active workers. CUDA kernel times use device events.
The confirmation and commit stage includes recording results. Review timers are
part of `continuity`, and the slope and local-search timers include their native
substages. A CUDA batch with both short and full rows contributes once to
`continuity_mixed_review`. The short and full search counters count individual rows,
including second-pass full searches after unsuccessful short windows.
Use unprofiled public-call wall times for throughput comparisons.
GPU and CPU stage counters and workspace estimates are recorded for each workload.

## Phase kernels, eigenfunctions and mode identification

Supply these options to `Solver`, `dispersion` or `dispersion_batch`. They are disabled
by default. Postprocessing uses the final reviewed roots and computes in FP64 on the
selected backend. Each output has the original model, mode-slot and period axes.

- `phase_kernels=True` selects all four layer parameters. A parameter name or a sequence
  selects individual derivatives. For example, `result.phase_kernels["vs"][b,k,t,l]`
  is the partial derivative of phase velocity at fixed period with respect to layer
  `l` shear speed. `phase_kernel_valid` and `phase_kernel_flags` have the same keys and
  shape. Parameter units are km for thickness, km/s for velocities and g/cm³ for
  density. Holding the other thicknesses fixed moves all deeper interfaces with the
  changed layer. Finite zero thickness uses the right derivative. Half-space
  thickness and Love-wave Vp have exact zero derivatives at a valid isolated
  root. Fluid Vs carries `PhaseKernelFlag.FIXED_PARAMETER`.
  Numerical failures carry NaN and a flag. The layer derivatives follow implicit
  differentiation of the signed SH or Dunkin equation at a polished root:
  `dc/dp = −(∂D/∂p)/(∂D/∂c)` at fixed frequency. The forward pass saves the
  layer states. A reverse pass combines the adjoint with two-step local
  transfer-operator differences, with work proportional to layer count.
- `eigenfunctions=True` returns fields at each layer top. `depths=[...]` enables the
  fields and supplies physical depths in km below the surface; ordering and repeated
  depths are preserved. `eigenfunction_depths[B,D]` gives their coordinates, and
  `eigenfunctions[name][B,K,T,D]` contains their values. The lower material owns an
  interface sample. Use `eigenfunction_flags[B,K,T]` to check the root and field.
  The mass integral of squared displacement is one, including fluid and the decaying
  half-space. With depth positive downward, propagation proportional to exp(i(kx−ωt))
  and traction on a positive-z plane, Rayleigh displacement is (i·ur, uz), traction
  is (i·tr, tz). Love uses real transverse ut and traction tt. An eigenvector's
  overall sign is arbitrary; cross-period overlaps are sign invariant.
- `identify_modes=True` enables mass-weighted displacement overlap and spectral
  checks on the sorted unique periods. `mode_order` is the number of lower
  eigenfrequencies at fixed horizontal wavenumber for a resolved Rayleigh mode;
  Love uses transverse displacement nodes and SH phase. `branch_id` follows
  displacement character within one model. Both arrays have shape [B,K,T], with
  −1 for unclassified roots. A cropped lower prefix can produce unknown orders
  with valid branch IDs. `result.mode` remains the index into the velocity array.
  `branch_match_score` is squared normalized overlap, or the minimum edge score of a
  refined path. A weak match to a known order also triggers midpoint checking. New branch starts can have NaN scores. `branch_flags` records
  invalid fields, unresolved orders, starts, ambiguity and midpoint refinements.
  Assignment maximizes total overlap. A link needs a score of at least 0.65 and
  a margin of 0.08 over both row and column alternatives. An ambiguous edge
  can trigger up to three midpoint bisections with independent FP64 high searches.
  Matching processes one model and a budgeted block of periods at a time.
  `Solver.stats()["mode_overlap_workspace_bytes"]` is the largest temporary overlap array
  and `mode_tracking_blocks` counts the processed model/period blocks.

The CLI accepts `--phase-kernels [thickness vp vs rho]`, `--eigenfunctions`,
`--depths KM [KM ...]` and `--identify-modes`. NPZ output uses
`phase_kernel_<parameter>`, `phase_kernel_valid_<parameter>`,
`phase_kernel_flags_<parameter>` and `eigenfunction_<component>`;
the remaining names match the Python attributes. All arrays load with
`allow_pickle=False`.
