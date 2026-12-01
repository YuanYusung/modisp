"""Screen nearby periods and confirm suspicious mode sequences in FP64."""
from enum import IntFlag
from time import perf_counter
import numpy as np


class ContinuityFlag(IntFlag):
    REVIEWED = 1
    REPAIRED = 2
    UNRESOLVED = 4
    NO_BILATERAL = 8
    ENVELOPE = 16
    CLOSE_FP32 = 32
    PREDICTION = 64
    SEARCH = 128


def review(solver, backend, models, periods, wave, bounds, velocity, trace, levels, counts,
           group, group_flags, flags, stats, occupied_bytes, witness_failures=None):
    """Confirm the complete prefix plus two guard roots, compacting only suspect rows."""
    from . import _cpu, Solver, TRACE_SEARCH_UNCONVERGED, TRACE_UNRESOLVED_BRACKET, TRACE_F_REJECTED, TRACE_FP64_REPAIR, TRACE_NEAR_CUTOFF
    reason_bits = int(ContinuityFlag.ENVELOPE | ContinuityFlag.CLOSE_FP32 | ContinuityFlag.PREDICTION | ContinuityFlag.SEARCH)
    pending = (flags & reason_bits) != 0
    if witness_failures is not None:
        # These CPU rows failed an independent dense review against the
        # private guard roots. The public prefix cannot resolve the mismatch.
        flags[witness_failures] |= int(ContinuityFlag.UNRESOLVED)
        stats["continuity_unresolved"] += int(np.count_nonzero(witness_failures))
        pending &= ~witness_failures
    model_ids, freq_ids = np.nonzero(pending)
    n = len(model_ids)
    stats['continuity_suspected'] = n
    if not n:
        return
    modes = velocity.shape[1]
    guards = min(256, modes + 2)
    # Models with the same suspect periods can share a native batch. On CPU this
    # also lets one prepared model serve every flagged period in that batch.
    batches = {}
    paired = backend == 'cuda' and getattr(solver._module, 'SUPPORTS_ROW_PERIODS', False)
    if backend == 'cpu':
        for ids in np.split(np.arange(n), np.flatnonzero(np.diff(model_ids)) + 1):
            batches.setdefault(tuple(freq_ids[ids]), []).append(model_ids[ids[0]])
    elif not paired:
        for f in np.unique(freq_ids):
            batches[(f,)] = model_ids[freq_ids == f]

    # At the public 256-mode limit the last mode's right neighbor is private
    # to the native search. Older optional plugins likewise use native output.
    native = _cpu if backend == 'cpu' else solver._module
    group_from_roots = getattr(native, '_review_groups', None)
    defer_groups = group is not None and modes < 256 and group_from_roots is not None
    # GroupResult holds two doubles and two 32-bit fields. At most one
    # accepted trace's scratch is live beside the verifier's native buffers.
    scratch = 24*modes if defer_groups else 0
    if defer_groups and backend == 'cuda':
        scratch += 24*modes + 8*(4*models[0].shape[1] + guards)
    settings = dict(backend=backend, device=solver.device, threads=solver.threads, accuracy='high',
                    frequency_strategy='independent',
                    cmin=solver.cmin, cmax=solver.cmax, c_tol_rel=min(solver.c_tol_rel, 1e-6),
                    f_accept=solver.f_accept, secular=solver.secular, refinement=solver.refinement,
                    group_velocity=solver.group_velocity and not defer_groups, group_rtol=solver.group_rtol,
                    close_root_rtol=solver.close_root_rtol, continuity_check=False,
                    workspace_bytes=max(1, solver.workspace_bytes-scratch), chunk_size=solver.chunk_size)

    if solver._review_settings != settings or solver._review_solver is None:
        solver._drop_reviewer()
        solver._review_solver = Solver(**settings)
        solver._review_settings = settings
    verifier = solver._review_solver

    def peak(extra=0):
        size = solver._engine_bytes + verifier._engine_bytes + extra
        stats['continuity_peak_workspace_bytes'] = max(stats.get('continuity_peak_workspace_bytes',0), size)

    def too_short(rows, frequencies, lower, upper):
        # The count can prove that a truncated window lacks the required
        # guards. A complete high-FP64 search still verifies every such trace.
        rejected = np.zeros(len(rows),dtype=bool)
        count_windows = getattr(native,'_review_love_short_counts',None)
        if wave != 'love' or solver.love_strategy != 'phase' or count_windows is None or not len(rows):
            return rejected
        start = perf_counter() if solver.profile else 0.
        layers = models[0].shape[1]
        width = 3*layers+3
        # Include the FP64 packed inputs, int results, one indexed material
        # gather, and on CUDA the device copy of the packed inputs and results.
        per_row = (8*width+4)*(2 if backend == 'cuda' else 1) + 8*layers
        free = solver.workspace_bytes-solver._engine_bytes-verifier._engine_bytes
        tile = min(len(rows),free//per_row)
        if tile < 1:
            return rejected
        try:
            packed = np.empty((tile,width),dtype=np.float64)
            for begin in range(0,len(rows),tile):
                end = min(begin+tile,len(rows))
                ids = rows[begin:end]
                data = packed[:len(ids)]
                for i,v in enumerate((models[0],models[2],models[3])):
                    data[:,i*layers:(i+1)*layers] = v[ids]
                data[:,-3] = periods[frequencies[begin:end]]
                data[:,-2] = lower[begin:end]
                data[:,-1] = upper[begin:end]
                counts = count_windows(data,layers)
                evaluated = 2*int(np.count_nonzero(counts != -2))
                stats['evaluations'] += evaluated
                stats['continuity_evaluations'] += evaluated
                stats['continuity_love_short_checks'] += len(ids)
                rejected[begin:end] = (counts>=0) & (counts<guards)
                peak(tile*per_row)
                del counts
        except MemoryError:
            pass  # Unexamined windows follow the usual independent search.
        if solver.profile:
            stats['continuity_love_short_count_s'] = stats.get('continuity_love_short_count_s',0.)+perf_counter()-start
        stats['continuity_love_short_skipped'] += int(rejected.sum())
        return rejected

    def solve(rows, frequencies, limits, short_traces):
        # GPU verification accepts one original period per row. This avoids
        # evaluating the Cartesian product or launching each frequency alone.
        selected_periods = periods[frequencies]
        per_row = {'_row_periods': selected_periods} if paired else {}
        traces = len(rows) if paired else len(rows)*len(frequencies)
        started = perf_counter() if solver.profile else 0.
        try:
            result = verifier._solve(*(v[rows] for v in models), selected_periods[:1] if paired else selected_periods, guards,
                                     wave, _bounds=limits, _reserved=occupied_bytes, _owner=solver, **per_row)
        except MemoryError:
            # A user budget sufficient for the original solve may be too
            # small for high precision and its two additional guard roots.
            return None
        finally:
            if solver.profile:
                if short_traces == traces:
                    key = 'continuity_local_review_s'
                elif short_traces == 0:
                    key = 'continuity_full_review_s'
                else:
                    key = 'continuity_mixed_review_s'
                stats[key] = stats.get(key,0.) + perf_counter()-started
        stats['continuity_local_searches'] += short_traces
        stats['continuity_full_searches'] += traces - short_traces
        verifier.last_result = None  # Keep the engine, release this high solve's public outputs.
        counters = verifier.stats()
        allocated = counters['engine_allocations']
        stats['continuity_verifier_allocations'] += allocated
        stats['continuity_verifier_reuses'] += 1-allocated
        peak(scratch)
        if paired:
            stats['continuity_cuda_batches'] = stats.get('continuity_cuda_batches', 0) + counters['chunks']
        evaluations = counters.get('evaluations', 0)
        derivative_evals = counters.get('group_evaluations', 0)
        if group is not None:
            stats['group_evaluations'] += derivative_evals
            stats['continuity_group_evaluations'] = stats.get('continuity_group_evaluations', 0) + derivative_evals
        stats['continuity_evaluations'] += evaluations
        stats['evaluations'] = stats.get('evaluations', 0) + evaluations
        return result

    def adopt(result, i, j, row, f, local):
        if result is None:
            return False
        count = int(result.root_count[i, j])
        roots = result.phase_velocity[i, :, j]
        known = min(guards, count)
        if (count < 0 or result.search_level[i, j] < 0 or
                result.trace_flags[i, j] & (TRACE_SEARCH_UNCONVERGED | TRACE_UNRESOLVED_BRACKET | TRACE_F_REJECTED)):
            return False
        if local and count < modes + 2:
            return False
        recovered = roots[:known].astype(velocity.dtype)
        if not np.isfinite(recovered).all() or np.any(recovered[1:] <= recovered[:-1]):
            return False
        if local and (not known or roots[known-1] >= result.search_bounds[i, 1]*(1-4*verifier.c_tol_rel)):
            return False
        old = velocity[row, :, f]
        new = roots[:modes].astype(old.dtype)
        count = min(count, modes + 2)
        alias_changed = (flags[row, f] & int(ContinuityFlag.CLOSE_FP32)
                         and not np.array_equal(old, new, equal_nan=True))
        search_failed = bool(flags[row, f] & int(ContinuityFlag.SEARCH))
        if (search_failed or counts[row, f] != count or alias_changed or
                not np.allclose(old, new, rtol=solver.c_tol_rel, atol=0, equal_nan=True)):
            if defer_groups:
                packed = np.concatenate((*[v[row] for v in models], roots[:known]))
                try:
                    new_group, new_flags, evaluations = group_from_roots(
                        packed, models[0].shape[1], modes, int(wave == 'love'),
                        int(result.secular == 'fast'), periods[f], *result.search_bounds[i],
                        solver.group_rtol, solver.close_root_rtol)
                except MemoryError:
                    return False
                stats['evaluations'] += evaluations
                stats['continuity_evaluations'] += evaluations
                stats['group_evaluations'] += evaluations
                stats['continuity_group_evaluations'] = stats.get('continuity_group_evaluations', 0) + evaluations
            elif group is not None:
                new_group = result.group_velocity[i, :modes, j]
                new_flags = result.group_velocity_flags[i, :modes, j]
            old[:] = new
            counts[row, f] = count
            word = int(result.trace_flags[i, j])
            cutoff = .99 * models[2][row, -1]
            if (word & TRACE_NEAR_CUTOFF and np.any(roots[modes:] >= cutoff)
                    and not np.any(roots[:modes] >= cutoff)):
                word &= ~TRACE_NEAR_CUTOFF
            trace[row, f] = word
            if old.dtype == np.float32:
                trace[row, f] |= TRACE_FP64_REPAIR
            levels[row, f] = result.search_level[i, j]
            if group is not None:
                stats['group_invalid'] += np.count_nonzero(new_flags) - np.count_nonzero(group_flags[row, :, f])
                group[row, :, f] = new_group
                group_flags[row, :, f] = new_flags
            flags[row, f] |= int(ContinuityFlag.REPAIRED)
            stats['continuity_repaired'] += 1
        return True

    def local_window(roots, counts_in_batch, limits):
        # Preserve rank by starting at the original lower bound. Only try
        # a truncated upper bound when there is evidence for two guards.
        observed = np.where(np.isfinite(roots), roots, 0.).max(axis=(1, 2))
        if modes > 1:
            gaps = np.diff(roots, axis=1)
            margin = np.where(np.isfinite(gaps), gaps, 0.).max(axis=(1, 2))
        else:
            margin = .1 * observed
        upper = observed + np.maximum(2.5*margin, .02*observed)
        have_guards = np.all(counts_in_batch >= modes + 2, axis=1)
        eligible = have_guards & (guards == modes + 2) & (upper > limits[:, 0]) & (upper < limits[:, 1]*.98)
        return eligible, upper

    if paired:
        limits = bounds[model_ids]
        eligible, upper = local_window(velocity[model_ids, :, freq_ids, None],
                                       counts[model_ids, freq_ids, None], limits)
        ids = np.flatnonzero(eligible)
        eligible[ids] &= ~too_short(model_ids[ids],freq_ids[ids],limits[ids,0],upper[ids])
        pending = np.ones(n, dtype=bool)
        def paired_pass(ids, first):
            # The native solver tiles its own workspace. If a host or device
            # allocation still fails, retry smaller subsets without replaying
            # previously adopted rows or changing their diagnostics.
            tiles = [ids] if ids.size else []
            while tiles:
                tile = tiles.pop()
                try:
                    local = eligible[tile] if first else np.zeros(tile.size, dtype=bool)
                    cut = limits[tile]
                    if np.any(local):
                        cut[local, 1] = upper[tile[local]]
                    result = solve(model_ids[tile], freq_ids[tile], cut, int(local.sum()))
                except MemoryError:
                    result = None
                if result is None:
                    if tile.size > 1:
                        mid = tile.size // 2
                        tiles.extend((tile[mid:], tile[:mid]))
                    continue
                for i, k in enumerate(tile):
                    pending[k] = not adopt(result, i, 0, model_ids[k], freq_ids[k], local[i])
                del result

        paired_pass(np.arange(n), True)
        paired_pass(np.flatnonzero(pending & eligible), False)
        flags[model_ids[pending], freq_ids[pending]] |= int(ContinuityFlag.UNRESOLVED)
        stats['continuity_unresolved'] += np.count_nonzero(pending)

    for indices, selected in batches.items():
        rows = np.asarray(selected, dtype=np.intp)
        frequencies = np.array(indices, dtype=np.intp)
        limits = bounds[rows].copy()
        roots = velocity[np.ix_(rows, np.arange(modes), frequencies)]
        local_rows, upper = local_window(roots, counts[np.ix_(rows, frequencies)], limits)
        pending = np.ones((len(rows), len(frequencies)), dtype=bool)
        if np.any(local_rows):
            ids = np.flatnonzero(local_rows)
            allowed = np.ones((len(ids),len(frequencies)),dtype=bool)
            if wave == 'love' and solver.love_strategy == 'phase':
                rep = len(frequencies)
                rejects = too_short(np.repeat(rows[ids],rep),np.tile(frequencies,len(ids)),
                                    np.repeat(limits[ids,0],rep),np.repeat(upper[ids],rep))
                allowed &= ~rejects.reshape(allowed.shape)
            local_groups = {}
            for index, mask in zip(ids,allowed):
                cols = tuple(np.flatnonzero(mask))
                if cols:
                    local_groups.setdefault(cols,[]).append(index)
            for cols, subset in local_groups.items():
                requested = frequencies[list(cols)]
                local_bounds = limits[subset].copy()
                local_bounds[:,1] = upper[subset]
                candidate = solve(rows[subset],requested,local_bounds,len(subset)*len(requested))
                for i,k in enumerate(subset):
                    for j,f in enumerate(requested):
                        pending[k,cols[j]] = not adopt(candidate,i,j,rows[k],f,True)
        # Group equal remaining CPU period lists to share layer preparation
        # during full review too. CUDA batches already contain a single period.
        remaining = {}
        for k, mask in enumerate(pending):
            cols = tuple(np.flatnonzero(mask))
            if cols:
                remaining.setdefault(cols, []).append(k)
        for cols, ids in remaining.items():
            requested = frequencies[list(cols)]
            full = solve(rows[ids], requested, limits[ids], 0)
            for i, k in enumerate(ids):
                for j, f in enumerate(requested):
                    if not adopt(full, i, j, rows[k], f, False):
                        flags[rows[k], f] |= int(ContinuityFlag.UNRESOLVED)
                        stats['continuity_unresolved'] += 1
    flags[model_ids, freq_ids] |= int(ContinuityFlag.REVIEWED)
