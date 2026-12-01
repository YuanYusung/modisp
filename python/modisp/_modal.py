"""Layer derivatives, displacement fields, and branch matching at the final roots."""
from enum import IntFlag
from functools import lru_cache

import numpy as np


class PhaseKernelFlag(IntFlag):
    MISSING_ROOT = 1
    POLISH_FAILED = 2
    DERIVATIVE_UNSTABLE = 4
    ILL_CONDITIONED = 8
    CLOSE_ROOT = 16
    NONFINITE = 32
    FIXED_PARAMETER = 64
    SEARCH_UNRESOLVED = 128


class EigenfunctionFlag(IntFlag):
    MISSING_ROOT = 1
    NONDECAYING = 2
    BOUNDARY_RESIDUAL = 4
    NORMALIZATION_FAILED = 8
    SEARCH_UNRESOLVED = 128


class BranchFlag(IntFlag):
    INVALID_FIELD = 1
    ORDER_UNRESOLVED = 2
    START = 4
    AMBIGUOUS = 8
    REFINED = 16


_PARAMETERS = ("thickness", "vp", "vs", "rho")


def boolean_option(name, value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be boolean")
    return bool(value)


def kernel_parameters(value):
    if isinstance(value, (bool, np.bool_)):
        return _PARAMETERS if value else ()
    if isinstance(value, str):
        value = (value,)
    try:
        choice = tuple(value)
    except TypeError:
        raise ValueError("phase_kernels must be boolean or a selection of layer parameters") from None
    if any(not isinstance(p, str) or p not in _PARAMETERS for p in choice) or len(set(choice)) != len(choice):
        raise ValueError("phase_kernels must select distinct thickness, vp, vs or rho parameters")
    return choice


def depth_grid(value):
    if value is None:
        return None
    if np.iscomplexobj(value):
        raise ValueError("depths must be real")
    a = np.array(value, dtype=np.float64, order="C", copy=True)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("depths must be a nonempty vector of finite non-negative depths (km)")
    a.flags.writeable = False
    return a


def _assignment(weights):
    """Maximum-weight one-to-one assignment; dummy rows/columns score zero."""
    rows, cols = weights.shape
    size = max(rows, cols)
    cost = np.zeros((size, size))
    np.negative(weights, out=cost[:rows, :cols])
    u = np.zeros(size+1)
    v = np.zeros(size+1)
    owner = np.zeros(size+1, dtype=int)
    parent = np.zeros_like(owner)
    for row in range(1, size+1):
        owner[0] = row
        j = 0
        distance = np.full(size+1, np.inf)
        visited = np.zeros(size+1, dtype=bool)
        while owner[j]:
            visited[j] = True
            i = owner[j]
            remaining = np.flatnonzero(~visited)
            new = cost[i-1, remaining-1] - u[i] - v[remaining]
            improved = new < distance[remaining]
            change = remaining[improved]
            distance[change] = new[improved]
            parent[change] = j
            j = remaining[np.argmin(distance[remaining])]
            delta = distance[j]
            u[owner[visited]] += delta
            v[visited] -= delta
            distance[remaining] -= delta
        while j:
            prev = parent[j]
            owner[j] = owner[prev]
            j = prev
    return [(i-1,j) for j,i in enumerate(owner[1:cols+1]) if i <= rows]


def _links(overlap, left, right):
    """Return source index per target, score and ambiguous-target mask."""
    source = np.full(right.size, -1, dtype=np.int32)
    score = np.full(right.size, np.nan)
    ambiguous = np.zeros(right.size, dtype=bool)
    a, b = np.flatnonzero(left), np.flatnonzero(right)
    if not a.size or not b.size:
        return source, score, ambiguous
    weights = np.nan_to_num(overlap[np.ix_(a,b)], copy=False, nan=0., posinf=0., neginf=0.)
    # A small overlap with all left fields gives no evidence for an inherited ID.
    ambiguous[b] = weights.max(axis=0) >= .25
    for i,j in _assignment(weights):
        value = weights[i,j]
        next_row = max(weights[i,:j].max(initial=0.), weights[i,j+1:].max(initial=0.))
        next_col = max(weights[:i,j].max(initial=0.), weights[i+1:,j].max(initial=0.))
        score[b[j]] = value
        if value >= .65 and value - max(next_row,next_col) >= .08:
            source[b[j]] = a[i]
            ambiguous[b[j]] = False
    return source, score, ambiguous


def _trace_links(overlap, left, right, t0, t1, midpoint, left_order=None, right_order=None, depth=0):
    source, score, ambiguous = _links(overlap, left, right)
    refined = np.zeros(right.size, dtype=bool)
    # An already observed order warrants a midpoint check when a near-cutoff
    # mode's penetration depth changes abruptly. Only overlap can link IDs.
    if left_order is not None:
        known = left_order[left & (left_order >= 0)]
        ambiguous |= right & (source < 0) & np.isin(right_order,known)
    if not ambiguous.any() or depth == 3:
        return source, score, ambiguous, refined
    tm = np.exp(.5*(np.log(t0)+np.log(t1)))
    if not t0 < tm < t1:
        return source, score, ambiguous, refined
    mid_valid, pair, mid_order = midpoint(t0,tm,t1)
    s1, q1, a1, _ = _trace_links(pair[0],left,mid_valid,t0,tm,midpoint,left_order,mid_order,depth+1)
    s2, q2, a2, _ = _trace_links(pair[1],mid_valid,right,tm,t1,midpoint,mid_order,right_order,depth+1)
    # Keep the entire refined one-to-one solution together. Replacing only
    # individual uncertain edges could give two targets the same predecessor.
    for j in np.flatnonzero(right):
        via = s2[j]
        if via >= 0 and s1[via] >= 0:
            source[j],score[j],ambiguous[j] = s1[via], min(q1[via],q2[j]), False
        else:
            source[j] = -1
            ambiguous[j] = a2[j] or (via >= 0 and a1[via]) or ambiguous[j]
    refined[right] = True
    return source, score, ambiguous, refined


def _track(fields, periods, midpoint, carry=None):
    """Carry the preceding column and the next unused ID across one-model blocks."""
    valid = fields["flags"] == 0
    order = fields["order"]
    B,K,T = valid.shape
    ids = np.full((B,K,T), -1, dtype=np.int32)
    scores = np.full((B,K,T), np.nan)
    flags = np.zeros((B,K,T), dtype=np.uint8)
    flags[~valid] |= int(BranchFlag.INVALID_FIELD)
    flags[order < 0] |= int(BranchFlag.ORDER_UNRESOLVED)
    for b in range(B):
        resumed = carry is not None and "previous" in carry
        uid = carry["next_id"] if resumed else 0
        if resumed:
            ids[b,:,0] = carry["previous"]
        for t in range(int(resumed),T):
            if t:
                src, quality, ambiguous, refined = _trace_links(
                    fields["overlap"][b,t-1],valid[b,:,t-1],valid[b,:,t],
                    periods[t-1],periods[t],lambda x,m,y: midpoint(b,x,m,y),order[b,:,t-1],order[b,:,t])
                scores[b,:,t] = quality
                flags[b,ambiguous,t] |= int(BranchFlag.AMBIGUOUS)
                flags[b,refined,t] |= int(BranchFlag.REFINED)
            for j in np.flatnonzero(valid[b,:,t]):
                if t and ambiguous[j]:
                    continue
                if t and src[j]>=0 and ids[b,src[j],t-1]>=0:
                    ids[b,j,t] = ids[b,src[j],t-1]
                else:
                    ids[b,j,t] = uid
                    uid += 1
                    flags[b,j,t] |= int(BranchFlag.START)
        if carry is not None:
            carry["previous"] = ids[b,:,-1].copy()
            carry["next_id"] = uid
    return ids,scores,flags


def _midpoint_builder(solver, result, models, native, periods, phase, budget, meter):
    from . import Solver

    wave = int(result.wave == "love")

    @lru_cache(maxsize=8)
    def roots(b,t):
        i = np.searchsorted(periods,t)
        if i < periods.size and periods[i] == t:
            return phase[b,:,i]
        if budget < 1:
            raise MemoryError("workspace_bytes is too small for mode-matching midpoint refinement")
        with Solver(backend=result.backend_used, device=solver.device, threads=solver.threads,
                    accuracy="high", frequency_strategy="independent", c_tol_rel=1e-9,
                    cmin=solver.cmin, cmax=solver.cmax, workspace_bytes=budget) as high:
            sample = high(*(v[b:b+1] for v in models),[t],nmodes=phase.shape[1],wave=result.wave)
            return sample.phase_velocity[0,:,0].copy()

    def midpoint(b,x,m,y):
        p = np.array([x,m,y])
        velocities = np.ascontiguousarray(np.stack([roots(b,t) for t in p],axis=-1)[None])
        out = native.eigenfunctions(*(v[b:b+1] for v in models),p,velocities,
                                    np.empty(0),wave,True,solver.device,budget,False)
        meter["overlap"] = max(meter["overlap"],out["overlap"].nbytes)
        return out["flags"][0,:,1] == 0, out["overlap"][0], out["order"][0,:,1]
    return midpoint


def _phase_block(result, model, unique_indices, unresolved):
    # One model and one period block. No sorted full-batch copy is necessary.
    block = np.ascontiguousarray(result.phase_velocity[model][:,unique_indices],
                                 dtype=np.float64)[None]
    if unresolved.any():
        block[:,:,unresolved] = np.nan
    return block


def _identified_fields(solver, result, models, native, periods, index, inverse,
                       unresolved, wave, budget):
    batch, modes, original_count = result.phase_velocity.shape
    count = periods.size
    depths = np.empty(0) if solver.depths is None else solver.depths
    ndepth = depths.size or models[0].shape[1]
    names = (("ut","tt") if wave else ("ur","uz","tr","tz")) if solver.eigenfunctions else ()
    shape = (batch,modes,original_count)
    targets = {
        "flags": np.empty(shape, dtype=np.uint8), "order": np.empty(shape, dtype=np.int32),
        "branch_id": np.empty(shape, dtype=np.int32), "branch_flags": np.empty(shape, dtype=np.uint8),
        "score": np.empty(shape, dtype=np.float64),
    }
    for name in names:
        targets[name] = np.empty((*shape,ndepth), dtype=np.float64)
    ordered = np.array_equal(result.period,periods)
    if not ordered:
        # Group original indices once, without making a second copy of any
        # model's mode or depth arrays when duplicate periods are restored.
        permutation = np.argsort(inverse,kind="stable")
        boundaries = np.r_[0,np.cumsum(np.bincount(inverse,minlength=count))]
    matrix_bytes = modes*modes*8
    # Per-column live arrays include the FP64 phase input, packed native
    # results, and the tracking output before scattering to requested order.
    column_bytes = modes*(8 + 5 + 1 + 13 + 8*len(names)*ndepth)
    # Scratch for the one-to-one assignment and its O(K) work vectors.
    match_scratch = 2*matrix_bytes + 256*modes if count > 1 else 0
    # Leave space for native QR and optional midpoint solves. A two-period
    # minimum is checked against the actual budget, including the overlap.
    edges_per_block = max(1,(budget//3-column_bytes)//(column_bytes+matrix_bytes))
    meter = {"overlap": 0}
    blocks = 0
    for b in range(batch):
        model = tuple(a[b:b+1] for a in models)
        carry = {}
        start = 0
        while start < count:
            end = min(count,start+edges_per_block+1)
            length = end-start
            scratch = length*column_bytes + (length-1)*matrix_bytes
            if scratch + match_scratch >= budget:
                raise MemoryError("workspace_bytes is too small for one mode-matching block")
            invalid = unresolved[b,start:end]
            phase = _phase_block(result,b,index[start:end],invalid)
            block_period = periods[start:end]
            try:
                fields = native.eigenfunctions(*model,block_period,phase,depths,wave,True,
                                               solver.device,budget-scratch,solver.eigenfunctions)
            except MemoryError:
                # A thick model can require more QR scratch than the initial
                # block estimate leaves. Retry with a shorter shared edge.
                if length <= 2:
                    raise
                edges_per_block = max(1,(length-1)//2)
                del phase
                continue
            blocks += 1
            meter["overlap"] = max(meter["overlap"],fields["overlap"].nbytes)
            if invalid.any():
                fields["flags"] |= invalid[None,None,:].astype(np.uint8)*int(EigenfunctionFlag.SEARCH_UNRESOLVED)
            order = fields["order"]
            if solver.cmin is not None or solver.search_strategy == "uniform":
                order[0,:,order[0,0,:]!=0] = -1
            # At most three nested midpoint calls are live. Each adds two
            # overlap matrices. The 8-entry cache stores only phase roots.
            midpoint_budget = budget-scratch-match_scratch-6*matrix_bytes-512*modes
            midpoint = _midpoint_builder(solver,result,model,native,block_period,phase,midpoint_budget,meter)
            try:
                fields["branch_id"],fields["score"],fields["branch_flags"] = _track(
                    fields,block_period,midpoint,carry)
            except MemoryError:
                if length <= 2:
                    raise
                edges_per_block = max(1,(length-1)//2)
                del fields,order,midpoint,phase
                continue
            first = start+int(start>0)
            for name,target in targets.items():
                value = fields[name][0]
                if ordered:
                    target[b,:,first:end] = value[:,first-start:]
                else:
                    for j in range(first,end):
                        for pos in permutation[boundaries[j]:boundaries[j+1]]:
                            target[b,:,pos] = value[:,j-start]
            # Release the previous block before native allocation for the next.
            del value,fields,order,midpoint,phase
            if end == count:
                break
            start = end-1
    # Individual repeated-frequency repairs may attach another one-column
    # block to the same solve. Preserve the peak measured for its main grid.
    stats = solver._last_stats
    stats["mode_overlap_workspace_bytes"] = max(stats.get("mode_overlap_workspace_bytes",0),meter["overlap"])
    stats["mode_tracking_blocks"] = stats.get("mode_tracking_blocks",0)+blocks
    result.eigenfunction_flags = targets["flags"]
    result.mode_order = targets["order"]
    result.branch_id = targets["branch_id"]
    result.branch_match_score = targets["score"]
    result.branch_flags = targets["branch_flags"]
    if names:
        result.eigenfunctions = {name:targets[name] for name in names}


def attach(solver, result, models, native):
    """Compute requested postprocessing after all independent phase repairs."""
    from ._continuity import ContinuityFlag
    periods, index, inverse = np.unique(result.period,return_index=True,return_inverse=True)
    unresolved = np.zeros((result.phase_velocity.shape[0],periods.size),dtype=bool)
    if result.continuity_flags is not None:
        unresolved |= (result.continuity_flags[:,index] & int(ContinuityFlag.UNRESOLVED)) != 0
    wave = int(result.wave == "love")
    budget = solver.workspace_bytes - solver._engine_bytes - solver._review_bytes
    if budget < solver.workspace_bytes//2 and solver._review_solver is not None:
        solver._drop_reviewer()
        budget = solver.workspace_bytes - solver._engine_bytes
    if solver._legacy is not None or budget < solver.workspace_bytes//2:
        solver.close()
        budget = solver.workspace_bytes
    ordered = np.array_equal(result.period,periods)
    def restore(a):
        return a if ordered else a.take(inverse,axis=2)

    if solver.phase_kernels or (solver.eigenfunctions and not solver.identify_modes):
        phase = np.ascontiguousarray(result.phase_velocity if ordered else result.phase_velocity[:,:,index],
                                     dtype=np.float64)
        if unresolved.any():
            phase = np.where(unresolved[:,None,:], np.nan, phase)
    if solver.phase_kernels:
        ids = np.array([_PARAMETERS.index(key) for key in solver.phase_kernels],dtype=np.int32)
        values, flags = native.phase_kernels(*models,periods,phase,result.search_bounds,wave,ids,
                                             solver.close_root_rtol,solver.device,budget,solver.threads)
        if unresolved.any():
            flags |= (unresolved[:,None,:,None,None].astype(np.uint8)*int(PhaseKernelFlag.SEARCH_UNRESOLVED))
        result.phase_kernels = {key:restore(values[:,:,:,i,:]) for i,key in enumerate(solver.phase_kernels)}
        result.phase_kernel_flags = {key:restore(flags[:,:,:,i,:]) for i,key in enumerate(solver.phase_kernels)}
        result.phase_kernel_valid = {key:f==0 for key,f in result.phase_kernel_flags.items()}
    if not (solver.eigenfunctions or solver.identify_modes):
        return
    depths = np.empty(0) if solver.depths is None else solver.depths
    if solver.eigenfunctions:
        h = models[0]
        result.eigenfunction_depths = (np.concatenate((np.zeros((len(h),1)),np.cumsum(h[:,:-1],axis=1)),axis=1)
                                       if not depths.size else np.broadcast_to(depths,(len(h),len(depths))).copy())
    if solver.identify_modes:
        if solver.phase_kernels:
            del phase,values,flags
        _identified_fields(solver,result,models,native,periods,index,inverse,unresolved,wave,budget)
    else:
        fields = native.eigenfunctions(*models,periods,phase,depths,wave,False,solver.device,budget,True)
        if unresolved.any():
            fields["flags"] |= unresolved[:,None,:].astype(np.uint8)*int(EigenfunctionFlag.SEARCH_UNRESOLVED)
        result.eigenfunction_flags = restore(fields["flags"])
        names = ("ut","tt") if wave else ("ur","uz","tr","tz")
        result.eigenfunctions = {key:restore(fields[key]) for key in names}


def reconcile_repeated_roots(solver, result, models, native):
    """Handle a CUDA FP32 high repair budget that treats equal periods separately."""
    from types import SimpleNamespace

    periods, first, inverse = np.unique(result.period, return_index=True, return_inverse=True)
    if periods.size == result.period.size:
        return
    for t in np.flatnonzero(first[inverse] != np.arange(len(inverse))):
        original = first[inverse[t]]
        phase = result.phase_velocity[:,:,t]
        reference = result.phase_velocity[:,:,original]
        differs = ~((phase == reference) | (np.isnan(phase) & np.isnan(reference))).all(axis=1)
        for b in np.flatnonzero(differs):
            individual = SimpleNamespace(phase_velocity=phase[b:b+1,:,None],
                search_bounds=result.search_bounds[b:b+1], backend_used=result.backend_used,
                wave=result.wave, period=result.period[t:t+1], continuity_flags=None)
            attach(solver, individual, tuple(v[b:b+1] for v in models), native)
            for attr in ("phase_kernels","phase_kernel_flags","phase_kernel_valid","eigenfunctions"):
                values = getattr(individual,attr,None)
                if values is not None:
                    for key, array in values.items():
                        getattr(result,attr)[key][b,:,t] = array[0,:,0]
            if hasattr(individual,"eigenfunction_flags"):
                result.eigenfunction_flags[b,:,t] = individual.eigenfunction_flags[0,:,0]
            if solver.identify_modes:
                result.mode_order[b,:,t] = individual.mode_order[0,:,0]
                # A changed slot can shift the recovered prefix. Only inherit an
                # ID on a unique, two-way velocity match to a valid reference field.
                c = phase[b].astype(float)
                ref = reference[b].astype(float)
                matches = np.abs(c[:,None]-ref) <= np.maximum(3e-6,2e-6*np.abs(ref))
                matches &= ((individual.eigenfunction_flags[0,:,0]==0)[:,None]
                            & (result.eigenfunction_flags[b,:,original]==0))
                result.branch_id[b,:,t] = -1
                result.branch_match_score[b,:,t] = np.nan
                result.branch_flags[b,:,t] = (individual.branch_flags[0,:,0]
                    & int(BranchFlag.INVALID_FIELD | BranchFlag.ORDER_UNRESOLVED))
                for j in np.flatnonzero(individual.eigenfunction_flags[0,:,0] == 0):
                    candidates = np.flatnonzero(matches[j])
                    if len(candidates)==1 and matches[:,candidates[0]].sum()==1:
                        source = candidates[0]
                        result.branch_id[b,j,t] = result.branch_id[b,source,original]
                        result.branch_match_score[b,j,t] = result.branch_match_score[b,source,original]
                        result.branch_flags[b,j,t] |= result.branch_flags[b,source,original]
                    else:
                        result.branch_flags[b,j,t] |= int(BranchFlag.AMBIGUOUS)
