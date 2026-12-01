"""Compare phase completeness, group coverage and timings of two forward builds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

from benchmark_continuity import MODEL_FIELDS, case_input
from backend_metrics import compare


PUBLIC_ARRAYS = ("phase_velocity", "trace_flags", "root_count", "group_velocity", "group_velocity_valid",
                 "group_velocity_flags", "status", "continuity_flags", "prediction_flags", "search_level",
                 "mode_mask", "close_root_mask", "numerical_flags", "close_root_risk", "mode_index_uncertain",
                 "potentially_ambiguous", "approximate_search", "period", "mode", "search_bounds")


def model(case, inputs):
    if case == "m06":
        with np.load(inputs/"solid24.npz") as z:
            return {**{f:z[f] for f in MODEL_FIELDS}, "periods":np.load(inputs/"periods64.npy"),"nmodes":5}
    if case == "large-wide":
        data = case_input("large",inputs)
        data["periods"] = np.geomspace(.15,10.,64)
        return data
    return case_input(case,inputs)


def setup(runtime,inputs,case,backend,precision,strategy,threads,group,physics):
    global engine,data
    sys.path.insert(0,str(runtime.resolve()))
    import modisp
    assert Path(modisp.__file__).parent.parent == runtime.resolve()
    data = model(case,inputs)
    options = {} if strategy == "default" else {"frequency_strategy":strategy}
    if physics == "kernels": options["phase_kernels"] = True
    if physics == "fields": options["eigenfunctions"] = True
    if physics == "tracking": options["identify_modes"] = True
    if strategy == "high":
        options.update(accuracy="high", frequency_strategy="independent",c_tol_rel=1e-9)
        data["nmodes"] += 2
    engine = modisp.Solver(backend=backend,threads=threads,precision=precision,group_velocity=group,
                           workspace_bytes=1024**3,**options)


def run(output=None, profile=False):
    engine.profile = profile
    start = time.perf_counter()
    obj = engine(**data)
    ms = 1000*(time.perf_counter()-start)
    if output:
        np.savez_compressed(output, **{k: getattr(obj, k) for k in PUBLIC_ARRAYS if getattr(obj, k, None) is not None})
    stats = engine.stats()
    counts = {key: int(value) for key,value in stats.items()
              if isinstance(value,(int,np.integer)) and
              (key.startswith(("continuation_","continuity_"))
               or key.endswith("workspace_bytes") or key in ("evaluations","engine_allocations"))}
    for key in ("frequency_strategy_used", "frequency_strategy_reason"):
        if key in stats:
            counts[key] = stats[key]
    if profile:
        counts["timings_s"] = stats["timings_s"]
    return ms, counts


def census(base, candidate, reference, group_reference):
    def load(path):
        with np.load(path) as z:
            return {k:z[k] for k in z.files}
    def finite(value):
        return float(value) if np.isfinite(value) else None
    a,b,ref = map(load,(base,candidate,reference))
    K = b["phase_velocity"].shape[1]
    r = ref["phase_velocity"][:,:K]
    judged = ((ref["trace_flags"]&5)==0)[:,None,:]
    report = {}
    for tol in (2e-5,2e-6):
        budget = np.maximum(3e-6,tol*np.abs(r))
        def wrong(d):
            v = d["phase_velocity"]
            return judged & ((np.isfinite(v)!=np.isfinite(r)) | (np.abs(v-r)>budget))
        old,new = wrong(a),wrong(b)
        changed = np.argwhere(new & ~old)
        row = {"new_wrong_slots":len(changed),"corrected_slots":int((old&~new).sum()),
               "first_new":changed[:30].tolist(),
               "endpoints":{str(i):[int(old[i,:,0].sum()),int(new[i,:,0].sum())] for i in (1193,1914) if i < len(r)}}
        if tol == 2e-6:
            row["strict_wrong_slot_indices"] = {
                "base": np.argwhere(old).tolist(), "candidate": np.argwhere(new).tolist()}
            # Retain magnitudes as well as membership so improvements in one
            # model cannot hide a worse error in another model.
            row["strict_slot_comparison"] = []
            for model_idx, mode, period_idx in np.argwhere(old | new).tolist():
                cell = (model_idx, mode, period_idx)
                row["strict_slot_comparison"].append({
                    "index": list(cell), "reference": finite(r[cell]), "budget": finite(budget[cell]),
                    "base": finite(a["phase_velocity"][cell]), "candidate": finite(b["phase_velocity"][cell]),
                    "base_error": finite(a["phase_velocity"][cell] - r[cell]),
                    "candidate_error": finite(b["phase_velocity"][cell] - r[cell]),
                    "was_wrong": bool(old[cell]), "is_wrong": bool(new[cell]),
                })
        if len(r)>1914 and r.shape[2]>47:
            row["witnesses"] = {}
            for model_idx,period_idx in ((1193,0),(1914,0),(1411,47)):
                item = {}
                for label,values in (("baseline",a["phase_velocity"]),("candidate",b["phase_velocity"]),("reference",r)):
                    item[label] = [float(x) if np.isfinite(x) else None for x in values[model_idx,:K,period_idx]]
                row["witnesses"][f"{model_idx}/{period_idx}"] = item
        for name,data in (("base",a),("candidate",b)):
            metrics = compare(data,ref,budget_rtol=tol)
            row[name]={k:metrics[k] for k in ("set_missing","set_extra","rank_shifts","ordinal_budget_wrong")}
        if group_reference:
            g = load(group_reference)
            gv,gr=g["group_velocity"][:,:K],g["phase_velocity"][:,:K]
            trusted=g["group_velocity_valid"][:,:K] & (np.abs(gr-r)<=budget) & judged
            row["lost_reference_groups"]=int((trusted & a["group_velocity_valid"] & ~old &
                                               (~b["group_velocity_valid"]|new)).sum())
            x=b["group_velocity"]
            group_budget=np.maximum(1e-6,.002*np.maximum(np.abs(gr),np.abs(gv)))
            row["new_wrong_groups"]=int((trusted & ~old & ~new & a["group_velocity_valid"] &
                                b["group_velocity_valid"] & (np.abs(a["group_velocity"]-gv)<=group_budget) &
                                (np.abs(x-gv)>group_budget)).sum())
        report[str(tol)] = row
    def unresolved(data):
        flags = (data["trace_flags"] & 5) != 0
        if "continuity_flags" in data:
            flags |= (data["continuity_flags"] & 4) != 0
        return flags
    report["new_unresolved_traces"] = int((unresolved(b) & ~unresolved(a)).sum())
    changes = {}
    for key in sorted(a.keys() & b.keys()):
        left, right = a[key], b[key]
        if left.shape != right.shape:
            raise ValueError(f"incompatible {key} shapes {left.shape} and {right.shape}")
        if left.dtype.kind == "f" and right.dtype.kind == "f":
            common = np.isfinite(left) & np.isfinite(right)
            delta = np.abs(left[common].astype(np.float64) - right[common].astype(np.float64))
            changes[key] = dict(changed_finite=int(np.count_nonzero(delta)),
                                max_abs_change=float(np.max(delta, initial=0.)),
                                lost_finite=int(np.count_nonzero(np.isfinite(left) & ~np.isfinite(right))),
                                added_finite=int(np.count_nonzero(~np.isfinite(left) & np.isfinite(right))))
        else:
            changes[key] = dict(changed=int(np.count_nonzero(left != right)))
        changes[key]["byte_equal"] = left.dtype == right.dtype and left.tobytes() == right.tobytes()
    report["missing_fields"] = sorted(a.keys() - b.keys())
    report["added_fields"] = sorted(b.keys() - a.keys())
    report["baseline_changes"] = changes
    return report


def main():
    if os.environ.get("MODISP_BENCH_PYTHON"):
        multiprocessing.set_executable(os.environ["MODISP_BENCH_PYTHON"])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("capture","time","compare"))
    p.add_argument("--base",type=Path)
    p.add_argument("--dev-baseline",type=Path,help="frozen development install for a fourth paired comparison")
    p.add_argument("--dev-label",default="dev0",choices=("dev0","dev1","dev2"),help="label for the development baseline")
    p.add_argument("--dev-pair",action="store_true",help="time only the development baseline and candidate")
    p.add_argument("--stage-profile",action="store_true",help="record a separate profiled call after warm timing")
    p.add_argument("--candidate",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--group-reference",type=Path)
    p.add_argument("--inputs",type=Path)
    p.add_argument("--backend",default="cpu")
    p.add_argument("--precision",default="float64")
    p.add_argument("--strategy",default="default")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--cases",nargs="+",default=["wide-dry","dense-dry","large","large-wide"])
    p.add_argument("--physics",choices=["none","kernels","fields","tracking"],default="none")
    p.add_argument("--pairs",type=int,default=11)
    p.add_argument("--group",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.action=="capture":
        setup(args.candidate,args.inputs,args.cases[0],args.backend,args.precision,args.strategy,args.threads,
              args.group,args.physics)
        ms, counters = run(args.output)
        args.output.with_suffix(".stats.json").write_text(json.dumps({"ms":ms,"stats":counters},indent=2)+"\n")
        print(ms,flush=True)
        return
    if args.action=="compare":
        report=census(args.base,args.candidate,args.reference,args.group_reference)
        args.output.write_text(json.dumps(report,indent=2)+"\n")
        return
    if args.dev_pair and not args.dev_baseline:
        p.error("--dev-pair requires --dev-baseline")
    variants = [] if args.dev_pair else [("independent",args.base,"independent"),
                                          ("continuation",args.base,"anchor_continuation")]
    if args.dev_baseline:
        variants.append((args.dev_label,args.dev_baseline,"default"))
    variants.append(("candidate",args.candidate,"default"))
    report={}
    for case in args.cases:
        runs=[]
        for reverse in (False,True):
            timings={}
            counts={}
            with ExitStack() as stack:
                workers={}
                for key,path,strategy in variants:
                    init=(path,args.inputs,case,args.backend,args.precision,strategy,args.threads,args.group,
                          args.physics if key=="candidate" else "none")
                    workers[key]=stack.enter_context(ProcessPoolExecutor(1,initializer=setup,initargs=init,
                                               mp_context=multiprocessing.get_context("spawn")))
                    timings[key]=[]
                for i in range(args.pairs+4):
                    order=list(workers)
                    for key in (reversed(order) if (i+reverse)%2 else order):
                        ms,counts[key]=workers[key].submit(run).result()
                        timings[key].append(ms)
                result = {key:{"first_ms":v[0],"median_ms":float(np.median(v[4:])),
                               "samples_ms":v,"stats":counts[key]} for key,v in timings.items()}
                if args.stage_profile:
                    for key,worker in workers.items():
                        _, diagnostics = worker.submit(run,None,True).result()
                        result[key]["profile"] = diagnostics
            runs.append(result)
        report[case]=runs
        args.output.write_text(json.dumps(report,indent=2)+"\n")
        print(case,flush=True)


if __name__=="__main__":
    main()
