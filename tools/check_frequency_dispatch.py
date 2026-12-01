"""Check frequency dispatch against dev2 continuation and independent FP64 high roots.

Capture each installed version separately, then judge the resulting directories.
The comparisons keep strategy-specific diagnostics and distinguish changes in
returned roots, group coverage and mode identity from numerical tolerances.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from benchmark_modal_forward import PUBLIC_ARRAYS, census, model as forward_model
from benchmark_continuity import MODEL_FIELDS
from backend_metrics import compare


def holdout_driver():
    path = Path(__file__).resolve().parents[1] / "docs/benchmarks/modal-20261201/holdout.py"
    spec = importlib.util.spec_from_file_location("dispatch_holdout", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def optional_capture(md, opts, output):
    dry = np.array([[1., 3., 1.5, 2.], [0., 6., 3.5, 2.75]])
    wet = np.vstack(([.25, 1.5, 0., 1.], dry))
    periods = np.geomspace(.3, .8, 13)
    periods = np.r_[periods[::-1], periods[5]]
    fields = {}
    for case, model, wave in (("dry", dry, "rayleigh"), ("wet", wet, "rayleigh"), ("love", dry, "love")):
        with md.Solver(**opts, phase_kernels=True, eigenfunctions=True, identify_modes=True,
                       depths=[0., .1, .25, .7, 1., 1.5, 2., 4.]) as solver:
            result = solver(*model.T, periods, nmodes=3, wave=wave)
        for key in ("phase_velocity", "status", "group_velocity", "group_velocity_valid",
                    "eigenfunction_flags", "branch_id", "mode_order", "branch_flags", "branch_match_score"):
            fields[f"{case}_{key}"] = getattr(result, key)
        for key, value in result.phase_kernels.items():
            fields[f"{case}_kernel_{key}"] = value
            fields[f"{case}_kernel_flag_{key}"] = result.phase_kernel_flags[key]
        for key, value in result.eigenfunctions.items():
            fields[f"{case}_field_{key}"] = value
    np.savez_compressed(output / "optional.npz", **fields)


def capture(args):
    sys.path.insert(0, str(args.runtime.resolve()))
    import modisp

    if Path(modisp.__file__).resolve().parent.parent != args.runtime.resolve():
        raise RuntimeError("unexpected modisp installation")
    destination = args.output
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").unlink(missing_ok=True)
    options = dict(backend=args.backend, precision=args.precision, group_velocity=True,
                   threads=args.threads, workspace_bytes=1024**3, profile=args.profile)
    if args.strategy != "default":
        options["frequency_strategy"] = args.strategy
    held = holdout_driver()
    names = ["m06", *held.CASES] if args.cases is None else args.cases
    manifest = {"version": modisp.__version__, "strategy": args.strategy, "backend": args.backend,
                "precision": args.precision, "profile": args.profile, "cases": {}}
    for name in names:
        if name == "optional":
            continue
        if name == "m06":
            data, extra = forward_model(name, args.inputs), {}
        else:
            data, extra = held.model(modisp, name, args.inputs)
        with modisp.Solver(**options, **extra) as solver:
            result = solver(**data)
            stats = solver.stats()
        arrays = {k: getattr(result, k) for k in PUBLIC_ARRAYS if getattr(result, k, None) is not None}
        np.savez_compressed(destination / (name + ".npz"), **arrays)
        digest = sha256()
        for key in (*MODEL_FIELDS, "periods"):
            digest.update(np.ascontiguousarray(data[key]).tobytes())
        manifest["cases"][name] = {"input_sha256": digest.hexdigest(), "used": result.frequency_strategy_used,
                                   "reason": result.frequency_strategy_reason,
                                   "sparse_fp64": {key: value for key, value in stats.items()
                                                   if key.startswith("sparse_fp64_")}}
    manifest["optional"] = args.cases is None or "optional" in args.cases
    if manifest["optional"]:
        optional_capture(modisp, options, destination)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def compare_optional(base, candidate):
    rows = {}
    with np.load(base) as old, np.load(candidate) as new:
        if set(old.files) != set(new.files):
            raise ValueError("optional output field sets differ")
        for key in old.files:
            a, b = old[key], new[key]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f"optional output changed layout: {key}")
            finite = np.isfinite(a) & np.isfinite(b)
            rows[key] = {"byte_equal": a.tobytes() == b.tobytes(),
                         "lost_finite": int(np.count_nonzero(np.isfinite(a) & ~np.isfinite(b))),
                         "added_finite": int(np.count_nonzero(~np.isfinite(a) & np.isfinite(b)))}
            if a.dtype.kind == "f":
                rows[key]["max_abs_change"] = float(np.max(np.abs(a[finite]-b[finite]), initial=0))
            else:
                rows[key]["changed"] = int(np.count_nonzero(a != b))
    return rows


def judge(args):
    held = holdout_driver()
    manifests = [json.loads((p / "manifest.json").read_text()) for p in (args.baseline, args.candidate)]
    left, right = manifests
    if any(left[k] != right[k] for k in ("precision", "backend")) or left["cases"].keys() != right["cases"].keys():
        raise ValueError("precision, backend, or captured cases differ")
    out = {"baseline": left, "candidate": right, "cases": {}}
    for name, info in right["cases"].items():
        if left["cases"][name]["input_sha256"] != info["input_sha256"]:
            raise ValueError(f"model or periods changed for {name}")
        base, candidate = (p / (name + ".npz") for p in (args.baseline, args.candidate))
        high = args.high_phase if name == "m06" else args.high_holdout / (name + ".npz")
        group_high = args.high_group if name == "m06" else high
        # census retains per-slot high-reference errors and 1193/1914/1411 witnesses.
        result = census(base, candidate, high, group_high)
        # Trace totals can conceal regressions offset by improvements elsewhere.
        # Every trace with an ordinal discrepancy at either tolerance appears
        # in the strict union. Recheck root-set and rank differences per trace.
        suspect_rows = {(item["index"][0], item["index"][2])
                        for item in result["2e-06"]["strict_slot_comparison"]}
        with np.load(base) as left_npz, np.load(candidate) as right_npz, np.load(high) as high_npz:
            arrays = [{k: data[k] for k in ("phase_velocity", "trace_flags")}
                      for data in (left_npz, right_npz, high_npz)]
        for tol in (2e-5, 2e-6):
            regressions = []
            for i, j in sorted(suspect_rows):
                small = [{k: value[i:i+1, ..., j:j+1] for k, value in data.items()}
                         for data in arrays]
                before, after = (compare(d, small[2], budget_rtol=tol) for d in small[:2])
                for key in ("set_missing", "set_extra", "rank_shifts"):
                    if after[key] > before[key]:
                        regressions.append({"index": [i, j], "metric": key,
                                            "baseline": before[key], "candidate": after[key]})
            result[str(tol)]["root_set_regressions_by_trace"] = regressions
        with np.load(base) as a, np.load(candidate) as b, np.load(group_high) as ref:
            result["lost_valid_groups_all"] = int(np.count_nonzero(a["group_velocity_valid"] & ~b["group_velocity_valid"]))
            # The per-slot comparisons include group changes even when the
            # two strategies use different flags, search levels and counts.
            for tol in (2e-5, 2e-6):
                if name == "m06":
                    continue  # M06 phase and group reference files are distinct.
                old_masks = held.issue_masks(a, ref, tol)
                new_masks = held.issue_masks(b, ref, tol)
                result[str(tol)]["new_group_error_indices"] = np.argwhere(new_masks[1] & ~old_masks[1]).tolist()
        out["cases"][name] = result
    paths = tuple(p / "optional.npz" for p in (args.baseline, args.candidate))
    optional = [m.get("optional", p.exists()) for m, p in zip(manifests, paths)]
    if optional[0] != optional[1]:
        raise ValueError("optional capture missing on one side")
    if optional[0]:
        out["optional"] = compare_optional(*paths)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    if args.fail_on_regression:
        for name, result in out["cases"].items():
            if result["lost_valid_groups_all"] or result["new_unresolved_traces"]:
                raise SystemExit(f"{name}: lost a valid group velocity or added an unresolved trace")
            for tol in ("2e-05", "2e-06"):
                row = result[tol]
                if any(row[k] for k in ("new_wrong_slots", "lost_reference_groups", "new_wrong_groups",
                                        "root_set_regressions_by_trace")):
                    raise SystemExit(f"{name}: numerical regression at relative tolerance {tol}")
        for key, metrics in out.get("optional", {}).items():
            if metrics["lost_finite"] or metrics.get("changed", 0):
                raise SystemExit(f"optional output {key}: lost coverage or changed labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    cap = subs.add_parser("capture")
    cap.set_defaults(task=capture)
    for option in ("runtime", "inputs", "output"):
        cap.add_argument("--" + option, type=Path, required=True)
    cap.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    cap.add_argument("--precision", choices=("float32", "float64"), required=True)
    cap.add_argument("--strategy", choices=("default", "auto", "independent", "anchor_continuation"), required=True)
    cap.add_argument("--threads", type=int, default=8)
    cap.add_argument("--profile", action="store_true", help="collect native FP64 check counters")
    cap.add_argument("--cases", choices=("m06", "optional", *holdout_driver().CASES), nargs="+")
    check = subs.add_parser("judge")
    check.set_defaults(task=judge)
    check.add_argument("--fail-on-regression", action="store_true")
    for option in ("baseline", "candidate", "high-phase", "high-group", "high-holdout", "output"):
        check.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    args.task(args)
