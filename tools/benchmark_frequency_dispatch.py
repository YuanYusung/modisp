"""Compare frequency strategies in one installation using paired public Solver calls."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

from benchmark_modal_forward import model

CASES = ("dense-dry", "wide-dry", "dense-wet", "wide-wet", "dense-love",
         "wide-love", "large", "large-wide")
STRATEGIES = ("independent", "anchor_continuation", "auto")


def compare_results(left, right):
    phase, other = left.phase_velocity, right.phase_velocity
    valid = np.isfinite(phase) & np.isfinite(other)
    delta = np.abs(phase.astype(np.float64) - other.astype(np.float64))
    budgets = {str(t): int(np.count_nonzero(valid & (delta > np.maximum(3e-6, t*np.abs(other)))))
               for t in (2e-5, 2e-6)}
    diff = dict(missing=int(np.count_nonzero(~np.isfinite(phase) & np.isfinite(other))),
                extra=int(np.count_nonzero(np.isfinite(phase) & ~np.isfinite(other))),
                differing_roots_at_tolerance=budgets,
                max_phase_difference=float(np.max(delta[valid], initial=0.)),
                different_root_counts=int(np.count_nonzero(left.root_count != right.root_count)))
    if left.group_velocity is not None:
        diff["missing_groups"] = int(np.count_nonzero(~left.group_velocity_valid & right.group_velocity_valid))
        diff["extra_groups"] = int(np.count_nonzero(left.group_velocity_valid & ~right.group_velocity_valid))
    return diff


def measure(args, name, options, strategies):
    import modisp
    data = model(name, args.inputs)
    if args.family is not None:
        data["wave"] = "love" if args.family == "love" else "rayleigh"
        if args.family == "wet" and np.all(data["vs"][:, 0] > 0):
            for key, value in (("thickness", .08), ("vp", 1.5), ("vs", 0.), ("rho", 1.02)):
                data[key] = np.column_stack((np.full(data[key].shape[0], value), data[key]))
    if args.models is not None:
        for k in ("thickness", "vp", "vs", "rho"):
            data[k] = data[k][:args.models]
    if args.period_count is not None:
        grid = data["periods"]
        indices = np.linspace(0, grid.size - 1, min(args.period_count, grid.size)).astype(int)
        data["periods"] = grid[indices]
    records, samples, results, engines, first = {}, {}, {}, {}, {}
    with ExitStack() as stack:
        for key in strategies:
            engines[key] = stack.enter_context(modisp.Solver(frequency_strategy=key, **options))
            samples[key] = [[], []]
        for order in range(2):
            for repeat in range(args.pairs + args.warmups):
                sequence = strategies if (order + repeat) % 2 == 0 else tuple(reversed(strategies))
                for key in sequence:
                    t0 = time.perf_counter_ns()
                    result = engines[key](**data)
                    elapsed = (time.perf_counter_ns()-t0)*1e-6
                    first.setdefault(key, elapsed)
                    if repeat >= args.warmups:
                        samples[key][order].append(elapsed)
                    results[key] = result
        for key, solver in engines.items():
            stats = solver.stats()
            records[key] = dict(first_ms=first[key], samples_ms=samples[key],
                                median_ms=median(median(r) for r in samples[key]),
                                used=results[key].frequency_strategy_used,
                                reason=results[key].frequency_strategy_reason,
                                stats={k: int(stats[k]) for k in ("workspace_bytes", "chunks", "evaluations",
                                       "continuation_accepted", "continuation_fallbacks", "continuity_suspected",
                                       "continuity_unresolved", "sparse_fp64_checked_roots",
                                       "sparse_fp64_polished_roots", "sparse_fp64_unconfirmed_roots",
                                       "sparse_fp64_evaluations") if k in stats})
            if args.profile_after:
                solver.profile = True
                solver(**data)
                profile = solver.stats()
                records[key]["profile"] = {k: int(value) for k, value in profile.items()
                                           if k.startswith("sparse_fp64_")}
                records[key]["profile"]["timings_s"] = profile["timings_s"]
    reference = strategies[0]
    ratios = {key: [median(a/b for a, b in zip(x, y)) for x, y in zip(samples[key], samples[reference])]
              for key in strategies[1:]}
    return dict(batch=data["vs"].shape[0], layers=data["vs"].shape[1], periods=len(data["periods"]),
                span=float(np.ptp(np.log(data["periods"]))), nmodes=data["nmodes"],
                wave=data["wave"], runs=records, paired_ratios=ratios,
                comparisons={key: compare_results(results[key], results[reference]) for key in strategies[1:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--precision", choices=("float32", "float64"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--accuracy", choices=("auto", "fast", "balanced", "high"), default="auto")
    parser.add_argument("--search-strategy", choices=("shape_adaptive", "qe_adaptive"), default=None)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES[:2])
    parser.add_argument("--group", action="store_true")
    parser.add_argument("--profile-after", action="store_true", help="collect counters in a separate call after timing")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--family", choices=("wet", "love"), help="benchmark a surface fluid or SH on a dry input")
    parser.add_argument("--models", type=int)
    parser.add_argument("--period-count", type=int)
    parser.add_argument("--pairs", type=int, default=5, help="warm pairs per starting order")
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    if args.pairs < 1 or args.warmups < 1 or any(n is not None and n < 1 for n in (args.models, args.period_count)):
        parser.error("pairs, warmups, models and period-count must be positive")
    if len(set(args.strategies)) != len(args.strategies):
        parser.error("each strategy must be selected only once")
    sys.path.insert(0, str(args.runtime.resolve()))
    import modisp
    if Path(modisp.__file__).resolve().parent.parent != args.runtime.resolve():
        raise RuntimeError(f"unexpected installation {modisp.__file__}")
    runs = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    opts = dict(backend=args.backend, precision=args.precision, threads=args.threads, accuracy=args.accuracy,
                device=args.device, workspace_bytes=2**30, group_velocity=args.group)
    if args.search_strategy is not None:
        opts["search_strategy"] = args.search_strategy
    report = dict(version=modisp.__version__, options=opts, strategies=args.strategies,
                  pairs_per_order=args.pairs, warmups_per_order=args.warmups, cases=runs)
    for case in args.cases:
        runs[case] = measure(args, case, opts, args.strategies)
        print(case, {k: round(v["median_ms"], 2) for k, v in runs[case]["runs"].items()}, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
