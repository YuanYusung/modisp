"""Time the public FP64 solve with each optional output at increasing layer counts."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from modisp import Solver


def run(backend):
    periods = np.geomspace(.5, .9, 8)
    options = {"phase": {}, "kernels": {"phase_kernels": True},
               "fields": {"eigenfunctions": True}, "identify": {"identify_modes": True}}
    rows = []
    for layers in (8, 32, 70, 128):
        model = np.empty((4, layers))
        model[:, :-1] = np.array([[1./(layers-1)], [3.], [1.5], [2.]])
        model[:, -1] = [0., 6., 3.5, 2.75]
        for name, extra in options.items():
            samples = []
            with Solver(backend=backend, threads=4, accuracy="auto", precision="float64",
                        frequency_strategy="independent", **extra) as solver:
                for _ in range(4):
                    start = time.perf_counter()
                    result = solver(*model, periods, nmodes=2)
                    samples.append(1000*(time.perf_counter()-start))
                stats = solver.stats()
            row = {"layers": layers, "option": name, "phase_roots": int(result.mode_mask.sum()),
                   "first_ms": samples[0], "warm_samples_ms": samples[1:],
                   "warm_median_ms": float(np.median(samples[1:])),
                   "root_search_workspace_bytes": stats["workspace_bytes"],
                   "mode_overlap_workspace_bytes": stats.get("mode_overlap_workspace_bytes", 0)}
            if name == "kernels":
                masks = result.phase_kernel_valid.values()
                total = sum(v.size for v in masks)
                valid = sum(int(v.sum()) for v in masks)
                row.update(total_components=total, valid_components=valid, valid_fraction=valid/total)
            if result.eigenfunction_flags is not None:
                row.update(field_total=result.eigenfunction_flags.size,
                           field_valid=int((result.eigenfunction_flags == 0).sum()))
            if name == "identify":
                row.update(identified=int(np.count_nonzero(result.mode_order >= 0)),
                           assigned_tracks=int(np.count_nonzero(result.branch_id >= 0)))
            rows.append(row)
    return {"settings": {"B": 1, "K": 2, "T": 8, "periods_s": periods.tolist(),
                         "precision": "float64", "frequency_strategy": "independent", "threads": 4,
                         "model": "1 km homogeneous guide subdivided above an elastic half-space",
                         "repeats": 3, "depths": "layer tops", "wave": "rayleigh"}, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.backend), indent=2)+"\n")
