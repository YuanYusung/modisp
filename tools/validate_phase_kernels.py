"""Compare fixed-period layer derivatives with QED variational kernels and independently re-solved models."""
import argparse
import ctypes as C
import json
from pathlib import Path

import numpy as np
import modisp


PARAMETERS = ("thickness", "vp", "vs", "rho")
MODELS = [0, 376, 1001, 1193, 1453, 1881, 1914]
QED_REF = "ed1b5dd7b449a2b3a27bb8e6581278790f5df8aa"


class QED:
    """Flat-earth CPS functions in the locked QEDispInv Fortran source."""

    def __init__(self, path):
        self.lib = C.CDLL(str(path.resolve()))
        floats = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C")
        doubles = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C")
        ptr = C.POINTER(C.c_double)
        self.lib.sregn96_.argtypes = [floats]*4+[C.c_int]+[ptr]*3+[doubles]*8+[C.c_int]
        self.lib.slegn96_.argtypes = [floats]*3+[C.c_int]+[ptr]*3+[doubles]*5+[C.c_int]
        self.lib.sregn96_.restype = self.lib.slegn96_.restype = None

    def __call__(self, model, period, speed, wave):
        m = np.ascontiguousarray(model, dtype=np.float32)
        layers = m.shape[1]
        kernels = np.zeros((4, layers))
        fields = np.zeros_like(kernels)
        t, c, group = map(C.c_double, (period, speed, 0.))
        args = [layers, C.byref(t), C.byref(c), C.byref(group)]
        if wave == "love":
            self.lib.slegn96_(m[0], m[2], m[3], *args, fields[0], fields[1],
                              kernels[2], kernels[0], kernels[3], 0)
        else:
            self.lib.sregn96_(*m, *args, *fields, kernels[1], kernels[2],
                              kernels[0], kernels[3], 0)
        return kernels


def perturbation(model, periods, wave, baseline, steps, threads):
    """Require both signs at both scales to remain within the original root's neighbor midpoints."""
    k = 5
    center = baseline[:, :k]
    below = np.concatenate((np.full_like(center[:, :1], -np.inf), center[:, :-1]), axis=1)
    above = baseline[:, 1:k+1]
    lower = np.where(np.isfinite(below), (center+below)/2., -np.inf)
    upper = np.where(np.isfinite(above), (center+above)/2., np.inf)
    slopes = np.full((len(steps), *center.shape, 4, model.shape[-1]), np.nan)
    with modisp.Solver(backend="cpu", threads=threads, frequency_strategy="independent",
                       accuracy="high", c_tol_rel=1e-11) as solver:
        for i in range(4):
            for j in range(model.shape[-1]):
                if (i == 0 and j == model.shape[-1]-1) or (wave == "love" and i == 1):
                    slopes[..., i, j] = np.where(np.isfinite(center), 0., np.nan)
                    continue
                base = model[i, :, j]
                for q, step in enumerate(steps):
                    phases = []
                    for sign in (-1., 1.):
                        changed = model.copy()
                        changed[i, :, j] = base*(1.+sign*step)
                        roots = solver(*changed, periods, nmodes=k+1, wave=wave).phase_velocity[:, :k]
                        phases.append(np.where((roots > lower) & (roots < upper), roots, np.nan))
                    slopes[q, ..., i, j] = (phases[1]-phases[0])/(2*step*base[:, None, None])
    return slopes


def judge(actual, reference, factor):
    mask = np.isfinite(actual) & np.isfinite(reference)
    err = np.abs((actual-reference)*factor)[mask]
    scaled = np.abs(reference*factor)[mask]
    return {"compared": int(mask.sum()), "max_abs_dimensionless": float(err.max()),
            "p99_abs_dimensionless": float(np.quantile(err, .99)),
            "outside_mixed_budget": int((err > 1e-5+1e-3*scaled).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--qed-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="write .json and .npz using this basename")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-perturbation", action="store_true")
    args = parser.parse_args()
    with np.load(args.inputs/"solid24.npz") as data:
        # QED accepts FP32 model inputs. Quantization before both solvers
        # gives the comparison a single physical medium.
        model = np.array([data[p][MODELS] for p in PARAMETERS], dtype=np.float32).astype(float)
    periods = np.load(args.inputs/"periods64.npy")[::8]
    external = QED(args.qed_library)
    steps = (1e-4, 5e-5)
    raw = dict(model=model, model_indices=MODELS, periods=periods, perturbation_steps=steps)
    report = dict(qed_ref=QED_REF, model_indices=MODELS, periods_s=periods.tolist(), steps=steps)
    for wave in ("rayleigh", "love"):
        options = dict(backend="cpu", threads=args.threads, accuracy="high",
                       frequency_strategy="independent", c_tol_rel=1e-11)
        with modisp.Solver(**options, phase_kernels=True) as solver:
            result = solver(*model, periods, nmodes=5, wave=wave)
        c = result.phase_velocity
        actual = np.stack([result.phase_kernels[key] for key in PARAMETERS], axis=-2)
        flags = np.stack([result.phase_kernel_flags[key] for key in PARAMETERS], axis=-2)
        reference = np.full_like(actual, np.nan)
        for b, k, t in zip(*np.where(np.isfinite(c))):
            reference[b, k, t] = external(model[:, b], periods[t], c[b, k, t], wave)
        factor = np.moveaxis(model, 0, 1)[:, None, None]/c[..., None, None]
        fixed_zero = np.zeros_like(actual, dtype=bool)
        fixed_zero[..., 0, -1] = True
        if wave == "love":
            fixed_zero[..., 1, :] = True
        fixed_zero &= np.isfinite(actual)
        info = dict(qed=judge(actual, reference, factor),
                    known_zero_components=int(fixed_zero.sum()),
                    nonzero_at_known_zero=int(np.count_nonzero(actual[fixed_zero])))
        values, counts = np.unique(flags, return_counts=True)
        info["component_flags"] = {int(i): int(n) for i, n in zip(values, counts)}
        for name, a in (("phase", c), ("kernel", actual), ("flags", flags), ("qed", reference)):
            raw[f"{wave}_{name}"] = a
        if not args.skip_perturbation:
            with modisp.Solver(**options) as solver:
                guard = solver(*model, periods, nmodes=6, wave=wave).phase_velocity
            # The extra guard must not silently change which center is being compared.
            aligned = np.abs(guard[:, :5]-c) <= 2e-7*c
            fd = perturbation(model, periods, wave, guard, steps, args.threads)
            rich = (4*fd[1]-fd[0])/3
            fd_error = np.abs((rich-fd[1])*factor)
            converged = aligned[..., None, None] & (fd_error <= 2e-6+2e-4*np.abs(rich*factor))
            rich = np.where(converged, rich, np.nan)
            info["perturbation"] = judge(actual, rich, factor)
            info["perturbation"]["from_perturbed_resolves"] = int(np.sum(
                np.isfinite(actual) & np.isfinite(rich) & ~fixed_zero))
            info["perturbation"]["excluded_valid_components"] = int(np.sum(np.isfinite(actual)&~np.isfinite(rich)))
            raw[wave+"_perturbed_derivatives"] = fd
            raw[wave+"_perturbed_converged"] = converged
        report[wave] = info
        print(wave, info, flush=True)
    np.savez_compressed(args.output.with_suffix(".npz"), **raw)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n")
    for wave in ("rayleigh", "love"):
        item = report[wave]
        failed = item["nonzero_at_known_zero"] or item["qed"]["outside_mixed_budget"]
        if not args.skip_perturbation:
            failed |= item["perturbation"]["outside_mixed_budget"]
        if failed:
            raise SystemExit(f"{wave} kernel verification failed; see {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
