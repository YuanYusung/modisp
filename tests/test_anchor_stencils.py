"""Check anchor eligibility, grouped derivative stencils, and reuse of failures."""
import os

import numpy as np
import pytest

import modisp


BACKEND = os.environ.get("MODISP_TEST_BACKEND", "cpu")


@pytest.mark.parametrize("layers", [1, 256])
def test_homogeneous_sparse_anchors_and_duplicate_periods(layers):
    # The isolated periods require no tangents. The central interval has
    # physical roots at both anchors even when subdivided into 256 layers.
    periods = np.r_[.3, np.geomspace(1., 1.06, 9), 5., 10.]
    request = np.r_[np.arange(len(periods))[::-1], 4, 4, 2]
    model = np.array([np.full(layers, value) for value in (.001, 6., 3.5, 2.7)])
    model[0, -1] = 0.
    with modisp.Solver(backend=BACKEND, group_velocity=True, threads=1, profile=True, frequency_strategy="anchor_continuation",
                       workspace_bytes=16*1024**2) as solver:
        original = solver(*model, periods, nmodes=2)
        stats = solver.stats()
        repeated = solver(*model, periods[request], nmodes=2)
    assert stats["continuation_derivative_roots"] > 0
    assert stats["continuation_prescreen_skipped_roots"] > 0
    assert stats["continuation_accepted"] > 0
    if BACKEND == "cpu":
        parts = ("continuation_derivative_evaluations", "continuation_window_evaluations",
                 "continuation_gap_evaluations")
        assert sum(stats[key] for key in parts) == stats["continuation_evaluations"]
        assert stats["timings_s"]["continuation_gaps_worker"] > 0.
        # Each corrected homogeneous root has one gap on each side.
        assert stats["continuation_window_refinements"] == stats["continuation_accepted"]
        assert stats["continuation_gap_intervals"] == 2 * stats["continuation_accepted"]
    if BACKEND == "cuda":
        assert 0 < stats["device_workspace_bytes"] <= stats["workspace_budget_bytes"]
    for attribute in ("phase_velocity", "group_velocity", "group_velocity_flags",
                      "group_velocity_valid", "prediction_flags"):
        np.testing.assert_array_equal(getattr(repeated, attribute),
                                      getattr(original, attribute)[..., request])
    assert np.isnan(original.phase_velocity[0, 1]).all()
    np.testing.assert_allclose(original.group_velocity[0, 0], 3.21335062, rtol=2.e-7)
    np.testing.assert_allclose(original.phase_velocity[0, 0], original.group_velocity[0, 0],
                               rtol=2.e-6)


def test_failed_anchor_derivatives_reuse_public_group_diagnostics():
    # This tolerance deliberately lies below the stencil's roundoff floor.
    # Valid phase roots still require a NaN group velocity with a reason.
    args = ([1., 0.], [3., 6.], [1.5, 3.5], [2., 2.7], np.geomspace(.3, .32, 9))
    options = dict(backend=BACKEND, group_velocity=True, group_rtol=1.e-16, threads=1, profile=True)
    with modisp.Solver(frequency_strategy="anchor_continuation", **options) as solver:
        actual = solver(*args, nmodes=3, wave="love")
        stats = solver.stats()
    with modisp.Solver(frequency_strategy="independent", **options) as solver:
        independent = solver(*args, nmodes=3, wave="love")
    assert stats["continuation_derivative_roots"] > 0
    if BACKEND == "cpu" or "continuation_anchor_stencils" in stats["timings_s"]:
        # The serial CUDA ablation can re-evaluate failed derivatives.
        assert stats["group_reused"] > 0
    assert stats["group_invalid"] == np.count_nonzero(actual.group_velocity_flags)
    assert np.any(actual.prediction_flags & int(modisp.PredictionFlag.FALLBACK))
    assert actual.mode_mask.all()
    assert np.all(actual.group_velocity_flags & int(modisp.GroupVelocityFlag.DERIVATIVE_UNSTABLE))
    for name in ("phase_velocity", "group_velocity", "group_velocity_flags", "group_velocity_valid"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(independent, name))
    if BACKEND == "cuda":
        np.testing.assert_array_equal(np.signbit(actual.group_velocity),
                                      np.signbit(independent.group_velocity))


@pytest.mark.skipif(BACKEND != "cpu", reason="CPU coefficient workspace")
def test_cpu_anchor_cache_fits_remaining_budget_and_reloads_model():
    per_layer = getattr(modisp._cpu, "ANCHOR_COEFFICIENT_BYTES_PER_LAYER", 0)
    if not per_layer:
        pytest.skip("CPU coefficient sharing disabled in this build")
    model = np.array([[1., 0.], [3., 6.], [1.5, 3.5], [2., 2.7]])
    periods = np.geomspace(.3, .32, 9)
    opts = dict(backend="cpu", threads=1, group_velocity=True, frequency_strategy="anchor_continuation")
    with modisp.Solver(**opts) as cached:
        cached(*model, periods, nmodes=3, wave="love")
        # Leave room for a single unshared stencil and its primary model.
        reserved = per_layer * model.shape[1] + 7*32
        budget = cached.stats()["primary_workspace_bytes"] - reserved
        with modisp.Solver(workspace_bytes=budget, **opts) as limited:
            for thickness in (1., 1.05):
                model[0, 0] = thickness
                expected = cached(*model, periods, nmodes=3, wave="love")
                actual = limited(*model, periods, nmodes=3, wave="love")
                assert limited.stats()["workspace_bytes"] <= budget
                for name in ("phase_velocity", "group_velocity", "group_velocity_flags",
                             "prediction_flags", "root_count"):
                    assert getattr(expected, name).tobytes() == getattr(actual, name).tobytes()


@pytest.mark.parametrize("wave", ["love", "rayleigh"])
@pytest.mark.parametrize("precision", ["float32", "float64"] if BACKEND == "cuda" else ["float64"])
def test_continuation_cache_lifetime(monkeypatch, wave, precision):
    # Several periods share the original upper bound because fewer than the
    # requested roots exist. Changing the same model arrays changes that grid.
    fields = [np.array(x, dtype=float) for x in ([.24, 0.], [3., 6.], [1.5, 3.5], [2., 2.7])]
    periods = np.geomspace(.2, .204, 24)
    periods = np.r_[periods[::-1], periods[5]]
    options = dict(backend=BACKEND, precision=precision, threads=2, group_velocity=True, profile=True)
    names = (["MODISP_CPU_DENSITY_COORDS"] if BACKEND == "cpu" else
             ["MODISP_CUDA_DENSITY_COORDS", "MODISP_CUDA_WINDOW_EDGES", "MODISP_CUDA_REDUCE_POLISHES"])
    def run(enabled):
        for name in names:
            monkeypatch.setenv(name, str(int(enabled)))
        results = []
        with modisp.Solver(frequency_strategy="anchor_continuation", **options) as solver:
            for depth in (.24, .29):
                fields[0][0] = depth
                result = solver(*fields, periods, wave=wave, nmodes=5)
                results.append((result, solver.stats().copy()))
        return results
    originals, cached = run(False), run(True)
    for (original, baseline), (actual, stats) in zip(originals, cached):
        assert stats["continuation_accepted"] > 0
        assert stats["continuation_density_coordinates_reused"] > 0
        assert stats["continuation_density_inversions"] < baseline["continuation_density_inversions"]
        if BACKEND == "cuda":
            if wave == "rayleigh":
                assert not stats["continuation_window_endpoint_cache_enabled"]
            assert bool(stats["continuation_window_endpoints_reused"]) == bool(stats["continuation_window_endpoint_cache_enabled"])
            assert stats["continuation_fp64_local_polished_roots"] == baseline["continuation_fp64_local_polished_roots"]
        for key in ("phase_velocity", "group_velocity", "group_velocity_flags", "trace_flags",
                    "root_count", "prediction_flags", "search_level", "continuity_flags"):
            assert getattr(original, key).tobytes() == getattr(actual, key).tobytes()
