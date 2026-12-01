"""Public CPU searches on finely sampled gradients and their guard cases."""
import numpy as np
import pytest

import modisp


def profile():
    vs = np.interp(np.arange(48), [0, 11, 16, 23, 47], [.9, 1.55, 1.55, 1.4, 2.8])
    h = np.full_like(vs, .08)
    h[-1] = 0.
    return h, 1.8 * vs, vs, 1.7 + .15 * vs


PERIODS = np.geomspace(.6, 1.4, 11)


@pytest.mark.parametrize("wave", ["rayleigh", "love"])
def test_graded_phase_handles_plateau_and_reversal(wave):
    model = profile()
    with modisp.Solver(backend="cpu", threads=1) as solver:
        result = solver(*model, PERIODS, wave=wave, nmodes=4)
        assert "graded solid profiles" in result.frequency_strategy_reason
    with modisp.Solver(backend="cpu", accuracy="high", threads=1) as reference:
        high = reference(*model, PERIODS, wave=wave, nmodes=4)
    np.testing.assert_array_equal(result.root_count, high.root_count)
    np.testing.assert_allclose(result.phase_velocity, high.phase_velocity, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("case", ["thick", "contrast", "reversals", "water"])
def test_graded_screen_retains_full_shape_mesh_for_hard_models(case):
    h, vp, vs, rho = profile()
    if case == "thick":
        h[8] = 2.
    elif case == "contrast":
        rho[20] *= 1.4
    elif case == "reversals":
        vs[1:8:2] *= .92
    else:
        vs[0] = 0.
    with modisp.Solver(backend="cpu", frequency_strategy="independent", threads=1) as solver:
        solver(h, vp, vs, rho, PERIODS[:1], nmodes=4)
        assert solver.stats()["graded_shape_searches"] == 0


def test_graded_close_roots_rechecked_on_original_shape_mesh():
    with modisp.Solver(backend="cpu", close_root_rtol=.5, threads=1) as solver:
        result = solver(*profile(), PERIODS[:1], nmodes=4)
        stats = solver.stats()
    assert stats["graded_shape_searches"] == stats["graded_shape_full_retries"] == 1
    assert np.isfinite(result.phase_velocity).all()


def test_graded_full_retry_preserves_two_bracketed_modes():
    from pathlib import Path

    # A synthetic graded low-velocity zone. The compact grid brackets two
    # modes that the original full shape grid misses between 1.25 and 1.27.
    with np.load(Path(__file__).parent / "data/graded_rayleigh_witness.npz") as data:
        vs = data["vs"]
        model = (data["thickness"], 1.78 * vs, vs, 1.8 + .1 * vs)
    options = dict(backend="cpu", threads=1, close_root_rtol=.12,
                   frequency_strategy="independent")
    with modisp.Solver(**options) as solver:
        result = solver(*model, [1.], nmodes=8)
        assert solver.stats()["graded_shape_conflicts"] == 1
        assert solver.stats()["continuity_unresolved"] == 0
    with modisp.Solver(**options, accuracy="high") as reference:
        high = reference(*model, [1.], nmodes=8)
    np.testing.assert_allclose(result.phase_velocity, high.phase_velocity, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(result.phase_velocity[0, 4:6, 0], [1.26119729, 1.26198975],
                               rtol=2e-6)


def test_exhausted_witness_review_is_local_to_failed_trace(monkeypatch):
    # An ordinary recoverable conflict in the same chunk must still receive
    # independent review even when another row's private guards disagree.
    original = modisp._cpu.CpuSolver.run
    first = True

    def inject(engine, *args):
        nonlocal first
        output = original(engine, *args)
        if first:
            first = False
            phase, flags, stats, levels, counts, _ = output
            flags[:, 0] |= modisp.TRACE_ROOT_CONFLICT | modisp.TRACE_ADAPTIVE_FALLBACK
            flags[0, 0] |= modisp.TRACE_SEARCH_UNCONVERGED
            phase[0, :, 0] = np.nan
            levels[0, 0], counts[0, 0] = -5, -1
            stats["graded_shape_conflicts"] = 2
        return output

    monkeypatch.setattr(modisp._cpu.CpuSolver, "run", inject)
    model = [np.stack([a, a]) for a in profile()]
    with modisp.Solver(backend="cpu", threads=1) as solver:
        result = solver(*model, [1.], nmodes=3)
        assert solver.stats()["continuity_unresolved"] == 1
        assert solver.stats()["continuity_repaired"] == 1
    assert result.search_level[0, 0] == -1
    assert result.root_count[0, 0] == -1
    assert np.all(result.status[0] == int(modisp.SolveStatus.UNRESOLVED))
    assert result.trace_flags[0, 0] & modisp.TRACE_ROOT_CONFLICT
    assert result.continuity_flags[0, 0] & modisp.ContinuityFlag.UNRESOLVED
    assert result.continuity_flags[1, 0] & modisp.ContinuityFlag.REPAIRED
