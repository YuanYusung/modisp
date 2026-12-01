"""Public dispatch, period restoration and explicit search overrides."""
import json
import os

import numpy as np
import pytest

import modisp
from modisp.cli import main


MODEL = ([1., 0.], [3., 6.], [1.5, 3.5], [2., 2.7])
DENSE = np.geomspace(.25, .28, 40)
WIDE = np.geomspace(.25, 10., 40)


def test_reused_solver_dispatches_per_grid_and_restores_all_periods():
    order = np.r_[np.arange(40)[::-1], 4, 4]
    with modisp.Solver(backend="cpu", threads=1, group_velocity=True) as solver:
        for periods, route in ((DENSE, "anchor_continuation"), (WIDE, "independent"),
                               (DENSE, "anchor_continuation")):
            out = solver(*MODEL, periods[order], nmodes=3)
            assert out.frequency_strategy == solver.stats()["frequency_strategy"] == "auto"
            assert out.frequency_strategy_used == solver.kernel_report()["frequency_strategy_used"] == route
            assert out.frequency_strategy_reason == solver.stats()["frequency_strategy_reason"]
            assert solver.stats()["periods_computed"] == len(periods)
            with modisp.Solver(backend="cpu", threads=1, group_velocity=True,
                               frequency_strategy=route) as forced:
                original = forced(*MODEL, periods, nmodes=3)
            for name in ("phase_velocity", "group_velocity", "group_velocity_valid",
                         "trace_flags", "root_count", "search_level"):
                np.testing.assert_array_equal(getattr(out, name), getattr(original, name)[..., order])
            if route == "independent":
                assert np.all(out.prediction_flags == int(modisp.PredictionFlag.BYPASSED))
            else:
                np.testing.assert_array_equal(out.prediction_flags, original.prediction_flags[..., order])


@pytest.mark.parametrize("accuracy,periods,route", [
    ("auto", DENSE[:7], "independent"),
    ("auto", np.geomspace(.25, 32., 8), "independent"),
    ("high", DENSE, "independent"),
    ("fast", WIDE, "anchor_continuation"),
])
def test_eligibility_and_fast_refinement(accuracy, periods, route):
    out = modisp.dispersion_batch(*MODEL, periods, nmodes=2, accuracy=accuracy, backend="cpu")
    assert out.frequency_strategy_used == route


def test_independent_workspace_fits_without_allocating_continuation():
    with modisp.Solver(backend="cpu", threads=1, frequency_strategy="independent") as independent:
        expected = independent(*MODEL, DENSE, nmodes=3)
        budget = independent.stats()["primary_workspace_bytes"]
    with modisp.Solver(backend="cpu", threads=1, workspace_bytes=budget) as auto:
        out = auto(*MODEL, DENSE, nmodes=3)
        assert out.frequency_strategy_used == "independent"
        assert "workspace" in out.frequency_strategy_reason
        assert auto.stats()["primary_workspace_bytes"] <= budget
        np.testing.assert_array_equal(out.phase_velocity, expected.phase_velocity)


def test_cli_reports_auto_request_and_actual_route(tmp_path, capsys):
    source, output = tmp_path/"model.npz", tmp_path/"out.npz"
    np.savez(source, **dict(zip(("thickness", "vp", "vs", "rho"), MODEL)), periods=WIDE)
    assert main(["doctor"]) == 0
    assert json.loads(capsys.readouterr().out)["default_frequency_strategy"] == "auto"
    assert main(["forward", str(source), "--output", str(output), "--backend", "cpu",
                 "--frequency-strategy", "auto", "--nmodes", "2"]) == 0
    with np.load(output, allow_pickle=False) as result:
        assert result["frequency_strategy"].item() == "auto"
        assert result["frequency_strategy_used"].item() == "independent"
        assert result["frequency_strategy_reason"].item()


def test_cuda_dispatch_uses_the_selected_devices_resident_capacity():
    from modisp._frequency_cuda import choose_cuda

    cfg = dict(layers=50, periods=np.geomspace(.25, .5, 64), nmodes=5,
               wave="rayleigh", wet=False, group_velocity=False, precision="float32",
               anchor_stride=4, sm_count=108, fp32_to_fp64=2)
    assert choose_cuda(batch_size=128, **cfg)[0]
    assert not choose_cuda(batch_size=1, **cfg)[0]
    assert not choose_cuda(batch_size=128, **dict(cfg, sm_count=20, fp32_to_fp64=64))[0]


@pytest.mark.skipif(os.environ.get("MODISP_TEST_BACKEND") != "cuda",
                    reason="CUDA FP32 Rayleigh QE confirmation")
def test_qe_guard_keeps_anchor_verification():
    with modisp.Solver(backend="cuda", precision="float32", search_strategy="qe_adaptive", profile=True) as solver:
        result = solver(*MODEL, DENSE, nmodes=3)
        assert result.frequency_strategy_used == "anchor_continuation"
        assert "qe_adaptive" in result.frequency_strategy_reason
        assert solver.stats()["sparse_fp64_checked_roots"] == 0


@pytest.mark.skipif(os.environ.get("MODISP_TEST_BACKEND") != "cuda",
                    reason="requires native CUDA root search")
def test_group_output_preserves_auto_route_at_cuda_workspace_boundary(monkeypatch):
    # With 20 SMs this dense grid needs eight resident models for continuation.
    monkeypatch.setattr(modisp.Solver, "_cuda_frequency_hardware", lambda self: (20, 64))
    model = modisp.random_model_batch(8, 24, seed=20261114, h_min=.04, h_max=.04)
    inputs = dict(**model, periods=np.geomspace(.1, .15, 40), nmodes=5)
    for reserve_groups, route in ((False, "independent"), (True, "anchor_continuation")):
        with modisp.Solver(backend="cuda", frequency_strategy="anchor_continuation",
                           group_velocity=reserve_groups) as anchors:
            anchors(**inputs)
            budget = anchors.stats()["primary_workspace_bytes"]

        options = dict(backend="cuda", workspace_bytes=budget)
        with modisp.Solver(**options) as phase, modisp.Solver(**options, group_velocity=True) as group:
            phase_only = phase(**inputs)
            with_group = group(**inputs)
            assert phase_only.frequency_strategy_used == with_group.frequency_strategy_used == route
            assert phase_only.phase_velocity.tobytes() == with_group.phase_velocity.tobytes()
            assert phase.stats()["workspace_bytes"] < group.stats()["workspace_bytes"] <= budget
