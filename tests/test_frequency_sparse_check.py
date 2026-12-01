"""Isolated Rayleigh fundamentals in the two-root long-period tail of M06."""
import os
from pathlib import Path

import numpy as np
import pytest

import modisp as md


@pytest.mark.skipif(os.environ.get("MODISP_TEST_BACKEND") != "cuda", reason="CUDA FP32 witness")
def test_auto_independent_checks_isolated_fp32_fundamentals():
    path = Path(__file__).parent / "data" / "dispatch_fp32_sparse.npz"
    if not path.is_file():
        pytest.skip("requires the local FP32 dispatch regression fixture")
    with np.load(path) as z:
        model = [z[k] for k in ("thickness", "vp", "vs", "rho")]
        periods, columns, reference = (z[k] for k in ("periods", "period_indices", "reference"))
    opts = dict(backend="cuda", precision="float32", group_velocity=True, chunk_size=1, profile=True)
    with md.Solver(**opts) as solver:
        result = solver(*model, periods, nmodes=5)
        counts = solver.stats()
        # Reusing the same engine for a different wave must disable this check.
        solver(*model, periods, wave="love", nmodes=5)
        assert solver.stats()["sparse_fp64_checked_roots"] == 0
    rows = np.arange(len(reference))
    assert result.frequency_strategy_used == "independent"
    assert counts["sparse_fp64_polished_roots"] >= len(reference)
    assert np.all(result.trace_flags[rows, columns] & md.TRACE_FP64_REPAIR)
    assert np.all(result.group_velocity_valid[rows, 0, columns])
    np.testing.assert_array_equal(result.root_count[rows, columns], 2)
    budget = np.maximum(3e-6, 2e-6 * abs(reference))
    assert np.all(abs(result.phase_velocity[rows, 0, columns] - reference) <= budget)
    with md.Solver(frequency_strategy="independent", **opts) as solver:
        solver(*model, periods, nmodes=5)
        assert solver.stats()["sparse_fp64_checked_roots"] == 0
